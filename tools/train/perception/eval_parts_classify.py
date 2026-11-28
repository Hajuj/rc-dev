"""Evaluate one wrist close look per part, including decoys and clutter.

For B33, build the served pack with `python -m tools.eval.packs <dir>`, start rc_engine
with `--task-packs <dir>`, and select `--task-packs tools/tasks_extra --profile eval` here.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import mujoco
import numpy as np

from eval_fixture import REPO_ROOT, ROOMS, body_pose, parse_seeds, post
from policy.common.config import MAX_CHUNK, TABLE_Z_M
from policy.common.kit import KIT, PartKind
from policy.common.types import StartState
from policy.kinematics import Kinematics
from policy.perception.camera import camera_from_mujoco
from policy.perception.config import WRIST_FOVY_DEG
from policy.perception.parts_classify import classify_part

TASKS = "bolt_to_tray,bolt_and_nut_to_fixture"
LOOK_HEIGHT_M = 0.20
PRIOR_ERROR_M = 0.010


def _state(part_id: str, rotation: np.ndarray) -> StartState:
    kind = KIT[part_id].kind
    if kind == PartKind.BOLT:
        up = rotation[2, 0]
        if up < -0.98:
            return StartState.ON_HEAD
        if up > 0.98:
            return StartState.HEAD_UP
        return StartState.LYING if abs(up) < 0.20 else StartState.LEANING
    return StartState.ON_EDGE if kind == PartKind.NUT and abs(rotation[2, 2]) < 0.5 else StartState.FLAT


def _task_ids(tasks: str | None, task_packs: Path | None) -> list[str]:
    if task_packs is None:
        return (tasks or TASKS).split(",")
    ids = [json.loads(path.read_text())["task_id"] for path in sorted(task_packs.glob("*.json"))]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Expected task JSON files with unique IDs in {task_packs}")
    return ids


def _reset_options(profile: str, index: int) -> dict[str, str]:
    return {"profile": profile, "room": ROOMS[index % len(ROOMS)]} if profile == "public" else {"profile": profile}


def _record_stop(reply: dict, stops: dict[str, dict], task: str, seed: int) -> None:
    stop = reply.get("info", {}).get("protective_stop")
    if stop is not None:
        stops[reply["episode_id"]] = {"task": task, "seed": seed, **stop}


def _safety_report(stops: dict[str, dict]) -> dict:
    counts = dict.fromkeys(("box", "J1", "J3", "flange_speed", "other"), 0)
    for stop in stops.values():
        limit = stop["limit"]
        category = "box" if limit.startswith("plane:") else {
            "joint:J1": "J1", "joint:J3": "J3", "speed:tcp": "flange_speed",
        }.get(limit, "other")
        counts[category] += 1
    return {"counts": counts, "events": list(stops.values())}


def _arm_look(engine: str, reset: dict, xy: np.ndarray, policy, episode) -> tuple[dict | None, str, dict | None]:
    from policy.entry_config import LOOK_SETTLE_STEPS, PART_LOOK_HEIGHT_M
    from policy.safety import hold

    policy.state.tracker.reset()
    if not policy._queue_look(episode, xy, PART_LOOK_HEIGHT_M):
        return None, "plan_rejected", None
    actions = list(episode.look_actions) + [hold(policy.cfg.gripper_open)] * LOOK_SETTLE_STEPS
    reply = reset
    for start in range(0, len(actions), MAX_CHUNK):
        reply = post(engine, "/step", {
            "episode_id": episode.episode_id, "step": reply["step"], "render_pose": True,
            "action": {"type": "action_chunk", "actions": actions[start:start + MAX_CHUNK]},
        })
        if reply.get("done"):
            status = "protective_stop" if reply.get("info", {}).get("protective_stop") else "episode_ended"
            return None, status, reply
    return reply, "captured", reply


def _capture(engine: str, tasks: list[str], seeds: list[int], views: Path, profile: str,
             arm_driven: bool = False) -> None:
    kin = Kinematics()
    wrist = kin.model.camera("wrist").id
    parent_name = kin.model.body(int(kin.model.cam_bodyid[wrist])).name
    arm_policy = None
    if arm_driven:
        sys.path.insert(0, str(REPO_ROOT / "rc_sdk"))
        from policy.entry import EpisodeContext, TeamPolicy
        from policy.episode import EpisodeState

        arm_policy = TeamPolicy()
        arm_policy.kin, arm_policy.state = kin, EpisodeState(kin)
    rows = []
    stops = {}
    for task in tasks:
        for i, seed in enumerate(seeds):
            request = {"task_id": task, "seed": seed, "max_steps": 1200, "render_pose": True,
                       "options": _reset_options(profile, i)}
            reset = post(engine, "/reset", request)
            _record_stop(reset, stops, task, seed)
            gt = reset["render_pose"]
            bodies = gt["bodies"]
            base_z = bodies["base_link"][2]
            parent_pos, parent_rot = body_pose(bodies, parent_name, base_z)
            rng = np.random.default_rng(seed)
            for name, (part_id, _) in gt["parts"].items():
                pos, rot = body_pose(bodies, name, base_z)
                angle = rng.uniform(0, 2 * np.pi)
                prior = pos[:2] + PRIOR_ERROR_M * np.array([np.cos(angle), np.sin(angle)])
                if arm_policy is not None:
                    attempt = post(engine, "/reset", request)
                    _record_stop(attempt, stops, task, seed)
                    render, status, final = _arm_look(engine, attempt, prior, arm_policy,
                                                      EpisodeContext(attempt["episode_id"]))
                    if final is not None:
                        _record_stop(final, stops, task, seed)
                    row = dict(task=task, seed=seed, room=gt["room"], profile=profile, name=name,
                               part_id=part_id, state=_state(part_id, rot).value, xy=pos[:2].tolist(),
                               prior=prior.tolist(), image=None, capture_status=status)
                    if render is not None:
                        rendered = render["render_pose"]["bodies"]
                        final_pos, final_rot = body_pose(rendered, name, rendered["base_link"][2])
                        pose = kin.wrist_camera(render["observation"]["proprio"]["joint_pos"])
                        filename = f"{task}_{seed}_{name}.jpg"
                        (views / filename).write_bytes(base64.b64decode(render["observation"]["images"]["wrist"]))
                        row.update(xy=final_pos[:2].tolist(), state=_state(part_id, final_rot).value,
                                   camera_position=pose.position.tolist(), camera_rotation=pose.rotation.tolist(),
                                   image=filename)
                    rows.append(row)
                    continue
                centre = np.r_[prior, TABLE_Z_M + LOOK_HEIGHT_M]
                # MuJoCo folds the tool_mount frame into the compiled camera's parent-relative pose.
                local_pos = parent_rot.T @ (centre - parent_pos)
                local_rot = parent_rot.T
                look = {"pos": local_pos.tolist(), "xyaxes": local_rot[:, :2].T.ravel().tolist(),
                        "fovy": WRIST_FOVY_DEG}
                render = post(engine, "/reset", {**request, "camera_poses": {"wrist": look}})
                _record_stop(render, stops, task, seed)
                rendered_bodies = render["render_pose"]["bodies"]
                if rendered_bodies[name] != bodies[name]:
                    raise RuntimeError(f"Camera override changed the part pose: {task}/{seed}/{name}")
                kin.model.cam_pos[wrist] = local_pos
                mujoco.mju_mat2Quat(kin.model.cam_quat[wrist], local_rot.ravel())
                pose = kin.wrist_camera(render["observation"]["proprio"]["joint_pos"])
                camera = camera_from_mujoco(pose.position, pose.rotation, WRIST_FOVY_DEG)
                rendered_pos, rendered_rot = body_pose(rendered_bodies, parent_name, base_z)
                engine_camera = camera_from_mujoco(rendered_pos + rendered_rot @ local_pos,
                                                   rendered_rot @ local_rot, WRIST_FOVY_DEG)
                if not (np.allclose(camera.position, engine_camera.position, atol=1e-6)
                        and np.allclose(camera.rotation, engine_camera.rotation, atol=1e-6)
                        and np.allclose(camera.position, centre, atol=1e-6)
                        and np.allclose(camera.rotation, np.eye(3), atol=1e-6)):
                    raise RuntimeError(f"Unexpected look pose: {task}/{seed}/{name}")
                filename = f"{task}_{seed}_{name}.jpg"
                (views / filename).write_bytes(base64.b64decode(render["observation"]["images"]["wrist"]))
                rows.append(dict(task=task, seed=seed, room=gt["room"], profile=profile, name=name, part_id=part_id,
                                 state=_state(part_id, rot).value, xy=pos[:2].tolist(),
                                 prior=prior.tolist(), camera_position=camera.position.tolist(),
                                 camera_rotation=camera.rotation.tolist(), image=filename))
            print(f"CAPTURED {task} seed={seed} room={gt['room']} parts={len(gt['parts'])}", flush=True)
    (views / "labels.json").write_text(json.dumps(rows, indent=2))
    safety = _safety_report(stops)
    (views / "safety.json").write_text(json.dumps(safety, indent=2))
    print("SAFETY " + json.dumps(safety["counts"]), flush=True)


def _distribution(values: list[float]) -> dict[str, float]:
    return {name: round(float(value), 3) for name, value in zip(
        ("median", "p95", "max"), np.percentile(values, [50, 95, 100]))}


def _summary(group: list[dict]) -> dict:
    scored = [r for r in group if r["xy_mm"] is not None]
    failures = Counter(r.get("capture_status", "unknown") for r in group if r["xy_mm"] is None)
    size_ok = sum(r["part_id"] == r["pred_part_id"] for r in scored)
    state_ok = sum(r["state"] == r["pred_state"] for r in scored)
    xy = [r["xy_mm"] for r in scored]
    latency = [r["latency_ms"] for r in scored]
    return {
        "episodes": len({(r["task"], r["seed"]) for r in group}), "parts": len(group), "views": len(scored),
        "capture_failures": len(group) - len(scored), "capture_failures_by_reason": dict(failures),
        "kind_size_correct": size_ok, "kind_size_pct": round(100 * size_ok / len(scored), 2) if scored else None,
        "state_correct": state_ok, "state_pct": round(100 * state_ok / len(scored), 2) if scored else None,
        "xy_mm": _distribution(xy) if xy else None, "xy_under_3mm": sum(e < 3 for e in xy),
        "latency_ms": _distribution(latency) if latency else None,
    }


def _kit_summaries(rows: list[dict]) -> list[dict]:
    summaries = []
    for part_id in KIT:
        group = [r for r in rows if r["part_id"] == part_id]
        if not group:
            summaries.append({"part_id": part_id, "parts": 0})
            continue
        states = {state.value: _summary([r for r in group if r["state"] == state.value])
                  for state in StartState if any(r["state"] == state.value for r in group)}
        summaries.append({"part_id": part_id, **_summary(group), "by_state": states})
    return summaries


def _evaluate(views: Path, out: Path, tasks: list[str], seeds: list[int], profile: str) -> None:
    labels = json.loads((views / "labels.json").read_text())
    labels = [r for r in labels if r["task"] in tasks and r["seed"] in seeds
              and r.get("profile", "public") == profile]
    if {(r["task"], r["seed"]) for r in labels} != {(task, seed) for task in tasks for seed in seeds}:
        raise ValueError(f"Capture does not contain every requested task/seed for profile {profile}")
    rows = []
    for gt in labels:
        if gt["image"] is None:
            rows.append({**gt, "pred_part_id": "", "pred_state": StartState.UNKNOWN.value,
                         "xy_mm": None, "latency_ms": None, "confidence": 0.0})
            continue
        bgr = cv2.imread(str(views / gt["image"]))
        if bgr is None:
            raise ValueError(f"Missing view: {gt['image']}")
        camera = camera_from_mujoco(gt["camera_position"], gt["camera_rotation"], WRIST_FOVY_DEG)
        start = perf_counter()
        estimate = classify_part(bgr, camera, gt["prior"])
        elapsed = (perf_counter() - start) * 1000
        rows.append({**gt, "pred_part_id": estimate.part_id, "pred_state": estimate.start_state.value,
                     "xy_mm": 1000 * float(np.linalg.norm(np.asarray(estimate.position[:2]) - gt["xy"])),
                     "latency_ms": elapsed, "confidence": estimate.confidence})
    (out / "rows.json").write_text(json.dumps(rows, indent=2))
    for task in [*tasks, "all"]:
        group = [r for r in rows if task == "all" or task == r["task"]]
        print("SUMMARY " + json.dumps({"task": task, **_summary(group)}), flush=True)
    kit = _kit_summaries(rows)
    (out / "by_kit_part.json").write_text(json.dumps(kit, indent=2))
    for row in kit:
        print("KIT " + json.dumps(row), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tasks", help=f"Comma-separated task IDs (default: {TASKS})")
    selection.add_argument("--task-packs", type=Path, help="Select all task IDs from this task-pack directory")
    parser.add_argument("--profile", choices=("public", "eval"), default="public")
    parser.add_argument("--arm-driven", action="store_true", help="Collect real B24 look motions instead of overrides")
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-only", action="store_true")
    mode.add_argument("--replay", type=Path, help="Read views from an earlier capture directory")
    args = parser.parse_args()
    tasks, seeds = _task_ids(args.tasks, args.task_packs), parse_seeds(args.seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    views = args.replay or args.out / "views"
    if not args.replay:
        views.mkdir(exist_ok=True)
        _capture(args.engine, tasks, seeds, views, args.profile, args.arm_driven)
    if not args.capture_only:
        _evaluate(views, args.out, tasks, seeds, args.profile)


if __name__ == "__main__":
    main()
