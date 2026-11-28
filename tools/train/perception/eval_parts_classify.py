"""Evaluate one wrist close look per public part, including decoys and clutter."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from time import perf_counter

import cv2
import mujoco
import numpy as np

from eval_fixture import ROOMS, body_pose, parse_seeds, post
from policy.common.config import TABLE_Z_M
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


def _capture(engine: str, tasks: list[str], seeds: list[int], views: Path) -> None:
    kin = Kinematics()
    wrist = kin.model.camera("wrist").id
    parent_name = kin.model.body(int(kin.model.cam_bodyid[wrist])).name
    rows = []
    for task in tasks:
        for i, seed in enumerate(seeds):
            room = ROOMS[i % len(ROOMS)]
            request = {"task_id": task, "seed": seed, "max_steps": 1200, "render_pose": True,
                       "options": {"room": room, "profile": "public"}}
            reset = post(engine, "/reset", request)
            gt = reset["render_pose"]
            bodies = gt["bodies"]
            base_z = bodies["base_link"][2]
            parent_pos, parent_rot = body_pose(bodies, parent_name, base_z)
            rng = np.random.default_rng(seed)
            for name, (part_id, _) in gt["parts"].items():
                pos, rot = body_pose(bodies, name, base_z)
                angle = rng.uniform(0, 2 * np.pi)
                prior = pos[:2] + PRIOR_ERROR_M * np.array([np.cos(angle), np.sin(angle)])
                centre = np.r_[prior, TABLE_Z_M + LOOK_HEIGHT_M]
                # MuJoCo folds the tool_mount frame into the compiled camera's parent-relative pose.
                local_pos = parent_rot.T @ (centre - parent_pos)
                local_rot = parent_rot.T
                look = {"pos": local_pos.tolist(), "xyaxes": local_rot[:, :2].T.ravel().tolist(),
                        "fovy": WRIST_FOVY_DEG}
                render = post(engine, "/reset", {**request, "camera_poses": {"wrist": look}})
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
                rows.append(dict(task=task, seed=seed, room=room, name=name, part_id=part_id,
                                 state=_state(part_id, rot).value, xy=pos[:2].tolist(),
                                 prior=prior.tolist(), camera_position=camera.position.tolist(),
                                 camera_rotation=camera.rotation.tolist(), image=filename))
            print(f"CAPTURED {task} seed={seed} room={room} parts={len(gt['parts'])}", flush=True)
    (views / "labels.json").write_text(json.dumps(rows, indent=2))


def _distribution(values: list[float]) -> dict[str, float]:
    return {name: round(float(value), 3) for name, value in zip(
        ("median", "p95", "max"), np.percentile(values, [50, 95, 100]))}


def _evaluate(views: Path, out: Path, tasks: list[str], seeds: list[int]) -> None:
    labels = json.loads((views / "labels.json").read_text())
    labels = [r for r in labels if r["task"] in tasks and r["seed"] in seeds]
    if {(r["task"], r["seed"]) for r in labels} != {(task, seed) for task in tasks for seed in seeds}:
        raise ValueError("Capture does not contain every requested task/seed")
    rows = []
    for gt in labels:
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
        size_ok = sum(r["part_id"] == r["pred_part_id"] for r in group)
        state_ok = sum(r["state"] == r["pred_state"] for r in group)
        xy = [r["xy_mm"] for r in group]
        print("SUMMARY " + json.dumps({
            "task": task, "episodes": len({(r["task"], r["seed"]) for r in group}), "parts": len(group),
            "kind_size_correct": size_ok, "kind_size_pct": round(100 * size_ok / len(group), 2),
            "state_correct": state_ok, "state_pct": round(100 * state_ok / len(group), 2),
            "xy_mm": _distribution(xy), "xy_under_3mm": sum(e < 3 for e in xy),
            "latency_ms": _distribution([r["latency_ms"] for r in group]),
        }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    parser.add_argument("--tasks", default=TASKS)
    parser.add_argument("--seeds", default="0-49")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-only", action="store_true")
    mode.add_argument("--replay", type=Path, help="Read views from an earlier capture directory")
    args = parser.parse_args()
    tasks, seeds = args.tasks.split(","), parse_seeds(args.seeds)
    args.out.mkdir(parents=True, exist_ok=True)
    views = args.replay or args.out / "views"
    if not args.replay:
        views.mkdir(exist_ok=True)
        _capture(args.engine, tasks, seeds, views)
    if not args.capture_only:
        _evaluate(views, args.out, tasks, seeds)


if __name__ == "__main__":
    main()
