"""Camera-policy suite run: a real `rc_sdk` policy on the proxy + held-out tasks, in-process, with its own perception.

The policy gets exactly what `/act` would deliver (the engine's own `encode_obs`: three live JPEGs, three goal
JPEGs, instruction, proprio) and its replies go through the same action validation as in the runner. The table has
the same columns as `expert_suite` (the privileged ceiling of the same controller), so the gap caused by
perception and task reading is explicit. Because the engine is in-process, each episode also records how far the
policy's scene was from ground truth (fixture error, goal parts found, kit ids, xy error, TaskSpec right or wrong).

    MUJOCO_GL=cgl RC_WEIGHTS_DIR=<snapshot> PYTHONPATH=pack/engine:rc_sdk:. python -m tools.eval.policy_suite \
        --suite all --seeds 0-2 --profile public --out runs/<HHMM>-scene/suite-public

Frames are rendered only for the observations the policy sees (not for the steps inside an action chunk). This
never measures the HTTP path, latency under the judged image or memory: `tools/eval/run_eval.py` does.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tools.eval.expert_suite import (
    MAX_STEPS, PUBLIC_TASKS, Episode, goal_shape, parse_seeds, record_goals, record_peaks, record_phase, report)
from tools.eval.packs import build_task_packs

JPEG_QUALITY = 90
MATCH_RADIUS_M = 0.04          # a scene part within this distance of a true part is that part

_catalog: Any = None
_policy: Any = None


@dataclass
class PolicyEpisode(Episode):
    perception: dict = field(default_factory=dict)
    act_seconds: float = 0.0
    act_calls: int = 0
    act_max_s: float = 0.0


def _init_worker(packs_dir: str, policy_path: str, threads: int) -> None:
    global _catalog, _policy
    import torch

    torch.set_num_threads(threads)
    tasks = importlib.import_module("rc_engine.tasks")  # dev-only: pack/engine on PYTHONPATH
    packs = importlib.import_module("rc_engine.packs")
    _catalog = tasks.builtin_catalog()
    packs.load_packs(packs_dir, _catalog)
    module, _, name = policy_path.partition(":")
    _policy = getattr(importlib.import_module(module), name)()
    _policy.load()


def _run(job: tuple[str, int, str]) -> PolicyEpisode:
    task_id, seed, profile = job
    episode = PolicyEpisode(task_id, seed, profile, None, [])
    started = time.perf_counter()
    try:
        _drive(episode)
    except Exception as exc:  # noqa: BLE001 - one broken task must not stop the sweep
        episode.error = f"{type(exc).__name__}: {exc}"
    episode.seconds = round(time.perf_counter() - started, 2)
    return episode


def _scene_report(env: Any, policy: Any) -> dict:
    """The policy's scene and TaskSpec against engine ground truth (only for policies that expose them)."""
    from tools.expert.expert import scene_from_engine

    ep = getattr(policy, "episode", None)
    scene, spec = getattr(ep, "scene", None), getattr(ep, "spec", None)
    if scene is None:
        return {"scene": False}
    truth = scene_from_engine(env)
    out: dict[str, Any] = {"scene": True}
    out["fixture_xy_mm"] = round(1000 * math.dist(scene.fixture.position[:2], truth.fixture.position[:2]), 2)
    out["fixture_yaw_deg"] = round(abs(math.degrees(math.remainder(scene.fixture.yaw - truth.fixture.yaw, math.tau))), 2)
    names: dict[str, str] = {}                      # policy track id -> engine part name
    for true_part in truth.parts:
        near = [p for p in scene.parts if math.dist(p.position[:2], true_part.position[:2]) < MATCH_RADIUS_M]
        if near:
            best = min(near, key=lambda p: math.dist(p.position[:2], true_part.position[:2]))
            names[best.track_id] = true_part.track_id
    goal_parts = [g.part for g in env.task.goals]
    found = {name: track for track, name in names.items()}
    out["goal_parts"] = len(goal_parts)
    out["goal_found"] = sum(1 for name in goal_parts if name in found)
    out["goal_kit_ok"] = sum(1 for name in goal_parts if name in found and
                             scene.part(found[name]).part_id == truth.part(name).part_id)
    errors = [1000 * math.dist(scene.part(found[n]).position[:2], truth.part(n).position[:2])
              for n in goal_parts if n in found]
    out["goal_xy_mm"] = round(max(errors), 2) if errors else None
    out["extra_parts"] = len(scene.parts) - len(names)
    if spec is not None:
        want = sorted((g.part, g.seat, g.on or "", g.pose or "") for g in env.task.goals)
        got = sorted((names.get(p.part_track_id, "?"), p.seat, names.get(p.on, "?") if p.on else "", p.pose)
                     for p in spec.placements)
        out["spec_ok"] = want == got
        out["spec"] = [f"{a}->{b or c}" for a, b, c, _ in got]
    return out


def _refresh_report(env: Any, scene: Any, before: Any, step: int) -> list[dict]:
    """Parts whose estimate changed between two scenes of the policy (a relook), against ground truth now:
    xy and z error (mm), angle between the estimated and the true main axis (bolt: head direction; else body z)."""
    from policy.controller.grasp import quat_to_matrix
    from tools.expert.expert import scene_from_engine

    truth = scene_from_engine(env)
    out = []
    for part in scene.parts:
        old = before.part(part.track_id) if before is not None else None
        if old is None or old == part:
            continue
        same_kit = [t for t in truth.parts if t.part_id == part.part_id]
        if not same_kit:
            continue
        true_part = min(same_kit, key=lambda t: math.dist(t.position[:2], part.position[:2]))
        column = 0 if part.part_id.startswith("bolt_") else 2
        a, b = quat_to_matrix(part.orientation)[:, column], quat_to_matrix(true_part.orientation)[:, column]
        cosine = float(a @ b) if column == 0 else abs(float(a @ b))
        out.append({"step": step, "track": part.track_id, "kit": part.part_id, "state": part.start_state.value,
                    "xy_mm": round(1000 * math.dist(part.position[:2], true_part.position[:2]), 1),
                    "z_mm": round(1000 * (part.position[2] - true_part.position[2]), 1),
                    "axis_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))), 1),
                    "true_axis_z": round(float(b[2]), 3),
                    "estimate": [round(float(v), 5) for v in (*part.position, *part.orientation)],
                    "truth": [round(float(v), 5) for v in (*true_part.position, *true_part.orientation)]})
    return out


def _drive(episode: PolicyEpisode) -> None:
    from policy.safety import validate_action

    schema = importlib.import_module("rc_engine.schema")
    env = _catalog.make(episode.task)
    env.render = True
    options = {"profile": episode.profile} if episode.profile != "public" else None
    raw = env.reset(seed=episode.seed, options=options)
    kinds = {name: part.part.shape for name, part in env._parts.items()}  # noqa: SLF001 - no public part table
    episode.shapes = [goal_shape(kinds.get(g.part, "?"), g.seat, g.on, g.pose) for g in env.task.goals]
    if env.task.ordered:
        episode.shapes.append("ordered")
    if getattr(env.task, "decoys", None):
        episode.shapes.append("decoy")
    episode_id = f"{episode.task}-{episode.seed}-{episode.profile}-{time.time_ns()}"
    step, result, reported, last_scene = 0, None, False, None
    while step < MAX_STEPS and not (result is not None and result.done):
        obs = schema.encode_obs(env.spec, step, raw, JPEG_QUALITY)
        obs["episode_id"] = episode_id
        t0 = time.perf_counter()
        action = _policy.act(obs)
        elapsed = time.perf_counter() - t0
        episode.act_seconds += elapsed
        episode.act_calls += 1
        episode.act_max_s = max(episode.act_max_s, elapsed)
        if not reported and getattr(getattr(_policy, "episode", None), "spec", None) is not None:
            episode.perception, reported = _scene_report(env, _policy), True
        record_phase(episode, getattr(getattr(_policy, "episode", None), "controller", None), step)
        scene = getattr(getattr(_policy, "episode", None), "scene", None)
        if reported and scene is not None and scene is not last_scene:
            episode.perception.setdefault("refreshes", []).extend(_refresh_report(env, scene, last_scene, step))
        last_scene = scene if scene is not None else last_scene
        steps = validate_action(action)
        for index, (values, gripper) in enumerate(steps):
            env.render = index == len(steps) - 1 or step + 1 >= MAX_STEPS   # only the frame the policy will see
            result = env.step(schema.JointDelta(tuple(values), gripper))
            raw, step = result.obs, step + 1
            stop = (result.limits or {}).get("protective_stop")
            if stop and episode.protective_stop is None:
                episode.protective_stop = str(stop.get("limit"))
                ep = getattr(_policy, "episode", None)
                episode.perception["stop"] = {
                    "step": step, "value": stop.get("value"), "chunk_index": index, "chunk_len": len(steps),
                    "look_purpose": getattr(ep, "look_purpose", None), "stage": getattr(ep, "stage", None),
                    "look_actions_left": len(getattr(ep, "look_actions", []) or []),
                    "returning": getattr(ep, "return_path", None) is None,
                    "phase": getattr(getattr(getattr(ep, "controller", None), "state", None), "phase", None) and
                    ep.controller.state.phase.value,
                    "delta": [round(float(v), 4) for v in values]}
            scaled = ((result.limits or {}).get("speed_scaled") or {})
            episode.speed_scaled_steps += int(bool(scaled.get("tcp_speed") or scaled.get("elbow_speed")))
            if result.done or step >= MAX_STEPS:
                break
        env.render = True
    episode.steps = step
    record_peaks(episode, result)
    record_goals(episode, env)
    controller = getattr(getattr(_policy, "episode", None), "controller", None)
    episode.notes = list(getattr(getattr(controller, "state", None), "notes", []))[:8]
    episode.act_seconds, episode.act_max_s = round(episode.act_seconds, 3), round(episode.act_max_s, 3)
    if result is not None:
        episode.success, episode.points = bool(result.success), float(result.score)
        episode.quality, episode.limited_by = float(result.quality or 0.0), result.quality_limit
        episode.doneness = float(result.doneness)
    env.close()


def perception_summary(rows: list[PolicyEpisode]) -> str:
    seen = [r for r in rows if r.perception.get("scene")]
    if not seen:
        return "perception: no scene estimates recorded"
    goal_parts = sum(r.perception["goal_parts"] for r in seen)
    found = sum(r.perception["goal_found"] for r in seen)
    kit_ok = sum(r.perception["goal_kit_ok"] for r in seen)
    xy = [r.perception["goal_xy_mm"] for r in seen if r.perception.get("goal_xy_mm") is not None]
    fixture_xy = [r.perception["fixture_xy_mm"] for r in seen]
    fixture_yaw = [r.perception["fixture_yaw_deg"] for r in seen]
    spec_ok = sum(1 for r in seen if r.perception.get("spec_ok"))
    act = sorted(r.act_seconds for r in rows)

    def pct(values: list[float], q: float) -> float:
        return sorted(values)[min(len(values) - 1, int(q * len(values)))] if values else float("nan")

    return (f"perception vs ground truth ({len(seen)}/{len(rows)} episodes with a scene): goal parts found "
            f"{found}/{goal_parts}, kit id right {kit_ok}/{goal_parts}; worst goal-part xy error per episode "
            f"median {pct(xy, 0.5):.1f} mm, p95 {pct(xy, 0.95):.1f} mm; fixture xy median {pct(fixture_xy, 0.5):.1f} mm, "
            f"p95 {pct(fixture_xy, 0.95):.1f} mm; fixture yaw median {pct(fixture_yaw, 0.5):.2f}°, p95 "
            f"{pct(fixture_yaw, 0.95):.2f}°; TaskSpec exactly right {spec_ok}/{len(seen)}. "
            f"/act time per episode (in-process, this machine): median {statistics.median(act):.1f} s, "
            f"max {act[-1]:.1f} s; slowest single call {max(r.act_max_s for r in rows):.2f} s.")


def suite_jobs(tasks: list[str] | None, seeds: list[int], profile: str, suite: str) -> list[tuple[str, int, str]]:
    """(task, seed, profile) for every task of the suite (or the given tasks)."""
    if tasks is None:
        with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
            build_task_packs(packs_dir, with_tasks=suite != "holdout", with_holdout=suite != "proxy")
            public = PUBLIC_TASKS if suite != "holdout" else ()
            tasks = sorted([*public, *(p.stem for p in Path(packs_dir).glob("*.json"))])
    return [(t, s, profile) for t in tasks for s in seeds]


def run_jobs(jobs: list[tuple[str, int, str]], policy: str, workers: int, threads: int) -> list[PolicyEpisode]:
    """Run episodes in a process pool; every worker loads its own policy (RC_WEIGHTS_DIR) and task catalog."""
    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=True, with_holdout=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(packs_dir, policy, threads)) as pool:
            return list(pool.map(_run, jobs, chunksize=1))


def write_report(rows: list[PolicyEpisode], header: str, out: Path | None) -> str:
    text = report(rows, header) + "\n\n" + perception_summary(rows)
    print(text)
    for r in rows:
        if r.error:
            print(f"ERROR {r.task} seed {r.seed}: {r.error}")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "episodes.json").write_text(json.dumps([asdict(r) for r in rows], indent=1))
        (out / "report.md").write_text(text + "\n")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", default="policy.learned.scene_policy:ScenePolicy", help="module:Class")
    ap.add_argument("--tasks", default=None, help="comma-separated task ids (default: every task of --suite)")
    ap.add_argument("--suite", choices=("proxy", "holdout", "all"), default="all")
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--profile", choices=("public", "eval"), default="public")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    ap.add_argument("--out", type=Path, default=None, help="directory for episodes.json and report.md")
    ap.add_argument("--label", default="ScenePolicy (camera)")
    args = ap.parse_args()
    if not os.environ.get("RC_WEIGHTS_DIR"):
        raise SystemExit("set RC_WEIGHTS_DIR to the weights snapshot")
    started = time.perf_counter()
    jobs = suite_jobs(args.tasks.split(",") if args.tasks else None, parse_seeds(args.seeds), args.profile, args.suite)
    rows = run_jobs(jobs, args.policy, args.workers, args.threads)
    header = (f"{args.label} · suite {args.suite} · profile {args.profile} · seeds {args.seeds} · {len(rows)} episodes · "
              f"{time.perf_counter() - started:.0f} s")
    write_report(rows, header, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
