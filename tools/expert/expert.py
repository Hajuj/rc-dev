"""Privileged expert: engine ground truth -> SceneEstimate/TaskSpec -> the shared Controller (B07-B10).

Runs the engine in-process with rendering off (no GL needed). Engine poses are in the world frame; the policy
works in the robot base frame, which sits BASE_Z above the world origin with no rotation.

    PYTHONPATH=pack/engine python -m tools.expert.expert --task bolt_to_tray --seeds 0-9
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from dataclasses import dataclass
from statistics import median
from typing import Any, Callable

import numpy as np

from policy.common.kit import KIT, PartKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, StartState, TaskSpec
from policy.controller import Controller
from policy.controller.grasp import classify_bolt
from policy.controller.nut_pocket import nut_start
from policy.episode import EpisodeState
from policy.kinematics import Kinematics

BASE_Z = 0.187          # base_link origin above the world origin (engine cell.json table_z_in_base)
PARKED_Z = -0.1         # engine parks unused clutter below the table


def _matrix_to_quat(rot: np.ndarray) -> tuple[float, float, float, float]:
    import mujoco

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(rot, float).flatten())
    return tuple(float(v) for v in quat)


def scene_from_engine(env: Any, step: int = 0) -> SceneEstimate:
    """Fixture pose and every live part (kit id, pose, start state) from TabletopEnv, in the base frame."""
    fixture_body = env.model.body("fixture").id
    fx, fy, _ = env.data.xpos[fixture_body]
    xmat = env.data.xmat[fixture_body]
    fixture = FixtureEstimate((float(fx), float(fy), -BASE_Z), float(math.atan2(xmat[3], xmat[0])))
    parts = []
    for name, task_part in env._parts.items():  # noqa: SLF001 - engine has no public part table
        pos, rot = env.part_pose(name)
        if pos[2] < PARKED_Z:
            continue
        kit_id = task_part.part.part_id
        kind = KIT[kit_id].kind if kit_id in KIT else None
        if kind == PartKind.BOLT:
            start = classify_bolt(rot[:, 0])
        elif kind == PartKind.NUT:
            start = nut_start(rot)
        else:
            start = StartState.UNKNOWN
        parts.append(PartEstimate(
            track_id=name, part_id=kit_id,
            position=(float(pos[0]), float(pos[1]), float(pos[2]) - BASE_Z),
            orientation=_matrix_to_quat(rot),
            start_state=start))
    return SceneEstimate(fixture=fixture, parts=tuple(parts), privileged=True, step=step)


def task_spec_from_engine(task: Any) -> TaskSpec:
    """The task's goals as placements, in the task's order."""
    placements = tuple(Placement(part_track_id=g.part, seat=g.seat, on=g.on, pose=g.pose) for g in task.goals)
    return TaskSpec(placements=placements, ordered=bool(task.ordered), instruction=task.instruction or "")


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    steps: int
    quality: float | None
    notes: list[str]
    seconds: float
    starts: dict[str, str]
    quality_limit: str | None
    clamped_steps: int
    tcp_scaled_steps: int
    elbow_scaled_steps: int
    act_p95_ms: float
    safety_peaks: dict[str, float]
    protective_stop: dict | None


def run_episode(task_id: str, seed: int, controller: Controller, max_steps: int = 1200, *,
                make_env: Callable[[str], Any] | None = None, profile: str = "public") -> EpisodeResult:
    """One episode: the controller drives the engine through EpisodeState, exactly as the policy would."""
    from policy.safety import validate_action

    # Dev-only engine (pack/engine on PYTHONPATH), never in the judged image: import by name.
    JointDelta = importlib.import_module("rc_engine.schema").JointDelta
    if make_env is None:
        make_env = importlib.import_module("rc_engine.tasks").make_env

    env = make_env(task_id)
    env.render = False
    obs = env.reset(seed=seed, options={"profile": profile})
    controller.reset()
    state = EpisodeState(controller.kin)
    spec = task_spec_from_engine(env.task)
    starts = {p.track_id: p.start_state.value for p in scene_from_engine(env).parts
              if any(placement.part_track_id == p.track_id for placement in spec.placements)}
    started, step, result = time.perf_counter(), 0, None
    timings = []
    clamped_steps = tcp_scaled_steps = elbow_scaled_steps = 0
    while step < max_steps:
        t0 = time.perf_counter()
        state.begin_step("expert", step)
        actions = controller.plan(scene_from_engine(env, step), spec, tuple(state.target), state.gripper,
                                  observed_gripper=float(obs.gripper), observed_q=tuple(obs.joint_pos))
        action = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        sent = state.commit("expert", step, action)
        timings.append((time.perf_counter() - t0) * 1e3)
        for values, gripper in validate_action(sent):
            result = env.step(JointDelta(tuple(values), gripper))
            limits = result.limits or {}
            scaled = limits.get("speed_scaled", {})
            clamped_steps += scaled.get("joint_clamp", 0)
            tcp_scaled_steps += scaled.get("tcp_speed", 0)
            elbow_scaled_steps += scaled.get("elbow_speed", 0)
            obs, step = result.obs, step + 1
            if result.done or step >= max_steps:
                break
        if result is not None and result.done:
            break
    success = bool(result is not None and result.success)
    quality = None if result is None else result.quality
    env.close()
    limits = (result.limits or {}) if result is not None else {}
    return EpisodeResult(seed, success, step, quality, list(controller.state.notes),
                         round(time.perf_counter() - started, 2), starts,
                         None if result is None else result.quality_limit,
                         clamped_steps, tcp_scaled_steps, elbow_scaled_steps,
                         round(float(np.percentile(timings, 95)), 3) if timings else 0.0,
                         limits.get("safety_peaks", {}), limits.get("protective_stop"))


def _seeds(text: str) -> list[int]:
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default="bolt_to_tray")
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--params", default=None, help="ControllerParams JSON")
    parser.add_argument("--task-pack", help="directory accepted by rc_engine.packs.load_packs")
    parser.add_argument("--profile", choices=("public", "eval"), default="public")
    args = parser.parse_args()
    importlib.import_module("rc_engine")  # fail early without PYTHONPATH=pack/engine
    from policy.config import load_params

    controller = Controller(Kinematics(), load_params(args.params))
    catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()
    if args.task_pack:
        importlib.import_module("rc_engine.packs").load_packs(args.task_pack, catalog)
    results = []
    for seed in _seeds(args.seeds):
        r = run_episode(args.task, seed, controller, make_env=catalog.make, profile=args.profile)
        results.append(r)
        print(json.dumps(r.__dict__), flush=True)
    done = [r for r in results if r.success]
    steps = sorted(r.steps for r in done)
    print(f"{args.task}: {len(done)}/{len(results)} complete; median steps "
          f"{median(steps) if steps else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
