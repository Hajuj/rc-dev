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
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable

import numpy as np

from policy.common.kit import KIT
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
from policy.controller import Controller
from policy.controller.grasp import classify_bolt, quat_to_matrix
from policy.episode import EpisodeState
from policy.kinematics import Kinematics

BASE_Z = 0.187          # base_link origin above the world origin (engine cell.json table_z_in_base)
PARKED_Z = -0.1         # engine parks unused clutter below the table
EXTRA_PACK = Path(__file__).resolve().parents[1] / "tasks_extra"
_CATALOG: Any = None


def make_task_env(task_id: str) -> Any:
    """An engine env (rendering off) for a public task or one of tools/tasks_extra (`ex_*`)."""
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = pack_catalog(EXTRA_PACK)
    env = _CATALOG.make(task_id)
    env.render = False
    return env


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
        start = classify_bolt(rot[:, 0]) if kit_id in KIT and KIT[kit_id].kind.value == "bolt" else None
        parts.append(PartEstimate(
            track_id=name, part_id=kit_id,
            position=(float(pos[0]), float(pos[1]), float(pos[2]) - BASE_Z),
            orientation=_matrix_to_quat(rot),
            **({"start_state": start} if start is not None else {})))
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
    quality_limit: str | None = None
    clamps: dict[str, int] = field(default_factory=dict)
    protective_stop: dict[str, str | int | float] | None = None


def run_episode(task_id: str, seed: int, controller: Controller, max_steps: int = 1200, *,
                profile: str = "public", make_env: Callable[[str], Any] = make_task_env) -> EpisodeResult:
    """One episode: the controller drives the engine through EpisodeState, exactly as the policy would."""
    from policy.safety import validate_action

    # Dev-only engine (pack/engine on PYTHONPATH), never in the judged image: import by name.
    JointDelta = importlib.import_module("rc_engine.schema").JointDelta

    env = make_env(task_id)
    env.render = False
    obs = env.reset(seed=seed, options={"profile": profile})
    controller.reset()
    state = EpisodeState(controller.kin)
    spec = task_spec_from_engine(env.task)
    started, step, result = time.perf_counter(), 0, None
    clamps: Counter[str] = Counter()
    protective_stop = None
    while step < max_steps:
        state.begin_step("expert", step)
        actions = controller.plan(scene_from_engine(env, step), spec, tuple(state.target), state.gripper,
                                  observed_gripper=float(obs.gripper))
        action = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        sent = state.commit("expert", step, action)
        for values, gripper in validate_action(sent):
            result = env.step(JointDelta(tuple(values), gripper))
            limits = result.limits or {}
            clamps.update(limits.get("speed_scaled", {}))
            protective_stop = limits.get("protective_stop")
            obs, step = result.obs, step + 1
            if protective_stop is not None or result.done or step >= max_steps:
                break
        if protective_stop is not None or (result is not None and result.done):
            break
    success = bool(result is not None and result.success and protective_stop is None)
    quality = None if result is None else result.quality
    return EpisodeResult(seed, success, step, quality, list(controller.state.notes),
                         round(time.perf_counter() - started, 2),
                         None if result is None else result.quality_limit, dict(clamps), protective_stop)


def pack_catalog(directory: Path) -> Any:
    catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()
    importlib.import_module("rc_engine.packs").load_packs(directory, catalog)
    return catalog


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
    parser.add_argument("--task-packs", type=Path, help="Directory of extra engine task definitions")
    parser.add_argument("--profile", choices=("public", "eval"), default="public")
    args = parser.parse_args()
    importlib.import_module("rc_engine")  # fail early without PYTHONPATH=pack/engine
    from policy.config import load_params

    controller = Controller(Kinematics(), load_params(args.params))
    make_env = make_task_env if args.task_packs is None else pack_catalog(args.task_packs).make
    results = [run_episode(args.task, s, controller, profile=args.profile, make_env=make_env)
               for s in _seeds(args.seeds)]
    for r in results:
        print(json.dumps(r.__dict__))
    done = [r for r in results if r.success]
    steps = median(r.steps for r in done) if done else "-"
    quality = f"{mean(r.quality for r in done if r.quality is not None):.3f}" if done else "-"
    clamps: Counter[str] = Counter()
    for result in results:
        clamps.update(result.clamps)
    print(f"{args.task} ({args.profile}): {len(done)}/{len(results)} complete; "
          f"median steps {steps}; mean Q {quality}; clamps {dict(clamps)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
