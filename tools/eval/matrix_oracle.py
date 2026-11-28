"""Render-off oracle for the matrix: use engine scene and goals with the pinned controller."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from tools.expert.expert import scene_from_engine, task_spec_from_engine


def _rollout(env: Any, task: str, seed: int, controller: Any, profile: str, max_steps: int | None) -> dict:
    from policy.episode import EpisodeState
    from policy.safety import validate_action

    joint_delta = importlib.import_module("rc_engine.schema").JointDelta
    env.render = False
    env.configure_episode("three_view", max_steps)
    obs = env.reset(seed, options={"profile": profile})
    controller.reset()
    state = EpisodeState(controller.kin)
    spec = task_spec_from_engine(env.task)
    clamps: dict[str, int] = {}
    stop = None
    result = None
    while result is None or not result.done:
        state.begin_step("oracle", env.step_count)
        actions = controller.plan(scene_from_engine(env, env.step_count), spec, tuple(state.target), state.gripper,
                                  observed_gripper=float(obs.gripper))
        sent = state.commit("oracle", env.step_count, {"type": "action_chunk", "actions": actions})
        for values, gripper in validate_action(sent):
            result = env.step(joint_delta(tuple(values), gripper))
            obs = result.obs
            for limit, count in result.limits["speed_scaled"].items():
                if count:
                    clamps[limit] = clamps.get(limit, 0) + count
            stop = result.limits.get("protective_stop")
            if result.done:
                break
    return {"task": task, "seed": seed, "success": bool(result.success), "score": result.score,
            "steps": env.step_count, "quality": result.quality, "quality_limit": result.quality_limit,
            "clamps": clamps, "protective_stop": stop, "safety_peaks": result.limits["safety_peaks"],
            "policy_seconds": 0.0, "failure_code": None,
            "end_reason": "protective_stop" if stop else ("done" if result.success else "step_limit")}


def oracle_episodes(packs: Path, jobs: list[tuple[str, int]], weights: Path, profile: str,
                    max_steps: int | None) -> tuple[list[dict], list[str]]:
    from policy.config import load_params
    from policy.controller import Controller

    module = importlib.import_module("rc_engine.tasks.tabletop")
    importlib.import_module("rc_engine.tasks.variation").load_eval_profile(packs)
    controller = Controller(params=load_params(weights / "config.json"))
    rows, errors = [], []
    for task, seed in jobs:
        try:
            doc = module.TableTask.from_json(json.loads((packs / f"{task}.json").read_text()))
            env = module.TabletopEnv(doc)
            rows.append(_rollout(env, task, seed, controller, profile, max_steps))
        except Exception as exc:
            errors.append(f"{task}/{seed}: {exc!r}")
    return rows, errors
