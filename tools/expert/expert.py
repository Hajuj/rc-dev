"""Privileged expert: engine ground truth -> SceneEstimate/TaskSpec -> the shared Controller. Scaffold (B07-B10)."""
from __future__ import annotations

from typing import Any

from policy.common.types import SceneEstimate, TaskSpec
from policy.controller import Controller


def scene_from_engine(env: Any) -> SceneEstimate:
    """TODO(Sean): fixture pose + every part's pose and start state from TabletopEnv (part_pose, bolt_points)."""
    raise NotImplementedError


def task_spec_from_engine(task: Any) -> TaskSpec:
    """TODO(Sean): TableTask goals/order -> TaskSpec (mirrors the engine Goal: part, seat, on, pose)."""
    raise NotImplementedError


class Expert:
    def __init__(self) -> None:
        self.controller = Controller()

    def act(self, env: Any, task: Any, target_q: tuple[float, ...], gripper: float) -> list[dict]:
        return self.controller.plan(scene_from_engine(env), task_spec_from_engine(task), target_q, gripper)
