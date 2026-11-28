"""Readers for `tools.eval.taskspec_eval --reader`: the goal-image reader alone and combined with the parser.

    RC_GOAL_READER_DIR=<weights dir holding goal_reader/> PYTHONPATH=pack/engine MUJOCO_GL=cgl \
        python -m tools.eval.taskspec_eval --suite all --reader tools.eval.goal_reader_eval:parser_plus_reader

Both read the episode's goal and first live frames straight from the engine (the pictures `/act` receives) and bind kit ids
to parts with the privileged scene, so the score isolates the reader from live perception.
"""
from __future__ import annotations

import os
from typing import Any

from policy.common.types import SceneEstimate, TaskSpec
from policy.learned.goal_reader import GoalReader, combine, placements_from_state
from policy.learned.goal_state import GoalState

_reader: GoalReader | None = None


def _state(env: Any, obs: Any) -> GoalState | None:
    global _reader
    if _reader is None:
        _reader = GoalReader.load(os.environ["RC_GOAL_READER_DIR"], device=os.environ.get("RC_GOAL_READER_DEVICE", "cpu"))
        if _reader is None:
            raise RuntimeError("no goal reader under RC_GOAL_READER_DIR")
    return _reader.read(env.episode_goal.frames(), obs.images)


def reader_only(instruction: str, scene: SceneEstimate, env: Any, obs: Any) -> TaskSpec:
    """Placements from the goal images alone, in the reader's own order (fixture seats, tray, washer on bolt)."""
    state = _state(env, obs)
    placements = placements_from_state(state, scene) if state is not None else None
    return TaskSpec(placements=placements or (), instruction=instruction,
                    confidence=state.confidence if state is not None else 0.0)


def parser_plus_reader(instruction: str, scene: SceneEstimate, env: Any, obs: Any) -> TaskSpec:
    """What the policy would execute: the parser's TaskSpec, corrected by a confident reader."""
    from policy.taskspec import parse

    return combine(parse(instruction, scene), _state(env, obs), scene)
