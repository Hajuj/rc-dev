"""Closed-grammar instruction parser. Scaffold (BOARD B17-B18)."""
from __future__ import annotations

from typing import Any, Mapping

from policy.common.types import SceneEstimate, TaskSpec


def parse(instruction: str, scene: SceneEstimate, goal_obs: Mapping[str, Any] | None = None) -> TaskSpec:
    """Resolve the instruction against the observed parts into an ordered TaskSpec.

    TODO(Matteo, B17): tokenise, match kind/size/position against `scene.parts`, map seat phrases to
    `policy.common.kit.SEATS`, detect order. TODO(Matteo, B18): cross-check with the goal-image diff.
    """
    raise NotImplementedError
