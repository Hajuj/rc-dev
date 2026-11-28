"""Per-placement state machine. Scaffold: interfaces only (BOARD B07-B11)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from policy.common.types import SceneEstimate, TaskSpec

JointDelta = dict  # {"type": "joint_delta", "values": [6 floats], "gripper": float}


class Phase(str, Enum):
    PREGRASP = "pregrasp"
    ALIGN = "align"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    REORIENT = "reorient"
    OVER_SEAT = "over_seat"
    INSERT = "insert"
    RELEASE = "release"
    RETREAT = "retreat"
    DONE = "done"


@dataclass
class ControllerState:
    """Where the controller is in the TaskSpec. Reset on a new episode_id."""

    placement_index: int = 0
    phase: Phase = Phase.PREGRASP
    retries: int = 0
    notes: list[str] = field(default_factory=list)


class Controller:
    """Turns (scene, spec, commanded target) into the next actions."""

    def __init__(self) -> None:
        self.state = ControllerState()

    def reset(self) -> None:
        self.state = ControllerState()

    def plan(self, scene: SceneEstimate, spec: TaskSpec, target_q: tuple[float, ...],
             gripper: float) -> list[JointDelta]:
        """Return 1-16 joint_delta actions (already within the action boundary).

        TODO(Sean, B07): implement phases; until then, hold.
        """
        return [{"type": "joint_delta", "values": [0.0] * 6, "gripper": gripper}]
