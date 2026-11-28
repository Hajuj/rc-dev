"""Controller tunables in one place (B07; tuned by B32 and shipped as /weights/config.json).

Distances in metres in the robot base frame, heights above the tabletop unless noted.
`load_params(path)` overrides any subset from a JSON object; unknown keys are ignored.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from policy.common.config import HOME_Q

FLANGE_SPEED_PLAN_MPS = 0.45
SAFETY_BOX_MIN = (-0.50, -0.60, -0.20)
SAFETY_BOX_MAX = (0.95, 0.45, math.inf)
SAFETY_BOX_BODIES = (
    "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
    "flange", "tool0",
)
J1_RANGE = (HOME_Q[0] - math.pi / 2, HOME_Q[0] + math.pi / 2)
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
SAFETY_BOX_MARGIN_M = 0.02
SAFETY_JOINT_MARGIN_RAD = math.radians(2.0)
COSMOS3_JOINT_LEAD_RAD = 0.045
COSMOS3_FLANGE_LEAD_M = 0.030
COSMOS3_MAX_AXIS_DELTA_RAD = 0.045
COSMOS3_LEAD_SHRINK_TRIES = 6
COSMOS3_SELF_COLLISION_MARGIN_M = 0.015


@dataclass(frozen=True)
class ControllerParams:
    # Motion
    max_joint_step_rad: float = 0.045   # per 50 ms step, under the 0.05 clamp
    cart_speed_mps: float = 0.25        # straight-line moves (descend, lift, lower)
    approach_height_m: float = 0.12     # pregrasp: above the grasp point
    carry_height_m: float = 0.22        # minimum TCP height while carrying
    carry_clearance_m: float = 0.04     # held part's lowest point above the fixture's top face while carrying
    retreat_height_m: float = 0.10
    # Grasp geometry: TCP offset above the point the finger pads should close on
    pad_center_below_tcp_m: float = 0.095
    min_tcp_height_m: float = 0.105     # lowest TCP height before the pads touch the table
    grasp_wait_steps: int = 10          # gripper closes in about 10 steps
    release_wait_steps: int = 14        # fully open before retreating, or a thin part is dragged out
    # A closed gripper reading at or below this held nothing
    empty_grip_reading: float = 0.10
    max_grasp_retries: int = 2
    # Release: part bottom this far above the tray floor
    release_clearance_m: float = 0.015


DEFAULT_PARAMS = ControllerParams()


def load_params(path: str | Path | None) -> ControllerParams:
    """Defaults, overridden by the keys of the JSON object at `path` (if it exists)."""
    if path is None or not Path(path).is_file():
        return DEFAULT_PARAMS
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name: f.type for f in fields(ControllerParams)}
    updates = {k: (int(v) if known[k] in ("int", int) else float(v)) for k, v in data.items() if k in known}
    return replace(DEFAULT_PARAMS, **updates)


def dump_params(params: ControllerParams) -> str:
    return json.dumps(asdict(params), indent=2, sort_keys=True)
