"""Controller tunables in one place (B07; tuned by B32 and shipped as /weights/config.json).

Distances in metres in the robot base frame, heights above the tabletop unless noted.
`load_params(path)` overrides any subset from a JSON object; unknown keys are ignored.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

WASHER_FOLLOWER_SWEEP_M = (0.008, 0.031, 0.102, 0.106)
WASHER_PAD_SWEEP_M = (0.014, 0.010, 0.073, 0.139)
WASHER_SPRING_SWEEP_M = (0.020, 0.084, 0.050)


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
    # Nuts (B09). Closed on a nut, the lowest fingertip sits ~0.134 m below the TCP (grip probe, M24/M36).
    fingertip_below_tcp_m: float = 0.134
    pocket_fingertip_margin_m: float = 0.004  # fingertips this far above the fixture top with the nut seated
    pocket_release_gap_m: float = 0.002       # nut bottom above the pocket floor at release
    topple_height_frac: float = 0.7           # push a standing nut at this fraction of its height
    topple_standoff_m: float = 0.03           # start this far outside the near face
    topple_overtravel_m: float = 0.02         # end this far past the far face
    topple_speed_mps: float = 0.10
    settle_steps: int = 10                    # let a pushed part come to rest before re-reading the scene
    # The servo lags the commanded target by ~0.1 s: hold this long so the arm stops before grasp / release.
    settle_before_grasp_steps: int = 4
    settle_over_seat_steps: int = 6
    settle_before_release_steps: int = 4
    # Flat washer pinch at the ends of the 2F-140 pads, and controlled placement.
    washer_grasp_height_m: float = 0.135
    washer_cart_speed_mps: float = 0.12
    washer_settle_steps: int = 6
    washer_carry_clearance_m: float = 0.025
    washer_tray_clearance_m: float = 0.034
    washer_bore_clearance_m: float = 0.008
    washer_bore_position_tol_m: float = 0.005  # venue WASHER_CENTRE_TOL
    washer_bore_max_retries: int = 2
    washer_fixture_wall_m: float = 0.004
    washer_fixture_wall_top_m: float = 0.022
    washer_finger_lateral_margin_m: float = 0.002
    washer_pad_depth_per_radius: float = 0.22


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
