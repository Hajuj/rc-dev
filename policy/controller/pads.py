"""Where the 2F-140's finger pads are for a given opening (the linkage keeps them parallel).

Closing swings the pads inward on an arc, so the fingertips also move away from the palm: closed on a 37 mm rim
they reach 3 mm deeper than on a 60 mm one. A pinch at the fingertip ends has to allow for that, or the tips land
on the table before they reach the part. The constants are fitted to the embedded model (tests/test_pads.py).
"""
from __future__ import annotations

import math

from policy.config import ControllerParams


def fingertip_depth(gap_m: float, params: ControllerParams) -> float:
    """Distance of the fingertips below the TCP along the approach axis with the pads' faces `gap_m` apart."""
    half = 0.5 * gap_m - params.pad_arc_centre_half_gap_m
    return params.pad_arc_centre_depth_m + math.sqrt(max(params.pad_arc_radius_m ** 2 - half ** 2, 0.0))


def opening_for_gap(gap_m: float, params: ControllerParams) -> float:
    """Gripper command (1 = open, 0 = closed) that puts the pads' faces `gap_m` apart in free air."""
    opening = params.pad_opening_c0 + params.pad_opening_c1 * gap_m + params.pad_opening_c2 * gap_m ** 2
    return min(1.0, max(0.0, opening))


def fingertip_low_point(rotation, gap_m: float, params: ControllerParams) -> float:
    """Height of the lowest fingertip corner relative to the TCP origin (negative: below it), for a TCP with
    rotation matrix `rotation` and the pads' faces `gap_m` apart. Tilting the gripper lowers one fingertip."""
    outer = 0.5 * gap_m + params.pad_thickness_m
    return float(rotation[2][2] * fingertip_depth(gap_m, params) - abs(rotation[2][0]) * params.pad_half_width_m
                 - abs(rotation[2][1]) * outer)
