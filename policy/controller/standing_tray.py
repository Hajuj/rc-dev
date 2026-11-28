"""A bolt that stands on its head goes into the tray still standing (goal pose `standing`).

Only the start that needs no regrasp: the bolt already stands upright on its head. It is gripped on the shank
from straight above, high enough that the fingertips stay clear of the table and later of the tray floor,
carried upright, lowered onto the tray floor with the fingers opening along the tray's long side, and released
slowly. A lying or leaning bolt would need turning head-down first; that is not done here.
"""
from __future__ import annotations

import math

import numpy as np

from policy.common.kit import PartKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement, StartState
from policy.config import ControllerParams
from policy.controller.grasp import MM, GraspCandidate, classify_bolt, free_yaws, quat_to_matrix, tray_center

UPRIGHT_MIN_DOWN = 0.98        # head direction's downward component: within about 11 degrees of vertical
STANDING = "standing"


def standing_in_tray(placement: Placement, part: PartEstimate | None) -> bool:
    """True for a tray goal with pose `standing` whose bolt already stands upright on its head."""
    if part is None or part.kit is None or part.kit.kind != PartKind.BOLT:
        return False
    if placement.seat != "tray" or placement.pose != STANDING or placement.on:
        return False
    axis = quat_to_matrix(part.orientation)[:, 0]
    return classify_bolt(axis) == StartState.ON_HEAD and -axis[2] >= UPRIGHT_MIN_DOWN


def standing_bolt_grasp(part: PartEstimate, params: ControllerParams) -> GraspCandidate:
    """Grip the shank from above with the fingertips just above the bolt's lowest point; any heading."""
    kit = part.kit
    assert kit is not None
    bottom = part.position[2] - 0.5 * (kit.length + kit.height) * MM
    drop = params.fingertip_below_tcp_m + params.standing_fingertip_margin_m
    return GraspCandidate(np.array([part.position[0], part.position[1], bottom + drop]), free_yaws(), drop)


def standing_tray_release(fixture: FixtureEstimate, drop_m: float, params: ControllerParams) -> GraspCandidate:
    """TCP over the tray centre with the bolt's head just above the tray floor; the fingers open along the
    tray's long side (TCP x across the tray), where there is room for them."""
    centre, _ = tray_center(fixture)
    position = centre + np.array([0.0, 0.0, drop_m + params.standing_release_gap_m])
    return GraspCandidate(position, (fixture.yaw, fixture.yaw + math.pi), drop_m)
