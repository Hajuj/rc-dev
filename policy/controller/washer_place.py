"""Grip a flat washer at its outside rim and set it down without sweeping the seat."""
from __future__ import annotations

import math

import numpy as np

from policy.common.kit import FIXTURE_TOP_Z, SEATS, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement
from policy.config import ControllerParams
from policy.controller.grasp import MM, GraspCandidate, free_yaws, tray_center
from policy.controller.pads import fingertip_depth, opening_for_gap


def supports_bore(placement: Placement) -> bool:
    seat = SEATS.get(placement.seat)
    return seat is not None and seat.kind == SeatKind.HOLE and not placement.on and not placement.pose


def washer_grasp(part: PartEstimate, fixture: FixtureEstimate, params: ControllerParams) -> GraspCandidate:
    assert part.kit is not None
    bottom_z = part.position[2] - part.kit.height * MM / 2
    # Fingertips just above the table once the pads have swung in onto this washer's rim.
    thin = part.kit.height * MM <= params.washer_light_grip_max_thickness_m
    clearance = params.washer_thin_tip_clearance_m if thin else params.washer_tip_clearance_m
    drop = fingertip_depth(part.kit.outer_diameter * MM, params) + clearance
    return GraspCandidate(np.array([*part.position[:2], bottom_z + drop]), free_yaws(fixture.yaw), drop)


def bore_centre(fixture: FixtureEstimate, placement: Placement) -> np.ndarray:
    x, y = (mm * MM for mm in SEATS[placement.seat].xy)
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    fx, fy, fz = fixture.position
    return np.array([fx + c * x - s * y, fy + s * x + c * y, fz + FIXTURE_TOP_Z * MM])


def washer_release(fixture: FixtureEstimate, placement: Placement, grasp_yaw: float, drop: float,
                   params: ControllerParams) -> GraspCandidate:
    if placement.seat == "tray":
        centre, _ = tray_center(fixture)
        clearance = params.washer_tray_clearance_m
    else:
        centre = bore_centre(fixture, placement)
        clearance = params.washer_bore_clearance_m
    return GraspCandidate(centre + [0.0, 0.0, drop + clearance], (grasp_yaw,), drop)


def washer_closure(part: PartEstimate, params: ControllerParams) -> list[float]:
    """Gripper commands, one per step, that close on the washer's rim: quickly to just outside it, then slowly
    onto it. Pads that arrive at full speed knock a flat washer up between the fingertips and leave it tilted."""
    assert part.kit is not None
    if params.washer_close_steps <= 0:
        return []
    rim = part.kit.outer_diameter * MM
    start = opening_for_gap(rim + params.washer_preclose_margin_m, params)
    end = opening_for_gap(max(rim - params.washer_squeeze_m, 0.0), params)
    steps = params.washer_close_steps
    return [start] * params.washer_preclose_steps + [start + (end - start) * i / steps for i in range(1, steps + 1)]


def washer_hold(part: PartEstimate, params: ControllerParams) -> float:
    """Gripper command that holds the washer: fully closed, or for a thin washer the end of the slow closure.
    A hold that is not fully closed reads the same with and without the washer, so it cannot be checked."""
    assert part.kit is not None
    if part.kit.height * MM > params.washer_light_grip_max_thickness_m:
        return 0.0
    return opening_for_gap(max(part.kit.outer_diameter * MM - params.washer_squeeze_m, 0.0), params)


def washer_opening(part: PartEstimate, params: ControllerParams) -> list[float]:
    """Gripper commands, one per step, that let go of the washer's rim slowly (the reverse of `washer_closure`)."""
    assert part.kit is not None
    if params.washer_release_steps <= 0:
        return []
    rim = part.kit.outer_diameter * MM
    start = opening_for_gap(max(rim - params.washer_squeeze_m, 0.0), params)
    end = opening_for_gap(rim + params.washer_preclose_margin_m, params)
    steps = params.washer_release_steps
    return [start + (end - start) * i / steps for i in range(1, steps + 1)]
