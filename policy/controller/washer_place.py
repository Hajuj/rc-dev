"""Grip a flat washer at its outside rim and set it down without sweeping the seat."""
from __future__ import annotations

import math

import numpy as np

from policy.common.kit import FIXTURE_TOP_Z, SEATS, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement
from policy.config import ControllerParams
from policy.controller.grasp import MM, GraspCandidate, free_yaws, tray_center


def supports_bore(placement: Placement) -> bool:
    seat = SEATS.get(placement.seat)
    return seat is not None and seat.kind == SeatKind.HOLE and not placement.on and not placement.pose


def washer_grasp(part: PartEstimate, fixture: FixtureEstimate, params: ControllerParams) -> GraspCandidate:
    assert part.kit is not None
    bottom_z = part.position[2] - part.kit.height * MM / 2
    drop = params.washer_grasp_height_m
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
