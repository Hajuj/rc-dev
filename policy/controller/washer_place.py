"""Grip a flat washer at its outside rim and set it down without sweeping the seat."""
from __future__ import annotations

import math

import numpy as np

from policy.common.kit import FIXTURE_TOP_Z, SEATS, TRAY_INNER_X, TRAY_INNER_Y, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement
from policy.controller.grasp import MM, GraspCandidate, free_yaws


GRASP_HEIGHT_M = 0.135
CART_SPEED_MPS = 0.12
SETTLE_STEPS = 6
CARRY_CLEARANCE_M = 0.025
BORE_CLEARANCE_M = 0.008
BORE_POSITION_TOL_M = 0.005
BORE_MAX_RETRIES = 2
FIXTURE_WALL_M = 0.004
FIXTURE_WALL_TOP_M = 0.022
FINGER_LATERAL_MARGIN_M = 0.002
PAD_DEPTH_PER_RADIUS = 0.22
FOLLOWER_SWEEP_M = (0.008, 0.031, 0.102, 0.106)
PAD_SWEEP_M = (0.014, 0.010, 0.073, 0.139)
SPRING_SWEEP_M = (0.020, 0.084, 0.050)


def supports_bore(placement: Placement) -> bool:
    seat = SEATS.get(placement.seat)
    return seat is not None and seat.kind == SeatKind.HOLE and not placement.on and not placement.pose


def _overlaps_wall(centre: np.ndarray, along: np.ndarray, across: np.ndarray,
                   half: np.ndarray, bounds: tuple[float, float, float, float]) -> bool:
    x0, x1, y0, y1 = bounds
    offset = centre - [(x0 + x1) / 2, (y0 + y1) / 2]
    wall_half = np.array([(x1 - x0) / 2, (y1 - y0) / 2])
    a, b = np.abs(along), np.abs(across)
    return (np.all(np.abs(offset) <= wall_half + half[0] * a + half[1] * b)
            and abs(offset @ along) <= half[0] + wall_half @ a
            and abs(offset @ across) <= half[1] + wall_half @ b)


def _clear_washer_yaws(position: np.ndarray, radius: float, fixture: FixtureEstimate) -> tuple[float, ...]:
    x0, x1 = (x * MM for x in TRAY_INNER_X)
    y0, y1 = (y * MM for y in TRAY_INNER_Y)
    wall = FIXTURE_WALL_M
    wall_top = FIXTURE_WALL_TOP_M
    block_bounds = (x1, -x0 + wall, y0 - wall, y1 + wall)
    sides = ((x0 - wall, x0, y0 - wall, y1 + wall),
             (x0, x1, y0 - wall, y0),
             (x0, x1, y1, y1 + wall))
    solids = ((FIXTURE_TOP_Z * MM, block_bounds), *((wall_top, side) for side in sides))
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    dx, dy, z = position - fixture.position
    xy = np.array([c * dx + s * dy, -s * dx + c * dy])
    margin = FINGER_LATERAL_MARGIN_M
    sweeps = []
    # TCP-frame envelopes of the 2F-140 follower and pad, from fully open to rim contact.
    for i, (half_width, behind_rim, outer, depth) in enumerate((FOLLOWER_SWEEP_M, PAD_SWEEP_M)):
        if i:
            depth -= PAD_DEPTH_PER_RADIUS * radius
        walls = tuple(bounds for top, bounds in solids if z - depth <= top)
        inner = max(0.0, radius - behind_rim)
        sweeps.append(((outer + inner) / 2, np.array([half_width, (outer - inner) / 2]) + margin, walls))

    # The open spring links can reach the tall block even when the pad and follower clear it.
    half_width, outer, depth = SPRING_SWEEP_M
    walls = tuple(bounds for top, bounds in solids if z - depth <= top)
    sweeps.append((outer / 2, np.array([half_width, outer / 2]) + margin, walls))

    def clear(yaw: float) -> bool:
        rel = yaw - fixture.yaw
        along = np.array([math.cos(rel), math.sin(rel)])
        across = np.array([-along[1], along[0]])
        return not any(_overlaps_wall(xy + sign * distance * across, along, across, half, bounds)
                       for distance, half, walls in sweeps for bounds in walls for sign in (-1, 1))

    yaws = free_yaws(fixture.yaw)
    half_step_yaws = free_yaws(fixture.yaw + math.pi / len(yaws))
    return tuple(yaw for yaw in (*yaws, *half_step_yaws) if clear(yaw))


def washer_grasp(part: PartEstimate, fixture: FixtureEstimate,
                 tried_yaws: set[float]) -> GraspCandidate:
    assert part.kit is not None
    bottom_z = part.position[2] - part.kit.height * MM / 2
    drop = GRASP_HEIGHT_M
    position = np.array([*part.position[:2], bottom_z + drop])
    clear_yaws = _clear_washer_yaws(position, part.kit.outer_diameter * MM / 2, fixture)
    if tried_yaws and clear_yaws:
        untried_yaws = tuple(yaw for yaw in clear_yaws if yaw not in tried_yaws)
        if untried_yaws:
            return GraspCandidate(position, untried_yaws, drop)
        tried_yaws.clear()
    return GraspCandidate(position, clear_yaws, drop)


def bore_centre(fixture: FixtureEstimate, placement: Placement) -> np.ndarray:
    x, y = (mm * MM for mm in SEATS[placement.seat].xy)
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    fx, fy, fz = fixture.position
    return np.array([fx + c * x - s * y, fy + s * x + c * y, fz + FIXTURE_TOP_Z * MM])


def washer_release(fixture: FixtureEstimate, placement: Placement, grasp_yaw: float, drop: float) -> GraspCandidate:
    position = bore_centre(fixture, placement) + [0.0, 0.0, drop + BORE_CLEARANCE_M]
    return GraspCandidate(position, (grasp_yaw,), drop)
