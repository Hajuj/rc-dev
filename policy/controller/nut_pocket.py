"""Geometry for flattening an edge-standing nut and seating a flat nut."""
from __future__ import annotations

import math

import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import FixtureSeat
from policy.common.types import FixtureEstimate, PartEstimate, StartState
from policy.config import ControllerParams
from policy.controller.grasp import GraspCandidate, quat_to_matrix
from policy.kinematics import Pose, down_rotation

MM = 1e-3
HEX_PERIOD = math.tau / 6


def heading(vector: np.ndarray) -> float:
    return math.atan2(vector[1], vector[0])


def nut_start(rotation: np.ndarray) -> StartState:
    return StartState.FLAT if abs(rotation[2, 2]) >= math.cos(math.pi / 4) else StartState.ON_EDGE


def nut_grasp(part: PartEstimate, params: ControllerParams) -> GraspCandidate:
    rotation = quat_to_matrix(part.orientation)
    position = np.array(part.position)
    if nut_start(rotation) == StartState.ON_EDGE:
        # Grip across the two faces, not across the narrow upper flat.
        yaw = heading(rotation[:, 2]) + math.pi / 2
        yaws = (yaw, yaw + math.pi)
    else:
        yaw = heading(rotation[:, 0]) + math.pi / 2
        yaws = tuple(yaw + k * HEX_PERIOD for k in range(6))
        position[2] += part.kit.height * MM * params.nut_pick_fraction
    position[2] += params.pad_center_below_tcp_m
    position[2] = max(position[2], TABLE_Z_M + params.min_tcp_height_m)
    return GraspCandidate(position, yaws, position[2] - TABLE_Z_M)


def pocket_center(fixture: FixtureEstimate, seat: FixtureSeat) -> np.ndarray:
    x, y = np.array(seat.xy) * MM
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    return np.array(fixture.position) + [c * x - s * y, s * x + c * y, seat.floor_z * MM]


def pocket_releases(part: PartEstimate, fixture: FixtureEstimate, seat: FixtureSeat, tcp: Pose,
                    params: ControllerParams) -> list[Pose]:
    """Preserve the measured hand-to-nut transform and try the six equivalent alignments."""
    flat = heading(quat_to_matrix(part.orientation)[:, 0])
    yaw = heading(tcp.rotation[:, 0])
    shift = (fixture.yaw + math.pi / 6 - flat + HEX_PERIOD / 2) % HEX_PERIOD - HEX_PERIOD / 2
    offset = tcp.rotation.T @ (np.array(part.position) - tcp.position)
    centre = pocket_center(fixture, seat)
    centre[2] += (seat.depth + part.kit.height / 2) * MM - params.nut_release_below_rim_m
    return [
        Pose(centre - rot @ offset, rot)
        for k in (0, -1, 1, -2, 2, 3)
        for rot in (down_rotation(yaw + shift + k * HEX_PERIOD),)
    ]


def nut_is_seated(part: PartEstimate, fixture: FixtureEstimate, seat: FixtureSeat,
                  params: ControllerParams) -> bool:
    axis = quat_to_matrix(part.orientation)[:, 2]
    centre = pocket_center(fixture, seat)
    centre[2] += part.kit.height * MM / 2
    offset = np.asarray(part.position) - centre
    slack = (seat.size - part.kit.across_flats) * MM / 2 + params.nut_verify_centre_slack_m
    return (abs(axis[2]) >= math.cos(params.nut_verify_tilt_rad)
            and abs(offset[2]) <= params.nut_verify_height_m and np.linalg.norm(offset[:2]) <= slack)


def roll_rotation(rotation: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return rotation @ np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
