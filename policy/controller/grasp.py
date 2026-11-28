"""Where to grasp a part and where to release it (B07: bolt and washer to the tray).

TCP frame (`gripperframe`): +z is the approach (down for every grasp here), the fingers open along +y.
A bolt is grasped across its shank: TCP x along the bolt axis' horizontal projection. Washers and bolts
standing on their head are symmetric about z, so their yaw is free and IK picks it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import TRAY_FLOOR_Z, TRAY_INNER_X, TRAY_INNER_Y, KitPart, PartKind
from policy.common.types import FixtureEstimate, PartEstimate, StartState
from policy.config import ControllerParams
from policy.kinematics import down_rotation

MM = 1e-3
N_FREE_YAWS = 8


@dataclass(frozen=True)
class GraspCandidate:
    """A TCP grasp position and the headings to try (the first that IK solves wins)."""

    position: np.ndarray
    yaws: tuple[float, ...]
    drop_m: float  # TCP height above the part's lowest point at the grasp


def quat_to_matrix(q: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q, float) / np.linalg.norm(q))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def classify_bolt(axis: np.ndarray) -> StartState:
    """Start state of a bolt from its head direction (body +x)."""
    if axis[2] < -0.8:
        return StartState.ON_HEAD
    if axis[2] > 0.8:
        return StartState.HEAD_UP
    if abs(axis[2]) < 0.3:
        return StartState.LYING
    return StartState.LEANING


def free_yaws(first: float = 0.0) -> tuple[float, ...]:
    return tuple(first + 2 * math.pi * i / N_FREE_YAWS for i in range(N_FREE_YAWS))


def grasp_candidate(part: PartEstimate, kit: KitPart, params: ControllerParams) -> GraspCandidate:
    """TCP position for closing on the part where it rests, and the headings to try."""
    point = np.asarray(part.position, float)
    floor_tcp = TABLE_Z_M + params.min_tcp_height_m
    tcp_z = max(point[2] + params.pad_center_below_tcp_m, floor_tcp)
    if kit.kind == PartKind.BOLT:
        axis = quat_to_matrix(part.orientation)[:, 0]
        horizontal = np.array([axis[0], axis[1], 0.0])
        if np.linalg.norm(horizontal) > 0.2:  # lying or leaning: close across the shank
            yaw = math.atan2(horizontal[1], horizontal[0])
            yaws = (yaw, yaw + math.pi)
        else:
            yaws = free_yaws()
    else:
        yaws = free_yaws()
    position = np.array([point[0], point[1], tcp_z])
    return GraspCandidate(position, yaws, drop_m=tcp_z - TABLE_Z_M)


def tray_center(fixture: FixtureEstimate) -> tuple[np.ndarray, float]:
    """Base-frame centre of the tray floor and the heading of its long side (fixture +y)."""
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    x, y = 0.5 * sum(TRAY_INNER_X) * MM, 0.5 * sum(TRAY_INNER_Y) * MM
    fx, fy = fixture.position[0], fixture.position[1]
    centre = np.array([fx + c * x - s * y, fy + s * x + c * y, TABLE_Z_M + TRAY_FLOOR_Z * MM])
    return centre, fixture.yaw + math.pi / 2


def tray_release(fixture: FixtureEstimate, drop_m: float, axial_grasp: bool,
                 params: ControllerParams) -> GraspCandidate:
    """TCP release position over the tray. A bolt held across its shank lies along the tray's long side."""
    centre, long_yaw = tray_center(fixture)
    position = centre + np.array([0.0, 0.0, drop_m + params.release_clearance_m])
    yaws = (long_yaw, long_yaw + math.pi) if axial_grasp else free_yaws(long_yaw)
    return GraspCandidate(position, yaws, drop_m)


def tcp_rotation(yaw: float) -> np.ndarray:
    return down_rotation(yaw)
