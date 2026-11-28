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


# ---------------------------------------------------------------- nuts (B09)

HEX_SYMMETRY = math.pi / 3
# A pocket's flat normals point along the fixture yaw + 30° (mod 60°) (engine Seat.flat_normal_yaw).
POCKET_FLAT_OFFSET = math.pi / 6


def classify_nut(rot: np.ndarray) -> StartState:
    """Flat when the nut's axis (body z) is vertical, else standing on a flat."""
    return StartState.FLAT if abs(rot[2, 2]) > 0.8 else StartState.ON_EDGE


def fixture_point(fixture: FixtureEstimate, x_mm: float, y_mm: float, z_mm: float) -> np.ndarray:
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    x, y = x_mm * MM, y_mm * MM
    return np.array([fixture.position[0] + c * x - s * y, fixture.position[1] + s * x + c * y,
                     TABLE_Z_M + z_mm * MM])


@dataclass(frozen=True)
class NutGrasp:
    """Grasp across two opposite flats: TCP y along a flat normal, fingertips `depth` + margin above the nut's
    bottom so they clear the fixture's top face when the nut sits in a pocket that deep."""

    candidate: GraspCandidate
    nut_minus_tcp_yaw: float  # nut flat-normal yaw minus TCP yaw, fixed while held


def nut_grasp(part: PartEstimate, kit: KitPart, pocket_depth_m: float, params: ControllerParams) -> NutGrasp:
    rot = quat_to_matrix(part.orientation)
    nut_yaw = math.atan2(rot[1, 0], rot[0, 0])
    bottom = part.position[2] - 0.5 * kit.height * MM
    tcp_z = bottom + params.fingertip_below_tcp_m + pocket_depth_m + params.pocket_fingertip_margin_m
    # TCP +y on a flat normal: TCP yaw = flat normal yaw - 90°, six equivalent flats.
    yaws = tuple(nut_yaw - math.pi / 2 + k * HEX_SYMMETRY for k in range(6))
    candidate = GraspCandidate(np.array([part.position[0], part.position[1], tcp_z]), yaws,
                               drop_m=tcp_z - bottom)
    return NutGrasp(candidate, math.pi / 2)


def pocket_release(fixture: FixtureEstimate, seat_xy_mm: tuple[float, float], floor_mm: float, drop_m: float,
                   grasp_yaw_offset: float, params: ControllerParams) -> GraspCandidate:
    """TCP over the pocket with the held nut's flats on the pocket's flats, its bottom just above the floor."""
    floor = fixture_point(fixture, seat_xy_mm[0], seat_xy_mm[1], floor_mm)
    position = floor + np.array([0.0, 0.0, drop_m + params.pocket_release_gap_m])
    flat = fixture.yaw + POCKET_FLAT_OFFSET
    yaws = tuple(flat - grasp_yaw_offset + k * HEX_SYMMETRY for k in range(6))
    return GraspCandidate(position, yaws, drop_m)


def topple_push(part: PartEstimate, kit: KitPart, params: ControllerParams) -> tuple[np.ndarray, np.ndarray, float]:
    """Start and end TCP positions (gripper closed) that push a nut standing on a flat over onto its face.

    The push runs along the nut's axis at `topple_height_frac` of its height, from just outside one face to
    past the other, so the nut tips onto the far face."""
    rot = quat_to_matrix(part.orientation)
    axis = np.array([rot[0, 2], rot[1, 2], 0.0])
    axis /= max(np.linalg.norm(axis), 1e-9)
    height = kit.across_flats * MM  # standing on a flat
    bottom = part.position[2] - 0.5 * height
    tcp_z = bottom + params.topple_height_frac * height + params.fingertip_below_tcp_m
    centre = np.array([part.position[0], part.position[1], tcp_z])
    reach = 0.5 * kit.height * MM + params.topple_standoff_m
    start = centre - axis * reach
    end = centre + axis * (reach + params.topple_overtravel_m)
    return start, end, math.atan2(axis[1], axis[0])


# ---------------------------------------------------------------- bolts into holes (B08)

def bolt_axis_points(kit: KitPart) -> dict[str, float]:
    """Positions along a bolt's body x (towards the head), metres from the body origin.

    The engine's bolt origin is the midpoint of its full length (shank + head): tip at -(L + k)/2.
    """
    total = (kit.length + kit.height) * MM
    tip = -0.5 * total
    under_head = tip + kit.length * MM
    return {"tip": tip, "under_head": under_head, "head_top": 0.5 * total}


def bolt_near_head_grasp(part: PartEstimate, kit: KitPart, params: ControllerParams) -> GraspCandidate:
    """Top-down grasp across the shank of a lying bolt, just below its head, so the finger pads stay above the
    fixture when the bolt later stands in its hole. TCP x runs along the bolt axis (head side first)."""
    rot = quat_to_matrix(part.orientation)
    axis = rot[:, 0]
    s = bolt_axis_points(kit)["under_head"] - params.bolt_grip_below_head_m
    point = np.asarray(part.position, float) + axis * s
    # Fingertips just clear of the table, or they jam on it and the fingers never close on a thin shank.
    tcp_z = max(point[2] + params.pad_center_below_tcp_m, TABLE_Z_M + params.fingertip_clear_tcp_m)
    yaw = math.atan2(axis[1], axis[0])
    position = np.array([point[0], point[1], tcp_z])
    return GraspCandidate(position, (yaw, yaw + math.pi), drop_m=tcp_z - TABLE_Z_M)


def upright_rotation(approach_yaw: float) -> np.ndarray:
    """TCP rotation with +x straight up and the approach (+z) horizontal at `approach_yaw`."""
    z = np.array([math.cos(approach_yaw), math.sin(approach_yaw), 0.0])
    x = np.array([0.0, 0.0, 1.0])
    return np.column_stack([x, np.cross(z, x), z])


def hole_mouth(fixture: FixtureEstimate, seat_xy_mm: tuple[float, float]) -> np.ndarray:
    """Base-frame centre of a hole at the fixture's top face."""
    from policy.common.kit import FIXTURE_TOP_Z

    return fixture_point(fixture, seat_xy_mm[0], seat_xy_mm[1], FIXTURE_TOP_Z)


def bolt_tcp_for_tip(tip_target: np.ndarray, tcp_to_tip: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """TCP position that puts the held bolt's tip at `tip_target`, given the tip in the TCP frame."""
    return tip_target - rotation @ tcp_to_tip


def bolt_topple_push(part: PartEstimate, kit: KitPart, fixture: FixtureEstimate,
                     params: ControllerParams) -> tuple[np.ndarray, np.ndarray, float]:
    """Push a bolt standing on its head (or tip) over, near its top, away from the fixture.

    Returns the TCP start and end (gripper closed) and the push heading."""
    rot = quat_to_matrix(part.orientation)
    axis = rot[:, 0]
    pts = bolt_axis_points(kit)
    ends = [np.asarray(part.position) + axis * pts["tip"], np.asarray(part.position) + axis * pts["head_top"]]
    top = max(ends, key=lambda p: p[2])
    bottom = min(ends, key=lambda p: p[2])
    away = np.array([top[0] - fixture.position[0], top[1] - fixture.position[1], 0.0])
    away /= max(np.linalg.norm(away), 1e-9)
    height = top[2] - bottom[2]
    push_z = bottom[2] + params.bolt_topple_height_frac * height
    centre = np.array([top[0], top[1], push_z + params.fingertip_below_tcp_m])
    reach = 0.5 * kit.shank_diameter * MM + params.topple_standoff_m
    start = centre - away * reach
    end = centre + away * (reach + params.topple_overtravel_m)
    return start, end, math.atan2(away[1], away[0])
