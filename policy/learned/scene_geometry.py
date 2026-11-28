"""Geometry of the scene reader: fixture keypoints, the rigid fit to them, and pixel <-> base-frame conversions.

All positions are in the robot base frame (metres, tabletop at `TABLE_Z_M`). The wrist camera pose comes from FK
(`Kinematics().wrist_camera(q)`), so a pixel plus a known height is a metric point: no depth is estimated.
numpy only.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, KIT, SEATS, PartKind
from policy.common.types import StartState

MM = 1e-3
# Block top face and tray wall-top corners (fixture_v3.json), fixture-local millimetres.
_BLOCK_X, _BLOCK_Y, _TRAY_X, _TRAY_WALL_TOP_Z = (-26.0, 125.0), (-115.0, 115.0), -125.0, 22.0
_CORNERS: dict[str, tuple[float, float, float]] = {
    "block_near_right": (_BLOCK_X[0], _BLOCK_Y[0], FIXTURE_TOP_Z),
    "block_near_left": (_BLOCK_X[0], _BLOCK_Y[1], FIXTURE_TOP_Z),
    "block_far_right": (_BLOCK_X[1], _BLOCK_Y[0], FIXTURE_TOP_Z),
    "block_far_left": (_BLOCK_X[1], _BLOCK_Y[1], FIXTURE_TOP_Z),
    "tray_right": (_TRAY_X, _BLOCK_Y[0], _TRAY_WALL_TOP_Z),
    "tray_left": (_TRAY_X, _BLOCK_Y[1], _TRAY_WALL_TOP_Z),
}
# name -> fixture-local (x, y, z) in millimetres: the six seat centres on the top face, then the corners.
KEYPOINTS_LOCAL_MM: dict[str, tuple[float, float, float]] = {
    **{seat.seat_id: (seat.xy[0], seat.xy[1], FIXTURE_TOP_Z) for seat in SEATS.values()}, **_CORNERS}
FIXTURE_KEYPOINTS: tuple[str, ...] = tuple(KEYPOINTS_LOCAL_MM)
MIN_FIT_POINTS = 2
# The survey look: the wrist camera straight down over this table point from this height sees the whole spawn
# area beyond the part of it the HOME view shows (the gripper hides the image's lower third in every view).
SURVEY_XY_M: tuple[float, float] = (0.74, -0.20)
SURVEY_HEIGHT_M = 0.72


def fixture_keypoints_base(xy: Sequence[float], yaw: float) -> np.ndarray:
    """(K, 3) base-frame positions of `FIXTURE_KEYPOINTS` for a fixture at `xy` with heading `yaw`."""
    local = np.array([KEYPOINTS_LOCAL_MM[name] for name in FIXTURE_KEYPOINTS]) * MM
    c, s = math.cos(yaw), math.sin(yaw)
    x = xy[0] + c * local[:, 0] - s * local[:, 1]
    y = xy[1] + s * local[:, 0] + c * local[:, 1]
    return np.column_stack([x, y, TABLE_Z_M + local[:, 2]])


def keypoint_heights() -> np.ndarray:
    """(K,) base-frame z of every fixture keypoint (the fixture stands on the table, so these are known)."""
    return TABLE_Z_M + np.array([KEYPOINTS_LOCAL_MM[name][2] for name in FIXTURE_KEYPOINTS]) * MM


def fit_fixture(points_xy: np.ndarray, names: Sequence[str], weights: Sequence[float] | None = None
                ) -> tuple[tuple[float, float], float, float] | None:
    """Least-squares rigid fit (2-D Procrustes) of the known keypoint layout to observed base-frame xy.

    Returns ((x, y), yaw, rms residual in metres), or None with fewer than `MIN_FIT_POINTS` points.
    """
    observed = np.asarray(points_xy, float).reshape(-1, 2)
    if len(observed) < MIN_FIT_POINTS or len(observed) != len(names):
        return None
    local = np.array([KEYPOINTS_LOCAL_MM[name][:2] for name in names]) * MM
    w = np.ones(len(observed)) if weights is None else np.asarray(weights, float)
    if not np.isfinite(observed).all() or w.sum() <= 0:
        return None
    w = w / w.sum()
    local_mean, observed_mean = w @ local, w @ observed
    a, b = local - local_mean, observed - observed_mean
    yaw = math.atan2(float(w @ (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(w @ (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])))
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    origin = observed_mean - rotation @ local_mean
    residual = observed - (local @ rotation.T + origin)
    rms = float(math.sqrt(float(w @ (residual ** 2).sum(axis=1))))
    return (float(origin[0]), float(origin[1])), yaw, rms


def robust_fit_fixture(points_xy: np.ndarray, names: Sequence[str], weights: Sequence[float],
                       outlier_m: float = 0.006) -> tuple[tuple[float, float], float, float, int] | None:
    """`fit_fixture` with the worst keypoint dropped while it lies more than `outlier_m` off the fit.
    Returns ((x, y), yaw, rms, points used)."""
    points = np.asarray(points_xy, float).reshape(-1, 2)
    keep = list(range(len(points)))
    while True:
        fit = fit_fixture(points[keep], [names[i] for i in keep], [weights[i] for i in keep])
        if fit is None:
            return None
        (x, y), yaw, rms = fit
        if len(keep) <= 3:
            return (x, y), yaw, rms, len(keep)
        local = np.array([KEYPOINTS_LOCAL_MM[names[i]][:2] for i in keep]) * MM
        c, s = math.cos(yaw), math.sin(yaw)
        predicted = local @ np.array([[c, -s], [s, c]]).T + np.array([x, y])
        errors = np.linalg.norm(points[keep] - predicted, axis=1)
        worst = int(np.argmax(errors))
        if errors[worst] <= outlier_m:
            return (x, y), yaw, rms, len(keep)
        keep.pop(worst)


# ---------------------------------------------------------------- parts

def symmetry_order(kit_id: str, state: str) -> int:
    """How many times the part's top view repeats per turn: the yaw is known modulo 2π / order (0 = no yaw).
    A bolt on its head has a heading only when it leans (see `MIN_TILT_RAD`)."""
    kit = KIT.get(kit_id)
    if kit is None or kit.kind == PartKind.WASHER:
        return 0
    if kit.kind == PartKind.NUT:
        return 6 if state == StartState.FLAT.value else 2      # flat: hexagon; on edge: the axis, either way
    return 1 if state in (StartState.LYING.value, *STANDING_STATES) else 0


LYING_SINK_MM = 0.15                      # the engine's lying bolts sit this much lower than the rigid geometry
STANDING_STATES = (StartState.ON_HEAD.value, StartState.LEANING.value)
MIN_TILT_RAD = math.radians(5.0)          # below this a standing bolt counts as upright (no heading)
ON_HEAD_MIN_COS = 0.8                     # policy.controller.grasp.classify_bolt: on its head while cos(tilt) > 0.8


def standing_state(tilt: float) -> str:
    """`on_head` or `leaning` for a bolt on its head tilted `tilt` rad from vertical (the controller's rule)."""
    return StartState.ON_HEAD.value if math.cos(tilt) > ON_HEAD_MIN_COS else StartState.LEANING.value


def rest_height(kit_id: str, state: str, tilt: float = 0.0) -> float:
    """Height of the part's body origin above the tabletop (metres) when it rests in `state` on the table.
    `tilt` (rad from vertical) applies to a bolt on its head: it leans on the fixture, pivoting on a head flat."""
    kit = KIT.get(kit_id)
    if kit is None:
        return 0.0
    if kit.kind == PartKind.WASHER:
        return 0.5 * kit.height * MM
    if kit.kind == PartKind.NUT:
        return 0.5 * (kit.height if state == StartState.FLAT.value else kit.across_flats) * MM
    full = (kit.length + kit.height) * MM
    if state in STANDING_STATES or state == StartState.HEAD_UP.value:
        return 0.5 * full * math.cos(tilt) + 0.5 * kit.across_flats * MM * math.sin(abs(tilt))
    # Lying: the shank end rests on the table, the head on a hex flat, so the axis climbs from the shank radius
    # at the tip by `lying_bolt_rise`; the origin sits half the overall length from the tip. (Engine scenes:
    # 10.2 / 15.5 / 19.6 mm for M16x50 / M24x70 / M30x100; a millimetre here decides whether a regrasp plans.)
    return (0.5 * kit.shank_diameter + math.sin(lying_bolt_rise(kit)) * 0.5 * (kit.length + kit.height)
            - LYING_SINK_MM) * MM


def lying_bolt_rise(kit: Any) -> float:
    """Angle (rad) by which a lying bolt's head direction points above the horizontal (4.5-4.9° for the kit)."""
    return math.asin(min(1.0, 0.5 * (kit.across_flats - kit.shank_diameter) / kit.length))


def yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))


def part_orientation(kit_id: str, state: str, yaw: float, tilt: float = 0.0) -> tuple[float, float, float, float]:
    """(w, x, y, z) of a part resting in `state` with heading `yaw`, in the controller's conventions:
    bolt body +x is the head direction, nut and washer body +z is the axis, a flat nut's body +x is a flat normal.
    A bolt on its head tilted by `tilt` has its head direction's horizontal part along `yaw`."""
    kit = KIT.get(kit_id)
    if kit is None or kit.kind == PartKind.WASHER:
        return (1.0, 0.0, 0.0, 0.0)
    c, s = math.cos(yaw), math.sin(yaw)
    if kit.kind == PartKind.BOLT:
        if state in STANDING_STATES:
            ct, st = math.cos(tilt), math.sin(tilt)
            x = np.array([st * c, st * s, -ct])                 # head direction: down, leaning along `yaw`
            y = np.array([-s, c, 0.0])
            return _matrix_quat(np.column_stack([x, y, np.cross(x, y)]))
        if state == StartState.HEAD_UP.value:
            return _matrix_quat(np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))   # +x up
        # Lying: the head rests on a hex flat and the shank end on the table, so the head end is the higher one.
        # The few degrees matter: the bolt-into-hole plan is built on the held bolt's axis.
        rise = lying_bolt_rise(kit)
        x = np.array([c * math.cos(rise), s * math.cos(rise), math.sin(rise)])
        y = np.array([-s, c, 0.0])
        return _matrix_quat(np.column_stack([x, y, np.cross(x, y)]))
    if state == StartState.FLAT.value:
        return yaw_quaternion(yaw)
    # On edge: body +z horizontal along `yaw`, body +x up.
    return _matrix_quat(np.array([[0.0, s, c], [0.0, -c, s], [1.0, 0.0, 0.0]]))


def _matrix_quat(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> (w, x, y, z), numerically stable branch by the largest diagonal term."""
    m = np.asarray(rot, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    return tuple(float(v) for v in q)


def _image_axes_on_table(rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal unit vectors along which the image's right and up directions run on the table: the camera's
    x axis flattened onto the table, and that turned a quarter turn about +z. Exact for a camera looking straight
    down, and a fixed, roll-free convention for a tilted one."""
    right = np.array([rotation[0][0], rotation[1][0], 0.0])
    norm = float(np.linalg.norm(right))
    right = right / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    return right, np.array([-right[1], right[0], 0.0])


def rectified_direction(yaw: float, rotation: np.ndarray) -> float:
    """The image angle (u right, v down) a base-frame heading `yaw` would have if the camera with this
    `rotation` (columns = camera axes) looked straight down. Headings 60° apart stay 60° apart, which the raw
    image direction in an oblique view does not: the network's symmetric yaw targets are exact in this frame."""
    right, up = _image_axes_on_table(np.asarray(rotation, float))
    direction = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return math.atan2(-float(direction @ up), float(direction @ right))


def yaw_from_rectified(angle: float, rotation: np.ndarray) -> float:
    """Inverse of `rectified_direction`."""
    right, up = _image_axes_on_table(np.asarray(rotation, float))
    direction = math.cos(angle) * right - math.sin(angle) * up
    return math.atan2(float(direction[1]), float(direction[0]))


def angle_error(a: float, b: float, order: int) -> float:
    """|a - b| modulo 2π / order, in radians (0 when the part has no yaw)."""
    if order <= 0:
        return 0.0
    period = 2 * math.pi / order
    return abs((a - b + 0.5 * period) % period - 0.5 * period)
