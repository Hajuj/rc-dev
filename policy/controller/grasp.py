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
from policy.common.kit import FIXTURE_TOP_Z, TRAY_FLOOR_Z, TRAY_INNER_X, TRAY_INNER_Y, KitPart, PartKind
from policy.common.types import FixtureEstimate, PartEstimate, StartState
from policy.config import ControllerParams
from policy.controller.pads import fingertip_depth
from policy.kinematics import down_rotation

MM = 1e-3
N_FREE_YAWS = 8


@dataclass(frozen=True)
class GraspCandidate:
    """A TCP grasp position and the headings to try (the first that IK solves wins)."""

    position: np.ndarray
    yaws: tuple[float, ...]
    drop_m: float  # TCP height above the part's lowest point at the grasp
    head_clearance_raise_m: float = 0.0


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


def head_clear_tcp_z(part: PartEstimate, kit: KitPart, params: ControllerParams) -> float:
    """Lowest TCP height at which the fingertips, closed on the shank of a bolt standing or leaning on its head,
    stay above that head (its upper rim, for a leaning bolt). -inf for a bolt that is not on its head."""
    axis = quat_to_matrix(part.orientation)[:, 0]
    if kit.kind != PartKind.BOLT or axis[2] > -0.3 or params.bolt_head_clear_margin_m < 0.0:
        return -math.inf
    under_head = part.position[2] + axis[2] * bolt_axis_points(kit)["under_head"]
    rim = 0.5 * kit.across_flats * MM * math.sqrt(max(0.0, 1.0 - axis[2] ** 2))
    return (under_head + rim + params.bolt_head_clear_margin_m
            + fingertip_depth(kit.shank_diameter * MM, params))


def free_yaws(first: float = 0.0) -> tuple[float, ...]:
    return tuple(first + 2 * math.pi * i / N_FREE_YAWS for i in range(N_FREE_YAWS))


def grasp_candidate(part: PartEstimate, kit: KitPart, params: ControllerParams, *,
                    clear_table: bool = False) -> GraspCandidate:
    """TCP position for closing on the part where it rests, and the headings to try."""
    point = np.asarray(part.position, float)
    floor_tcp = TABLE_Z_M + params.min_tcp_height_m
    tcp_z = max(point[2] + params.pad_center_below_tcp_m, floor_tcp)
    head_raise = 0.0
    if kit.kind == PartKind.BOLT:
        axis = quat_to_matrix(part.orientation)[:, 0]
        if clear_table and classify_bolt(axis) == StartState.LYING:
            tcp_z = max(tcp_z, TABLE_Z_M + params.fingertip_clear_tcp_m)
        horizontal = np.array([axis[0], axis[1], 0.0])
        if np.linalg.norm(horizontal) > 0.2:  # lying or leaning: close across the shank
            yaw = math.atan2(horizontal[1], horizontal[0])
            yaws = (yaw, yaw + math.pi)
        else:
            yaws = free_yaws()
        head_raise = max(0.0, head_clear_tcp_z(part, kit, params) - tcp_z)
    else:
        yaws = free_yaws()
    tcp_z += head_raise
    position = np.array([point[0], point[1], tcp_z])
    return GraspCandidate(position, yaws, tcp_z - TABLE_Z_M, head_raise)


def retry_grasp(part: PartEstimate, grasp: GraspCandidate, attempt: int,
                params: ControllerParams) -> GraspCandidate:
    """The grasp to try after `attempt` empty closures (from the recovery fixes on arena/scene-b08-recovery).
    A lying bolt is gripped higher, with the fingertips clear of the table: at the first grasp height they can
    jam on the table and never close on a thin shank. A second retry also moves along the shank."""
    kit = part.kit
    if not attempt or kit is None:
        return grasp
    position = grasp.position.copy()
    lift = 0.0
    if kit.kind == PartKind.BOLT:
        axis = quat_to_matrix(part.orientation)[:, 0]
        if abs(axis[2]) < 0.3:
            lift = max(0.0, TABLE_Z_M + params.fingertip_clear_tcp_m - position[2])
            if attempt > 1:
                position[:2] -= axis[:2] * min(params.pad_half_width_m, kit.length * MM / 8)
    position[2] += lift
    return GraspCandidate(position, grasp.yaws, grasp.drop_m + lift, grasp.head_clearance_raise_m)


def tray_center(fixture: FixtureEstimate) -> tuple[np.ndarray, float]:
    """Base-frame centre of the tray floor and the heading of its long side (fixture +y)."""
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    x, y = 0.5 * sum(TRAY_INNER_X) * MM, 0.5 * sum(TRAY_INNER_Y) * MM
    fx, fy = fixture.position[0], fixture.position[1]
    centre = np.array([fx + c * x - s * y, fy + s * x + c * y, TABLE_Z_M + TRAY_FLOOR_Z * MM])
    return centre, fixture.yaw + math.pi / 2


def tray_release(fixture: FixtureEstimate, drop_m: float, axial_grasp: bool,
                 params: ControllerParams, *, head_clearance_raise_m: float = 0.0) -> GraspCandidate:
    """TCP release position over the tray. A bolt held across its shank lies along the tray's long side."""
    centre, long_yaw = tray_center(fixture)
    # A higher grip changes how a leaning bolt lands. Spend some of the extra release gap to shorten the
    # fall, while still reserving the full height of the held bolt and a gap over the block.
    available_gap = max(0.0, params.release_clearance_m - params.tray_bolt_min_release_clearance_m)
    release_gap = params.release_clearance_m - min(head_clearance_raise_m, available_gap)
    centre[2] = (TABLE_Z_M + FIXTURE_TOP_Z * MM + max(drop_m, params.fingertip_below_tcp_m)
                 + release_gap)
    yaws = (long_yaw, long_yaw + math.pi) if axial_grasp else free_yaws(long_yaw)
    return GraspCandidate(centre, yaws, drop_m)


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
    fraction = (params.bolt_short_grasp_fraction if kit.shank_diameter * MM <= params.bolt_tip_max_shank_m
                else params.bolt_center_grasp_fraction)
    shank_length = kit.length * MM
    head_gap = max(params.bolt_grip_below_head_m, shank_length * fraction)
    upright_gap = max(params.bolt_upright_min_head_gap_m, shank_length - params.bolt_upright_min_tip_span_m)
    s = bolt_axis_points(kit)["under_head"] - min(head_gap, upright_gap)
    point = np.asarray(part.position, float) + axis * s
    # Fingertips just clear of the table, or they jam on it and the fingers never close on a thin shank.
    tcp_z = max(point[2] + params.pad_center_below_tcp_m, TABLE_Z_M + params.fingertip_clear_tcp_m)
    yaw = math.atan2(axis[1], axis[0])
    position = np.array([point[0], point[1], tcp_z])
    return GraspCandidate(position, (yaw, yaw + math.pi), drop_m=tcp_z - TABLE_Z_M)


def hole_mouth(fixture: FixtureEstimate, seat_xy_mm: tuple[float, float]) -> np.ndarray:
    """Base-frame centre of a hole at the fixture's top face."""
    from policy.common.kit import FIXTURE_TOP_Z

    return fixture_point(fixture, seat_xy_mm[0], seat_xy_mm[1], FIXTURE_TOP_Z)


def _fixture_outside(fixture: FixtureEstimate, xy: np.ndarray, wall_m: float) -> np.ndarray:
    """Vector from the nearest point of the footprint to an outside point, in base coordinates."""
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    frame = np.array([[c, -s], [s, c]])
    local = frame.T @ (xy - fixture.position[:2])
    half = np.array([-TRAY_INNER_X[0], TRAY_INNER_Y[1]]) * MM + wall_m
    return frame @ (local - np.clip(local, -half, half))


def bolt_fixture_gap(fixture: FixtureEstimate, xy: np.ndarray, params: ControllerParams) -> float:
    return float(np.linalg.norm(_fixture_outside(fixture, xy, params.bolt_fixture_wall_m)))


def _standing_shank_offset(kit: KitPart, axis: np.ndarray, params: ControllerParams) -> float:
    return bolt_axis_points(kit)["under_head"] - kit.length * MM * (
        params.bolt_standing_grasp_fraction * axis[2] ** 2)


def leaning_bolt_needs_edge_grasp(part: PartEstimate, fixture: FixtureEstimate, axis: np.ndarray,
                                  params: ControllerParams) -> bool:
    """A head-down bolt lies close enough to the fixture to limit the fingers' approach."""
    kit = part.kit
    if kit is None or axis[2] >= 0.0 or np.linalg.norm(axis[:2]) < params.bolt_lean_min_sin:
        return False
    grip_xy = np.asarray(part.position[:2]) + axis[:2] * _standing_shank_offset(kit, axis, params)
    return 0.0 < bolt_fixture_gap(fixture, grip_xy, params) < params.bolt_lean_finger_room_m


def _leaning_shank_point(part: PartEstimate, kit: KitPart, fixture: FixtureEstimate, params: ControllerParams,
                         axis: np.ndarray, offset: float, minimum_z: float) -> np.ndarray:
    center = np.asarray(part.position)
    point = center + axis * offset
    room = params.bolt_lean_finger_room_m
    outside = _fixture_outside(fixture, point[:2], params.bolt_fixture_wall_m)
    gap = float(np.linalg.norm(outside))
    if gap >= room or axis[2] >= 0.0:
        return point
    # A lower grasp can clear the side of the block, but not by lowering the pads onto the head.
    lower_limit = min(bolt_axis_points(kit)["under_head"] - params.bolt_lean_below_head_m,
                      (minimum_z - params.pad_center_below_tcp_m - center[2]) / axis[2])
    shift_max = params.pad_half_width_m - params.bolt_lean_pad_hold_m
    for along in np.linspace(offset, max(offset, lower_limit), 12)[1:]:
        lower = center + axis * along
        outward = _fixture_outside(fixture, lower[:2], params.bolt_fixture_wall_m)
        clearance = float(np.linalg.norm(outward))
        if clearance <= gap:
            break
        point, gap, outside = lower, clearance, outward
        if gap >= room - shift_max:
            break
    if gap > 0.0:
        point[:2] += outside * min(max(room - gap, 0.0), shift_max) / gap
    return point


def bolt_standing_grasp(part: PartEstimate, kit: KitPart, fixture: FixtureEstimate,
                        params: ControllerParams, *, beside_fixture: bool = False) -> GraspCandidate:
    """Lift by the exposed shank before regrasping, opening the fingers along the fixture edge."""
    axis = quat_to_matrix(part.orientation)[:, 0]
    offset = _standing_shank_offset(kit, axis, params)
    minimum_z = max(TABLE_Z_M + params.fingertip_clear_tcp_m, head_clear_tcp_z(part, kit, params))
    point = (_leaning_shank_point(part, kit, fixture, params, axis, offset, minimum_z) if beside_fixture
             else np.asarray(part.position) + axis * offset)
    z = max(point[2] + params.pad_center_below_tcp_m, minimum_z)
    away = point[:2] - fixture.position[:2]
    u = np.array([math.cos(fixture.yaw), math.sin(fixture.yaw)])
    v = np.array([-u[1], u[0]])
    yaw = fixture.yaw if abs(np.dot(away, u)) > abs(np.dot(away, v)) else fixture.yaw + math.pi / 2
    if np.dot(away, [math.cos(yaw), math.sin(yaw)]) < 0:
        yaw += math.pi
    return GraspCandidate(np.array([*point[:2], z]), free_yaws(yaw), z - TABLE_Z_M)


def bolt_tip_grasp(part: PartEstimate, kit: KitPart, yaw: float,
                   params: ControllerParams) -> GraspCandidate | None:
    axis = quat_to_matrix(part.orientation)[:, 0]
    if classify_bolt(axis) != StartState.ON_HEAD or kit.shank_diameter * MM > params.bolt_tip_max_shank_m:
        return None
    tip = np.asarray(part.position) + axis * bolt_axis_points(kit)["tip"]
    shift = params.bolt_tip_outward_shift_m
    position = tip + [shift * math.cos(yaw), shift * math.sin(yaw),
                      params.bolt_tip_finger_reach_m - params.bolt_tip_overlap_m]
    yaws = tuple(yaw + k * 2 * math.pi / params.bolt_heading_samples for k in range(params.bolt_heading_samples))
    return GraspCandidate(position, yaws, position[2] - TABLE_Z_M)


def rotation_for_axis(local_axis: np.ndarray, world_axis: np.ndarray, local_hint: np.ndarray,
                      world_hint: np.ndarray) -> np.ndarray:
    """Align one axis exactly and choose the twist by projecting the hint into its normal plane."""
    def basis(axis: np.ndarray, hint: np.ndarray) -> np.ndarray:
        tangent = hint - axis * np.dot(axis, hint)
        tangent /= np.linalg.norm(tangent)
        return np.column_stack((axis, tangent, np.cross(axis, tangent)))

    return basis(world_axis, world_hint) @ basis(local_axis, local_hint).T
