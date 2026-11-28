"""A bolt goes into the tray standing on its head (goal pose `standing`).

A bolt that already stands upright on its head is gripped on the shank from straight above, high enough that
the fingertips stay clear of the table and later of the tray floor, carried upright, lowered onto the tray floor
with the fingers opening along the tray's long side, and released slowly.

A lying bolt is turned head-down in the hand (`upend_in_tray`): gripped from above across the shank near its
tip with TCP x towards the head, lifted, turned until the head points straight down, lowered until the head is
just above the tray floor and released slowly. The gripper is then nearly horizontal, reaching over the tray's
outer wall towards the block, so the grip sits as far from the head as the bolt allows: the horizontal wrist
with its camera mount needs that height above the table. The pick is pitched (fingertips towards the head), so
that with the bolt upright the approach points a little downwards: that lifts the wrist and shortens its reach
towards the safety box's side. Where no upright release is reachable the bolt is released leaning, inside the
angle from which a bolt on its head rocks back upright (about 25 degrees for every kit bolt); the engine starts
its success hold while the bolt still rocks, so a leaning release completes with a lower finish quality.
A leaning bolt is laid down first, like a bolt for a hole.
"""
from __future__ import annotations

import math

import numpy as np

from policy.common.kit import PartKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement, StartState
from policy.config import ControllerParams
from policy.common.config import TABLE_Z_M
from policy.common.kit import TRAY_INNER_Y, KitPart
from policy.controller.grasp import (MM, GraspCandidate, bolt_axis_points, classify_bolt, free_yaws,
                                     head_clear_tcp_z, quat_to_matrix, rotation_for_axis, tray_center)

UPRIGHT_MIN_DOWN = 0.98        # head direction's downward component: within about 11 degrees of vertical
STANDING = "standing"


def _standing_goal(placement: Placement, part: PartEstimate | None) -> bool:
    if part is None or part.kit is None or part.kit.kind != PartKind.BOLT:
        return False
    return placement.seat == "tray" and placement.pose == STANDING and not placement.on


def standing_in_tray(placement: Placement, part: PartEstimate | None) -> bool:
    """True for a tray goal with pose `standing` whose bolt already stands upright on its head."""
    if not _standing_goal(placement, part):
        return False
    axis = quat_to_matrix(part.orientation)[:, 0]
    return classify_bolt(axis) == StartState.ON_HEAD and -axis[2] >= UPRIGHT_MIN_DOWN


def upend_in_tray(placement: Placement, part: PartEstimate | None) -> bool:
    """True for a tray goal with pose `standing` whose bolt has to be turned head-down first."""
    return _standing_goal(placement, part) and not standing_in_tray(placement, part)


def upend_grip_height(kit: KitPart, params: ControllerParams) -> float:
    """How far from the head's outer face the gripper's centre plane holds the bolt: the pads end just short of
    the tip, but never lower than the horizontal wrist needs (a short bolt's tip then sits inside the pads)."""
    total = (kit.length + kit.height) * MM
    on_shank = total - params.pad_half_width_m - params.upend_tip_margin_m
    return min(max(on_shank, params.upend_min_grip_height_m), params.upend_max_grip_height_m)


def bolt_near_tip_grasp(part: PartEstimate, params: ControllerParams) -> GraspCandidate:
    """Top-down grasp across the shank of a lying bolt near its tip. TCP x points towards the head, the only
    heading whose turn head-down keeps the wrist's camera mount on the upper side of the horizontal gripper."""
    kit = part.kit
    assert kit is not None
    axis = quat_to_matrix(part.orientation)[:, 0]
    along = bolt_axis_points(kit)["head_top"] - upend_grip_height(kit, params)
    point = np.asarray(part.position, float) + axis * along
    tcp_z = max(point[2] + params.pad_center_below_tcp_m, TABLE_Z_M + params.fingertip_clear_tcp_m)
    yaw = math.atan2(axis[1], axis[0])
    return GraspCandidate(np.array([point[0], point[1], tcp_z]), (yaw,), tcp_z - TABLE_Z_M)


def upend_pick_rotation(pitch: float) -> np.ndarray:
    """In the TCP frame of a straight-down grasp: the approach pitched about the closing direction, fingertips
    towards the head (TCP +x)."""
    c, sn = math.cos(pitch), math.sin(pitch)
    return np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]])


def upend_pick_raise(pitch: float, params: ControllerParams) -> float:
    """Raise of a pitched pick that keeps the pads' lower corner off the table."""
    return params.pad_half_width_m * math.sin(abs(pitch))


def upend_releases(fixture: FixtureEstimate, kit: KitPart, params: ControllerParams
                   ) -> list[tuple[np.ndarray, float, float]]:
    """(point on the tray floor under the head, the gripper's approach heading, the bolt's lean at release),
    best first: the smaller lean, the gripper square to the tray's outer wall, the tray centre; then turned
    headings and spots along the tray's long side (the head's corners stay clear of the end walls)."""
    centre, long_yaw = tray_center(fixture)
    along = np.array([math.cos(long_yaw), math.sin(long_yaw), 0.0])
    half_length = 0.5 * (TRAY_INNER_Y[1] - TRAY_INNER_Y[0]) * MM
    reach = half_length - kit.across_flats * MM / math.sqrt(3.0) - params.upend_wall_margin_m
    offsets = [0.0, 0.5 * reach, -0.5 * reach, reach, -reach]
    turns = [0.0]
    for k in range(1, params.upend_heading_samples + 1):
        turns += [k * params.upend_heading_step_rad, -k * params.upend_heading_step_rad]
    return [(centre + along * offset, fixture.yaw + turn, lean)
            for lean in params.upend_leans_rad for turn in turns for offset in offsets]


def upend_rotation(head_in_tcp: np.ndarray, heading: float, lean: float) -> np.ndarray:
    """TCP rotation that points the held bolt's head straight down with the approach towards `heading`, then
    leans the bolt's tip away from the wrist by `lean` (the approach pitches down by the same angle)."""
    forward = np.array([math.cos(heading), math.sin(heading), 0.0])
    hint = np.eye(3)[2 if abs(head_in_tcp[2]) < 0.9 else 1]
    upright = rotation_for_axis(head_in_tcp, np.array([0.0, 0.0, -1.0]), hint, forward)
    n = np.cross([0.0, 0.0, 1.0], forward)
    cross = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    return (np.eye(3) + math.sin(lean) * cross + (1.0 - math.cos(lean)) * cross @ cross) @ upright


def upend_release_height(kit: KitPart, lean: float, params: ControllerParams) -> float:
    """Height of the head's face centre above the tray floor at release: its lowest corner clears the floor."""
    return params.standing_release_gap_m + kit.across_flats * MM / math.sqrt(3.0) * math.sin(lean)


def standing_bolt_grasp(part: PartEstimate, params: ControllerParams) -> GraspCandidate:
    """Grip the shank from above with the fingertips just above the bolt's lowest point; any heading."""
    kit = part.kit
    assert kit is not None
    bottom = part.position[2] - 0.5 * (kit.length + kit.height) * MM
    # ... and above its head: closed on the shank beside the wider head, the pads would hold the bolt by it.
    drop = max(params.fingertip_below_tcp_m + params.standing_fingertip_margin_m,
               head_clear_tcp_z(part, kit, params) - bottom)
    return GraspCandidate(np.array([part.position[0], part.position[1], bottom + drop]), free_yaws(), drop)


def standing_tray_release(fixture: FixtureEstimate, drop_m: float, params: ControllerParams) -> GraspCandidate:
    """TCP over the tray centre with the bolt's head just above the tray floor; the fingers open along the
    tray's long side (TCP x across the tray), where there is room for them."""
    centre, _ = tray_center(fixture)
    position = centre + np.array([0.0, 0.0, drop_m + params.standing_release_gap_m])
    return GraspCandidate(position, (fixture.yaw, fixture.yaw + math.pi), drop_m)
