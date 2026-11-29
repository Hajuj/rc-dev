"""Geometry and motion for placements that constrain both parts of a washer stack."""
from __future__ import annotations

import math

import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import PartKind, SEATS, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement, StartState
from policy.config import ControllerParams
from policy.controller.grasp import MM, GraspCandidate, classify_bolt, grasp_candidate, quat_to_matrix
from policy.controller.motion import PlanningError, cartesian_line, joint_move
from policy.controller.washer_place import bore_centre
from policy.kinematics import Kinematics, Pose

UP = np.array([0.0, 0.0, 1.0])


def stack_kind(part: PartEstimate, base: PartEstimate, placement: Placement) -> PartKind | None:
    kit, base_kit = part.kit, base.kit
    if kit is None or base_kit is None or placement.pose:
        return None
    if not placement.seat and kit.kind == PartKind.WASHER and base_kit.kind == PartKind.BOLT:
        # On its head by the controller's one rule (`classify_bolt`), not only when read within 11.5 degrees of
        # upright: the read lean of a standing bolt is noisy, and a placement that is skipped scores nothing.
        axis = quat_to_matrix(base.orientation)[:, 0]
        if classify_bolt(axis) == StartState.ON_HEAD and kit.inner_diameter > base_kit.shank_diameter:
            return PartKind.WASHER
    seat = SEATS.get(placement.seat)
    if seat is not None and seat.kind == SeatKind.HOLE and kit.kind == PartKind.BOLT and base_kit.kind == PartKind.WASHER:
        if kit.shank_diameter < min(seat.size, base_kit.inner_diameter):
            return PartKind.BOLT
    return None


def washer_base_axis(base: PartEstimate, p: ControllerParams) -> np.ndarray:
    """Head direction of the standing bolt a washer is lowered onto.

    A bolt on its head stands free only when it is upright, so a lean read beyond `washer_base_upright_min_down`
    is taken as a misread of an upright bolt: following a wrong lean would put the washer's hole beside the tip
    (15 mm at 15 degrees on an M30x100, against 2 mm of clearance). The read height is kept: a leaning pose puts
    the body origin above the upright one, so the release only ends up a few millimetres higher."""
    axis = quat_to_matrix(base.orientation)[:, 0]
    return axis if axis[2] < -p.washer_base_upright_min_down else -UP


def washer_on_bolt(base: PartEstimate, yaw: float, drop: float,
                   p: ControllerParams) -> tuple[GraspCandidate, np.ndarray]:
    kit = base.kit
    assert kit is not None
    axis = washer_base_axis(base, p)
    bearing = np.asarray(base.position) + axis * (kit.length - kit.height) * MM / 2
    tip = bearing - axis * kit.length * MM
    release = bearing + UP * (drop + p.washer_on_bolt_clearance_m)
    approach = tip + UP * (p.carry_clearance_m + drop)
    return GraspCandidate(release, (yaw,), drop), approach


def bolt_stack_grasp(part: PartEstimate, p: ControllerParams) -> GraspCandidate:
    kit = part.kit
    assert kit is not None
    grasp = grasp_candidate(part, kit, p)
    axis = quat_to_matrix(part.orientation)[:, 0]
    if abs(axis[2]) >= 0.3:
        return grasp
    head = np.asarray(part.position) + axis * kit.length * MM / 2
    head[2] = max(head[2] + p.pad_center_below_tcp_m, TABLE_Z_M + p.min_tcp_height_m)
    return GraspCandidate(head, grasp.yaws, float(head[2] - TABLE_Z_M))


def _rotate(vector: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    skew = np.cross(axis, np.eye(3)).T
    return (c * np.eye(3) + s * skew + (1 - c) * np.outer(axis, axis)) @ vector


def bolt_stack_motion(kin: Kinematics, target: np.ndarray, part: PartEstimate, washer: PartEstimate,
                      fixture: FixtureEstimate, placement: Placement, p: ControllerParams
                      ) -> tuple[list[np.ndarray], list[np.ndarray], bool]:
    """Reorient a side-grasped bolt for insertion, or lay a head-down bolt flat for regrasp."""
    kit, washer_kit = part.kit, washer.kit
    assert kit is not None and washer_kit is not None
    pose = kin.tcp(target)
    axis = quat_to_matrix(part.orientation)[:, 0]
    laydown = axis[2] < -0.3
    if laydown:
        direction = -pose.rotation[:, 0].copy()
        direction[2] = 0
        direction /= np.linalg.norm(direction)
    else:
        direction = UP
    turn = np.cross(axis, direction)
    angle = math.atan2(np.linalg.norm(turn), float(axis @ direction))
    path: list[np.ndarray] = []
    q = target
    if angle > 1e-6:
        turn /= np.linalg.norm(turn)
        steps = math.ceil(angle / p.stack_rotate_step_rad)
        for i in range(1, steps + 1):
            rotation = _rotate(pose.rotation, turn, angle * i / steps)
            result = kin.solve_ik(Pose(pose.position, rotation), q, local=True)
            if not result.ok:
                raise PlanningError("no clear bolt stack rotation")
            path.extend(joint_move(q, result.q, p.max_joint_step_rad))
            q = result.q
    else:
        rotation = pose.rotation

    centre = np.asarray(part.position)
    bearing = centre + axis * (kit.length - kit.height) * MM / 2
    if laydown:
        anchor = centre
        goal = centre.copy()
        goal[2] = TABLE_Z_M + kit.across_flats * MM / math.sqrt(3) + p.stack_drop_clearance_m
    else:
        anchor = bearing
        goal = bore_centre(fixture, placement)
        # The shaft must fit both openings, so take the midpoint of their axes.
        goal[:2] = (goal[:2] + np.asarray(washer.position[:2])) / 2
        goal[2] += washer_kit.height * MM + p.stack_drop_clearance_m

    release = goal - rotation @ (pose.rotation.T @ (anchor - pose.position))
    above = np.array([*release[:2], max(pose.position[2], release[2] + p.approach_height_m)])
    waypoints = (np.array([*pose.position[:2], above[2]]), above, release)
    for pos in waypoints:
        path.extend(cartesian_line(kin, q, Pose(pos, rotation), p.stack_cart_speed_mps, p.max_joint_step_rad))
        q = path[-1]
    away = release - rotation[:, 2] * p.retreat_height_m
    retreat = cartesian_line(kin, q, Pose(away, rotation), p.stack_cart_speed_mps, p.max_joint_step_rad)
    return path, retreat, laydown
