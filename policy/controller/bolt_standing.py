"""Geometry and motion for standing a bolt upright on its head in the tray."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Callable

import mujoco
import numpy as np

from policy.common.config import HOME_Q, TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, PartKind, TRAY_FLOOR_Z, TRAY_INNER_X, TRAY_INNER_Y
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, StartState
from policy.config import ControllerParams
from policy.controller.bolt_clearance import _GRIPPER_BOUNDS
from policy.controller.grasp import (
    MM, GraspCandidate, bolt_axis_points, classify_bolt, grasp_candidate, quat_to_matrix, rotation_for_axis,
    tcp_rotation, tray_center,
)
from policy.controller.motion import PlanningError, cartesian_line, hold_for, joint_move
from policy.kinematics import MODEL_XML, Kinematics, Pose

OPEN, CLOSED = 1.0, 0.0
HEAD_DOWN = np.array([0.0, 0.0, -1.0])
STANDING_PITCH_DEGS = (38.0, 28.0, 18.0, 10.0)
STANDING_DROP_GAP_M = 0.0005             # set hex head almost flush on the tray floor before slow release
STANDING_TIP_FRACTION = 0.40             # balance pad clearance above tray against gravity sag on heavy bolts
STANDING_MAX_TIP_OFFSET_M = 0.040
STANDING_PREGRASP_LIFT_M = 0.085
STANDING_CARRY_ABOVE_FIXTURE_M = 0.14
STANDING_HOVER_ABOVE_FIXTURE_M = 0.06
STANDING_PREPLACE_ABOVE_M = 0.055
STANDING_PAD_FLOOR_MARGIN_M = 0.005
STANDING_TABLE_CLEAR_M = 0.004
STANDING_TRAY_SHIFTS_M = ((0.0, 0.0), (-0.016, 0.0))


class StandingClearance:
    """Swept arm/gripper collision checker with hollow tray walls + floor + fixture block."""

    def __init__(self, params: ControllerParams) -> None:
        wall = params.bolt_fixture_wall_m
        x0, x1 = TRAY_INNER_X[0] * MM, TRAY_INNER_X[1] * MM
        y0, y1 = TRAY_INNER_Y[0] * MM, TRAY_INNER_Y[1] * MM
        xmax = -x0 + wall
        half_y = y1 + wall
        bh = FIXTURE_TOP_Z * MM
        th = params.bolt_fixture_tray_height_m
        fl = TRAY_FLOOR_Z * MM
        boxes = (
            ("block", (x1 + xmax) / 2, 0.0, bh / 2, (xmax - x1) / 2, half_y, bh / 2),
            ("tray_floor", (x0 + x1) / 2, 0.0, fl / 2, (x1 - x0) / 2, y1, fl / 2),
            ("tray_back", x0 - wall / 2, 0.0, th / 2, wall / 2, half_y, th / 2),
            ("tray_yneg", (x0 + x1) / 2, y0 - wall / 2, th / 2, (x1 - x0) / 2 + wall, wall / 2, th / 2),
            ("tray_ypos", (x0 + x1) / 2, y1 + wall / 2, th / 2, (x1 - x0) / 2 + wall, wall / 2, th / 2),
        )
        margin = min(params.bolt_collision_margin_m, 0.004)
        geoms = "".join(
            f'<geom name="{n}" type="box" pos="{x} {y} {z}" size="{hx} {hy} {hz}" conaffinity="3" margin="{margin}"/>'
            for n, x, y, z, hx, hy, hz in boxes
        )
        xml = MODEL_XML.read_text().replace(
            '<geom name="forearm_collision"', '<geom name="forearm_collision" conaffinity="3"'
        )
        for link, (pos, size, quat) in _GRIPPER_BOUNDS.items():
            names = (link,) if link.startswith("base") else (f"left_{link}", f"right_{link}")
            for name in names:
                at = xml.index(">", xml.index(f'<body name="gripper/{name}"')) + 1
                geom = (f'<geom class="gripper/collision" type="box" pos="{pos}" size="{size}" quat="{quat}" '
                        'contype="2" conaffinity="0" mass="0"/>')
                xml = xml[:at] + geom + xml[at:]
        xml = xml.replace("</worldbody>", f'<body mocap="true">{geoms}</body></worldbody>')
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        grip_joints = ("driver", "spring_link", "follower")
        self.jaws = np.array([
            int(self.model.joint(f"gripper/{side}_{link}_joint").qposadr[0])
            for side in ("right", "left") for link in grip_joints
        ])
        self.gripper_range = float(self.model.joint("gripper/right_driver_joint").range[0])
        self.data.mocap_pos[0, 2] = TABLE_Z_M

    def clear(self, path: Sequence[np.ndarray], fixture: FixtureEstimate, opening: float) -> bool:
        self.data.mocap_pos[0, :2] = fixture.position[:2]
        self.data.mocap_quat[0] = (math.cos(fixture.yaw / 2), 0.0, 0.0, math.sin(fixture.yaw / 2))
        angle = (1.0 - opening) * self.gripper_range
        self.data.qpos[self.jaws] = (angle, angle, -angle) * 2
        for q in path:
            self.data.qpos[:6] = q
            mujoco.mj_fwdPosition(self.model, self.data)
            if self.data.ncon:
                return False
        return True


def is_standing_tray(placement: Placement, part: PartEstimate | None) -> bool:
    return (placement.seat == "tray" and placement.pose == "standing" and not placement.on
            and part is not None and part.kit is not None and part.kit.kind == PartKind.BOLT)


def _pitch_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _head_down_rotation(head_axis_tcp: np.ndarray, yaw: float) -> np.ndarray:
    hint = np.eye(3)[2 if abs(head_axis_tcp[2]) < 0.9 else 1]
    return rotation_for_axis(head_axis_tcp, HEAD_DOWN, hint, np.array([math.cos(yaw), math.sin(yaw), 0.0]))


def plan_standing_grasp(
    kin: Kinematics,
    scene: SceneEstimate,
    part: PartEstimate,
    target: np.ndarray,
    params: ControllerParams,
    check_path: Callable[[SceneEstimate, list[np.ndarray], float], None],
) -> tuple[GraspCandidate, float, list[np.ndarray], list[np.ndarray], list[np.ndarray], Pose]:
    """Plan a pitched shank grasp (or vertical grasp if already ON_HEAD) verified to reach head-down over tray."""
    assert part.kit is not None
    kit = part.kit
    axis = quat_to_matrix(part.orientation)[:, 0]
    state = classify_bolt(axis)
    carry_z = TABLE_Z_M + FIXTURE_TOP_Z * MM + STANDING_CARRY_ABOVE_FIXTURE_M
    pts = bolt_axis_points(kit)

    if state == StartState.LYING:
        offset_from_tip = min(kit.length * MM * STANDING_TIP_FRACTION, STANDING_MAX_TIP_OFFSET_M)
        grip_pt = np.asarray(part.position, float) + axis * (pts["tip"] + offset_from_tip)
        base_yaw = math.atan2(axis[1], axis[0])
        candidates = []
        for pdeg in STANDING_PITCH_DEGS:
            pr = math.radians(pdeg)
            candidates.append((base_yaw, pr))
            candidates.append((base_yaw + math.pi, -pr))
    else:
        g = grasp_candidate(part, kit, params)
        grip_pt = None
        candidates = [(y, 0.0) for y in g.yaws]

    for yaw, pitch in candidates:
        r = tcp_rotation(yaw) @ _pitch_y(pitch)
        if grip_pt is not None:
            tcp_pos = grip_pt - r[:, 2] * params.pad_center_below_tcp_m
            min_z = (TABLE_Z_M + STANDING_TABLE_CLEAR_M
                     + params.fingertip_below_tcp_m * max(0.0, -r[2, 2])
                     + params.pad_half_width_m * abs(r[2, 0]))
            tcp_pos[2] = max(tcp_pos[2], min_z)
        else:
            tcp_pos = grasp_candidate(part, kit, params).position.copy()
        above = np.array([tcp_pos[0], tcp_pos[1], tcp_pos[2] + STANDING_PREGRASP_LIFT_M])
        carry = np.array([tcp_pos[0], tcp_pos[1], max(carry_z, above[2])])
        approach_ok: list[np.ndarray] | None = None
        q_above: np.ndarray | None = None
        res_a = kin.solve_ik(Pose(above, r), target)
        if res_a.ok:
            try:
                app = joint_move(target, res_a.q, params.bolt_joint_step_rad)
                check_path(scene, app, OPEN)
                approach_ok, q_above = app, res_a.q
            except PlanningError:
                pass
        if approach_ok is None:
            res_c = kin.solve_ik(Pose(carry, r), target)
            if not res_c.ok:
                continue
            try:
                app = joint_move(target, res_c.q, params.bolt_joint_step_rad)
                to_abv = cartesian_line(kin, res_c.q, Pose(above, r), params.cart_speed_mps,
                                        params.bolt_joint_step_rad)
                check_path(scene, app + to_abv, OPEN)
                approach_ok, q_above = app + to_abv, to_abv[-1]
            except PlanningError:
                continue
        try:
            descent = cartesian_line(kin, q_above, Pose(tcp_pos, r), params.cart_speed_mps,
                                     params.bolt_joint_step_rad)
            lift = cartesian_line(kin, descent[-1], Pose(carry, r), params.cart_speed_mps,
                                  params.bolt_joint_step_rad)
            check_path(scene, descent, OPEN)
            check_path(scene, lift, CLOSED)
        except PlanningError:
            continue
        grasp = GraspCandidate(tcp_pos, (yaw,), drop_m=float(tcp_pos[2] - TABLE_Z_M))
        return grasp, yaw, approach_ok, descent, lift, kin.tcp(descent[-1])

    raise PlanningError("no reachable standing-bolt grasp")


def plan_standing_descent(
    kin: Kinematics,
    scene: SceneEstimate,
    target: np.ndarray,
    tray_floor: np.ndarray,
    head_in_tcp: np.ndarray,
    r: np.ndarray,
    params: ControllerParams,
    check_path: Callable[[SceneEstimate, list[np.ndarray], float], None],
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Plan straight vertical descent of a head-down bolt onto the tray floor plus clean retreat."""
    insert = tray_floor + np.array([0.0, 0.0, STANDING_DROP_GAP_M]) - r @ head_in_tcp
    lowest_pad = min(0.0, params.fingertip_below_tcp_m * r[2, 2]) - params.pad_half_width_m * abs(r[2, 0])
    if insert[2] + lowest_pad < tray_floor[2] + STANDING_PAD_FLOOR_MARGIN_M:
        raise PlanningError("insufficient pad clearance over tray floor for standing bolt")
    # Quick single-IK feasibility check at the release pose before running full Cartesian interpolation.
    res_ins = kin.solve_ik(Pose(insert, r), target)
    if not res_ins.ok:
        raise PlanningError("standing release pose unreachable")
    check_path(scene, [res_ins.q], CLOSED)
    check_path(scene, [res_ins.q], OPEN)
    above = np.array([insert[0], insert[1], max(kin.tcp(target).position[2], insert[2] + STANDING_PREPLACE_ABOVE_M)])
    path = cartesian_line(kin, target, Pose(above, r), params.cart_speed_mps, params.bolt_joint_step_rad)
    path += hold_for(path[-1], params.settle_over_seat_steps)
    descent = cartesian_line(kin, path[-1], Pose(insert, r), params.insert_speed_mps, params.bolt_joint_step_rad)
    escape = insert - r[:, 2] * params.bolt_retreat_back_m
    escape[2] = max(escape[2], insert[2] + 0.015)
    retreat = cartesian_line(kin, descent[-1], Pose(escape, r), params.insert_speed_mps, params.bolt_joint_step_rad)
    retreat += cartesian_line(kin, retreat[-1], Pose(escape + np.array([0.0, 0.0, params.retreat_height_m]), r),
                              params.cart_speed_mps, params.bolt_joint_step_rad)
    check_path(scene, path + descent, CLOSED)
    check_path(scene, [descent[-1], *retreat], OPEN)
    return insert, path + descent, retreat


def plan_standing_over_tray(
    kin: Kinematics,
    scene: SceneEstimate,
    part: PartEstimate,
    target: np.ndarray,
    position: np.ndarray,
    head_dir: np.ndarray,
    params: ControllerParams,
    check_path: Callable[[SceneEstimate, list[np.ndarray], float], None],
) -> tuple[list[np.ndarray], float, np.ndarray, np.ndarray, np.ndarray]:
    """Reorient a held bolt head-down high over the tray, verifying full descent and open retreat."""
    assert part.kit is not None
    tcp = kin.tcp(target)
    head_top = position + head_dir * bolt_axis_points(part.kit)["head_top"]
    head_in_tcp = tcp.rotation.T @ (head_top - tcp.position)
    head_axis_tcp = tcp.rotation.T @ head_dir
    base_floor, _ = tray_center(scene.fixture)
    c, s = math.cos(scene.fixture.yaw), math.sin(scene.fixture.yaw)
    fx_x = np.array([c, s, 0.0])
    fx_y = np.array([-s, c, 0.0])
    hover_head_z = max(TABLE_Z_M + FIXTURE_TOP_Z * MM + STANDING_HOVER_ABOVE_FIXTURE_M,
                       base_floor[2] + STANDING_PREPLACE_ABOVE_M)
    home = np.asarray(HOME_Q, dtype=float)
    for dx, dy in STANDING_TRAY_SHIFTS_M:
        tray_floor = base_floor + fx_x * dx + fx_y * dy
        for k in range(params.bolt_heading_samples):
            yaw = scene.fixture.yaw + k * 2 * math.pi / params.bolt_heading_samples
            r = _head_down_rotation(head_axis_tcp, yaw)
            above = np.array([tray_floor[0], tray_floor[1], hover_head_z]) - r @ head_in_tcp
            result = kin.solve_ik(Pose(above, r), target)
            if not result.ok:
                result = kin.solve_ik(Pose(above, r), home)
            if not result.ok:
                continue
            path: list[np.ndarray] | None = None
            direct = joint_move(target, result.q, params.bolt_joint_step_rad)
            try:
                check_path(scene, direct, CLOSED)
                path = direct
            except PlanningError:
                via_home = joint_move(target, home, params.bolt_joint_step_rad) + joint_move(
                    home, result.q, params.bolt_joint_step_rad
                )
                try:
                    check_path(scene, via_home, CLOSED)
                    path = via_home
                except PlanningError:
                    continue
            try:
                plan_standing_descent(kin, scene, result.q, tray_floor, head_in_tcp, r, params, check_path)
            except PlanningError:
                continue
            return path, yaw, r, head_in_tcp, tray_floor
    raise PlanningError("no reachable head-down pose over tray")
