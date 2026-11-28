"""Per-placement state machine shared by the submission and the expert (B07: placements into the tray).

`plan()` keeps a queue of commanded joint targets (one per step, each with a gripper target). When the queue
runs dry it advances one phase, re-reading the scene, so every phase starts from the latest estimate and the
real commanded target. It emits at most 16 steps per call as deltas against the actual target.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from policy.common.config import HOME_Q, MAX_CHUNK, TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, SEATS, PartKind, SeatKind
from policy.common.types import StartState

MM = 1e-3
from policy.common.types import PartEstimate, Placement, SceneEstimate, TaskSpec
from policy.config import DEFAULT_PARAMS, ControllerParams
from policy.controller.grasp import (
    GraspCandidate, bolt_axis_points, bolt_near_head_grasp, bolt_topple_push, classify_bolt, classify_nut,
    grasp_candidate, hole_mouth, nut_grasp, pocket_release, quat_to_matrix, tcp_rotation, topple_push, tray_release,
    upright_rotation)
from policy.controller.motion import PlanningError, cartesian_line, hold_for, joint_move, limit_flange_speed
from policy.kinematics import Kinematics, Pose
from policy.safety import FLANGE_SPEED_PLAN_MPS, joint_delta

OPEN, CLOSED = 1.0, 0.0


class Phase(str, Enum):
    PREGRASP = "pregrasp"
    ALIGN = "align"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    REORIENT = "reorient"
    OVER_SEAT = "over_seat"
    INSERT = "insert"
    RELEASE = "release"
    RETREAT = "retreat"
    DONE = "done"


@dataclass
class ControllerState:
    """Where the controller is in the TaskSpec. Reset on a new episode_id."""

    placement_index: int = 0
    phase: Phase = Phase.PREGRASP
    retries: int = 0
    notes: list[str] = field(default_factory=list)
    grasp: GraspCandidate | None = None
    grasp_yaw: float = 0.0
    axial_grasp: bool = False
    release: GraspCandidate | None = None
    release_yaw: float = 0.0
    nut_yaw_offset: float | None = None  # held nut's flat-normal yaw minus the TCP yaw
    topples: int = 0
    release_rot: np.ndarray | None = None  # TCP rotation for insert / release / retreat


class Controller:
    """Turns (scene, spec, commanded target) into the next actions."""

    def __init__(self, kinematics: Kinematics | None = None, params: ControllerParams = DEFAULT_PARAMS) -> None:
        self.kin = kinematics or Kinematics()
        self.params = params
        self.state = ControllerState()
        self._queue: deque[tuple[np.ndarray, float]] = deque()
        self._plan_start = np.array(HOME_Q, dtype=float)

    def reset(self) -> None:
        self.state = ControllerState()
        self._queue.clear()

    @property
    def done(self) -> bool:
        return self.state.phase == Phase.DONE and not self._queue

    def plan(self, scene: SceneEstimate, spec: TaskSpec, target_q: tuple[float, ...], gripper: float,
             observed_gripper: float | None = None) -> list[dict[str, Any]]:
        """Return 1-16 joint_delta actions (within the action boundary)."""
        target = np.asarray(target_q, float)
        self._plan_start = target
        guard = 0
        while not self._queue and guard < len(Phase) + 2:
            guard += 1
            self._advance(scene, spec, target, gripper, observed_gripper)
        if not self._queue:
            return [joint_delta([0.0] * 6, gripper)]
        actions, previous = [], target
        while self._queue and len(actions) < MAX_CHUNK:
            q, grip = self._queue.popleft()
            actions.append(joint_delta((q - previous).tolist(), grip))
            previous = q
        return actions

    # ------------------------------------------------------------------ phases

    def _advance(self, scene: SceneEstimate, spec: TaskSpec, target: np.ndarray, gripper: float,
                 observed_gripper: float | None) -> None:
        st, p = self.state, self.params
        if st.placement_index >= len(spec.placements):
            st.phase = Phase.DONE
            return
        placement = spec.placements[st.placement_index]
        part = scene.part(placement.part_track_id)
        try:
            if st.phase == Phase.DONE:
                self._push(hold_for(target, MAX_CHUNK), gripper)
            elif part is None or part.kit is None or not self._supported(placement, part):
                st.notes.append(f"skipped unsupported placement {placement.part_track_id} -> {placement.seat}")
                st.placement_index += 1
                st.phase, st.retries = Phase.PREGRASP, 0
            elif st.phase == Phase.PREGRASP:
                rot = quat_to_matrix(part.orientation)
                if part.kit.kind == PartKind.NUT and classify_nut(rot) == StartState.ON_EDGE:
                    self._topple(part, target, *topple_push(part, part.kit, p))
                elif self._into_hole(placement) and classify_bolt(rot[:, 0]) != StartState.LYING:
                    self._topple(part, target, *bolt_topple_push(part, part.kit, scene.fixture, p))
                else:
                    self._pregrasp(part, placement, target)
            elif st.phase == Phase.DESCEND:
                # A washer (5 mm) is only caught while the fingertips still press down on the table: no settle.
                settle = 0 if part.kit.kind == PartKind.WASHER else p.settle_before_grasp_steps
                self._line(target, st.grasp.position, st.grasp_yaw, OPEN, Phase.GRASP, settle=settle)
            elif st.phase == Phase.GRASP:
                self._push(hold_for(target, p.grasp_wait_steps), CLOSED)
                st.phase = Phase.LIFT
            elif st.phase == Phase.LIFT:
                up = np.array([*st.grasp.position[:2], self._carry_z()])
                self._line(target, up, st.grasp_yaw, CLOSED, Phase.OVER_SEAT)
            elif st.phase == Phase.OVER_SEAT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._retry(target)
                else:
                    self._over_seat(scene, placement, target)
            elif st.phase == Phase.INSERT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._retry(target)  # dropped on the way: pick it up where it fell
                elif self._into_hole(placement):
                    self._insert_bolt(scene, placement, target)
                else:
                    self._line_rot(target, st.release.position, st.release_rot, CLOSED, Phase.RELEASE,
                                   settle=p.settle_before_release_steps)
            elif st.phase == Phase.RELEASE:
                self._push(hold_for(target, p.release_wait_steps), OPEN)
                st.phase = Phase.RETREAT
            elif st.phase == Phase.RETREAT:
                start = st.release.position
                if self._into_hole(placement):  # slide the open fingers off the bolt before lifting
                    back = start - st.release_rot[:, 2] * p.bolt_retreat_back_m
                    path = cartesian_line(self.kin, target, Pose(back, st.release_rot), p.cart_speed_mps,
                                          p.max_joint_step_rad)
                    self._push(path, OPEN)
                    target, start = path[-1], back
                self._line_rot(target, start + np.array([0.0, 0.0, p.retreat_height_m]), st.release_rot, OPEN,
                               Phase.PREGRASP)
                st.placement_index += 1
                st.retries = st.topples = 0
        except PlanningError as exc:
            st.notes.append(f"{st.phase.value}: {exc}")
            self._retry(target)

    @staticmethod
    def _supported(placement: Placement, part: PartEstimate) -> bool:
        if placement.seat == "tray" and not placement.pose:
            return True
        seat = SEATS.get(placement.seat)
        if seat is None or placement.on:
            return False
        return ((seat.kind == SeatKind.HEX_POCKET and part.kit.kind == PartKind.NUT)
                or (seat.kind == SeatKind.HOLE and part.kit.kind == PartKind.BOLT))

    @staticmethod
    def _into_hole(placement: Placement) -> bool:
        seat = SEATS.get(placement.seat)
        return seat is not None and seat.kind == SeatKind.HOLE

    def _topple(self, part: PartEstimate, target: np.ndarray, start: np.ndarray, end: np.ndarray,
                yaw: float) -> None:
        """Push a standing part (nut on a flat, bolt on its head) over, then plan the grasp again from the new scene."""
        st, p = self.state, self.params
        st.topples += 1
        if st.topples > p.max_grasp_retries + 1:
            raise PlanningError(f"{part.track_id} still standing after {st.topples - 1} pushes")
        above = start + np.array([0.0, 0.0, p.approach_height_m])
        # The closed fingers push the same from any heading; try four for arm clearance.
        for heading in (yaw, yaw + np.pi / 2, yaw + np.pi, yaw - np.pi / 2):
            result = self.kin.solve_ik(Pose(above, tcp_rotation(heading)), target)
            if not result.ok:
                continue
            try:
                path = joint_move(target, result.q, p.max_joint_step_rad)
                path += cartesian_line(self.kin, path[-1], Pose(start, tcp_rotation(heading)), p.cart_speed_mps,
                                       p.max_joint_step_rad)
                path += cartesian_line(self.kin, path[-1], Pose(end, tcp_rotation(heading)), p.topple_speed_mps,
                                       p.max_joint_step_rad)
                path += cartesian_line(self.kin, path[-1], Pose(end + [0.0, 0.0, p.approach_height_m],
                                                                tcp_rotation(heading)),
                                       p.cart_speed_mps, p.max_joint_step_rad)
            except PlanningError:
                continue
            self._push(hold_for(target, p.grasp_wait_steps), CLOSED)  # close first: push with the fingertips
            self._push(path, CLOSED)
            self._push(hold_for(path[-1], p.settle_steps), OPEN)
            st.phase = Phase.PREGRASP
            return
        raise PlanningError(f"no reachable push for {part.track_id}")

    def _pregrasp(self, part: PartEstimate, placement: Placement, target: np.ndarray) -> None:
        st, p = self.state, self.params
        st.nut_yaw_offset = None
        if part.kit.kind == PartKind.NUT:
            seat = SEATS.get(placement.seat)
            depth = seat.depth * MM if seat is not None and seat.kind == SeatKind.HEX_POCKET else 0.0
            nut = nut_grasp(part, part.kit, depth, p)
            grasp, st.nut_yaw_offset = nut.candidate, nut.nut_minus_tcp_yaw
        elif self._into_hole(placement):
            grasp = bolt_near_head_grasp(part, part.kit, p)
        else:
            grasp = grasp_candidate(part, part.kit, p)
        above = grasp.position + np.array([0.0, 0.0, p.approach_height_m])
        yaws = grasp.yaws
        if len(yaws) > 2 and st.retries:  # symmetric part missed: close across a different chord
            yaws = tuple(y + st.retries * np.pi / 8 for y in yaws)
        for yaw in yaws:
            result = self.kin.solve_ik(Pose(above, tcp_rotation(yaw)), target)
            if not result.ok:
                continue
            down = self.kin.solve_ik(Pose(grasp.position, tcp_rotation(yaw)), result.q, local=True)
            if not down.ok:
                continue
            st.grasp, st.grasp_yaw = grasp, yaw
            st.axial_grasp = part.kit.kind == PartKind.BOLT and len(grasp.yaws) == 2
            self._push(joint_move(target, result.q, p.max_joint_step_rad), OPEN)
            st.phase = Phase.DESCEND
            return
        raise PlanningError(f"no reachable grasp for {part.track_id}")

    def _in_hand_offset(self, part: PartEstimate | None, target: np.ndarray) -> tuple[np.ndarray, float | None]:
        """Where the held part sits relative to the TCP now: xy offset in the TCP's heading frame, and for a nut
        its flat-normal yaw minus the TCP yaw. Zero / None when the part estimate is unavailable."""
        if part is None:
            return np.zeros(2), None
        tcp = self.kin.tcp(target)
        offset_world = np.asarray(part.position[:2]) - tcp.position[:2]
        heading = tcp.rotation[:2, 0]
        c, s = heading
        offset_tcp = np.array([c * offset_world[0] + s * offset_world[1], -s * offset_world[0] + c * offset_world[1]])
        nut_offset = None
        if part.kit is not None and part.kit.kind == PartKind.NUT:
            rot = quat_to_matrix(part.orientation)
            nut_offset = float(np.arctan2(rot[1, 0], rot[0, 0]) - np.arctan2(heading[1], heading[0]))
        return offset_tcp, nut_offset

    def _over_seat(self, scene: SceneEstimate, placement: Placement, target: np.ndarray) -> None:
        st, p = self.state, self.params
        if self._into_hole(placement):
            self._over_hole(scene, placement, target)
            return
        offset_tcp, nut_offset = self._in_hand_offset(scene.part(placement.part_track_id), target)
        if nut_offset is not None:
            st.nut_yaw_offset = nut_offset
        if placement.seat == "tray":
            release = tray_release(scene.fixture, st.grasp.drop_m, st.axial_grasp, p)
        else:
            seat = SEATS[placement.seat]
            release = pocket_release(scene.fixture, seat.xy, seat.floor_z, st.grasp.drop_m,
                                     st.nut_yaw_offset or 0.0, p)
        # Keep the wrist turn small: try the heading closest to the grasp heading first.
        yaws = sorted(release.yaws, key=lambda y: abs(np.angle(np.exp(1j * (y - st.grasp_yaw)))))
        for yaw in yaws:
            # Put the part, not the TCP, on the seat: shift by the in-hand offset turned to this heading.
            c, s = np.cos(yaw), np.sin(yaw)
            shift = np.array([c * offset_tcp[0] - s * offset_tcp[1], s * offset_tcp[0] + c * offset_tcp[1], 0.0])
            position = release.position - shift
            above = np.array([*position[:2], self._carry_z()])
            result = self.kin.solve_ik(Pose(above, tcp_rotation(yaw)), target)
            if result.ok:
                st.release = GraspCandidate(position, release.yaws, release.drop_m)
                st.release_yaw, st.release_rot = yaw, tcp_rotation(yaw)
                path = joint_move(target, result.q, p.max_joint_step_rad)
                self._push(path + hold_for(path[-1], p.settle_over_seat_steps), CLOSED)
                st.phase = Phase.INSERT
                return
        raise PlanningError(f"no reachable pose over {placement.seat}")

    def _over_hole(self, scene: SceneEstimate, placement: Placement, target: np.ndarray) -> None:
        """Turn the held bolt upright (head up, approach horizontal) above its hole, tip on the hole axis."""
        st, p = self.state, self.params
        part = scene.part(placement.part_track_id)
        tcp = self.kin.tcp(target)
        head_dir = quat_to_matrix(part.orientation)[:, 0]
        tip = np.asarray(part.position) + head_dir * bolt_axis_points(part.kit)["tip"]
        tip_in_tcp = tcp.rotation.T @ (tip - tcp.position)
        head_sign = 1.0 if (tcp.rotation.T @ head_dir)[0] >= 0 else -1.0
        mouth = hole_mouth(scene.fixture, SEATS[placement.seat].xy)
        insert_tip = mouth - np.array([0.0, 0.0, p.bolt_insert_depth_m])
        lift = p.bolt_preinsert_above_m + p.bolt_insert_depth_m + p.bolt_reorient_clearance_m
        for k in range(8):
            yaw = st.grasp_yaw + k * np.pi / 4
            r = upright_rotation(yaw)
            if head_sign < 0:  # the head lies along TCP -x: turn x and y over so the head still points up
                r = r @ np.diag([-1.0, -1.0, 1.0])
            insert = insert_tip - r @ tip_in_tcp
            above = insert + np.array([0.0, 0.0, lift])
            result = self.kin.solve_ik(Pose(above, r), target)
            if not result.ok:
                continue
            down = self.kin.solve_ik(Pose(insert, r), result.q, local=True)
            if not down.ok:
                continue
            st.release = GraspCandidate(insert, (yaw,), st.grasp.drop_m)
            st.release_yaw, st.release_rot = yaw, r
            path = joint_move(target, result.q, p.max_joint_step_rad)
            self._push(path + hold_for(path[-1], p.settle_over_seat_steps), CLOSED)
            st.phase = Phase.INSERT
            return
        raise PlanningError(f"no reachable upright pose over {placement.seat}")

    def _insert_bolt(self, scene: SceneEstimate, placement: Placement, target: np.ndarray) -> None:
        """Re-measure the tip now that the bolt hangs upright (it pivots in the grip while turning), put it on the
        hole axis, then go straight down until the tip is `bolt_insert_depth_m` inside the hole."""
        st, p = self.state, self.params
        part = scene.part(placement.part_track_id)
        head_dir = quat_to_matrix(part.orientation)[:, 0]
        tip = np.asarray(part.position) + head_dir * bolt_axis_points(part.kit)["tip"]
        tcp = self.kin.tcp(target)
        mouth = hole_mouth(scene.fixture, SEATS[placement.seat].xy)
        # As deep as the pads allow: a shallow tip lets the opening fingers tip the bolt back out.
        pad_reach = p.bolt_grip_below_head_m + p.pad_half_width_m + p.pad_fixture_margin_m
        depth = max(p.bolt_insert_depth_m, part.kit.length * MM - pad_reach)
        correction = np.array([mouth[0] - tip[0], mouth[1] - tip[1], mouth[2] - depth - tip[2]])
        above_mouth = tcp.position + np.array([correction[0], correction[1], 0.0])
        insert = tcp.position + correction
        path = cartesian_line(self.kin, target, Pose(above_mouth, st.release_rot), p.cart_speed_mps,
                              p.max_joint_step_rad)
        path += hold_for(path[-1], p.settle_over_seat_steps)
        path += cartesian_line(self.kin, path[-1], Pose(insert, st.release_rot), p.insert_speed_mps,
                               p.max_joint_step_rad)
        self._push(path + hold_for(path[-1], p.settle_before_release_steps), CLOSED)
        st.release = GraspCandidate(insert, (st.release_yaw,), st.grasp.drop_m)
        st.phase = Phase.RELEASE

    def _line_rot(self, target: np.ndarray, position: np.ndarray, rotation: np.ndarray, grip: float, then: Phase,
                  settle: int = 0) -> None:
        path = cartesian_line(self.kin, target, Pose(position, rotation), self.params.cart_speed_mps,
                              self.params.max_joint_step_rad)
        self._push(path + hold_for(path[-1], settle), grip)
        self.state.phase = then

    def _carry_z(self) -> float:
        """TCP height that keeps the held part's lowest point above the fixture's top face."""
        p, drop = self.params, self.state.grasp.drop_m
        return TABLE_Z_M + max(p.carry_height_m, FIXTURE_TOP_Z * MM + drop + p.carry_clearance_m)

    def _line(self, target: np.ndarray, position: np.ndarray, yaw: float, grip: float, then: Phase,
              settle: int = 0) -> None:
        path = cartesian_line(self.kin, target, Pose(position, tcp_rotation(yaw)),
                              self.params.cart_speed_mps, self.params.max_joint_step_rad)
        self._push(path + hold_for(path[-1], settle), grip)
        self.state.phase = then

    def _retry(self, target: np.ndarray) -> None:
        st = self.state
        st.retries += 1
        if st.retries > self.params.max_grasp_retries:
            st.notes.append("giving up on this placement")
            st.placement_index += 1
            st.retries = 0
        self._push(hold_for(target, self.params.release_wait_steps), OPEN)
        st.phase = Phase.PREGRASP

    def _push(self, path: list[np.ndarray], grip: float) -> None:
        """Queue a path, subdivided so the flange never exceeds the planning speed (safety box)."""
        start = self._queue[-1][0] if self._queue else self._plan_start
        safe = limit_flange_speed(self.kin, start, list(path), FLANGE_SPEED_PLAN_MPS)
        self._queue.extend((np.asarray(q, float), grip) for q in safe)
