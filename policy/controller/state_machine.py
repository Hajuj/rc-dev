"""Per-placement state machine shared by the submission and the expert (B07: placements into the tray).

`plan()` keeps a queue of commanded joint targets (one per step, each with a gripper target). When the queue
runs dry it advances one phase, re-reading the scene, so every phase starts from the latest estimate and the
real commanded target. It emits at most 16 steps per call as deltas against the actual target.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

import numpy as np

from policy.common.config import HOME_Q, MAX_CHUNK, TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, SEATS, PartKind, SeatKind, matching_seat
from policy.common.types import StartState

MM = 1e-3
from policy.common.types import PartEstimate, Placement, SceneEstimate, TaskSpec
from policy.config import DEFAULT_PARAMS, ControllerParams
from policy.controller.grasp import (
    GraspCandidate, classify_nut, grasp_candidate, nut_grasp, pocket_release, quat_to_matrix, tcp_rotation,
    topple_push, tray_release)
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


class Controller:
    """Turns (scene, spec, commanded target) into the next actions."""

    def __init__(self, kinematics: Kinematics | None = None, params: ControllerParams = DEFAULT_PARAMS) -> None:
        self.kin = kinematics or Kinematics()
        self.params = params
        self.state = ControllerState()
        self._queue: deque[tuple[np.ndarray, float]] = deque()
        self._plan_start = np.array(HOME_Q, dtype=float)
        self._resolved_spec: tuple[TaskSpec, TaskSpec] | None = None

    def reset(self) -> None:
        self.state = ControllerState()
        self._queue.clear()
        self._resolved_spec = None

    @property
    def done(self) -> bool:
        return self.state.phase == Phase.DONE and not self._queue

    def plan(self, scene: SceneEstimate, spec: TaskSpec, target_q: tuple[float, ...], gripper: float,
             observed_gripper: float | None = None) -> list[dict[str, Any]]:
        """Return 1-16 joint_delta actions (within the action boundary)."""
        if self._resolved_spec is None or self._resolved_spec[0] is not spec:
            self._resolved_spec = (spec, self._bind_unbound(scene, spec))
        spec = self._resolved_spec[1]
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

    def _bind_unbound(self, scene: SceneEstimate, spec: TaskSpec) -> TaskSpec:
        placements = list(spec.placements)
        occupied = {part.in_seat for part in scene.parts if part.in_seat}
        for index, placement in enumerate(placements):
            part = scene.part(placement.part_track_id)
            if part is not None and part.kit is not None and (placement.seat or placement.on):
                continue

            others = placements[:index] + placements[index + 1:]
            used = {track for other in others for track in (other.part_track_id, other.on)}
            claimed = occupied | {other.seat for other in others}
            kind = getattr(placement, "kind", "")
            size = getattr(placement, "size", None)
            reason = "no kind" if not kind else "no classified candidate"
            if kind:
                candidate = max(
                    (p for p in scene.parts if p.track_id and p.track_id not in used and not p.in_seat
                     and p.kit is not None and p.kit.kind == kind and (size is None or p.kit.metric == size)),
                    key=lambda p: p.confidence, default=None,
                )
                if candidate is not None:
                    seat = matching_seat(candidate.part_id)
                    if seat is None:
                        reason = f"no matching seat for {candidate.part_id}"
                    elif seat.seat_id in claimed:
                        reason = f"matching seat {seat.seat_id} is occupied or claimed"
                    else:
                        fallback = Placement(candidate.track_id, seat.seat_id, seat.kind)
                        if self._supported(fallback, candidate):
                            placements[index] = fallback
                            missing = "no classified binding" if part is None or part.kit is None else "no destination"
                            reason = f"{missing}; fallback {candidate.track_id} -> {seat.seat_id}"
                        else:
                            reason = f"unsupported motion {candidate.track_id} -> {seat.seat_id}"
            note = f"unbound placement {index + 1} ({placement.part_track_id} -> {placement.seat or placement.on}): {reason}"
            self.state.notes.append(note)
            print(f"[controller] {note}", flush=True)
        return replace(spec, placements=tuple(placements))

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
                if part.kit.kind == PartKind.NUT and classify_nut(quat_to_matrix(part.orientation)) == StartState.ON_EDGE:
                    self._topple(part, target)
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
                else:
                    self._line(target, st.release.position, st.release_yaw, CLOSED, Phase.RELEASE,
                               settle=p.settle_before_release_steps)
            elif st.phase == Phase.RELEASE:
                self._push(hold_for(target, p.release_wait_steps), OPEN)
                st.phase = Phase.RETREAT
            elif st.phase == Phase.RETREAT:
                up = st.release.position + np.array([0.0, 0.0, p.retreat_height_m])
                between_placements = st.placement_index + 1 < len(spec.placements)
                if between_placements:
                    # Clear the fixture and let the arm catch up before swinging toward the next part.
                    up[2] = max(up[2], TABLE_Z_M + FIXTURE_TOP_Z * MM
                                + p.fingertip_below_tcp_m + p.carry_clearance_m)
                self._line(target, up, st.release_yaw, OPEN, Phase.PREGRASP,
                           settle=p.settle_over_seat_steps if between_placements else 0)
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
        return seat is not None and seat.kind == SeatKind.HEX_POCKET and part.kit.kind == PartKind.NUT

    def _topple(self, part: PartEstimate, target: np.ndarray) -> None:
        """Push a nut standing on a flat over onto its face, then plan the grasp again from the new scene."""
        st, p = self.state, self.params
        st.topples += 1
        if st.topples > p.max_grasp_retries + 1:
            raise PlanningError(f"{part.track_id} still on edge after {st.topples - 1} pushes")
        start, end, yaw = topple_push(part, part.kit, p)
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
            above = np.array([*position[:2], max(self._carry_z(), position[2])])
            result = self.kin.solve_ik(Pose(above, tcp_rotation(yaw)), target)
            if result.ok:
                st.release = GraspCandidate(position, release.yaws, release.drop_m)
                st.release_yaw = yaw
                path = joint_move(target, result.q, p.max_joint_step_rad)
                self._push(path + hold_for(path[-1], p.settle_over_seat_steps), CLOSED)
                st.phase = Phase.INSERT
                return
        raise PlanningError(f"no reachable pose over {placement.seat}")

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
