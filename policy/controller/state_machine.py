"""Per-placement state machine shared by the submission and the expert.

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

from policy.common.config import MAX_CHUNK, TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, SEATS, FixtureSeat, SeatKind
from policy.common.types import PartEstimate, SceneEstimate, StartState, TaskSpec
from policy.config import DEFAULT_PARAMS, ControllerParams
from policy.controller.grasp import GraspCandidate, grasp_candidate, quat_to_matrix, tcp_rotation, tray_release
from policy.controller.motion import PlanningError, cartesian_line, hold_for, joint_move
from policy.controller.nut_pocket import heading, nut_grasp, nut_is_seated, nut_start, pocket_releases, roll_rotation
from policy.kinematics import Kinematics, Pose
from policy.safety import joint_delta

OPEN, CLOSED = 1.0, 0.0
MM = 1e-3


class Phase(str, Enum):
    PREGRASP = "pregrasp"
    ALIGN = "align"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    REORIENT = "reorient"
    FLATTEN_RELEASE = "flatten_release"
    FLATTEN_RETREAT = "flatten_retreat"
    OVER_SEAT = "over_seat"
    INSERT = "insert"
    RELEASE = "release"
    RETREAT = "retreat"
    VERIFY = "verify"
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
    flatten_pose: Pose | None = None
    flatten_attempts: int = 0
    nut_scene_step: int = -1


class Controller:
    """Turns (scene, spec, commanded target) into the next actions."""

    def __init__(self, kinematics: Kinematics | None = None, params: ControllerParams = DEFAULT_PARAMS) -> None:
        self.kin = kinematics or Kinematics()
        self.params = params
        self.state = ControllerState()
        self._queue: deque[tuple[np.ndarray, float]] = deque()

    def reset(self) -> None:
        self.state = ControllerState()
        self._queue.clear()

    @property
    def done(self) -> bool:
        return self.state.phase == Phase.DONE and not self._queue

    def plan(self, scene: SceneEstimate, spec: TaskSpec, target_q: tuple[float, ...], gripper: float,
             observed_gripper: float | None = None,
             observed_q: tuple[float, ...] | None = None) -> list[dict[str, Any]]:
        """Return 1-16 joint_delta actions. Nut placements require fresh poses after lift and release."""
        target = np.asarray(target_q, float)
        guard = 0
        while not self._queue and guard < len(Phase) + 2:
            guard += 1
            self._advance(scene, spec, target, gripper, observed_gripper, observed_q)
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
                 observed_gripper: float | None, observed_q: tuple[float, ...] | None) -> None:
        st, p = self.state, self.params
        if st.placement_index >= len(spec.placements):
            st.phase = Phase.DONE
            return
        placement = spec.placements[st.placement_index]
        part = scene.part(placement.part_track_id)
        seat = SEATS.get(placement.seat)
        pocket = (seat if part is not None and seat is not None and seat.kind == SeatKind.HEX_POCKET
                  and seat.part_id == part.part_id and not placement.on and not placement.pose else None)
        speed = p.nut_cart_speed_mps if pocket else p.cart_speed_mps
        max_step = p.nut_max_joint_step_rad if pocket else p.max_joint_step_rad
        try:
            if st.phase == Phase.DONE:
                self._push(hold_for(target, MAX_CHUNK), gripper)
            elif part is None or part.kit is None or (placement.seat != "tray" and pocket is None):
                st.notes.append(f"unsupported placement {placement} (B08-B10)")
                st.phase = Phase.DONE
            elif (pocket and st.phase in (Phase.PREGRASP, Phase.REORIENT, Phase.VERIFY)
                  and scene.step <= st.nut_scene_step):
                self._push(hold_for(target, MAX_CHUNK), gripper)
            elif st.phase == Phase.PREGRASP:
                self._pregrasp(part, target, pocket)
                if pocket:
                    st.nut_scene_step = scene.step
            elif st.phase == Phase.DESCEND:
                self._line(target, st.grasp.position, st.grasp_yaw, OPEN, Phase.GRASP, speed, max_step)
                if pocket:
                    self._settle(OPEN)
            elif st.phase == Phase.GRASP:
                self._push(hold_for(target, p.grasp_wait_steps), CLOSED)
                st.phase = Phase.LIFT
            elif st.phase == Phase.LIFT:
                up = np.array([*st.grasp.position[:2], self._carry_z()])
                self._line(target, up, st.grasp_yaw, CLOSED, Phase.REORIENT if pocket else Phase.OVER_SEAT,
                           speed, max_step)
                if pocket:
                    self._settle(CLOSED)
            elif st.phase == Phase.REORIENT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._retry(target)
                else:
                    tcp = self.kin.tcp(target if observed_q is None else observed_q)
                    if nut_start(quat_to_matrix(part.orientation)) == StartState.ON_EDGE:
                        if st.flatten_attempts > p.max_grasp_retries:
                            self._retry(target)
                        else:
                            self._flatten(part, tcp, target)
                    else:
                        self._over_pocket(part, scene, pocket, tcp, target)
            elif st.phase == Phase.FLATTEN_RELEASE:
                self._push(hold_for(target, p.release_wait_steps), OPEN)
                st.phase = Phase.FLATTEN_RETREAT
            elif st.phase == Phase.FLATTEN_RETREAT:
                self._leave_flatten_pose(target)
                st.phase = Phase.PREGRASP
                st.nut_scene_step = scene.step
            elif st.phase == Phase.OVER_SEAT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._retry(target)
                else:
                    self._over_tray(scene, target)
            elif st.phase == Phase.INSERT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._retry(target)  # dropped on the way: pick it up where it fell
                else:
                    self._line(target, st.release.position, st.release_yaw, CLOSED, Phase.RELEASE, speed, max_step)
                    if pocket:
                        self._settle(CLOSED)
            elif st.phase == Phase.RELEASE:
                self._push(hold_for(target, p.release_wait_steps), OPEN)
                st.phase = Phase.RETREAT
            elif st.phase == Phase.RETREAT:
                up = st.release.position + np.array([0.0, 0.0, p.retreat_height_m])
                self._line(target, up, st.release_yaw, OPEN, Phase.VERIFY if pocket else Phase.PREGRASP,
                           speed, max_step)
                if not pocket:
                    self._finish()
                else:
                    st.nut_scene_step = scene.step
            elif st.phase == Phase.VERIFY:
                if nut_is_seated(part, scene.fixture, pocket, p):
                    self._finish()
                else:
                    self._retry(target)
        except PlanningError as exc:
            st.notes.append(f"{st.phase.value}: {exc}")
            self._retry(target)

    def _pregrasp(self, part: PartEstimate, target: np.ndarray, pocket: FixtureSeat | None) -> None:
        st, p = self.state, self.params
        grasp = nut_grasp(part, p) if pocket else grasp_candidate(part, part.kit, p)
        above = grasp.position + np.array([0.0, 0.0, p.approach_height_m])
        yaws = grasp.yaws
        if pocket:
            yaws = yaws[st.retries % len(yaws):] + yaws[:st.retries % len(yaws)]
        elif len(yaws) > 2 and st.retries:  # symmetric part missed: close across a different chord
            yaws = tuple(y + st.retries * np.pi / 8 for y in yaws)
        for yaw in yaws:
            result = self.kin.solve_ik(Pose(above, tcp_rotation(yaw)), target)
            if not result.ok:
                continue
            down = self.kin.solve_ik(Pose(grasp.position, tcp_rotation(yaw)), result.q, local=True)
            if not down.ok:
                continue
            st.grasp, st.grasp_yaw, st.axial_grasp = grasp, yaw, len(grasp.yaws) == 2
            max_step = p.nut_max_joint_step_rad if pocket else p.max_joint_step_rad
            self._push(joint_move(target, result.q, max_step), OPEN)
            if pocket:
                self._settle(OPEN)
            st.phase = Phase.DESCEND
            return
        raise PlanningError(f"no reachable grasp for {part.track_id}")

    def _over_tray(self, scene: SceneEstimate, target: np.ndarray) -> None:
        st, p = self.state, self.params
        release = tray_release(scene.fixture, st.grasp.drop_m, st.axial_grasp, p)
        above = np.array([*release.position[:2], self._carry_z()])
        # Keep the wrist turn small: try the heading closest to the grasp heading first.
        yaws = sorted(release.yaws, key=lambda y: abs(np.angle(np.exp(1j * (y - st.grasp_yaw)))))
        for yaw in yaws:
            result = self.kin.solve_ik(Pose(above, tcp_rotation(yaw)), target)
            if result.ok:
                st.release, st.release_yaw = release, yaw
                self._push(joint_move(target, result.q, p.max_joint_step_rad), CLOSED)
                st.phase = Phase.INSERT
                return
        raise PlanningError("no reachable pose over the tray")

    def _over_pocket(self, part: PartEstimate, scene: SceneEstimate, seat: FixtureSeat,
                     tcp: Pose, target: np.ndarray) -> None:
        st, p = self.state, self.params
        for release in pocket_releases(part, scene.fixture, seat, tcp, p):
            above = np.array([*release.position[:2], self._carry_z()])
            result = self.kin.solve_ik(Pose(above, release.rotation), target)
            if result.ok and self.kin.solve_ik(release, result.q, local=True).ok:
                yaw = heading(release.rotation[:, 0])
                st.release, st.release_yaw = GraspCandidate(release.position, (yaw,), st.grasp.drop_m), yaw
                self._push(joint_move(target, result.q, p.nut_max_joint_step_rad), CLOSED)
                self._settle(CLOSED)
                st.phase = Phase.INSERT
                return
        raise PlanningError("no reachable pose over the hex pocket")

    def _flatten(self, part: PartEstimate, tcp: Pose, target: np.ndarray) -> None:
        st, p = self.state, self.params
        centre = np.array(part.position)
        offset = tcp.rotation.T @ (centre - tcp.position)
        flat_centre = np.array([*centre[:2], TABLE_Z_M + p.nut_flatten_release_height_m])
        robot_side = -1 if tcp.rotation[0, 1] > 0 else 1
        for direction in (robot_side, -robot_side):
            q = target
            path = []
            for fraction in np.linspace(0, 1, 13)[1:]:
                rotation = roll_rotation(tcp.rotation, direction * p.nut_flatten_angle_rad * fraction)
                goal = Pose(centre - rotation @ offset, rotation)
                result = self.kin.solve_ik(goal, q, local=True)
                if not result.ok:
                    break
                path.extend(joint_move(q, result.q, p.nut_max_joint_step_rad))
                q = result.q
            else:
                release = Pose(flat_centre - rotation @ offset, rotation)
                try:
                    path.extend(cartesian_line(self.kin, q, release, p.nut_cart_speed_mps, p.nut_max_joint_step_rad))
                except PlanningError:
                    continue
                st.flatten_pose = release
                self._push(path + hold_for(path[-1], p.nut_pose_settle_steps), CLOSED)
                st.phase = Phase.FLATTEN_RELEASE
                st.flatten_attempts += 1
                return
        raise PlanningError("no reachable edge-to-flat motion")

    def _leave_flatten_pose(self, target: np.ndarray) -> None:
        p, pose = self.params, self.state.flatten_pose
        away = pose.position - pose.rotation[:, 2] * p.retreat_height_m
        high = np.array([*away[:2], self._carry_z()])
        path = cartesian_line(self.kin, target, Pose(away, pose.rotation),
                              p.nut_cart_speed_mps, p.nut_max_joint_step_rad)
        path.extend(cartesian_line(self.kin, path[-1], Pose(high, pose.rotation),
                                   p.nut_cart_speed_mps, p.nut_max_joint_step_rad))
        self._push(path + hold_for(path[-1], p.nut_flatten_settle_steps), OPEN)

    def _finish(self) -> None:
        self.state.placement_index += 1
        self.state.retries = 0
        self.state.flatten_attempts = 0
        self.state.nut_scene_step = -1
        self.state.phase = Phase.PREGRASP

    def _carry_z(self) -> float:
        """TCP height that keeps the held part's lowest point above the fixture's top face."""
        p, drop = self.params, self.state.grasp.drop_m
        return TABLE_Z_M + max(p.carry_height_m, FIXTURE_TOP_Z * MM + drop + p.carry_clearance_m)

    def _line(self, target: np.ndarray, position: np.ndarray, yaw: float, grip: float, then: Phase,
              speed: float, max_step: float) -> None:
        path = cartesian_line(self.kin, target, Pose(position, tcp_rotation(yaw)),
                              speed, max_step)
        self._push(path, grip)
        self.state.phase = then

    def _retry(self, target: np.ndarray) -> None:
        st = self.state
        st.retries += 1
        if st.retries > self.params.max_grasp_retries:
            st.notes.append("giving up on this placement")
            self._finish()
        self._push(hold_for(target, self.params.release_wait_steps), OPEN)
        st.phase = Phase.PREGRASP

    def _push(self, path: list[np.ndarray], grip: float) -> None:
        self._queue.extend((np.asarray(q, float), grip) for q in path)

    def _settle(self, grip: float) -> None:
        self._push(hold_for(self._queue[-1][0], self.params.nut_pose_settle_steps), grip)
