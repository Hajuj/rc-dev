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

from policy.common.config import MAX_CHUNK, TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z

MM = 1e-3
from policy.common.types import PartEstimate, Placement, SceneEstimate, TaskSpec
from policy.config import DEFAULT_PARAMS, ControllerParams
from policy.controller.grasp import GraspCandidate, grasp_candidate, tcp_rotation, tray_release
from policy.controller.motion import PlanningError, cartesian_line, hold_for, joint_move
from policy.kinematics import Kinematics, Pose
from policy.safety import joint_delta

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
             observed_gripper: float | None = None) -> list[dict[str, Any]]:
        """Return 1-16 joint_delta actions (within the action boundary)."""
        target = np.asarray(target_q, float)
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
            elif part is None or part.kit is None or placement.seat != "tray":
                st.notes.append(f"unsupported placement {placement} (B08-B10)")
                st.phase = Phase.DONE
            elif st.phase == Phase.PREGRASP:
                self._pregrasp(part, target)
            elif st.phase == Phase.DESCEND:
                self._line(target, st.grasp.position, st.grasp_yaw, OPEN, Phase.GRASP)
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
                    self._over_tray(scene, target)
            elif st.phase == Phase.INSERT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._retry(target)  # dropped on the way: pick it up where it fell
                else:
                    self._line(target, st.release.position, st.release_yaw, CLOSED, Phase.RELEASE)
            elif st.phase == Phase.RELEASE:
                self._push(hold_for(target, p.release_wait_steps), OPEN)
                st.phase = Phase.RETREAT
            elif st.phase == Phase.RETREAT:
                up = st.release.position + np.array([0.0, 0.0, p.retreat_height_m])
                self._line(target, up, st.release_yaw, OPEN, Phase.PREGRASP)
                st.placement_index += 1
                st.retries = 0
        except PlanningError as exc:
            st.notes.append(f"{st.phase.value}: {exc}")
            self._retry(target)

    def _pregrasp(self, part: PartEstimate, target: np.ndarray) -> None:
        st, p = self.state, self.params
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
            st.grasp, st.grasp_yaw, st.axial_grasp = grasp, yaw, len(grasp.yaws) == 2
            self._push(joint_move(target, result.q, p.max_joint_step_rad), OPEN)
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

    def _carry_z(self) -> float:
        """TCP height that keeps the held part's lowest point above the fixture's top face."""
        p, drop = self.params, self.state.grasp.drop_m
        return TABLE_Z_M + max(p.carry_height_m, FIXTURE_TOP_Z * MM + drop + p.carry_clearance_m)

    def _line(self, target: np.ndarray, position: np.ndarray, yaw: float, grip: float, then: Phase) -> None:
        path = cartesian_line(self.kin, target, Pose(position, tcp_rotation(yaw)),
                              self.params.cart_speed_mps, self.params.max_joint_step_rad)
        self._push(path, grip)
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
        self._queue.extend((np.asarray(q, float), grip) for q in path)
