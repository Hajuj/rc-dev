"""Per-placement state machine shared by the submission and the expert (B07: placements into the tray).

`plan()` keeps a queue of commanded joint targets (one per step, each with a gripper target). When the queue
runs dry it advances one phase, re-reading the scene, so every phase starts from the latest estimate and the
real commanded target. It emits at most 16 steps per call as deltas against the actual target.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from copy import deepcopy
from typing import Any

import numpy as np

from policy.common.config import HOME_Q, MAX_CHUNK, TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, SEATS, PartKind, SeatKind
from policy.common.types import PartEstimate, Placement, SceneEstimate, StartState, TaskSpec
from policy.config import DEFAULT_PARAMS, ControllerParams
from policy.controller.bolt_clearance import BoltClearance
from policy.controller.grasp import (
    GraspCandidate, bolt_axis_points, bolt_near_head_grasp, bolt_standing_grasp, bolt_tip_grasp, classify_bolt, classify_nut,
    grasp_candidate, head_clear_tcp_z, hole_mouth, nut_grasp, pocket_release, quat_to_matrix, retry_grasp, rotation_for_axis,
    tcp_rotation,
    topple_push, tray_release)
from policy.controller.motion import PlanningError, cartesian_line, hold_for, joint_move, limit_flange_speed
from policy.controller.nut_on_edge import nut_edge_grasp, tray_slot_offset
from policy.controller.pads import fingertip_depth, fingertip_low_point, opening_for_gap
from policy.controller.standing_tray import (bolt_near_tip_grasp, standing_bolt_grasp, standing_in_tray,
                                             standing_tray_release, upend_in_tray, upend_pick_raise,
                                             upend_pick_rotation, upend_release_height, upend_releases,
                                             upend_rotation)
from policy.controller.washer_place import (
    bore_centre, supports_bore, washer_closure, washer_grasp, washer_hold, washer_opening, washer_release)
from policy.controller.washer_stack import bolt_stack_grasp, bolt_stack_motion, stack_kind, washer_on_bolt
from policy.kinematics import CLEARANCE_MARGIN_M, Kinematics, Pose, joints_in_safety_ranges, wrist_branch
from policy.safety import FLANGE_SPEED_PLAN_MPS, SAFETY_BOX_MARGIN_M, joint_delta

OPEN, CLOSED = 1.0, 0.0
GRASP_CLOSURE_SAMPLES = 8
MM = 1e-3


class Phase(str, Enum):
    PREGRASP = "pregrasp"
    ALIGN = "align"
    DESCEND = "descend"
    GRASP = "grasp"
    LIFT = "lift"
    LAY_DOWN = "lay_down"
    LAY_RELEASE = "lay_release"
    REORIENT = "reorient"
    OVER_SEAT = "over_seat"
    ALIGN_BOLT = "align_bolt"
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
    bore_retries: int = 0
    retreat_scene_step: int = -1
    stack_laid_down: bool = False
    stack_lift_scene_step: int = -1
    notes: list[str] = field(default_factory=list)
    grasp: GraspCandidate | None = None
    grasp_yaw: float = 0.0
    bolt_lift_path: tuple[np.ndarray, ...] = ()
    bolt_descent: tuple[np.ndarray, ...] = ()
    bolt_pick_opening: float = 1.0
    axial_grasp: bool = False
    release: GraspCandidate | None = None
    release_yaw: float = 0.0
    nut_yaw_offset: float | None = None  # held nut's flat-normal yaw minus the TCP yaw
    topples: int = 0
    release_rot: np.ndarray | None = None  # TCP rotation for insert / release / retreat
    bolt_lay: bool = False
    bolt_hole: bool = False                      # the careful bolt pipeline: a bolt for a hole, or `bolt_upend`
    standing_tray: bool = False
    bolt_upend: bool = False                     # a bolt turned head-down in the hand to stand in the tray
    lay_exit: tuple[np.ndarray, ...] = ()
    align_repeats: int = 0
    bolt_tip_in_tcp: np.ndarray | None = None
    bolt_reorient_retries: int = 0
    bolt_grasp_tcp: Pose | None = None
    bolt_laid_xy: tuple[float, float] | None = None
    laid_settle_steps: int = 0
    fixture_pick_track: str | None = None
    nut_toppled_xy: tuple[float, float] | None = None
    crossed_to_home_branch: bool = False    # this placement used the HOME wrist branch fallback (grasp or push)
    drop_xy: tuple[float, float] | None = None   # where a held part was lost (visual recovery)
    empty_bolt_grasps: int = 0                   # bolt grasps of this placement that closed on nothing
    slow_retry: bool = False                     # moves after an empty closure go at the bolt speed
    hold_grip: float = CLOSED                    # gripper command while the part is held (a thin washer: not shut)
    lay_spot: int = 0                            # which lay-down spot the next planning call tries
    tray_shift_m: float = 0.0                    # release offset along the tray's long side (nut held on edge)
    bolt_tip_span_m: float | None = None         # grip centre to tip along the shank, as the lying bolt was gripped


class Controller:
    """Turns (scene, spec, commanded target) into the next actions."""

    def __init__(self, kinematics: Kinematics | None = None, params: ControllerParams = DEFAULT_PARAMS,
                 *, visual_recovery: bool = False, guarded_nut_relook: bool = False,
                 measured_settling: bool = False) -> None:
        self.kin = kinematics or Kinematics()
        self.params = params
        # Recovery behaviour beyond main's TeamPolicy (off by default so that policy is unchanged): a different
        # grasp after an empty closure. ScenePolicy and the suites turn it on.
        self.visual_recovery = visual_recovery
        self.guarded_nut_relook = guarded_nut_relook
        self.measured_settling = measured_settling
        self._bolt_clearance: BoltClearance | None = None
        self.state = ControllerState()
        self._queue: deque[tuple[np.ndarray, float]] = deque()
        self._plan_start = np.array(HOME_Q, dtype=float)

    def reset(self) -> None:
        self.state = ControllerState()
        self._queue.clear()

    @property
    def done(self) -> bool:
        return self.state.phase == Phase.DONE and not self._queue

    @property
    def bolt_regrasp_xy(self) -> tuple[float, float] | None:
        if self.state.phase == Phase.PREGRASP and not self._queue:
            return self.state.bolt_laid_xy
        return None

    def confirm_bolt_regrasp(self) -> None:
        self.state.bolt_laid_xy = None

    @property
    def laid_settle_steps(self) -> int:
        return self.state.laid_settle_steps if self.bolt_regrasp_xy is not None else 0

    def finish_laid_settle(self) -> None:
        self.state.laid_settle_steps = 0

    def record_fixture_relook(self, spec: TaskSpec, part: PartEstimate, *, beside: bool) -> bool:
        """Accept an outside-footprint re-look only for a bolt using the guarded bore pick."""
        st = self.state
        if not beside:
            st.fixture_pick_track = None
            return True
        if not self.visual_recovery or st.phase != Phase.PREGRASP or st.placement_index >= len(spec.placements):
            return False
        placement = spec.placements[st.placement_index]
        if (placement.part_track_id != part.track_id or placement.on or not self._into_hole(placement)
                or part.kit is None or part.kit.kind != PartKind.BOLT):
            return False
        axis = quat_to_matrix(part.orientation)[:, 0]
        if (classify_bolt(axis) != StartState.LYING
                and (axis[2] >= 0 or np.linalg.norm(axis[:2]) < self.params.bolt_lean_min_sin)):
            return False
        st.fixture_pick_track = part.track_id
        return True

    @property
    def nut_refresh_xy(self) -> tuple[float, float] | None:
        if self.state.phase == Phase.PREGRASP and not self._queue:
            return self.state.nut_toppled_xy
        return None

    def confirm_nut_refresh(self) -> None:
        self.state.nut_toppled_xy = None

    def abandon_nut_refresh(self, ordered: bool) -> None:
        self.state.notes.append("could not safely reacquire toppled nut")
        self.state.topples = 0
        self._finish_placement()
        if ordered:
            self.state.phase = Phase.DONE

    @property
    def drop_recovery_xy(self) -> tuple[float, float] | None:
        """Where the policy should look for a part the gripper lost while carrying it (visual recovery only);
        `plan` holds with the gripper open until `resolve_drop_recovery` is called."""
        return self.state.drop_xy if not self._queue else None

    def resolve_drop_recovery(self, found: bool, ordered: bool) -> None:
        """The policy looked for the dropped part: with `found` its scene pose is fresh and the pick restarts;
        otherwise the placement is given up (and an ordered program stops)."""
        self.state.drop_xy = None
        if not found:
            self.state.notes.append("could not reacquire dropped part")
            self._finish_placement()
            if ordered:
                self.state.phase = Phase.DONE

    def plan(self, scene: SceneEstimate, spec: TaskSpec, target_q: tuple[float, ...], gripper: float,
             observed_gripper: float | None = None) -> list[dict[str, Any]]:
        """Return 1-16 joint_delta actions (within the action boundary)."""
        target = np.asarray(target_q, float)
        self._plan_start = target
        self._plan_gripper = gripper
        # Still holding it? Checked on every call while a closed gripper carries a part to its seat, not only
        # when a phase ends (from the drop recovery of arena/scene-b08-recovery).
        if (self.visual_recovery and gripper == CLOSED and not self._carrying_washer(scene, spec)
                and self.state.phase in (Phase.INSERT, Phase.ALIGN_BOLT, Phase.RELEASE, Phase.LAY_RELEASE)
                and observed_gripper is not None and observed_gripper <= self.params.empty_grip_reading):
            self._recover_drop(scene, spec, target, gripper)
        if self.drop_recovery_xy is not None:
            return [joint_delta([0.0] * 6, OPEN)]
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

    def prepare_relook_approach(self, scene: SceneEstimate, spec: TaskSpec, target: np.ndarray,
                                return_q: np.ndarray, opening: float, return_steps: int) -> bool:
        """Use a fresh bore/hex pickup from the look pose only if its fully checked plan is shorter."""
        st = self.state
        if self._queue or st.phase != Phase.PREGRASP or wrist_branch(target) != wrist_branch(return_q):
            return False
        part = scene.part(spec.placements[st.placement_index].part_track_id)
        if part is None or part.start_state == StartState.ON_EDGE:
            return False

        def approach(start: np.ndarray) -> bool:
            self.state = deepcopy(st)
            self._queue.clear()
            self._plan_start, self._plan_gripper = start, OPEN
            self._advance(scene, spec, start, OPEN, opening)
            return (bool(self._queue) and self.state.phase == Phase.DESCEND
                    and self.state.placement_index == st.placement_index
                    and wrist_branch(self._queue[-1][0]) == wrist_branch(start))

        use_direct = False
        try:
            if not approach(return_q):
                return False
            reference_steps = return_steps + len(self._queue)
            if not approach(target) or len(self._queue) >= reference_steps:
                return False
            path = [target, *(q for q, _ in self._queue)]
            samples = [q for a, b in zip(path, path[1:]) for q in (a, (a + b) / 2)] + path[-1:]
            preopen = self._pregrasp_opening()
            for grip in dict.fromkeys((opening, (opening + preopen) / 2, preopen)):
                self._check_bolt_path(scene, samples, grip)
            if not self.state.bolt_hole:
                self._check_descent(scene, path[-1], self.state.grasp.position, tcp_rotation(self.state.grasp_yaw))
            use_direct = True
            return True
        except PlanningError:
            return False
        finally:
            if not use_direct:
                self.state = st
                self._queue.clear()
                self._plan_start, self._plan_gripper = target, OPEN

    def _carrying_washer(self, scene: SceneEstimate, spec: TaskSpec) -> bool:
        """Washers keep their own retry handling: a washer re-grasp on or beside the fixture needs the pinch
        checks of the washer skill (measured without them: reps of 330-900 N), so the drop recovery and the
        slow guarded retries below leave washers alone."""
        index = self.state.placement_index
        if index >= len(spec.placements):
            return False
        part = scene.part(spec.placements[index].part_track_id)
        return part is not None and part.kit is not None and part.kit.kind == PartKind.WASHER

    def _recover_drop(self, scene: SceneEstimate, spec: TaskSpec, target: np.ndarray, gripper: float) -> None:
        """The gripper closed on nothing mid-carry: stop, rise clear of the fixture, open, and ask the policy to
        find the part where it fell (`drop_recovery_xy`). Out of retries, fall back to the old handling."""
        st, p = self.state, self.params
        self._queue.clear()
        if st.phase is Phase.LAY_RELEASE:           # a lay-down that never happened: no laid bolt to wait for
            self.confirm_bolt_regrasp()
            st.lay_exit = ()
        if st.retries >= p.max_grasp_retries:
            self._missed_grasp(scene, spec, target, gripper)
            return
        tcp = self.kin.tcp(target)
        height = TABLE_Z_M + FIXTURE_TOP_Z * MM + p.fingertip_below_tcp_m + p.carry_clearance_m
        try:
            path = []
            if tcp.position[2] < height:
                pose = Pose(np.array([*tcp.position[:2], height]), tcp.rotation)
                path = cartesian_line(self.kin, target, pose, p.cart_speed_mps, self._joint_step())
            if st.bolt_hole:
                self._check_bolt_path(scene, [target, *path], gripper)
                self._check_bolt_path(scene, [path[-1] if path else target], OPEN)
        except PlanningError as exc:
            st.notes.append(f"drop recovery: {exc}")
            st.phase = Phase.DONE
            return
        st.drop_xy = tuple(float(x) for x in tcp.position[:2])
        st.retries += 1
        st.phase = Phase.PREGRASP
        st.notes.append("grip lost during carry; reacquiring")
        if path:
            self._push(path, gripper)
        self._push(hold_for(path[-1] if path else target, p.release_wait_steps), OPEN)

    # ------------------------------------------------------------------ phases

    def _advance(self, scene: SceneEstimate, spec: TaskSpec, target: np.ndarray, gripper: float,
                 observed_gripper: float | None) -> None:
        st, p = self.state, self.params
        if st.placement_index >= len(spec.placements):
            st.phase = Phase.DONE
            return
        placement = spec.placements[st.placement_index]
        part = scene.part(placement.part_track_id)
        washer = part is not None and part.kit is not None and part.kit.kind == PartKind.WASHER
        washer_bore = washer and supports_bore(placement)
        base = scene.part(placement.on) if placement.on else None
        stacking = stack_kind(part, base, placement) if part is not None and base is not None else None
        # A bolt through a washer that already lies over the bore is a bolt into that hole: the insert skill
        # needs no observed pose of the held bolt, the stack skill does.
        through_washer = stacking == PartKind.BOLT and bool(p.bolt_through_washer_by_insert)
        if through_washer:
            stacking = None
        speed = p.washer_cart_speed_mps if washer else p.cart_speed_mps
        carry_speed = p.washer_carry_speed_mps if washer else speed
        precise = washer_bore or stacking == PartKind.WASHER   # a washer set down where its final pose is scored
        # A bolt that already stands upright on its head goes into the tray as it stands (no regrasp); any other
        # is turned head-down in the hand. Decided when the pick is planned: a held bolt's pose says nothing.
        if st.phase == Phase.PREGRASP:
            st.bolt_upend = upend_in_tray(placement, part)
        st.standing_tray = not st.bolt_upend and standing_in_tray(placement, part)
        st.bolt_hole = st.bolt_upend or (self._into_hole(placement) and part is not None and part.kit is not None
                                         and part.kit.kind == PartKind.BOLT and not stacking)
        st.slow_retry = bool(self.visual_recovery and st.retries and not washer)
        if st.standing_tray:
            speed = p.standing_cart_speed_mps
        try:
            if st.phase == Phase.DONE:
                self._push(hold_for(target, MAX_CHUNK), gripper)
            elif st.phase == Phase.VERIFY:
                if washer_bore and scene.step > st.retreat_scene_step:
                    offset = np.linalg.norm(np.asarray(part.position[:2]) - bore_centre(scene.fixture, placement)[:2])
                    if offset > p.washer_bore_position_tol_m:
                        if st.bore_retries < p.washer_bore_max_retries:
                            st.bore_retries += 1
                            st.retries = 0
                            st.phase = Phase.PREGRASP
                            return
                        st.notes.append(f"washer still {offset * 1000:.1f} mm off bore after retries")
                self._finish_placement()
            elif part is None or part.kit is None or not (
                    stacking or through_washer or st.standing_tray or st.bolt_upend
                    or self._supported(placement, part)):
                st.notes.append(f"skipped unsupported placement {placement.part_track_id} -> {placement.seat}")
                st.fixture_pick_track = None
                st.crossed_to_home_branch = False
                st.placement_index += 1
                st.phase, st.retries, st.bore_retries = Phase.PREGRASP, 0, 0
            elif st.phase == Phase.PREGRASP:
                if st.nut_toppled_xy is not None:
                    raise PlanningError(f"no fresh pose after toppling {part.track_id}")
                rot = quat_to_matrix(part.orientation)
                on_edge = part.kit.kind == PartKind.NUT and classify_nut(rot) == StartState.ON_EDGE
                if (on_edge and placement.seat == "tray" and not placement.pose
                        and st.topples >= p.nut_edge_grasp_after_pushes):
                    self._pregrasp(scene, part, placement, target, nut_edge_grasp(part, part.kit, p))
                    st.tray_shift_m = tray_slot_offset(spec, st.placement_index, p)
                elif on_edge:
                    self._topple(scene, part, placement, target)
                else:
                    grasp = (washer_grasp(part, scene.fixture, p) if washer
                             else bolt_stack_grasp(part, p) if stacking == PartKind.BOLT
                             else standing_bolt_grasp(part, p) if st.standing_tray else None)
                    self._pregrasp(scene, part, placement, target, grasp)
            elif st.phase == Phase.DESCEND:
                settle = p.washer_settle_steps if washer or stacking == PartKind.BOLT else p.settle_before_grasp_steps
                if st.bolt_hole:
                    self._push(list(st.bolt_descent) + hold_for(st.bolt_descent[-1], settle),
                               self._pregrasp_opening())
                    st.phase = Phase.GRASP
                else:
                    # A descent after an empty closure is checked first, down to the closed jaws: the part may
                    # no longer be there to stop them.
                    guarded = self.visual_recovery and st.retries and not washer
                    self._line(target, st.grasp.position, st.grasp_yaw, self._pregrasp_opening(), Phase.GRASP,
                               settle=settle, speed=speed, clearance_scene=scene if guarded else None)
            elif st.phase == Phase.GRASP:
                for opening in (washer_closure(part, p) if washer else ()):
                    self._push(hold_for(target, 1), opening)
                st.hold_grip = washer_hold(part, p) if washer else CLOSED
                self._push(hold_for(target, p.washer_grip_settle_steps if washer else p.grasp_wait_steps),
                           st.hold_grip)
                st.phase = Phase.LIFT
            elif st.phase == Phase.LIFT:
                if st.bolt_hole:
                    lift = list(st.bolt_lift_path)
                    self._push(lift + hold_for(lift[-1], p.bolt_hover_settle_steps), CLOSED)
                    st.phase = Phase.LAY_DOWN if st.bolt_lay else Phase.OVER_SEAT
                else:
                    up = np.array([*st.grasp.position[:2], self._carry_z(washer)])
                    lift_speed = (carry_speed if washer or st.standing_tray or stacking
                                  else max(carry_speed, p.free_travel_speed_mps))
                    self._line(target, up, st.grasp_yaw, st.hold_grip,
                               Phase.REORIENT if stacking == PartKind.BOLT else Phase.OVER_SEAT, speed=lift_speed)
                    if stacking == PartKind.BOLT:
                        st.stack_lift_scene_step = scene.step
                        self._push(hold_for(self._queue[-1][0], p.washer_settle_steps), CLOSED)
            elif st.phase == Phase.REORIENT and stacking == PartKind.BOLT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._retry(target)
                elif scene.step <= st.stack_lift_scene_step:
                    st.notes.append("bolt stack needs an observed pose after lift")
                    st.phase = Phase.DONE
                    self._push(hold_for(target, MAX_CHUNK), CLOSED)
                else:
                    transport, retreat, laydown = bolt_stack_motion(self.kin, target, part, base, scene.fixture,
                                                                     placement, p)
                    if laydown and st.stack_laid_down:
                        raise PlanningError("bolt did not settle on its side")
                    self._push(transport, CLOSED)
                    self._push(hold_for(transport[-1], p.release_wait_steps), OPEN)
                    self._push(retreat, OPEN)
                    if laydown:
                        st.stack_laid_down = True
                        st.phase = Phase.PREGRASP
                    else:
                        self._finish_placement()
            elif st.phase == Phase.LAY_DOWN:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._missed_grasp(scene, spec, target, gripper)
                else:
                    self._lay_bolt(scene, part, target)
            elif st.phase == Phase.LAY_RELEASE:
                self._push(hold_for(target, p.release_wait_steps), OPEN)
                self._push(list(st.lay_exit), OPEN)
                if (self.measured_settling and p.relook_settle_samples >= 2
                        and not scene.privileged and st.bolt_laid_xy is not None and not st.bolt_upend):
                    st.laid_settle_steps = p.bolt_settle_laid_steps
                else:
                    self._push(hold_for(st.lay_exit[-1], p.bolt_settle_laid_steps), OPEN)
                st.retries += 1
                st.phase = Phase.PREGRASP
            elif st.phase == Phase.OVER_SEAT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._missed_grasp(scene, spec, target, gripper)
                elif stacking == PartKind.WASHER:
                    release, approach = washer_on_bolt(base, st.grasp_yaw, st.grasp.drop_m, p)
                    self._over_standing_bolt(release, approach, target)
                elif washer:
                    release = washer_release(scene.fixture, placement, st.grasp_yaw, st.grasp.drop_m, p)
                    above = np.array([*release.position[:2], self._carry_z(washer)])
                    self._line(target, above, st.grasp_yaw, st.hold_grip, Phase.INSERT, speed=carry_speed)
                    st.release, st.release_yaw = release, st.grasp_yaw
                else:
                    self._over_seat(scene, placement, target)
            elif st.phase == Phase.ALIGN_BOLT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._missed_grasp(scene, spec, target, gripper)
                else:
                    self._align_bolt(scene, placement, target)
            elif st.phase == Phase.INSERT:
                if observed_gripper is not None and observed_gripper <= p.empty_grip_reading:
                    self._missed_grasp(scene, spec, target, gripper)
                elif st.bolt_hole:
                    try:
                        self._insert_bolt(scene, placement, target)
                    except PlanningError:
                        if st.bolt_reorient_retries >= p.max_grasp_retries:
                            raise
                        st.bolt_reorient_retries += 1
                        self._over_hole(scene, placement, target)
                else:
                    settle = p.washer_settle_steps if washer else self._release_settle(placement)
                    self._line(target, st.release.position, st.release_yaw, st.hold_grip, Phase.RELEASE,
                               settle=settle, speed=speed if precise else carry_speed)
            elif st.phase == Phase.RELEASE:
                if st.bolt_hole or st.standing_tray:      # open slowly: a snap release knocks the bolt over
                    for i in range(1, p.bolt_slow_release_steps + 1):
                        self._push(hold_for(target, 1), i / p.bolt_slow_release_steps)
                for opening in (washer_opening(part, p) if precise else ()):
                    self._push(hold_for(target, 1), opening)
                self._push(hold_for(target, p.washer_release_wait_steps if precise else p.release_wait_steps), OPEN)
                st.phase = Phase.RETREAT
            elif st.phase == Phase.RETREAT:
                if st.bolt_hole:  # slide the open fingers off the bolt before lifting
                    self._push(list(st.lay_exit), OPEN)
                    self._finish_placement()
                    st.topples = 0
                else:
                    up = st.release.position + np.array([0.0, 0.0, p.retreat_height_m])
                    between_placements = st.placement_index + 1 < len(spec.placements)
                    if between_placements:
                        # Clear the fixture and let the arm catch up before swinging toward the next part.
                        up[2] = max(up[2], TABLE_Z_M + FIXTURE_TOP_Z * MM
                                    + p.fingertip_below_tcp_m + p.carry_clearance_m)
                    retreat_speed = speed if washer or st.standing_tray else max(speed, p.free_travel_speed_mps)
                    self._line(target, up, st.release_yaw, OPEN, Phase.VERIFY if washer_bore else Phase.PREGRASP,
                               settle=p.settle_over_seat_steps if between_placements else 0, speed=retreat_speed)
                    if washer_bore:
                        st.retreat_scene_step = scene.step
                    else:
                        self._finish_placement()
                        st.topples = 0
        except PlanningError as exc:
            st.notes.append(f"{st.phase.value}: {exc}")
            if st.bolt_hole:
                if not self._skip_failed_bolt(scene, spec, target, gripper):
                    st.phase = Phase.DONE
            else:
                self._retry(target)

    def _missed_grasp(self, scene: SceneEstimate, spec: TaskSpec, target: np.ndarray, gripper: float) -> None:
        st, p = self.state, self.params
        if not st.bolt_hole:
            self._retry(target)
        elif (self.visual_recovery and st.phase in (Phase.LAY_DOWN, Phase.OVER_SEAT)
              and st.empty_bolt_grasps < p.max_empty_bolt_grasps):
            # Closed on nothing right after the lift: the bolt is still on the table (where it stood, or knocked
            # over). Pick it again from a fresh pose instead of giving the bolt up at once: the leaning-start
            # bolt of the public assembly task lost half its episodes here, with and without ground truth.
            st.empty_bolt_grasps += 1
            st.retries += 1
            self._push(hold_for(target, p.release_wait_steps), OPEN)
            st.phase = Phase.PREGRASP
        elif not self._skip_failed_bolt(scene, spec, target, gripper, empty=True):
            self.state.notes.append("no safe independent placement after empty bolt grasp")
            self.state.phase = Phase.DONE

    def _skip_failed_bolt(self, scene: SceneEstimate, spec: TaskSpec, target: np.ndarray, gripper: float,
                          *, empty: bool = False) -> bool:
        st, p = self.state, self.params
        next_index = st.placement_index + 1
        # Also for ordered specs: the engine's order rule comes from the task file, not the instruction's "then",
        # and even an ordered task keeps progress credit for a later placement and still counts an earlier one
        # met afterwards (rc_engine score.py, tabletop.py), so moving on never costs points.
        if next_index >= len(spec.placements):
            return False
        failed, next_placement = spec.placements[st.placement_index:next_index + 1]
        if (failed.part_track_id in (next_placement.part_track_id, next_placement.on)
                or (failed.on and failed.on == next_placement.part_track_id)
                or (failed.seat and failed.seat == next_placement.seat)):
            return False
        if st.phase == Phase.OVER_SEAT and not empty:
            part = scene.part(next_placement.part_track_id)
            if part is None or part.kit is None or not self._supported(next_placement, part):
                return False
            if not self._return_bolt_to_pickup(scene, target, gripper):
                return False
            self.state = ControllerState(placement_index=next_index, notes=st.notes)
            return True
        if st.phase != Phase.PREGRASP and not empty:
            return False
        tcp = self.kin.tcp(target)
        transit_z = TABLE_Z_M + FIXTURE_TOP_Z * MM + p.pad_center_below_tcp_m + p.approach_height_m
        path = []
        try:
            if tcp.position[2] < transit_z:
                path = cartesian_line(self.kin, target, Pose(np.array([*tcp.position[:2], transit_z]), tcp.rotation),
                                      p.cart_speed_mps, self._joint_step())
            self._check_bolt_path(scene, [target, *path], gripper, CLEARANCE_MARGIN_M)
        except PlanningError as exc:
            st.notes.append(f"bolt retraction: {exc}")
            return False
        if path:
            self._push(path, gripper)
        self.state = ControllerState(placement_index=next_index, notes=st.notes)
        return True

    def _return_bolt_to_pickup(self, scene: SceneEstimate, target: np.ndarray, gripper: float) -> bool:
        st, p = self.state, self.params
        if (not st.bolt_lift_path or not st.bolt_descent or gripper != CLOSED
                or not np.allclose(target, st.bolt_lift_path[-1], atol=1e-8, rtol=0)):
            return False
        floor = self.kin.tcp(st.bolt_descent[-1]).position[2] + p.release_clearance_m
        descent = []
        for q in reversed(st.bolt_lift_path[:-1]):
            if self.kin.tcp(q).position[2] < floor:
                break
            descent.append(q)
        if not descent:
            return False
        release = descent[-1]
        retreat = [*reversed(descent[:-1]), target]
        openings = [i / p.bolt_slow_release_steps for i in range(1, p.bolt_slow_release_steps + 1)]
        try:
            self._check_bolt_path(scene, [target, *descent], CLOSED)
            for opening in openings:
                self._check_bolt_path(scene, [release], opening)
            self._check_bolt_path(scene, [release, *retreat], OPEN)
        except PlanningError as exc:
            st.notes.append(f"bolt set-down: {exc}")
            return False
        self._push(descent + hold_for(release, p.settle_before_release_steps), CLOSED)
        for opening in openings:
            self._push(hold_for(release, 1), opening)
        self._push(hold_for(release, p.release_wait_steps), OPEN)
        self._push(retreat + hold_for(target, p.settle_over_seat_steps), OPEN)
        st.notes.append("set down bolt at pickup before the next independent placement")
        return True

    @staticmethod
    def _supported(placement: Placement, part: PartEstimate) -> bool:
        if placement.seat == "tray" and not placement.pose:
            return True
        if part.kit.kind == PartKind.WASHER:
            return supports_bore(placement)
        seat = SEATS.get(placement.seat)
        if seat is None or placement.on:
            return False
        return ((seat.kind == SeatKind.HEX_POCKET and part.kit.kind == PartKind.NUT)
                or (seat.kind == SeatKind.HOLE and part.kit.kind == PartKind.BOLT))

    @staticmethod
    def _into_hole(placement: Placement) -> bool:
        seat = SEATS.get(placement.seat)
        return seat is not None and seat.kind == SeatKind.HOLE

    @staticmethod
    def _into_hex(placement: Placement) -> bool:
        seat = SEATS.get(placement.seat)
        return seat is not None and seat.kind == SeatKind.HEX_POCKET

    def _topple(self, scene: SceneEstimate, part: PartEstimate, placement: Placement, target: np.ndarray) -> None:
        """Push a nut standing on a flat over onto its face, then plan the grasp again from the new scene."""
        st, p = self.state, self.params
        st.topples += 1
        if st.topples > p.max_grasp_retries + 1:
            raise PlanningError(f"{part.track_id} still on edge after {st.topples - 1} pushes")
        start, end, yaw = topple_push(part, part.kit, p)
        above = start + np.array([0.0, 0.0, p.approach_height_m])
        found = self._reach_push(scene, placement, target, start, end, yaw, above,
                                 check=st.crossed_to_home_branch)
        lead: list[np.ndarray] = []
        if found is None and wrist_branch(target) != wrist_branch(HOME_Q):
            try:
                lead = self._home_branch_path(scene, target, CLOSED)
            except PlanningError:
                lead = []
            else:
                found = self._reach_push(scene, placement, lead[-1], start, end, yaw, above, check=True)
                st.crossed_to_home_branch = st.crossed_to_home_branch or found is not None
        if found is not None:
            path = lead + found
            if not self._closes_on_the_way(scene, target, path, start[2]):
                self._push(hold_for(target, p.grasp_wait_steps), CLOSED)  # close first: push with the fingertips
            self._push(path, CLOSED)
            settle = p.topple_camera_settle_steps if self.guarded_nut_relook and not scene.privileged else p.settle_steps
            self._push(hold_for(path[-1], max(1, settle)), OPEN)
            if not scene.privileged:
                st.nut_toppled_xy = tuple((start[:2] + end[:2]) / 2)
            st.phase = Phase.PREGRASP
            return
        raise PlanningError(f"no reachable push for {part.track_id}")

    def _closes_on_the_way(self, scene: SceneEstimate, target: np.ndarray, path: list[np.ndarray],
                           push_z: float) -> bool:
        """The empty gripper can close during the first steps of `path`: they are clear of the fixture, the arm and
        the table at every opening, and stay high above the push until the gripper has closed. The speed limit only
        ever adds steps to `path`, so it has at least this long to close."""
        p = self.params
        count = p.grasp_wait_steps + p.topple_close_spare_steps
        if not p.topple_close_on_the_way or len(path) < count:
            return False
        way = [target, *path[:count]]
        sweep = [way[0], *(q for a, b in zip(way, way[1:]) for q in ((a + b) / 2, b))]
        if min(self.kin.tcp(q).position[2] for q in sweep) < push_z + p.topple_close_min_height_m:
            return False
        try:
            for opening in np.linspace(OPEN, CLOSED, GRASP_CLOSURE_SAMPLES + 1):
                self._check_bolt_path(scene, sweep, float(opening), p.topple_transit_finger_clearance_m)
        except PlanningError:
            return False
        return True

    def _reach_push(self, scene: SceneEstimate, placement: Placement, start_q: np.ndarray, start: np.ndarray,
                    end: np.ndarray, yaw: float, above: np.ndarray, *, check: bool = False) -> list[np.ndarray] | None:
        """Checked approach from `start_q` and the push from `start` to `end` at the first heading that solves on
        start_q's wrist branch; None when none does. `check` clears approach and push for every seat, not only
        hex pockets (a start on HOME's branch after the fallback)."""
        p = self.params
        # The closed fingers push the same from any heading; try four for arm clearance.
        for heading in (yaw, yaw + np.pi / 2, yaw + np.pi, yaw - np.pi / 2):
            result = self.kin.solve_ik(Pose(above, tcp_rotation(heading)), start_q, preserve_wrist_branch=True)
            if not result.ok:
                continue
            try:
                push = cartesian_line(self.kin, result.q, Pose(start, tcp_rotation(heading)), p.cart_speed_mps,
                                      p.max_joint_step_rad)
                push += cartesian_line(self.kin, push[-1], Pose(end, tcp_rotation(heading)), p.topple_speed_mps,
                                       p.max_joint_step_rad)
                push += cartesian_line(self.kin, push[-1], Pose(end + [0.0, 0.0, p.approach_height_m],
                                                                tcp_rotation(heading)),
                                       p.cart_speed_mps, p.max_joint_step_rad)
                return self._checked_approach(scene, start_q, result.q, CLOSED, check or self._into_hex(placement),
                                              push)
            except PlanningError:
                continue
        return None

    def _pregrasp(self, scene: SceneEstimate, part: PartEstimate, placement: Placement, target: np.ndarray,
                  grasp_override: GraspCandidate | None = None) -> None:
        st, p = self.state, self.params
        st.nut_yaw_offset = None
        st.bolt_lay = False
        st.lay_spot = 0
        st.tray_shift_m = 0.0
        st.bolt_pick_opening = OPEN
        st.bolt_reorient_retries = 0
        if grasp_override is not None:
            grasp = grasp_override
        elif part.kit.kind == PartKind.NUT:
            seat = SEATS.get(placement.seat)
            depth = seat.depth * MM if seat is not None and seat.kind == SeatKind.HEX_POCKET else 0.0
            nut = nut_grasp(part, part.kit, depth, p)
            grasp, st.nut_yaw_offset = nut.candidate, nut.nut_minus_tcp_yaw
        elif self._into_hole(placement) or st.bolt_upend:
            if not scene.privileged and st.bolt_laid_xy is not None:
                raise PlanningError(f"no fresh pose after laying down {part.track_id}")
            st.bolt_laid_xy = None
            st.bolt_lay = classify_bolt(quat_to_matrix(part.orientation)[:, 0]) != StartState.LYING
            if st.bolt_lay:
                if st.retries >= p.max_grasp_retries:
                    raise PlanningError(f"could not lay down {part.track_id}")
                grasp = bolt_standing_grasp(part, part.kit, scene.fixture, p,
                                            beside_fixture=part.track_id == st.fixture_pick_track)
                st.bolt_pick_opening = p.bolt_standing_preopen
            else:
                grasp = bolt_near_tip_grasp(part, p) if st.bolt_upend else bolt_near_head_grasp(part, part.kit, p)
        else:
            grasp = grasp_candidate(part, part.kit, p, clear_table=placement.seat == "tray")
        if self.visual_recovery and not st.bolt_hole and grasp_override is None:
            grasp = retry_grasp(part, grasp, st.retries, p)
        if st.bolt_upend and not st.bolt_lay and self._plan_upend_grasp(scene, target, grasp):
            return
        if st.bolt_hole:
            self._plan_bolt_grasp(scene, part, target, grasp)
            return
        above = grasp.position + np.array([0.0, 0.0, p.approach_height_m])
        yaws = grasp.yaws
        retries = st.retries + st.bore_retries
        if len(yaws) > 2 and retries:  # symmetric part missed: close across a different chord
            yaws = tuple(y + retries * np.pi / 8 for y in yaws)
        # Replans after a fallback (a pre-grasp relook, the grasp after a topple) start on HOME's branch and need
        # the same descent check.
        found = self._reach_grasp(scene, part, placement, target, grasp, yaws, above,
                                  check_descent=st.crossed_to_home_branch)
        lead: list[np.ndarray] = []
        if found is None and wrist_branch(target) != wrist_branch(HOME_Q):
            try:
                lead = self._home_branch_path(scene, target, self._pregrasp_opening())
            except PlanningError:
                lead = []
            else:
                found = self._reach_grasp(scene, part, placement, lead[-1], grasp, yaws, above, check_descent=True)
                st.crossed_to_home_branch = st.crossed_to_home_branch or found is not None
        if found is not None:
            path, yaw = found
            st.grasp, st.grasp_yaw = grasp, yaw
            st.axial_grasp = part.kit.kind == PartKind.BOLT and len(grasp.yaws) == 2
            self._push(lead + path, self._pregrasp_opening())
            st.phase = Phase.DESCEND
            return
        raise PlanningError(f"no reachable grasp for {part.track_id}")

    def _reach_grasp(self, scene: SceneEstimate, part: PartEstimate, placement: Placement, start: np.ndarray,
                     grasp: GraspCandidate, yaws: tuple[float, ...], above: np.ndarray, *,
                     check_descent: bool = False) -> tuple[list[np.ndarray], float] | None:
        """Checked approach from `start` to the first yaw whose pregrasp and grasp poses solve on start's wrist
        branch, with that yaw; None when no yaw does. `check_descent` also clears the approach for every seat, and the
        straight descent and the closure at the bottom: from another branch's start a yaw can put a finger on the
        fixture."""
        for yaw in yaws:
            rotation = tcp_rotation(yaw)
            if part.kit.kind == PartKind.WASHER:
                down = self.kin.solve_ik(Pose(grasp.position, rotation), start, preserve_wrist_branch=True)
                if not down.ok:
                    continue
                result = self.kin.solve_ik(Pose(above, rotation), down.q, local=True, preserve_wrist_branch=True)
                if result.ok and not self._washer_descent_clear(scene, result.q, down.q, grasp, rotation):
                    continue
            else:
                result = self.kin.solve_ik(Pose(above, rotation), start, preserve_wrist_branch=True)
                if not result.ok:
                    continue
                down = self.kin.solve_ik(Pose(grasp.position, rotation), result.q, local=True,
                                         preserve_wrist_branch=True)
            if not result.ok or not down.ok:
                continue
            if check_descent and part.kit.kind != PartKind.WASHER:
                try:
                    self._check_descent(scene, result.q, grasp.position, rotation)
                except PlanningError:
                    continue
            try:
                return self._checked_approach(scene, start, result.q, self._pregrasp_opening(),
                                              check_descent or self._into_hex(placement)), yaw
            except PlanningError:
                continue
        return None

    def _check_descent(self, scene: SceneEstimate, above_q: np.ndarray, position: np.ndarray,
                       rotation: np.ndarray) -> None:
        opening = self._pregrasp_opening()
        path = cartesian_line(self.kin, above_q, Pose(position, rotation), self.params.cart_speed_mps,
                              self._joint_step())
        self._check_bolt_path(scene, [above_q, *path], opening)
        for closing in np.linspace(opening, CLOSED, GRASP_CLOSURE_SAMPLES + 1)[1:]:
            self._check_bolt_path(scene, path[-1:], float(closing))

    def _home_branch_path(self, scene: SceneEstimate, target: np.ndarray, opening: float) -> list[np.ndarray]:
        """Straight up from where the TCP is, then a joint move to HOME_Q. An earlier move can leave the arm on
        the other wrist branch, from which a part may have no grasp IK at all; this crosses back high above the
        table. Crossing a wrist branch can fold the gripper into the forearm, so every waypoint gets the bolt-path
        checks (fixture, self and finger clearance, table, safety box, joint ranges) at the gripper's current
        opening and at `opening`, the one it moves to on the way; raises PlanningError otherwise."""
        p, step = self.params, self._joint_step()
        start = self.kin.tcp(target)
        height = max(start.position[2], TABLE_Z_M + p.carry_height_m) + p.approach_transit_lift_m
        lift = cartesian_line(self.kin, target, Pose(np.array([*start.position[:2], height]), start.rotation),
                              p.cart_speed_mps, step)
        path = lift + joint_move(lift[-1] if lift else target, HOME_Q, step)
        for grip in dict.fromkeys((getattr(self, "_plan_gripper", opening), opening)):
            try:
                self._check_bolt_path(scene, [target, *path], grip)
            except PlanningError as exc:
                raise PlanningError(f"no clear move back to the home wrist branch: {exc}") from exc
        return path

    def _checked_approach(self, scene: SceneEstimate, target: np.ndarray, goal: np.ndarray, opening: float,
                          check: bool, tail: list[np.ndarray] | None = None) -> list[np.ndarray]:
        """Joint targets from `target` to `goal` (then `tail`). With `check` (a part bound for a hex pocket, picked
        with the arm possibly beside the fixture) the straight joint move must clear the fixture; when it does
        not, go up, across and down instead (the overhead approach of arena/scene-b08-recovery). Raises
        PlanningError when neither is clear."""
        tail = tail or []
        path = joint_move(target, goal, self._joint_step()) + tail
        if not check:
            return path
        try:
            self._check_bolt_path(scene, [target, *path], opening)
            return path
        except PlanningError:
            path = self._overhead_approach(target, goal) + tail
            self._check_bolt_path(scene, [target, *path], opening)
            return path

    def _overhead_approach(self, target: np.ndarray, goal: np.ndarray) -> list[np.ndarray]:
        """Straight up from where the TCP is, across at that height, straight down to the goal pose."""
        p, step = self.params, self._joint_step()
        start_pose, goal_pose = self.kin.tcp(target), self.kin.tcp(goal)
        height = max(start_pose.position[2], goal_pose.position[2], TABLE_Z_M + p.carry_height_m)
        height += p.approach_transit_lift_m
        raised = Pose(np.array([*start_pose.position[:2], height]), start_pose.rotation)
        over_goal = Pose(np.array([*goal_pose.position[:2], height]), goal_pose.rotation)
        lift = cartesian_line(self.kin, target, raised, p.cart_speed_mps, step)
        transit = self.kin.solve_ik(over_goal, goal, local=True, preserve_wrist_branch=True)
        if not transit.ok:
            raise PlanningError("no reachable overhead approach")
        cross = joint_move(lift[-1], transit.q, step)
        descend = cartesian_line(self.kin, transit.q, goal_pose, p.cart_speed_mps, step)
        return lift + cross + descend + joint_move(descend[-1], goal, step)

    def _washer_descent_clear(self, scene: SceneEstimate, above_q: np.ndarray, down_q: np.ndarray,
                              grasp: GraspCandidate, rotation: np.ndarray) -> bool:
        """True when the open gripper comes down onto the washer without touching the fixture. The open fingers
        span 140 mm: beside the block or the tray only some headings bring both down clear of it. Checked to just
        above the grasp pose, because on the block's top face the fingertips end a hair above it by design."""
        p = self.params
        near = self.kin.solve_ik(Pose(grasp.position + [0.0, 0.0, p.washer_descent_check_lift_m], rotation), down_q,
                                 local=True, preserve_wrist_branch=True)
        if not near.ok:
            return False
        if self._bolt_clearance is None:
            self._bolt_clearance = BoltClearance(p)
        path = [above_q, *joint_move(above_q, near.q, p.max_joint_step_rad)]
        return self._bolt_clearance.clear(path, scene.fixture, self._pregrasp_opening())

    def _over_standing_bolt(self, release: GraspCandidate, approach: np.ndarray, target: np.ndarray) -> None:
        st, p = self.state, self.params
        rotation = tcp_rotation(st.grasp_yaw)
        start = self.kin.tcp(target).position
        if start[2] < approach[2]:
            lift = cartesian_line(self.kin, target, Pose(np.array([*start[:2], approach[2]]), rotation),
                                  p.washer_carry_speed_mps, p.max_joint_step_rad)
            travel = cartesian_line(self.kin, lift[-1], Pose(approach, rotation),
                                    p.washer_carry_speed_mps, p.max_joint_step_rad)
            self._push(lift + travel, st.hold_grip)
            st.phase = Phase.INSERT
        else:
            self._line(target, approach, st.grasp_yaw, st.hold_grip, Phase.INSERT, speed=p.washer_carry_speed_mps)
        st.release, st.release_yaw = release, st.grasp_yaw

    def _plan_bolt_grasp(self, scene: SceneEstimate, part: PartEstimate, target: np.ndarray,
                         grasp: GraspCandidate) -> None:
        st, p = self.state, self.params
        opening = self._pregrasp_opening()
        raises = (0.0, p.bolt_pick_raise_m) if st.bolt_lay else (0.0,)
        shank = part.kit.shank_diameter * MM
        axis = quat_to_matrix(part.orientation)[:, 0]
        guarded = part.track_id == st.fixture_pick_track
        tip = np.asarray(part.position) + axis * bolt_axis_points(part.kit)["tip"]
        st.bolt_tip_span_m = None if st.bolt_lay else abs(float((grasp.position[:2] - tip[:2]) @ axis[:2])
                                                          / max(float(np.linalg.norm(axis[:2])), 1e-9))
        tilts = (0.0, p.bolt_pick_tilt_rad, -p.bolt_pick_tilt_rad)
        if st.empty_bolt_grasps and not guarded:  # a fixture-side re-look already changed the grasp
            shift = st.empty_bolt_grasps % len(tilts)
            tilts, raises = tilts[shift:] + tilts[:shift], raises[::-1]
        rotations = [
            np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            for a in tilts
        ]
        small_shank = part.kit.shank_diameter * MM <= p.bolt_tip_max_shank_m
        finger_clearance = p.bolt_pick_transit_finger_clearance_m if small_shank and st.retries else None
        minimum_tip_z = head_clear_tcp_z(part, part.kit, p) - fingertip_depth(shank, p) if guarded else -np.inf
        # Beside the fixture the open fingers (140 mm) do not fit: a lying bolt is then taken with them just wide
        # of the shank. Each tilt is tried wide, then narrow, before the next: a tilted grasp shifts the bolt in
        # the hand by 5-9 mm, which the camera policy cannot see, so the upright narrow grasp comes first.
        narrow = opening_for_gap(shank + 2 * p.bolt_narrow_pregrasp_margin_m, p)
        if st.bolt_lay or p.bolt_narrow_pregrasp_margin_m <= 0.0 or narrow >= opening:
            attempts = [(opening, rotations)]
        elif p.bolt_upright_grasp_first:
            attempts = [(width, [rotation]) for rotation in rotations for width in (opening, narrow)]
        else:
            attempts = [(opening, rotations), (narrow, rotations)]
        for width, tilted in attempts:
            if self._try_bolt_grasp(scene, target, grasp, width, raises, tilted,
                                    finger_clearance=finger_clearance, grip_gap_m=shank, sweep_closure=guarded,
                                    minimum_tip_z=minimum_tip_z):
                return
        if st.bolt_lay and not guarded:
            tip_grasp = bolt_tip_grasp(part, part.kit, grasp.yaws[0], p)
            if tip_grasp is not None:
                a = -p.bolt_tip_pitch_rad
                pitch = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
                if self._try_bolt_grasp(scene, target, tip_grasp, p.bolt_tip_preopen,
                                        (0.0,), [np.eye(3), pitch], p.bolt_tip_finger_reach_m,
                                        p.bolt_pick_transit_finger_clearance_m):
                    return
        raise PlanningError(f"no reachable grasp for {part.track_id}")

    def _try_bolt_grasp(self, scene: SceneEstimate, target: np.ndarray, grasp: GraspCandidate,
                        opening: float, raises: tuple[float, ...], rotations: list[np.ndarray],
                        reach: float | None = None, finger_clearance: float | None = None,
                        grip_gap_m: float | None = None, *, sweep_closure: bool = False,
                        minimum_tip_z: float = -np.inf) -> bool:
        st, p = self.state, self.params
        reach = p.pad_center_below_tcp_m if reach is None else reach
        closure_clearance = -p.bolt_grip_table_interference_m if sweep_closure else None
        for raise_m in raises:
            for tilt_r in rotations:
                for yaw in grasp.yaws:
                    down = tcp_rotation(yaw)
                    r = down @ tilt_r
                    position = grasp.position + reach * (down[:, 2] - r[:, 2])
                    position[2] += raise_m
                    if grip_gap_m is not None:      # fingertips closed on the shank must not end in the table
                        low = position[2] + fingertip_low_point(r, grip_gap_m, p)
                        floor = max(TABLE_Z_M - p.bolt_grip_table_interference_m, minimum_tip_z)
                        position[2] += max(0.0, floor - low)
                    above = position + [0.0, 0.0, p.approach_height_m]
                    result = self.kin.solve_ik(Pose(above, r), target)
                    if not result.ok:
                        continue
                    try:
                        path = joint_move(target, result.q, self._joint_step())
                        descent = cartesian_line(self.kin, result.q, Pose(position, r), p.cart_speed_mps,
                                                 self._joint_step())
                        self._check_bolt_path(scene, path, opening, finger_clearance)
                        self._check_bolt_path(scene, descent, opening)
                        closing = (np.linspace(opening, CLOSED, GRASP_CLOSURE_SAMPLES + 1)[1:]
                                   if sweep_closure else (opening / 2, CLOSED))
                        for aperture in closing:
                            self._check_bolt_path(scene, [descent[-1]], float(aperture), closure_clearance,
                                                  allow_pad_contact=sweep_closure and aperture != CLOSED)
                        st.grasp = GraspCandidate(position, (yaw,), position[2] - TABLE_Z_M)
                        up = np.array([*position[:2], self._carry_z()])
                        lift = cartesian_line(self.kin, descent[-1], Pose(up, r), p.cart_speed_mps,
                                              self._joint_step())
                        self._check_bolt_path(scene, lift, CLOSED)
                    except PlanningError:
                        continue
                    st.grasp_yaw = yaw
                    st.bolt_descent, st.bolt_lift_path = tuple(descent), tuple(lift)
                    st.bolt_grasp_tcp = self.kin.tcp(descent[-1])
                    st.bolt_pick_opening = opening
                    self._push(path, opening)
                    st.phase = Phase.DESCEND
                    return True
        return False

    def _lay_bolt(self, scene: SceneEstimate, part: PartEstimate, target: np.ndarray) -> None:
        p = self.params
        tcp = self.kin.tcp(target)
        position, axis = self._held_bolt(scene, part, tcp)
        local_axis = tcp.rotation.T @ axis
        local_hint = np.eye(3)[int(abs(local_axis[0]) > 0.9)]
        offset = tcp.rotation.T @ (position - tcp.position)
        st = self.state
        spots = self._lay_spots(scene, part)
        xy = spots[min(st.lay_spot, len(spots) - 1)]
        radius = max(part.kit.shank_diameter, part.kit.across_flats) * MM / 2
        center = np.array([*xy, TABLE_Z_M + radius + p.bolt_lay_drop_m])
        bearing = np.arctan2(center[1], center[0])
        for k in range(2 * p.bolt_heading_samples):
            yaw = bearing + (k % p.bolt_heading_samples) * 2 * np.pi / p.bolt_heading_samples
            axis_xy = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            up = 1.0 if k < p.bolt_heading_samples else -1.0
            rotation = rotation_for_axis(local_axis, axis_xy, local_hint, np.array([0.0, 0.0, up]))
            release = center - rotation @ offset
            hover = release + [0.0, 0.0, p.bolt_lay_hover_m]
            above = self.kin.solve_ik(Pose(hover, rotation), target)
            if not above.ok:
                continue
            try:
                carry = joint_move(target, above.q, p.bolt_joint_step_rad)
                down = cartesian_line(self.kin, above.q, Pose(release, rotation), p.cart_speed_mps,
                                      p.bolt_joint_step_rad)
                back = release - rotation[:, 2] * p.bolt_lay_retreat_m
                retreat = cartesian_line(self.kin, down[-1], Pose(back + [0.0, 0.0, p.bolt_lay_hover_m], rotation),
                                         p.cart_speed_mps, p.bolt_joint_step_rad)
                self._check_bolt_path(scene, carry + down, CLOSED)
                self._check_bolt_path(scene, [down[-1], *retreat], OPEN)
            except PlanningError:
                continue
            self._push(carry + down, CLOSED)
            self._push(hold_for(down[-1], p.settle_before_release_steps), CLOSED)
            st.lay_exit = tuple(retreat)
            st.bolt_laid_xy = (float(xy[0]), float(xy[1]))
            st.phase = Phase.LAY_RELEASE
            return
        if st.lay_spot + 1 < len(spots):
            # One spot per call keeps the planning time of a call where it was; the bolt is held meanwhile.
            st.lay_spot += 1
            self._push(hold_for(target, 1), CLOSED)
            return
        raise PlanningError(f"no reachable lay-down pose for {part.track_id}")

    def _lay_spots(self, scene: SceneEstimate, part: PartEstimate) -> list[np.ndarray]:
        """Where a standing bolt may be laid down, first choice first: beside the fixture on the bolt's own side,
        then round the fixture to either side of that, nearest the robot first. With a long bolt and the fixture turned, the first spot
        can leave no heading that clears the fixture, the table and the safety box at once. Spots on another
        part are left out."""
        p = self.params
        fixture_xy = np.asarray(scene.fixture.position[:2])
        relative = np.asarray(part.position[:2]) - fixture_xy
        outward = relative / max(np.linalg.norm(relative), p.bolt_lay_drop_m)
        first = fixture_xy + outward * p.bolt_lay_clearance_m
        bearing = np.arctan2(outward[1], outward[0])
        others = [np.asarray(o.position[:2]) for o in scene.parts if o.track_id != part.track_id]
        more = []
        for turn in range(1, p.bolt_lay_spot_turns + 1):
            for side in (1.0, -1.0):
                angle = bearing + side * turn * p.bolt_lay_spot_step_rad
                xy = fixture_xy + p.bolt_lay_clearance_m * np.array([np.cos(angle), np.sin(angle)])
                if all(np.linalg.norm(xy - other) >= p.bolt_lay_part_gap_m for other in others):
                    more.append(xy)
        # The other spots nearest the robot first: the bolt has to be picked up again where it comes to rest,
        # and far out that pick runs into the safety box (ho_bolt_m16_far_spawn).
        return [first, *sorted(more, key=lambda xy: float(np.linalg.norm(xy)))]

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
        if st.bolt_upend:
            self._stand_in_tray(scene, placement, target)
            return
        if st.bolt_hole:
            self._over_hole(scene, placement, target)
            return
        offset_tcp, nut_offset = self._in_hand_offset(scene.part(placement.part_track_id), target)
        if nut_offset is not None:
            st.nut_yaw_offset = nut_offset
        if st.standing_tray:
            release = standing_tray_release(scene.fixture, st.grasp.drop_m, p)
        elif placement.seat == "tray":
            release = tray_release(scene.fixture, st.grasp.drop_m, st.axial_grasp, p,
                                   head_clearance_raise_m=st.grasp.head_clearance_raise_m)
            if st.tray_shift_m:
                along = scene.fixture.yaw + np.pi / 2
                shift = st.tray_shift_m * np.array([np.cos(along), np.sin(along), 0.0])
                release = GraspCandidate(release.position + shift, release.yaws, release.drop_m)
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
            result = self.kin.solve_ik(Pose(above, tcp_rotation(yaw)), target, preserve_wrist_branch=True)
            if result.ok:
                st.release = GraspCandidate(position, release.yaws, release.drop_m)
                st.release_yaw, st.release_rot = yaw, tcp_rotation(yaw)
                path = joint_move(target, result.q, p.max_joint_step_rad)
                self._push(path + hold_for(path[-1], p.settle_over_seat_steps), CLOSED)
                st.phase = Phase.INSERT
                return
        raise PlanningError(f"no reachable pose over {placement.seat}")

    def _over_hole(self, scene: SceneEstimate, placement: Placement, target: np.ndarray) -> None:
        """Carry high while turning, then let the bolt settle before measuring its grip transform again."""
        st, p = self.state, self.params
        part = scene.part(placement.part_track_id)
        tcp = self.kin.tcp(target)
        position, head_dir = self._held_bolt(scene, part, tcp)
        tip = position + head_dir * bolt_axis_points(part.kit)["tip"]
        tip_in_tcp = tcp.rotation.T @ (tip - tcp.position)
        mouth = hole_mouth(scene.fixture, SEATS[placement.seat].xy)
        lift = p.bolt_preinsert_above_m + p.bolt_reorient_clearance_m + part.kit.length * MM
        bearing = np.arctan2(mouth[1], mouth[0])
        if st.bolt_reorient_retries:
            bearing = st.release_yaw + np.pi / p.bolt_heading_samples
        for k in range(p.bolt_heading_samples):
            yaw = bearing + k * 2 * np.pi / p.bolt_heading_samples
            r = self._bolt_upright(tcp.rotation.T @ head_dir, yaw)
            above = mouth - r @ tip_in_tcp + [0.0, 0.0, lift]
            compact = (self.guarded_nut_relook and not scene.privileged and not st.placement_index
                       and not any(other.in_seat for other in scene.parts) and p.bolt_compact_carry_m > 0.0)
            for drop in (p.bolt_compact_carry_m, 0.0) if compact else (0.0,):
                waypoint = above - [0.0, 0.0, drop]
                result = self.kin.solve_ik(Pose(waypoint, r), target)
                if not result.ok:
                    continue
                path = joint_move(target, result.q, p.bolt_joint_step_rad)
                if drop and not self._held_bolt_clears_top(scene, part, [target, *path], mouth[2]):
                    continue
                try:
                    self._check_bolt_path(scene, path, CLOSED)
                    self._plan_bolt_insert(scene, result.q, mouth - (waypoint + r @ tip_in_tcp), r)
                except PlanningError:
                    continue
                st.release_yaw, st.release_rot = yaw, r
                st.bolt_tip_in_tcp = tip_in_tcp
                self._push_bolt_carry(scene, part, target, path, mouth[2])
                st.align_repeats = 0
                st.phase = Phase.ALIGN_BOLT
                return
        raise PlanningError(f"no reachable upright pose over {placement.seat}")

    def _push_bolt_carry(self, scene: SceneEstimate, part: PartEstimate, target: np.ndarray,
                         path: list[np.ndarray], top_z: float) -> None:
        p = self.params
        speed = min(p.free_travel_speed_mps, FLANGE_SPEED_PLAN_MPS)
        fast = p.bolt_motion_speed_mps < speed and p.bolt_joint_step_rad < p.max_joint_step_rad
        if fast:
            quicker = limit_flange_speed(self.kin, target, joint_move(target, path[-1], p.max_joint_step_rad), speed)
            points = [target, *quicker]
            midpoints = [(a + b) / 2 for a, b in zip(points, points[1:])]
            if len(quicker) < len(path) and self._held_bolt_clears_top(scene, part, points, top_z):
                try:
                    self._check_bolt_path(scene, points + midpoints, CLOSED)
                except PlanningError:
                    pass
                else:
                    self._queue.extend((q, CLOSED) for q in quicker + hold_for(path[-1], p.bolt_hover_settle_steps))
                    return
        self._push(path + hold_for(path[-1], p.bolt_hover_settle_steps), CLOSED)

    def _held_bolt_clears_top(self, scene: SceneEstimate, part: PartEstimate,
                             path: list[np.ndarray], top_z: float) -> bool:
        points = bolt_axis_points(part.kit)
        radius = part.kit.across_flats * MM / np.sqrt(3)
        tolerance = self.params.bolt_max_grip_shift_m + self.params.bolt_reorient_clearance_m
        floor = top_z + tolerance
        samples = (q for start, end in zip(path, path[1:]) for q in (start, (start + end) / 2))
        for q in (*samples, path[-1]):
            position, axis = self._held_bolt(scene, part, self.kin.tcp(q))
            low = position[2] + min(axis[2] * points["tip"], axis[2] * points["head_top"])
            if low - radius <= floor:
                return False
        return True

    def _plan_upend_grasp(self, scene: SceneEstimate, target: np.ndarray, grasp: GraspCandidate) -> bool:
        """The pitched pick of a lying bolt that is to stand in the tray; False when none is clear (the
        straight-down pick is then tried)."""
        p = self.params
        for pitch in p.upend_pick_pitches_rad:
            raises = (upend_pick_raise(pitch, p) + p.upend_pick_margin_m,)
            if self._try_bolt_grasp(scene, target, grasp, self._pregrasp_opening(), raises,
                                    [upend_pick_rotation(pitch)], p.fingertip_below_tcp_m):
                return True
        return False

    def _stand_in_tray(self, scene: SceneEstimate, placement: Placement, target: np.ndarray) -> None:
        """Turn the held bolt head-down high over the tray, lower its head onto the tray floor; the release
        follows. The gripper ends nearly horizontal over the tray's outer wall (standing_tray.py)."""
        st, p = self.state, self.params
        part = scene.part(placement.part_track_id)
        tcp = self.kin.tcp(target)
        position, head_dir = self._held_bolt(scene, part, tcp)
        face = position + head_dir * bolt_axis_points(part.kit)["head_top"]
        face_in_tcp = tcp.rotation.T @ (face - tcp.position)
        head_in_tcp = tcp.rotation.T @ head_dir
        step = p.bolt_joint_step_rad
        for floor, heading, lean in upend_releases(scene.fixture, part.kit, p):
            r = upend_rotation(head_in_tcp, heading, lean)
            release = floor + [0.0, 0.0, upend_release_height(part.kit, lean, p)] - r @ face_in_tcp
            above = self.kin.solve_ik(Pose(release + [0.0, 0.0, p.upend_hover_m], r), target)
            if not above.ok:
                continue
            try:
                turn = joint_move(target, above.q, step)
                near = Pose(release + [0.0, 0.0, p.upend_slow_descent_m], r)
                down = cartesian_line(self.kin, above.q, near, p.cart_speed_mps, step)
                down += cartesian_line(self.kin, down[-1], Pose(release, r), p.standing_cart_speed_mps, step)
                self._check_bolt_path(scene, turn + down, CLOSED)
                retreat = self._upend_retreat(scene, down[-1], release, r)
            except PlanningError:
                continue
            self._push(turn + hold_for(turn[-1], p.bolt_hover_settle_steps), CLOSED)
            self._push(down + hold_for(down[-1], p.settle_before_release_steps), CLOSED)
            st.release = GraspCandidate(release, (heading,), st.grasp.drop_m)
            st.release_yaw, st.release_rot = heading, r
            st.lay_exit = tuple(retreat)
            st.phase = Phase.RELEASE
            return
        raise PlanningError("no reachable head-down pose over the tray")

    def _upend_retreat(self, scene: SceneEstimate, q: np.ndarray, release: np.ndarray, r: np.ndarray
                       ) -> list[np.ndarray]:
        """Open fingers away from the standing bolt: back off along the approach where the arm has the room
        (the wrist is near the safety box's side there), else straight up, the open fingers passing either
        side of the shank."""
        p, step = self.params, self.params.bolt_joint_step_rad
        error: PlanningError | None = None
        for back_m in (p.upend_retreat_back_m, 0.0):
            try:
                back = release - r[:, 2] * back_m
                retreat = cartesian_line(self.kin, q, Pose(back, r), p.insert_speed_mps, step) if back_m else []
                retreat += cartesian_line(self.kin, retreat[-1] if retreat else q,
                                          Pose(back + [0.0, 0.0, p.upend_retreat_rise_m], r), p.insert_speed_mps, step)
                self._check_bolt_path(scene, [q, *retreat], OPEN)
                return retreat
            except PlanningError as exc:
                error = exc
        raise error

    @staticmethod
    def _bolt_upright(head_axis_tcp: np.ndarray, yaw: float) -> np.ndarray:
        hint = np.eye(3)[2 if abs(head_axis_tcp[2]) < 0.9 else 1]
        return rotation_for_axis(head_axis_tcp, np.array([0.0, 0.0, 1.0]), hint,
                                 np.array([np.cos(yaw), np.sin(yaw), 0.0]))

    def _held_bolt(self, scene: SceneEstimate, part: PartEstimate, tcp: Pose) -> tuple[np.ndarray, np.ndarray]:
        position = np.asarray(part.position)
        axis = quat_to_matrix(part.orientation)[:, 0]
        if scene.privileged:
            return position, axis
        grasp_tcp = self.state.bolt_grasp_tcp
        if grasp_tcp is None:
            raise PlanningError("missing bolt grasp pose")
        rotation = tcp.rotation @ grasp_tcp.rotation.T
        return tcp.position + rotation @ (position - grasp_tcp.position), rotation @ axis

    def _align_bolt(self, scene: SceneEstimate, placement: Placement, target: np.ndarray) -> None:
        st, p = self.state, self.params
        part = scene.part(placement.part_track_id)
        tcp = self.kin.tcp(target)
        position, axis = self._held_bolt(scene, part, tcp)
        tip = position + axis * bolt_axis_points(part.kit)["tip"]
        tip_in_tcp = tcp.rotation.T @ (tip - tcp.position)
        if np.linalg.norm(tip_in_tcp - st.bolt_tip_in_tcp) > p.bolt_max_grip_shift_m:
            raise PlanningError(f"bolt slipped during reorientation over {placement.seat}")
        mouth = hole_mouth(scene.fixture, SEATS[placement.seat].xy)
        if st.align_repeats and axis[2] >= p.bolt_align_axis_tolerance and (
                np.linalg.norm(tip[:2] - mouth[:2]) <= p.bolt_align_tip_tolerance_m):
            st.phase = Phase.INSERT
            return
        if st.align_repeats >= p.bolt_align_repeats:
            raise PlanningError(f"bolt slipped during alignment over {placement.seat}")
        r = self._bolt_upright(tcp.rotation.T @ axis, st.release_yaw)
        hover = mouth - r @ tip_in_tcp + [
            0.0, 0.0, p.bolt_preinsert_above_m + p.bolt_reorient_clearance_m]
        result = self.kin.solve_ik(Pose(hover, r), target, local=True)
        if not result.ok:
            raise PlanningError(f"unable to align over {placement.seat}")
        path = joint_move(target, result.q, p.bolt_joint_step_rad)
        self._check_bolt_path(scene, path, CLOSED)
        self._push(path + hold_for(path[-1], p.bolt_hover_settle_steps), CLOSED)
        st.align_repeats += 1
        st.release_rot = r

    def _insert_bolt(self, scene: SceneEstimate, placement: Placement, target: np.ndarray) -> None:
        """Lower the measured tip as far as the pads, IK and retreat clearance allow."""
        st, p = self.state, self.params
        part = scene.part(placement.part_track_id)
        position, head_dir = self._held_bolt(scene, part, self.kin.tcp(target))
        tip = position + head_dir * bolt_axis_points(part.kit)["tip"]
        mouth = hole_mouth(scene.fixture, SEATS[placement.seat].xy)
        insert, path, retreat = self._plan_bolt_insert(scene, target, mouth - tip, st.release_rot)
        self._push(path + hold_for(path[-1], self._release_settle(placement)), CLOSED)
        st.release = GraspCandidate(insert, (st.release_yaw,), st.grasp.drop_m)
        st.lay_exit = tuple(retreat)
        st.phase = Phase.RELEASE

    def _plan_bolt_insert(self, scene: SceneEstimate, target: np.ndarray, correction: np.ndarray,
                          r: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        p = self.params
        tcp = self.kin.tcp(target)
        lowest_pad = min(0.0, p.fingertip_below_tcp_m * r[2, 2]) - p.pad_half_width_m * abs(r[2, 0])
        mouth_z = TABLE_Z_M + FIXTURE_TOP_Z * MM
        available_depth = tcp.position[2] + correction[2] - mouth_z + lowest_pad - p.pad_fixture_margin_m
        span = self.state.bolt_tip_span_m
        # A short grip span is seated less deep by what it lacks: the gripper then stands at every depth
        # tried exactly as high over the fixture as with a full span.
        short = max(0.0, p.bolt_upright_min_tip_span_m - span) if (
            p.bolt_short_span_shallow_insert and span is not None) else 0.0
        min_depth = max(p.bolt_insert_floor_depth_m, p.bolt_insert_min_depth_m - short)
        depth = min(p.bolt_max_insert_depth_m - short, available_depth)
        if depth < min_depth:
            raise PlanningError("insufficient pad clearance for bolt insertion")
        above_mouth = tcp.position + np.array([correction[0], correction[1], 0.0])
        path = cartesian_line(self.kin, target, Pose(above_mouth, r), p.cart_speed_mps,
                              p.bolt_joint_step_rad)
        path += hold_for(path[-1], p.settle_over_seat_steps)
        while True:
            insert = tcp.position + correction - [0.0, 0.0, depth]
            try:
                descent = cartesian_line(self.kin, path[-1], Pose(insert, r), p.insert_speed_mps,
                                         p.bolt_joint_step_rad)
                back = insert - r[:, 2] * p.bolt_retreat_back_m
                rise = 0.0 if scene.privileged else p.bolt_camera_retreat_rise_m
                escape = back + [0.0, 0.0, rise]
                retreat = cartesian_line(self.kin, descent[-1], Pose(escape, r), p.insert_speed_mps,
                                         p.bolt_joint_step_rad)
                retreat += cartesian_line(self.kin, retreat[-1], Pose(back + [0.0, 0.0, p.retreat_height_m], r),
                                          p.cart_speed_mps, p.bolt_joint_step_rad)
                self._check_bolt_path(scene, path + descent, CLOSED)
                self._check_bolt_path(scene, [descent[-1], *retreat], OPEN)
            except PlanningError:
                if depth <= min_depth:
                    raise
                depth = max(min_depth, depth - p.bolt_insert_depth_step_m)
                continue
            break
        return insert, path + descent, retreat

    def _carry_z(self, washer: bool = False) -> float:
        """TCP height that keeps the held part's lowest point above the fixture's top face."""
        p, drop = self.params, self.state.grasp.drop_m
        clearance = p.washer_carry_clearance_m if washer else p.carry_clearance_m
        extra = p.bolt_reorient_clearance_m if self.state.bolt_hole else 0.0
        return TABLE_Z_M + max(p.carry_height_m, FIXTURE_TOP_Z * MM + drop + clearance) + extra

    def _line(self, target: np.ndarray, position: np.ndarray, yaw: float, grip: float, then: Phase,
              settle: int = 0, speed: float | None = None, clearance_scene: SceneEstimate | None = None) -> None:
        path = cartesian_line(self.kin, target, Pose(position, tcp_rotation(yaw)),
                              self.params.cart_speed_mps if speed is None else speed, self._joint_step())
        if clearance_scene is not None:
            self._check_bolt_path(clearance_scene, [target, *path], grip)
            for opening in np.linspace(grip, CLOSED, GRASP_CLOSURE_SAMPLES + 1)[1:]:
                self._check_bolt_path(clearance_scene, [path[-1]], float(opening))
        self._push(path + hold_for(path[-1], settle), grip)
        self.state.phase = then

    def _joint_step(self) -> float:
        return self.params.bolt_joint_step_rad if self.state.bolt_hole else self.params.max_joint_step_rad

    def _pregrasp_opening(self) -> float:
        return self.state.bolt_pick_opening

    def _release_settle(self, placement: Placement) -> int:
        """Hold steps before opening: the longer precise hold only for bore and hex-pocket seats."""
        p = self.params
        if p.settle_before_precise_release_steps >= 0 and (self._into_hole(placement) or self._into_hex(placement)):
            return p.settle_before_precise_release_steps
        return p.settle_before_release_steps

    def _check_bolt_path(self, scene: SceneEstimate, path: list[np.ndarray], opening: float,
                         finger_clearance: float | None = None, *, allow_pad_contact: bool = False) -> None:
        if self._bolt_clearance is None:
            self._bolt_clearance = BoltClearance(self.params)
        if not self._bolt_clearance.clear(path, scene.fixture, opening, finger_clearance,
                                          allow_pad_contact=allow_pad_contact):
            raise PlanningError("bolt motion lacks fixture, arm or finger clearance")
        for q in path:
            if not joints_in_safety_ranges(q) or self.kin.safety_box_margin(q) < SAFETY_BOX_MARGIN_M:
                raise PlanningError("bolt motion would leave the arm safety margins")
            if self.kin.table_clearance(q)[0] < CLEARANCE_MARGIN_M:
                raise PlanningError("bolt motion would leave the table clearance margin")

    def _retry(self, target: np.ndarray) -> None:
        st = self.state
        if st.bolt_hole and st.phase != Phase.PREGRASP:
            st.notes.append("not retrying bolt pickup from a loaded pose")
            st.phase = Phase.DONE
            return
        st.retries += 1
        if st.retries > self.params.max_grasp_retries:
            st.notes.append("giving up on this placement")
            self._finish_placement()
        self._push(hold_for(target, self.params.release_wait_steps), OPEN)
        st.phase = Phase.PREGRASP

    def _finish_placement(self) -> None:
        st = self.state
        st.placement_index += 1
        st.retries = st.bore_retries = 0
        st.stack_laid_down = False
        st.nut_toppled_xy = None
        st.crossed_to_home_branch = False
        st.drop_xy = None
        st.fixture_pick_track = None
        st.empty_bolt_grasps = 0
        st.phase = Phase.PREGRASP

    def _push(self, path: list[np.ndarray], grip: float) -> None:
        """Queue a path, subdivided so the flange never exceeds the planning speed (safety box)."""
        start = self._queue[-1][0] if self._queue else self._plan_start
        slow = self.state.bolt_hole or self.state.slow_retry
        speed = min(self.params.bolt_motion_speed_mps, FLANGE_SPEED_PLAN_MPS) if slow else FLANGE_SPEED_PLAN_MPS
        safe = limit_flange_speed(self.kin, start, list(path), speed)
        self._queue.extend((np.asarray(q, float), grip) for q in safe)
