"""ScenePolicy: learned scene perception + goal reader -> the scripted controller (architecture candidate A2).

Per episode:
1. Step 0, arm at HOME: the scene reader finds the fixture and the parts the HOME wrist view shows; the goal reader
   reads the goal state from the goal and live views.
2. Survey look: the wrist camera moves straight above the spawn area (the HOME view misses its far side), the
   scene reader runs again, the two views are merged into one `SceneEstimate`, and the arm returns to HOME.
3. The instruction parser and the goal state give the `TaskSpec`; the controller then plans every call against the
   commanded joint target, exactly as in the privileged runner.
4. Whenever the controller is about to pick the same part again (it pushed a standing nut over, or a grasp came up
   empty), the camera looks at where the part was, the estimate of that part is refreshed, and the arm returns to
   where the controller left it.
5. A washer set over a bore is looked at on the block (`block_view.washer_on_block`): the controller's own check
   then re-places it when it lies off the bore, and a washer dropped onto the block is found again.

`load()` builds and warms up; `act()` never raises: any failure degrades to a hold (zero deltas, last gripper
target). Everything loads from `RC_WEIGHTS_DIR` (`scene_reader/`, `goal_reader/`, optional `config.json`).
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from rc_sdk.policy import Policy

from policy.common.config import CONTROL_HZ, HOME_Q, MAX_CHUNK, MAX_STEPS, MAX_TCP_SPEED_MPS, TABLE_Z_M
from policy.common.types import PartEstimate, SceneEstimate, TaskSpec
from policy.config import DEFAULT_PARAMS, load_params
from policy.entry import _joint_pos, _observed_gripper, _view, decode_jpeg
from policy.entry_config import CONFIG_FILE, weights_dir
from policy.learned.scene_geometry import SURVEY_HEIGHT_M, SURVEY_XY_M
from policy.safety import hold

VIEWS = ("wrist", "left", "right")
WARMUP_INSTRUCTION = "Move the bolt to the tray."
WARMUP_IMAGE_HW = (360, 640)
GRIPPER_OPEN = 1.0
LOOK_JOINT_STEP_RAD = 0.04      # joint-space look moves; the flange-speed limit subdivides them further
LOOK_FLANGE_SPEED_MPS = 0.30    # planned flange speed of look moves: a long one planned at the controller's 0.45
                                # peaked at 0.607 m/s in the engine (limit 0.6: protective stop)
LOOK_SETTLE_STEPS = 6           # the servo lags the target by ~2 steps; wait before trusting the frame
LOOK_ARRIVED_RAD = 0.01         # ... and until every joint is this close to the commanded look pose
LOOK_TIMEOUT_STEPS = 40         # give up waiting after this long and read the frame from where the arm is
LOOK_HEADINGS = 8               # camera headings tried for a look (the view straight down is the same for all)
LONG_LOOK_STEPS = 80            # a close look that takes longer than this is traded for the survey pose
LOOK_LIFT_M = 0.20              # straight rise before a look move that is unsafe from where the arm is
LOOK_MARGIN_SLACK_M = 0.002     # numerical slack on the table-clearance and safety-box floors of a look move
LAG_TOLERANCE_RAD = 0.08        # the servo normally trails the target by a few hundredths of a radian
LAG_TIMEOUT_STEPS = 60
LOOK_MAX_JOINT_OFFSET_RAD = 1.3  # a look pose further than this (any joint but the last) from the survey pose is
                                 # another IK branch: reaching it swings the arm through the safety planes
SURVEY_IMAGE_UP_YAW = -math.pi / 2   # camera heading that puts base +x at the top of the survey image
RELOOK_HEIGHT_M = 0.42          # camera height above the table when re-finding one part
RELOOK_AHEAD_PX = 70.0          # put the part this far above the image centre, clear of the gripper
RELOOK_RADIUS_M = 0.15          # how far a pushed or dropped part may have moved
BLOCK_LOOK_HEIGHT_M = 0.50      # camera height above the table when looking at the block's top face
MAX_RELOOKS = 8                 # per episode, block looks included
MAX_HINT_LOOKS = 2              # looks (each: close, then wide) for one pose the controller is waiting for
FIXTURE_KEEPOUT_M = 0.045       # close to the fixture, allow only explicitly guarded recovery grasps
WIDE_RADIUS_M = 0.45            # ... as seen from the survey pose when the close look does not show it
PART_LOOK, WIDE_LOOK, BLOCK_LOOK, VERIFY_LOOK = "part", "wide", "block", "verify"
DROP_LOOK, DROP_BLOCK_LOOK = "drop", "drop_block"   # for a part the gripper lost while carrying it
SLOW_CALL_S = 0.5

Action = dict[str, Any]


def _log(message: str) -> None:
    print(f"[scene_policy] {message}", flush=True)


@dataclass
class Episode:
    """Everything one episode remembers besides the commanded target (`EpisodeState`)."""

    episode_id: str
    controller: Any = None
    stage: str = "start"                      # start -> survey -> run
    fixture: Any = None
    detections: list = field(default_factory=list)
    goal_state: Any = None
    instruction: str = ""
    scene: SceneEstimate | None = None
    spec: TaskSpec | None = None
    look_actions: collections.deque = field(default_factory=collections.deque)
    look_ready_step: int = 0
    look_motion_end: int = 0
    look_deadline_step: int = 0
    settle_sample: tuple[int, PartEstimate, int] | None = None
    settled_scene: SceneEstimate | None = None
    laid_settle_start: int | None = None
    fresh_relook: bool = False
    return_path: Any = None                   # joint targets leading back to where the current look started
    returning: bool = False                   # the queued look actions lead back from a look: no frame is read
    lag_since: int = -1
    topple_wait_since: int | None = None
    pick_key: tuple[int, int, int] | None = None
    notes_seen: int = 0                       # controller notes already accounted for
    verify_key: tuple[int, int] | None = None
    look_purpose: str = ""                    # what the look in progress is for (PART_LOOK, BLOCK_LOOK, VERIFY_LOOK)
    relook_track: str = ""
    relook_xy: Any = None                     # where the part being looked for is expected
    hint_tries: dict = field(default_factory=dict)   # looks already spent on each pose the controller asked for
    relooks: int = 0
    notes_logged: int = 0                     # controller notes already printed (they explain skips and stops)


def log_new_notes(ep: Episode) -> None:
    """Print the controller notes added since the last call; a fresh notes list starts over."""
    notes = list(getattr(getattr(ep.controller, "state", None), "notes", None) or [])
    if len(notes) < ep.notes_logged:
        ep.notes_logged = 0
    if len(notes) > ep.notes_logged:
        _log(f"{ep.episode_id}: controller: {'; '.join(str(n) for n in notes[ep.notes_logged:])}")
        ep.notes_logged = len(notes)


class ScenePolicy(Policy):
    def __init__(self) -> None:
        self.kin: Any = None
        self.state: Any = None                 # policy.episode.EpisodeState
        self.controller_cls: Any = None
        self.controller_params = DEFAULT_PARAMS
        self.scene_reader: Any = None
        self.goal_reader: Any = None
        self.survey_q: Any = None
        self.clearance: Any = None             # gripper against forearm and fixture, for look moves
        self.episode: Episode | None = None
        self.call_s: collections.deque[float] = collections.deque(maxlen=5000)

    # ------------------------------------------------------------------ load

    def load(self) -> None:
        t0 = time.perf_counter()
        directory = weights_dir()
        from policy.controller import Controller
        from policy.episode import EpisodeState
        from policy.kinematics import Kinematics
        from policy.learned.goal_reader import GoalReader
        from policy.learned.scene_reader import SceneReader

        self.kin = Kinematics()
        self.state = EpisodeState(self.kin)
        self.controller_cls = Controller
        try:
            self.controller_params = load_params(directory / CONFIG_FILE)
        except Exception as exc:  # noqa: BLE001 - a bad config must not stop the policy
            self.controller_params = DEFAULT_PARAMS
            _log(f"controller config unreadable ({exc!r}); using defaults")
        try:
            from policy.controller.bolt_clearance import BoltClearance

            self.clearance = BoltClearance(self.controller_params)
        except Exception as exc:  # noqa: BLE001
            _log(f"no clearance model ({exc!r}); look moves are checked against the table and safety box only")
        self.scene_reader = SceneReader.load(directory)
        self.goal_reader = GoalReader.load(directory)
        try:
            self.survey_q = self._look_joints(SURVEY_XY_M, SURVEY_HEIGHT_M, (SURVEY_IMAGE_UP_YAW,))
        except Exception as exc:  # noqa: BLE001
            _log(f"no survey pose ({exc!r}); the HOME view alone will be used")
        self._warmup()
        _log(f"loaded in {time.perf_counter() - t0:.2f} s (scene reader {'ok' if self.scene_reader else 'MISSING'}, "
             f"goal reader {'ok' if self.goal_reader else 'MISSING'})")

    def _warmup(self) -> None:
        """Run the step-0 and the steady-state path once on blank frames so the first real request is fast."""
        import base64

        import cv2
        import numpy as np

        ok, jpeg = cv2.imencode(".jpg", np.zeros((*WARMUP_IMAGE_HW, 3), np.uint8))
        payload = base64.b64encode(jpeg.tobytes()).decode() if ok else ""
        views = {view: payload for view in VIEWS}
        obs = {"episode_id": "__warmup__", "step": 0, "instruction": WARMUP_INSTRUCTION, "images": views,
               "goal": views, "proprio": {"joint_pos": list(HOME_Q), "gripper": GRIPPER_OPEN}}
        self.act(obs)
        self.act(dict(obs, step=1))
        self.episode = None
        if self.state is not None:
            self.state = type(self.state)(self.kin)
        self.call_s.clear()

    # ------------------------------------------------------------------- act

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            self._start_or_continue(obs)
            action = self._act(obs)
        except Exception as exc:  # noqa: BLE001 - act() must never raise
            _log(f"act failed, holding: {exc!r}")
            action = hold(self.state.gripper if self.state is not None else GRIPPER_OPEN)
        elapsed = time.perf_counter() - t0
        self.call_s.append(elapsed)
        if elapsed > SLOW_CALL_S:
            _log(f"slow call: {elapsed * 1000:.0f} ms")
        return action

    def _start_or_continue(self, obs: Mapping[str, Any]) -> None:
        episode_id = str(obs.get("episode_id")) if isinstance(obs, Mapping) else "None"
        if self.episode is not None and self.episode.episode_id == episode_id:
            return
        controller = None
        if self.controller_cls is not None:
            try:
                controller = self.controller_cls(self.kin, self.controller_params, visual_recovery=True,
                                                 guarded_nut_relook=True, measured_settling=True)
            except Exception as exc:  # noqa: BLE001
                _log(f"controller init failed ({exc!r}); holding")
        self.episode = Episode(episode_id, controller)

    def _act(self, obs: Mapping[str, Any]) -> Action:
        ep, state = self.episode, self.state
        if ep is None or state is None:
            return hold(GRIPPER_OPEN)
        step = obs.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step <= MAX_STEPS:
            return hold(state.gripper)
        cached = state.begin_step(ep.episode_id, step)
        if cached is not None:
            return cached
        try:
            actions = self._next_actions(ep, obs, step)
        except Exception as exc:  # noqa: BLE001 - cache the fail-safe reply as well
            _log(f"step {step} failed, holding: {exc!r}")
            actions = []
        if not actions:
            raw: Any = hold(state.gripper)
        elif len(actions) == 1:
            raw = actions[0]
        else:
            raw = {"type": "action_chunk", "actions": actions}
        return state.commit(ep.episode_id, step, raw)   # sanitized: a malformed plan becomes a hold

    def _next_actions(self, ep: Episode, obs: Mapping[str, Any], step: int) -> list[Action]:
        if ep.stage == "start":
            self._first_look(ep, obs)
            ep.stage = "survey" if self._queue_look(ep, self.survey_q) else "bind"
        if ep.look_actions:
            return self._pop_look(ep, step)
        if step < ep.look_ready_step:
            if not self._measured_relook(ep):
                return self._wait(ep.look_ready_step - step)
            if not self._relook_settled(ep, obs, step):
                return self._wait(1)
        if step < ep.look_deadline_step and not self._arrived(obs, LOOK_ARRIVED_RAD):
            return self._wait(1)
        ep.look_ready_step = 0
        ep.look_deadline_step = 0
        if ep.stage == "survey":
            self._read_view(ep, obs)
            ep.stage = "bind"
            if not self.controller_params.return_after_survey and self._on_home_branch():
                ep.return_path = None
            elif self._queue_return(ep):
                return self._pop_look(ep, step)
        if ep.stage == "bind":
            self._bind(ep, step)
            ep.stage = "run"
        laid_wait = self._laid_bolt_wait(ep, obs, step)
        if laid_wait:
            return self._wait(laid_wait)
        nut_pending = ep.spec is not None and getattr(ep.controller, "nut_refresh_xy", None) is not None
        if ep.look_purpose:
            opening = _observed_gripper(obs) if self._arrived(obs, LOOK_ARRIVED_RAD) else None
            if self._after_look(ep, obs) or self._queue_return(
                    ep, opening=opening if ep.fresh_relook else None):
                return self._pop_look(ep, step)
            if nut_pending and ep.controller.nut_refresh_xy is not None:
                return self._topple_relook(ep, obs, step)
        elif nut_pending:
            return self._topple_relook(ep, obs, step)
        elif ep.controller is not None and ep.spec is not None and \
                getattr(ep.controller, "drop_recovery_xy", None) is not None:
            if self._queue_drop_look(ep) or self._queue_block_look(ep, DROP_BLOCK_LOOK):
                return self._pop_look(ep, step)
            self._resolve_drop(ep, found=False)
        elif (self._needs_verify(ep) and self._queue_block_look(ep, VERIFY_LOOK)) or \
                (self._needs_relook(ep) and self._queue_relook(ep)):
            return self._pop_look(ep, step)
        if self._lagging(ep, obs, step):
            return self._wait(1)
        return self._plan(ep, _observed_gripper(obs))

    def _topple_relook(self, ep: Episode, obs: Mapping[str, Any], step: int) -> list[Action]:
        opening = _observed_gripper(obs)
        params = self.controller_params
        if (opening is None or opening < GRIPPER_OPEN - params.topple_relook_open_tolerance
                or not self._arrived(obs, LAG_TOLERANCE_RAD)):
            if ep.topple_wait_since is None:
                ep.topple_wait_since = step
            if step - ep.topple_wait_since >= params.topple_relook_wait_steps:
                ep.controller.abandon_nut_refresh(ordered=True)
                ep.topple_wait_since = None
            return self._wait(1)
        ep.topple_wait_since = None
        if self._needs_relook(ep):
            wide = ep.hint_tries[tuple(ep.controller.nut_refresh_xy)] > 1
            if self._queue_relook(ep, wide=wide, opening_from=opening):
                return self._pop_look(ep, step)
        ep.controller.abandon_nut_refresh(ordered=ep.spec.ordered)
        return self._wait(1)

    # ------------------------------------------------------------ perception

    def _camera(self, obs: Mapping[str, Any]) -> Any:
        from policy.perception.camera import camera_from_mujoco

        q = _joint_pos(obs)
        if q is None:
            return None
        pose = self.kin.wrist_camera(q)
        return camera_from_mujoco(pose.position, pose.rotation)

    @staticmethod
    def _rgb(obs: Mapping[str, Any], group: str, view: str) -> Any:
        image = decode_jpeg(_view(obs, group, view))
        return None if image is None else image[:, :, ::-1]

    def _read_view(self, ep: Episode, obs: Mapping[str, Any]) -> Any:
        """Run the scene reader on the current wrist frame and fold the result into the episode."""
        from policy.learned.scene_reader import better_fixture, merge_detections

        if self.scene_reader is None:
            return None
        camera, image = self._camera(obs), self._rgb(obs, "images", "wrist")
        if camera is None or image is None:
            return None
        reading = self.scene_reader.read(image, camera)
        if reading is None:
            return None
        ep.fixture = better_fixture(ep.fixture, reading.fixture)
        ep.detections = merge_detections(ep.detections, reading.parts)
        return reading

    def _first_look(self, ep: Episode, obs: Mapping[str, Any]) -> None:
        instruction = obs.get("instruction")
        ep.instruction = instruction if isinstance(instruction, str) else ""
        self._read_view(ep, obs)
        if self.goal_reader is not None:
            goal = {view: self._rgb(obs, "goal", view) for view in VIEWS}
            live = {view: self._rgb(obs, "images", view) for view in VIEWS}
            if all(image is not None for image in (*goal.values(), *live.values())):
                ep.goal_state = self.goal_reader.read(goal, live)

    def _bind(self, ep: Episode, step: int) -> None:
        from policy.learned.goal_reader import combine
        from policy.learned.scene_reader import scene_estimate
        from policy.taskspec import parse

        if ep.fixture is None:
            _log(f"{ep.episode_id}: no fixture estimate; holding")
            return
        ep.scene = scene_estimate(ep.fixture, ep.detections)
        parsed = parse(ep.instruction, ep.scene)
        ep.spec = combine(parsed, ep.goal_state, ep.scene)
        goal = "none" if ep.goal_state is None else f"{ep.goal_state.confidence:.2f}"
        _log(f"{ep.episode_id} step {step}: fixture ({ep.fixture.position[0]:.3f}, {ep.fixture.position[1]:.3f}) "
             f"yaw {ep.fixture.yaw:.3f} conf {ep.fixture.confidence:.2f}; parts "
             f"[{', '.join(f'{p.track_id}={p.part_id}/{p.start_state.value}' for p in ep.scene.parts)}]; goal reader "
             f"{goal}; placements [{', '.join(f'{p.part_track_id}->{p.seat or p.on}' for p in ep.spec.placements)}]")

    # ----------------------------------------------------------------- looks

    def _look_joints(self, xy: Any, height_m: float, yaws: Any = None, ahead_px: float = 0.0, near: Any = None) -> Any:
        """Joint target that puts the wrist camera `height_m` above the table looking straight down, with the
        table point `xy` `ahead_px` above the image centre. The camera heading is free: of the headings tried,
        the pose nearest `near` (the current target) wins, so the wrist turns as little as possible. Only poses
        on the survey pose's IK branch count (near HOME for the survey itself); None when there is none."""
        import numpy as np

        from policy.common.config import JOINT_LIMIT_RAD
        from policy.kinematics import Pose, down_rotation
        from policy.perception.camera import Camera
        from policy.perception.config import WRIST_FOVY_DEG

        reference = np.asarray(self.survey_q if self.survey_q is not None else HOME_Q, float)
        near = reference if near is None else np.asarray(near, float)
        focal = Camera.from_fovy(WRIST_FOVY_DEG, np.eye(3), np.zeros(3)).focal_px
        shift = ahead_px * height_m / focal
        best, best_cost = None, math.inf
        for yaw in (yaws if yaws is not None else [i * math.pi / LOOK_HEADINGS * 2 for i in range(LOOK_HEADINGS)]):
            down = down_rotation(yaw)
            rotation = np.column_stack([down[:, 0], -down[:, 1], -down[:, 2]])   # camera -z looks down
            up = rotation[:, 1]                                                   # image-up direction on the table
            position = np.array([xy[0] - shift * up[0], xy[1] - shift * up[1], TABLE_Z_M + height_m])
            result = self.kin.solve_ik(Pose(position, rotation), reference, frame="wrist_camera",
                                       preserve_wrist_branch=True)
            if not result.ok or float(np.max(np.abs(result.q[:5] - reference[:5]))) > LOOK_MAX_JOINT_OFFSET_RAD:
                continue
            q = result.q.copy()
            turn = q[5] + 2 * math.pi * round((near[5] - q[5]) / (2 * math.pi))   # same camera heading, less turning
            if abs(turn) <= JOINT_LIMIT_RAD:
                q[5] = turn
            cost = float(np.max(np.abs(q - near)))
            if cost < best_cost:
                best, best_cost = q, cost
        return best

    def _leg_actions(self, start: Any, goal_q: Any, opening_from: float | None = None) -> list[Action] | None:
        """Joint-space move from `start` to `goal_q` (gripper target unchanged), or None when it would come
        closer to the table or the safety box than the margins allow. A leg that starts or ends inside a margin
        (the controller's own poses sometimes do) may keep that distance but not reduce it."""
        import numpy as np

        from policy.controller.motion import joint_move, limit_flange_speed
        from policy.kinematics import CLEARANCE_MARGIN_M
        from policy.safety import SAFETY_BOX_MARGIN_M, joint_delta

        goal = np.asarray(goal_q, float)
        ends = (start, goal)
        clearance_floor = min(CLEARANCE_MARGIN_M, *(self.kin.table_clearance(q)[0] for q in ends)) - LOOK_MARGIN_SLACK_M
        box_floor = min(SAFETY_BOX_MARGIN_M, *(self.kin.safety_box_margin(q) for q in ends)) - LOOK_MARGIN_SLACK_M
        if clearance_floor < 0.0 or box_floor < 0.0:
            return None
        path = limit_flange_speed(self.kin, start, joint_move(start, goal, LOOK_JOINT_STEP_RAD), LOOK_FLANGE_SPEED_MPS)
        actions, previous = [], start
        for q in path:
            clearance, _ = self.kin.table_clearance(q)
            if not math.isfinite(clearance) or clearance < clearance_floor or \
                    self.kin.safety_box_margin(q) < box_floor:
                return None
            if max(self.kin.step_speeds(q, q - previous, 1 / CONTROL_HZ)) > MAX_TCP_SPEED_MPS:
                return None
            actions.append(joint_delta((q - previous).tolist(), self.state.gripper))
            previous = q
        if not self._clear_of_arm_and_fixture(path if opening_from is None else [start, *path], opening_from):
            return None
        return actions

    def _clear_of_arm_and_fixture(self, path: list, opening_from: float | None = None) -> bool:
        """The gripper stays off the forearm and the fixture along `path` (the controller's own contact model).
        A look move that folded the gripper into the forearm peaked at 144 N and 0.63 m/s flange speed."""
        ep = self.episode
        fixture = None if ep is None else (ep.scene.fixture if ep.scene is not None else ep.fixture)
        if self.clearance is None or fixture is None:
            return opening_from is None
        try:
            if opening_from is None:
                return bool(self.clearance.clear(path, fixture, self.state.gripper))
            end = self.state.gripper
            openings = dict.fromkeys((opening_from, (opening_from + end) / 2, end))
            return all(self.clearance.clear(path, fixture, opening, self.controller_params.topple_transit_finger_clearance_m)
                       for opening in openings)
        except Exception as exc:  # noqa: BLE001 - a broken check must not stop the policy: refuse the move
            _log(f"clearance check failed ({exc!r}); refusing the look move")
            return False

    def _path_actions(self, waypoints: list, opening_from: float | None = None) -> list[Action] | None:
        """Actions for the legs through `waypoints` from the current target; None unless every leg is safe."""
        import numpy as np

        actions, previous = [], np.asarray(self.state.target, float)
        for waypoint in waypoints:
            leg = self._leg_actions(previous, waypoint, opening_from)
            if leg is None:
                return None
            actions.extend(leg)
            previous = np.asarray(waypoint, float)
        return actions

    def _lift(self, start: Any) -> list:
        """Joint targets that raise the TCP straight up from `start` (same orientation), or [] when unreachable.
        Low, tilted poses (the bolt lay-down exit) leave the safety box when interpolated in joint space."""
        from policy.controller.motion import PlanningError, cartesian_line
        from policy.kinematics import Pose

        tcp = self.kin.tcp(start)
        try:
            return cartesian_line(self.kin, start, Pose(tcp.position + [0.0, 0.0, LOOK_LIFT_M], tcp.rotation),
                                  self.controller_params.cart_speed_mps, LOOK_JOINT_STEP_RAD)
        except PlanningError:
            return []

    def _plan_look(self, goal_q: Any, opening_from: float | None = None) -> tuple[list[Action], list] | None:
        """(actions, way back) of the shortest safe route of the camera to `goal_q`: straight there in joint
        space, through HOME, or after a straight lift (then straight or through HOME). None when none is safe."""
        import numpy as np

        if goal_q is None:
            return None
        start = np.asarray(self.state.target, float)
        home = np.asarray(HOME_Q, float)
        best, lift = None, None
        for use_lift, use_home in ((False, False), (False, True), (True, False), (True, True)):
            if best is not None and use_lift:
                break                                   # a route without the lift exists: take the shorter of those
            if use_lift and lift is None:
                lift = self._lift(start)
            if use_lift and not lift:
                continue
            via = [*(lift if use_lift else []), *([home] if use_home else [])]
            actions = self._path_actions([*via, goal_q], opening_from)
            if actions is not None and (best is None or len(actions) < len(best[0])):
                best = (actions, [*reversed(via), start])
        return best

    def _queue_look(self, ep: Episode, goal_q: Any, plan: Any = None) -> bool:
        """Queue the move of the camera to `goal_q` (or an already planned one) and remember the way back."""
        plan = plan if plan is not None else self._plan_look(goal_q)
        if plan is None:
            return False
        ep.look_actions.extend(plan[0])
        ep.return_path = plan[1]
        ep.returning = False
        ep.settle_sample = None
        ep.settled_scene = None
        ep.fresh_relook = False
        return True

    def _on_home_branch(self) -> bool:
        """The commanded target is on HOME's wrist branch, so planning from it reaches what planning from HOME does."""
        from policy.kinematics import wrist_branch

        return wrist_branch(self.state.target) == wrist_branch(HOME_Q)

    def _queue_return(self, ep: Episode, *, opening: float | None = None) -> bool:
        """After a look, go back to where the look started, so the controller plans from the pose it left (its
        IK picks the branch nearest the current target; from a look pose that can be a far, slow one)."""
        back, ep.return_path = ep.return_path, None
        actions = self._path_actions(back) if back else None
        p = self.controller_params
        if (back and opening is not None and opening >= GRIPPER_OPEN - p.topple_relook_open_tolerance
                and self.state.gripper == GRIPPER_OPEN and self.clearance is not None
                and p.relook_short_return and self._recovery_pick(ep)):
            import numpy as np

            if len(back) > 1:
                direct = self._path_actions([back[-1]], opening)
                if direct and (actions is None or len(direct) < len(actions)):
                    actions = direct
            if actions and ep.controller.prepare_relook_approach(
                    ep.scene, ep.spec, np.asarray(self.state.target), np.asarray(back[-1]), opening, len(actions)):
                return False  # the next controller chunk is the checked approach; no return to queue
        if actions is None:
            return False
        ep.look_actions.extend(actions)
        ep.returning = True
        return True

    def _pop_look(self, ep: Episode, step: int) -> list[Action]:
        actions = [ep.look_actions.popleft() for _ in range(min(MAX_CHUNK, len(ep.look_actions)))]
        if not ep.look_actions:
            ep.look_motion_end = step + len(actions)
            if ep.returning and not self.controller_params.settle_after_look_return:
                ep.look_ready_step, ep.look_deadline_step = ep.look_motion_end, 0
            else:
                ep.look_ready_step = ep.look_motion_end + LOOK_SETTLE_STEPS
                ep.look_deadline_step = ep.look_ready_step + LOOK_TIMEOUT_STEPS
            ep.returning = False
        return actions

    def _arrived(self, obs: Mapping[str, Any], tolerance_rad: float) -> bool:
        """The arm is within `tolerance_rad` of the commanded target on every joint."""
        q = _joint_pos(obs)
        return q is not None and max(abs(a - float(b)) for a, b in zip(q, self.state.target)) < tolerance_rad

    def _measured_relook(self, ep: Episode) -> bool:
        return (self.controller_params.relook_settle_samples >= 2 and self._recovery_pick(ep)
                and ep.look_purpose in (PART_LOOK, WIDE_LOOK, DROP_LOOK))

    def _recovery_pick(self, ep: Episode) -> bool:
        from policy.common.kit import SEATS, SeatKind

        if ep.controller is None or ep.scene is None or ep.spec is None:
            return False
        placement, _ = self._current(ep)
        seat = SEATS.get(placement.seat) if placement is not None else None
        return (seat is not None and seat.kind in (SeatKind.HOLE, SeatKind.HEX_POCKET) and not placement.on)

    def _relook_settled(self, ep: Episode, obs: Mapping[str, Any], step: int) -> bool:
        radius = RELOOK_RADIUS_M if ep.look_purpose == PART_LOOK else WIDE_RADIUS_M
        update = self._settled_part_scene(ep, obs, step, ep.relook_track, radius, ep.relook_xy)
        ep.settled_scene = update
        return update is not None

    def _laid_bolt_wait(self, ep: Episode, obs: Mapping[str, Any], step: int) -> int:
        cap = getattr(ep.controller, "laid_settle_steps", 0)
        if not cap:
            return 0
        if ep.laid_settle_start is None:
            ep.laid_settle_start = step
        remaining = cap - (step - ep.laid_settle_start)
        _, part = self._current(ep)
        if remaining > 0 and part is not None:
            hint = ep.controller.bolt_regrasp_xy
            if self._settled_part_scene(ep, obs, step, part.track_id, RELOOK_RADIUS_M, hint) is None:
                return 1
        ep.laid_settle_start = None
        ep.settle_sample = None
        ep.controller.finish_laid_settle()
        return 0

    def _settled_part_scene(self, ep: Episode, obs: Mapping[str, Any], step: int, track: str,
                            radius: float, near_xy: Any) -> SceneEstimate | None:
        p = self.controller_params
        proprio = obs.get("proprio")
        velocity = proprio.get("joint_vel") if isinstance(proprio, Mapping) else None
        opening = _observed_gripper(obs)
        if (step < ep.look_motion_end or not self._arrived(obs, LOOK_ARRIVED_RAD)
                or opening is None or opening < GRIPPER_OPEN - p.topple_relook_open_tolerance
                or not isinstance(velocity, (list, tuple)) or len(velocity) != len(HOME_Q)
                or not all(isinstance(v, (float, int)) and not isinstance(v, bool)
                           and abs(v) <= p.relook_settle_joint_speed_rad_s for v in velocity)):
            ep.settle_sample = None
            return None
        image, camera = self._rgb(obs, "images", "wrist"), self._camera(obs)
        update = (None if image is None or camera is None
                  else self._observed_part_scene(ep, track, image, camera, radius, near_xy))
        part = None if update is None else update.part(track)
        if part is None or part.confidence < p.relook_settle_min_confidence:
            ep.settle_sample = None
            return None
        previous = ep.settle_sample
        count = 1
        if previous is not None and previous[0] + 1 == step:
            old = previous[1]
            cosine = min(1.0, abs(sum(a * b for a, b in zip(old.orientation, part.orientation))))
            if (part.start_state == old.start_state and math.dist(old.position, part.position) <= p.relook_settle_position_m
                    and 2 * math.acos(cosine) <= p.relook_settle_angle_rad):
                count = previous[2] + 1
        ep.settle_sample = (step, part, count)
        return update if count >= p.relook_settle_samples else None

    def _lagging(self, ep: Episode, obs: Mapping[str, Any], step: int) -> bool:
        """True while the arm is far behind the commanded target at the moment the controller would plan its next
        phase (a long joint move can saturate the servo): planning then would grasp or push where the arm is not.
        Bounded: after LAG_TIMEOUT_STEPS of waiting the controller goes on regardless."""
        controller = ep.controller
        if controller is None or controller._queue or self._arrived(obs, LAG_TOLERANCE_RAD):  # noqa: SLF001
            ep.lag_since = -1
            return False
        if ep.lag_since < 0:
            ep.lag_since = step
        return step - ep.lag_since < LAG_TIMEOUT_STEPS

    def _wait(self, steps: int) -> list[Action]:
        return [hold(self.state.gripper) for _ in range(max(1, min(MAX_CHUNK, steps)))]

    # --------------------------------------------------------------- relooks

    @staticmethod
    def _pick_key(controller: Any) -> tuple[int, int, int]:
        st = controller.state
        return (st.placement_index, st.topples, st.retries)

    def _needs_relook(self, ep: Episode) -> bool:
        """True when the controller is about to plan a pick of the same part again: it pushed a standing nut
        over or a grasp came up empty, so the part is no longer where the scene says."""
        from policy.controller.state_machine import Phase

        controller = ep.controller
        if controller is None or ep.scene is None or ep.spec is None or controller._queue:  # noqa: SLF001
            return False
        key = self._pick_key(controller)
        previous, ep.pick_key = ep.pick_key, key
        notes = len(controller.state.notes)
        planning_failure, ep.notes_seen = notes > ep.notes_seen, notes
        if ep.relooks >= MAX_RELOOKS or key[0] >= len(ep.spec.placements):
            return False
        hint = self._refresh_hint(controller)
        if hint is not None:                                # the controller itself waits for a fresh pose
            tries = ep.hint_tries.get(tuple(hint), 0)
            ep.hint_tries[tuple(hint)] = tries + 1
            return tries < MAX_HINT_LOOKS
        if previous is None or controller.state.phase != Phase.PREGRASP or key == previous:
            return False
        # A retry the controller noted is a plan that failed (no reachable grasp, no clearance): the part has not
        # moved, and a look from that spot, often right beside the fixture, only adds risk.
        return key[0] == previous[0] and not planning_failure

    @staticmethod
    def _refresh_hint(controller: Any) -> Any:
        """Where the controller expects the part it just laid down (a standing bolt) or pushed over (a nut)."""
        hint = getattr(controller, "bolt_regrasp_xy", None)
        return hint if hint is not None else getattr(controller, "nut_refresh_xy", None)

    @staticmethod
    def _confirm_refresh(controller: Any) -> None:
        for name in ("confirm_bolt_regrasp", "confirm_nut_refresh"):
            confirm = getattr(controller, name, None)
            if confirm is not None:
                confirm()

    def _current(self, ep: Episode) -> tuple[Any, Any]:
        """(placement, part) the controller is working on, or (None, None)."""
        index = ep.controller.state.placement_index
        if ep.spec is None or ep.scene is None or index >= len(ep.spec.placements):
            return None, None
        placement = ep.spec.placements[index]
        return placement, ep.scene.part(placement.part_track_id)

    @staticmethod
    def _washer_over_bore(placement: Any, part: Any) -> bool:
        from policy.common.kit import PartKind
        from policy.controller.washer_place import supports_bore

        return (placement is not None and part is not None and part.kit is not None
                and part.kit.kind == PartKind.WASHER and supports_bore(placement))

    def _queue_relook(self, ep: Episode, wide: bool = False, opening_from: float | None = None) -> bool:
        """Look at where the current part should be now: from close above it, or from the survey pose when
        `wide`, when no close look is safe, or when the close look is a long way round (the survey sees it too)."""
        _, part = self._current(ep)
        if part is None:
            return False
        hint = self._refresh_hint(ep.controller)
        xy = tuple(hint) if hint is not None else part.position[:2]
        back = ep.return_path
        plan = None if wide else self._plan_look(
            self._look_joints(xy, RELOOK_HEIGHT_M, ahead_px=RELOOK_AHEAD_PX, near=self.state.target), opening_from)
        if plan is None or len(plan[0]) > LONG_LOOK_STEPS:
            survey = self._plan_look(self.survey_q, opening_from)
            if survey is not None and (plan is None or len(survey[0]) < len(plan[0])):
                plan, wide = survey, True
        if plan is None:
            _log(f"{ep.episode_id}: no safe look at {part.track_id}")
            return False
        self._queue_look(ep, None, plan)
        ep.return_path = self._chained_return(back, ep.return_path)
        ep.look_purpose, ep.relook_track, ep.relook_xy = (WIDE_LOOK if wide else PART_LOOK), part.track_id, xy
        ep.relooks += 1
        return True

    def _queue_drop_look(self, ep: Episode) -> bool:
        """Look at where the gripper lost the part it was carrying: close above that spot, or from the survey
        pose when no close look is safe or short."""
        _, part = self._current(ep)
        xy = ep.controller.drop_recovery_xy
        if part is None or xy is None or ep.relooks >= MAX_RELOOKS:
            return False
        back = ep.return_path
        plan = self._plan_look(self._look_joints(xy, RELOOK_HEIGHT_M, ahead_px=RELOOK_AHEAD_PX,
                                                 near=self.state.target))
        if plan is None or len(plan[0]) > LONG_LOOK_STEPS:
            survey = self._plan_look(self.survey_q)
            if survey is not None and (plan is None or len(survey[0]) < len(plan[0])):
                plan = survey
        if plan is None:
            return False
        self._queue_look(ep, None, plan)
        ep.return_path = self._chained_return(back, ep.return_path)
        ep.look_purpose, ep.relook_track, ep.relook_xy = DROP_LOOK, part.track_id, tuple(xy)
        ep.relooks += 1
        return True

    def _resolve_drop(self, ep: Episode, found: bool) -> None:
        """Hand the controller the outcome of the look for a dropped part and settle the relook bookkeeping, so
        the retry it counted for the drop does not trigger a second look."""
        ep.controller.resolve_drop_recovery(found, bool(ep.spec.ordered))
        ep.pick_key = self._pick_key(ep.controller)
        ep.notes_seen = len(ep.controller.state.notes)

    @staticmethod
    def _chained_return(earlier: Any, latest: Any) -> Any:
        """The way back after a look that followed another look without returning in between: back to the pose
        this look started from, then along the earlier look's way back."""
        return latest if not earlier else [*latest, *earlier]

    def _needs_verify(self, ep: Episode) -> bool:
        """True once per release of a washer over a bore: the controller is about to check where it lies."""
        from policy.controller.state_machine import Phase

        controller = ep.controller
        if controller is None or controller._queue or controller.state.phase != Phase.VERIFY:  # noqa: SLF001
            return False
        key = (controller.state.placement_index, controller.state.bore_retries)
        if key == ep.verify_key or ep.relooks >= MAX_RELOOKS:
            return False
        ep.verify_key = key
        return self._washer_over_bore(*self._current(ep))

    def _queue_block_look(self, ep: Episode, purpose: str) -> bool:
        """Look straight down at the bore the current washer goes over. Keeps the pose to return to when this
        look follows another one."""
        from policy.controller.washer_place import bore_centre

        placement, part = self._current(ep)
        if not self._washer_over_bore(placement, part):
            return False
        back = ep.return_path
        centre = bore_centre(ep.scene.fixture, placement)
        goal_q = self._look_joints(centre[:2], BLOCK_LOOK_HEIGHT_M, ahead_px=RELOOK_AHEAD_PX, near=self.state.target)
        if not self._queue_look(ep, goal_q):
            ep.return_path = back
            return False
        ep.return_path = self._chained_return(back, ep.return_path)
        ep.look_purpose, ep.relook_track = purpose, part.track_id
        ep.relooks += 1
        return True

    def _after_look(self, ep: Episode, obs: Mapping[str, Any]) -> bool:
        """Use the frame of the look that just ended. True when another look was queued instead of returning."""
        purpose, track = ep.look_purpose, ep.relook_track
        ep.look_purpose, ep.relook_track = "", ""
        if ep.scene is None:
            return False
        camera, image = self._camera(obs), self._rgb(obs, "images", "wrist")
        if purpose in (DROP_LOOK, DROP_BLOCK_LOOK):
            found = False
            if camera is not None and image is not None:
                if purpose == DROP_LOOK:
                    found = self._refresh_part(ep, track, image, camera, WIDE_RADIUS_M)
                else:
                    found = self._refresh_on_block(ep, track, image, camera, verify=False)
            if not found and purpose == DROP_LOOK and self._queue_block_look(ep, DROP_BLOCK_LOOK):
                return True                              # a dropped washer may lie on the block
            self._resolve_drop(ep, found)
            return False
        if camera is None or image is None:
            return False
        if purpose in (PART_LOOK, WIDE_LOOK):
            wide = purpose == WIDE_LOOK
            if self._refresh_part(ep, track, image, camera, WIDE_RADIUS_M if wide else RELOOK_RADIUS_M):
                self._confirm_refresh(ep.controller)
                return False
            if getattr(ep.controller, "nut_refresh_xy", None) is not None:
                return False  # The next look must also pass the topple gate; never consume a stale pose.
            if self._queue_block_look(ep, BLOCK_LOOK):       # a dropped washer may lie on the block
                return True
            if not wide and self._queue_relook(ep, wide=True):   # pushed or laid further away than expected
                return True
            return False
        self._refresh_on_block(ep, track, image, camera, verify=purpose == VERIFY_LOOK)
        return False

    def _refresh_part(self, ep: Episode, track: str, image: Any, camera: Any, radius_m: float) -> bool:
        from policy.learned.scene_reader import fixture_distance

        update, ep.settled_scene = ep.settled_scene, None
        if update is None:
            update = self._observed_part_scene(ep, track, image, camera, radius_m, ep.relook_xy)
        if update is None:
            _log(f"{ep.episode_id}: relook did not find {track}; keeping the last estimate")
            return False
        part = update.part(track)
        gap = fixture_distance(update.fixture, part.position[:2])
        beside = gap < FIXTURE_KEEPOUT_M
        if beside:
            if (gap <= 0.0 or ep.controller is None or ep.spec is None
                    or not ep.controller.record_fixture_relook(ep.spec, part, beside=True)):
                _log(f"{ep.episode_id}: {track} now lies against the fixture; not picking it up there")
                return False
        elif ep.controller is not None and ep.spec is not None:
            ep.controller.record_fixture_relook(ep.spec, part, beside=False)
        ep.scene = update
        ep.fresh_relook = True
        _log(f"{ep.episode_id}: relook moved {track} to ({part.position[0]:.3f}, {part.position[1]:.3f}) "
             f"{part.start_state.value}")
        return True

    def _observed_part_scene(self, ep: Episode, track: str, image: Any, camera: Any,
                             radius_m: float, near_xy: Any) -> SceneEstimate | None:
        from policy.learned.scene_reader import refreshed

        if self.scene_reader is None or ep.scene is None:
            return None
        reading = self.scene_reader.read(image, camera)
        return None if reading is None else refreshed(ep.scene, track, reading.parts, radius_m, near_xy)

    def _refresh_on_block(self, ep: Episode, track: str, image: Any, camera: Any, verify: bool) -> bool:
        """Put the washer where it lies on the block. For a verify look the scene also gets a newer step, which
        is what makes the controller compare the washer with the bore (and re-place it when it is off)."""
        from dataclasses import replace

        from policy.common.types import StartState
        from policy.learned.block_view import washer_on_block

        part = ep.scene.part(track)
        found = None if part is None else washer_on_block(image, camera, ep.scene.fixture, part.part_id)
        if found is None:
            _log(f"{ep.episode_id}: no washer seen on the block")
            return False
        moved = replace(part, position=found, orientation=(1.0, 0.0, 0.0, 0.0), start_state=StartState.FLAT)
        step = ep.controller.state.retreat_scene_step + 1 if verify else ep.scene.step
        ep.scene = replace(ep.scene, parts=tuple(moved if p.track_id == track else p for p in ep.scene.parts),
                           step=max(step, ep.scene.step))
        _log(f"{ep.episode_id}: washer {track} on the block at ({found[0]:.3f}, {found[1]:.3f})")
        return True

    # ------------------------------------------------------------- control

    def _plan(self, ep: Episode, observed_gripper: float | None) -> list[Action]:
        if ep.controller is None or ep.scene is None or ep.spec is None or not ep.spec.placements:
            return []
        actions = ep.controller.plan(ep.scene, ep.spec, tuple(float(v) for v in self.state.target),
                                     self.state.gripper, observed_gripper=observed_gripper)[:MAX_CHUNK]
        log_new_notes(ep)
        return actions
