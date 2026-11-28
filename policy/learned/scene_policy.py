"""ScenePolicy: learned scene perception + goal reader -> the scripted controller (architecture candidate A2).

Per episode:
1. Step 0, arm at HOME: the scene reader finds the fixture and the parts the HOME wrist view shows; the goal reader
   reads the goal state from the goal and live views.
2. Survey look: the wrist camera moves straight above the spawn area (the HOME view misses its far side), the
   scene reader runs again and the two views are merged into one `SceneEstimate`.
3. The instruction parser and the goal state give the `TaskSpec`; the controller then plans every call against the
   commanded joint target, exactly as in the privileged runner.
4. Whenever the controller is about to pick the same part again (it pushed a standing nut over, or a grasp came up
   empty), the camera looks at where the part was and the estimate of that part is refreshed.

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
from policy.common.types import SceneEstimate, TaskSpec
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
LOOK_SETTLE_STEPS = 6           # the servo lags the target by ~2 steps; wait before trusting the frame
SURVEY_IMAGE_UP_YAW = -math.pi / 2   # camera heading that puts base +x at the top of the survey image
RELOOK_HEIGHT_M = 0.42          # camera height above the table when re-finding one part
RELOOK_AHEAD_PX = 70.0          # put the part this far above the image centre, clear of the gripper
RELOOK_RADIUS_M = 0.15          # how far a pushed or dropped part may have moved
MAX_RELOOKS = 6                 # per episode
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
    pick_key: tuple[int, int, int] | None = None
    relook_track: str = ""
    relooks: int = 0


class ScenePolicy(Policy):
    def __init__(self) -> None:
        self.kin: Any = None
        self.state: Any = None                 # policy.episode.EpisodeState
        self.controller_cls: Any = None
        self.controller_params = DEFAULT_PARAMS
        self.scene_reader: Any = None
        self.goal_reader: Any = None
        self.survey_q: Any = None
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
        self.scene_reader = SceneReader.load(directory)
        self.goal_reader = GoalReader.load(directory)
        try:
            self.survey_q = self._look_joints(SURVEY_XY_M, SURVEY_HEIGHT_M, HOME_Q, (SURVEY_IMAGE_UP_YAW,))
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
                controller = self.controller_cls(self.kin, self.controller_params)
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
            return self._wait(ep.look_ready_step - step)
        if ep.stage == "survey":
            self._read_view(ep, obs)
            ep.stage = "bind"
        if ep.stage == "bind":
            self._bind(ep, step)
            ep.stage = "run"
        if ep.relook_track:
            self._refresh_part(ep, obs)
        elif self._needs_relook(ep) and self._queue_relook(ep):
            return self._pop_look(ep, step)
        return self._plan(ep, _observed_gripper(obs))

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

    def _look_joints(self, xy: Any, height_m: float, seed: Any, yaws: Any = None, ahead_px: float = 0.0) -> Any:
        """Joint target that puts the wrist camera `height_m` above the table looking straight down, with the
        table point `xy` `ahead_px` above the image centre. None when no safe pose exists."""
        import numpy as np

        from policy.kinematics import Pose, down_rotation
        from policy.perception.camera import Camera
        from policy.perception.config import WRIST_FOVY_DEG

        focal = Camera.from_fovy(WRIST_FOVY_DEG, np.eye(3), np.zeros(3)).focal_px
        shift = ahead_px * height_m / focal
        best = None
        for yaw in (yaws if yaws is not None else [i * math.pi / 4 for i in range(8)]):
            down = down_rotation(yaw)
            rotation = np.column_stack([down[:, 0], -down[:, 1], -down[:, 2]])   # camera -z looks down
            up = rotation[:, 1]                                                   # image-up direction on the table
            position = np.array([xy[0] - shift * up[0], xy[1] - shift * up[1], TABLE_Z_M + height_m])
            result = self.kin.solve_ik(Pose(position, rotation), seed, frame="wrist_camera")
            if result.ok and (best is None or np.max(np.abs(result.q - seed)) < np.max(np.abs(best - seed))):
                best = result.q
        return best

    def _queue_look(self, ep: Episode, goal_q: Any) -> bool:
        """Queue a joint-space move of the camera to `goal_q` (gripper target unchanged). False when the path
        would leave the table clearance, the safety box or the speed limits."""
        import numpy as np

        from policy.controller.motion import joint_move, limit_flange_speed
        from policy.kinematics import CLEARANCE_MARGIN_M
        from policy.safety import FLANGE_SPEED_PLAN_MPS, SAFETY_BOX_MARGIN_M, joint_delta

        if goal_q is None:
            return False
        start = np.asarray(self.state.target, float)
        path = limit_flange_speed(self.kin, start, joint_move(start, goal_q, LOOK_JOINT_STEP_RAD),
                                  FLANGE_SPEED_PLAN_MPS)
        actions, previous = [], start
        for q in path:
            clearance, _ = self.kin.table_clearance(q)
            if not math.isfinite(clearance) or clearance < CLEARANCE_MARGIN_M or \
                    self.kin.safety_box_margin(q) < SAFETY_BOX_MARGIN_M:
                return False
            if max(self.kin.step_speeds(q, q - previous, 1 / CONTROL_HZ)) > MAX_TCP_SPEED_MPS:
                return False
            actions.append(joint_delta((q - previous).tolist(), self.state.gripper))
            previous = q
        ep.look_actions.extend(actions)
        return True

    def _pop_look(self, ep: Episode, step: int) -> list[Action]:
        actions = [ep.look_actions.popleft() for _ in range(min(MAX_CHUNK, len(ep.look_actions)))]
        if not ep.look_actions:
            ep.look_ready_step = step + len(actions) + LOOK_SETTLE_STEPS
        return actions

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
        if previous is None or controller.state.phase != Phase.PREGRASP or key == previous:
            return False
        return key[0] == previous[0] and key[0] < len(ep.spec.placements) and ep.relooks < MAX_RELOOKS

    def _queue_relook(self, ep: Episode) -> bool:
        placement = ep.spec.placements[ep.controller.state.placement_index]
        part = ep.scene.part(placement.part_track_id)
        if part is None:
            return False
        goal_q = self._look_joints(part.position[:2], RELOOK_HEIGHT_M, self.state.target, ahead_px=RELOOK_AHEAD_PX)
        if not self._queue_look(ep, goal_q):
            return False
        ep.relook_track = part.track_id
        ep.relooks += 1
        return True

    def _refresh_part(self, ep: Episode, obs: Mapping[str, Any]) -> None:
        from policy.learned.scene_reader import refreshed

        track, ep.relook_track = ep.relook_track, ""
        if self.scene_reader is None or ep.scene is None:
            return
        camera, image = self._camera(obs), self._rgb(obs, "images", "wrist")
        reading = self.scene_reader.read(image, camera) if camera is not None and image is not None else None
        update = None if reading is None else refreshed(ep.scene, track, reading.parts, RELOOK_RADIUS_M)
        if update is None:
            _log(f"{ep.episode_id}: relook did not find {track}; keeping the last estimate")
            return
        ep.scene = update
        part = update.part(track)
        _log(f"{ep.episode_id}: relook moved {track} to ({part.position[0]:.3f}, {part.position[1]:.3f}) "
             f"{part.start_state.value}")

    # ------------------------------------------------------------- control

    def _plan(self, ep: Episode, observed_gripper: float | None) -> list[Action]:
        if ep.controller is None or ep.scene is None or ep.spec is None or not ep.spec.placements:
            return []
        return ep.controller.plan(ep.scene, ep.spec, tuple(float(v) for v in self.state.target),
                                  self.state.gripper, observed_gripper=observed_gripper)[:MAX_CHUNK]

