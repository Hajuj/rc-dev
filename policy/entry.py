"""TeamPolicy: the judged entry point (B24). `load()` builds and warms up; `act()` never raises.

Per episode, on its first request only: decode the wrist + goal-wrist JPEGs, place the wrist camera by FK on
`proprio.joint_pos`, estimate the fixture and the parts (SceneEstimate), parse the instruction (TaskSpec) and
cross-check it with the goal picture. Every request then asks the controller for 1-16 actions planned against
the commanded joint target, which is tracked exactly as the runner applies it (api.md "How actions move
the arm"). Any failure degrades to a hold: zero deltas with the last gripper target.
"""
from __future__ import annotations

import base64
import binascii
import collections
import math
import time
from dataclasses import dataclass
from typing import Any, Mapping

from rc_sdk.policy import Policy

from policy.common.config import HOME_Q, JOINT_LIMIT_RAD, MAX_CHUNK, MAX_STEPS
from policy.common.types import SceneEstimate, TaskSpec
from policy.config import DEFAULT_PARAMS, load_params
from policy.entry_config import CONFIG_FILE, EntryConfig, load_entry_config, weights_dir
from policy.safety import hold

N_JOINTS = 6
WARMUP_INSTRUCTION = "Move the bolt to the tray."
WARMUP_IMAGE_HW = (360, 640)
TIMING_WINDOW = 5000

Action = dict[str, Any]


def _log(message: str) -> None:
    print(f"[entry] {message}", flush=True)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass
class EpisodeContext:
    """What the policy works out once per episode (target tracking and retries live in `policy.episode`)."""

    episode_id: str
    controller: Any = None
    scene: SceneEstimate | None = None
    spec: TaskSpec | None = None
    perceived: bool = False


def decode_jpeg(payload: Any) -> Any:
    """Base64 JPEG -> BGR uint8 (H, W, 3), or None when missing or undecodable."""
    import cv2
    import numpy as np

    if not isinstance(payload, str) or not payload:
        return None
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError):
        return None
    if not raw:
        return None
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return None
    return image


def _view(obs: Mapping[str, Any], group: str, view: str) -> Any:
    views = obs.get(group)
    return views.get(view) if isinstance(views, Mapping) else None


def _joint_pos(obs: Mapping[str, Any]) -> list[float] | None:
    proprio = obs.get("proprio")
    q = proprio.get("joint_pos") if isinstance(proprio, Mapping) else None
    if (isinstance(q, (list, tuple)) and len(q) == N_JOINTS
            and all(_finite(v) and abs(v) <= JOINT_LIMIT_RAD for v in q)):
        return [float(v) for v in q]
    return None


def _observed_gripper(obs: Mapping[str, Any]) -> float | None:
    proprio = obs.get("proprio")
    reading = proprio.get("gripper") if isinstance(proprio, Mapping) else None
    if isinstance(reading, (int, float)) and not isinstance(reading, bool) and 0.0 <= reading <= 1.0:
        return float(reading)
    return None


class TeamPolicy(Policy):
    def __init__(self) -> None:
        self.cfg = EntryConfig()
        self.kin: Any = None
        self.goal_camera: Any = None
        self.controller_cls: Any = None
        self.controller_params = DEFAULT_PARAMS
        self.state: Any = None                 # policy.episode.EpisodeState: commanded target, retries
        self.episode: EpisodeContext | None = None
        self.call_s: collections.deque[float] = collections.deque(maxlen=TIMING_WINDOW)
        self.first_call_s: list[float] = []

    # ------------------------------------------------------------------ load

    def load(self) -> None:
        t0 = time.perf_counter()
        directory = weights_dir()
        self.cfg = load_entry_config(directory)
        from policy.controller import Controller
        from policy.episode import EpisodeState
        from policy.kinematics import Kinematics
        from policy.perception.camera import camera_from_mujoco
        from policy.taskspec.config import GOAL_ARM_Q

        self.kin = Kinematics()
        self.state = EpisodeState(self.kin)
        pose = self.kin.wrist_camera(GOAL_ARM_Q)
        self.goal_camera = camera_from_mujoco(pose.position, pose.rotation)
        self.controller_cls = Controller
        try:
            self.controller_params = load_params(directory / CONFIG_FILE)
        except (OSError, ValueError, TypeError, OverflowError, AttributeError) as exc:
            self.controller_params = DEFAULT_PARAMS
            _log(f"controller config unreadable ({exc!r}); using defaults")
        self._warmup()
        _log(f"loaded in {time.perf_counter() - t0:.2f} s")

    def _warmup(self) -> None:
        """Run every step-0 code path once on a blank frame so the first real request is fast."""
        import cv2
        import numpy as np

        blank = np.zeros((*WARMUP_IMAGE_HW, 3), np.uint8)
        ok, jpeg = cv2.imencode(".jpg", blank)
        payload = base64.b64encode(jpeg.tobytes()).decode() if ok else ""
        obs = {"episode_id": "__warmup__", "step": 0, "instruction": WARMUP_INSTRUCTION,
               "images": {"wrist": payload}, "goal": {"wrist": payload},
               "proprio": {"joint_pos": list(HOME_Q), "gripper": self.cfg.gripper_open}}
        self.act(obs)
        self.act(dict(obs, step=1))
        self.episode = None
        self.state = type(self.state)(self.kin)
        self.call_s.clear()
        self.first_call_s.clear()

    # ------------------------------------------------------------------- act

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        first = False
        try:
            first = self._start_or_continue(obs)
            action = self._act(obs)
        except Exception as exc:  # noqa: BLE001 - act() must never raise
            _log(f"act failed, holding: {exc!r}")
            action = hold(self.state.gripper if self.state is not None else self.cfg.gripper_open)
        elapsed = time.perf_counter() - t0
        self.call_s.append(elapsed)
        if first:
            self.first_call_s.append(elapsed)
            if elapsed > self.cfg.step0_warn_s:
                _log(f"slow first call: {elapsed * 1000:.0f} ms")
        elif elapsed > self.cfg.step_warn_s:
            _log(f"slow call: {elapsed * 1000:.0f} ms")
        return action

    def _start_or_continue(self, obs: Mapping[str, Any]) -> bool:
        """New per-episode context on a new episode_id; True when this request starts an episode."""
        episode_id = str(obs.get("episode_id"))
        if self.episode is not None and self.episode.episode_id == episode_id:
            return False
        controller = None
        if self.controller_cls is not None:
            try:
                controller = self.controller_cls(self.kin, self.controller_params)
            except Exception as exc:  # noqa: BLE001
                _log(f"controller init failed ({exc!r}); holding")
        self.episode = EpisodeContext(episode_id, controller)
        return True

    def _act(self, obs: Mapping[str, Any]) -> Action:
        ep, state = self.episode, self.state
        assert ep is not None and state is not None
        step = obs.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step <= MAX_STEPS:
            return hold(state.gripper)
        cached = state.begin_step(ep.episode_id, step)
        if cached is not None:
            return cached
        try:
            if not ep.perceived:
                ep.perceived = True
                self._perceive(ep, obs)
            actions = self._plan(ep, _observed_gripper(obs))[:MAX_CHUNK]
        except Exception as exc:  # noqa: BLE001 - cache the fail-safe reply as well
            _log(f"act failed, holding: {exc!r}")
            actions = []
        if not actions:
            raw: Any = hold(state.gripper)
        elif len(actions) == 1:
            raw = actions[0]
        else:
            raw = {"type": "action_chunk", "actions": actions}
        return state.commit(ep.episode_id, step, raw)   # sanitized: a malformed plan becomes a hold

    # ------------------------------------------------------------ perception

    def _perceive(self, ep: EpisodeContext, obs: Mapping[str, Any]) -> None:
        """Scene + TaskSpec from the first request of an episode. Each stage degrades on its own."""
        from policy.perception.camera import camera_from_mujoco
        from policy.perception.fixture import estimate_fixture
        from policy.perception.parts import detect_parts
        from policy.taskspec import parse
        from policy.taskspec.goal_diff import goal_occupancy, reconcile

        step = obs.get("step") if isinstance(obs.get("step"), int) else 0
        q = _joint_pos(obs)
        wrist = decode_jpeg(_view(obs, "images", "wrist"))
        goal = decode_jpeg(_view(obs, "goal", "wrist"))
        fixture, parts = None, ()
        if wrist is not None and q is not None:
            pose = self.kin.wrist_camera(q)
            camera = camera_from_mujoco(pose.position, pose.rotation)
            try:
                fixture = estimate_fixture(wrist, camera)
            except Exception as exc:  # noqa: BLE001
                _log(f"fixture estimate failed: {exc!r}")
            try:
                parts = tuple(detect_parts(wrist, camera, step))
            except Exception as exc:  # noqa: BLE001
                _log(f"part detection failed: {exc!r}")
        if fixture is None:
            _log(f"{ep.episode_id} step {step}: fixture not observed; holding")
            return
        ep.scene = SceneEstimate(fixture=fixture, parts=parts, step=step)
        instruction = obs.get("instruction")
        spec = parse(instruction if isinstance(instruction, str) else "", ep.scene)
        if goal is not None and self.goal_camera is not None:
            try:
                spec = reconcile(spec, goal_occupancy(goal, self.goal_camera, ep.scene.fixture), ep.scene)
            except Exception as exc:  # noqa: BLE001
                _log(f"goal cross-check failed: {exc!r}")
        ep.spec = spec
        _log(f"{ep.episode_id} step {step}: fixture ({fixture.position[0]:.3f}, {fixture.position[1]:.3f}) "
             f"yaw {fixture.yaw:.3f} conf {fixture.confidence:.2f}; {len(parts)} parts; "
             f"{len(spec.placements)} placements "
             f"[{', '.join(f'{p.part_track_id}->{p.seat or p.on}' for p in spec.placements)}] "
             f"conf {spec.confidence:.2f}; wrist {'ok' if wrist is not None else 'missing'}, "
             f"goal {'ok' if goal is not None else 'missing'}")

    # ------------------------------------------------------------- control

    def _plan(self, ep: EpisodeContext, observed_gripper: float | None) -> list[Any]:
        if ep.controller is None or ep.scene is None or ep.spec is None or not ep.spec.placements:
            return []
        return ep.controller.plan(ep.scene, ep.spec, tuple(float(v) for v in self.state.target),
                                  self.state.gripper, observed_gripper=observed_gripper)
