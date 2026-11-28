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
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from rc_sdk.policy import Policy

from policy.common.config import ELBOW_INDEX, ELBOW_LIMIT_RAD, HOME_Q, JOINT_LIMIT_RAD, MAX_CHUNK, MAX_JOINT_STEP_RAD
from policy.common.types import FixtureEstimate, SceneEstimate, TaskSpec
from policy.entry_config import EntryConfig, load_entry_config

N_JOINTS = 6
WARMUP_INSTRUCTION = "Move the bolt to the tray."
WARMUP_IMAGE_HW = (360, 640)
TIMING_WINDOW = 5000

Action = dict[str, Any]


def _log(message: str) -> None:
    print(f"[entry] {message}", flush=True)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _joint_limit(joint: int) -> float:
    return ELBOW_LIMIT_RAD if joint == ELBOW_INDEX else JOINT_LIMIT_RAD


class TargetTracker:
    """The runner's commanded joint target, rebuilt from the actions we send.

    TODO(B06): switch to `policy.episode` once Sean lands it; this is the minimal private copy.
    """

    def __init__(self, start: Sequence[float] = HOME_Q) -> None:
        self.q = [float(v) for v in start]

    def apply(self, values: Sequence[float]) -> list[float]:
        """Clamp like the runner (±0.05 rad per step, then joint limits); add; return the applied increments."""
        applied = []
        for j, raw in enumerate(values):
            step = max(-MAX_JOINT_STEP_RAD, min(MAX_JOINT_STEP_RAD, float(raw)))
            limit = _joint_limit(j)
            new = max(-limit, min(limit, self.q[j] + step))
            if new != self.q[j] + step:
                step = new - self.q[j]
            self.q[j] = new
            applied.append(step)
        return applied


@dataclass
class EpisodeState:
    episode_id: str
    tracker: TargetTracker
    gripper: float
    controller: Any = None
    scene: SceneEstimate | None = None
    spec: TaskSpec | None = None
    perceived: bool = False
    next_step: int = 0
    cache: dict[int, Action] = field(default_factory=dict)


def hold_action(gripper: float) -> Action:
    g = float(gripper) if _finite(gripper) else 1.0
    return {"type": "joint_delta", "values": [0.0] * N_JOINTS, "gripper": max(0.0, min(1.0, g))}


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
    if isinstance(q, (list, tuple)) and len(q) == N_JOINTS and all(_finite(v) for v in q):
        return [float(v) for v in q]
    return None


class TeamPolicy(Policy):
    def __init__(self) -> None:
        self.cfg = EntryConfig()
        self.kin: Any = None
        self.goal_camera: Any = None
        self.controller_cls: Any = None
        self.episode: EpisodeState | None = None
        self.call_s: collections.deque[float] = collections.deque(maxlen=TIMING_WINDOW)
        self.first_call_s: list[float] = []

    # ------------------------------------------------------------------ load

    def load(self) -> None:
        t0 = time.perf_counter()
        self.cfg = load_entry_config()
        from policy.kinematics import Kinematics
        from policy.perception.camera import camera_from_mujoco
        from policy.taskspec.config import GOAL_ARM_Q

        self.kin = Kinematics()
        pose = self.kin.wrist_camera(GOAL_ARM_Q)
        self.goal_camera = camera_from_mujoco(pose.position, pose.rotation)
        try:
            from policy.controller.state_machine import Controller
            self.controller_cls = Controller
        except Exception as exc:  # noqa: BLE001 - no controller: the policy holds
            _log(f"controller unavailable ({exc!r}); holding")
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
            action = hold_action(self.episode.gripper if self.episode else self.cfg.gripper_open)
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
        """Reset per-episode state on a new episode_id; True when this request starts an episode."""
        episode_id = str(obs.get("episode_id"))
        if self.episode is not None and self.episode.episode_id == episode_id:
            return False
        controller = None
        if self.controller_cls is not None:
            try:
                controller = self.controller_cls()
            except Exception as exc:  # noqa: BLE001
                _log(f"controller init failed ({exc!r}); holding")
        self.episode = EpisodeState(episode_id, TargetTracker(), self.cfg.gripper_open, controller)
        return True

    def _act(self, obs: Mapping[str, Any]) -> Action:
        ep = self.episode
        assert ep is not None
        step = obs.get("step")
        if not isinstance(step, int) or isinstance(step, bool):
            return hold_action(ep.gripper)
        if step in ep.cache:
            return ep.cache[step]
        if step < ep.next_step:
            # An earlier step we never answered: answering now would double-count the target.
            _log(f"step {step} after {ep.next_step - 1} in {ep.episode_id}; holding without tracking")
            return hold_action(ep.gripper)
        if not ep.perceived:
            ep.perceived = True
            self._perceive(ep, obs)
        actions = self._plan(ep)
        action = self._commit(ep, actions)
        ep.cache[step] = action
        ep.next_step = step + (len(action["actions"]) if action["type"] == "action_chunk" else 1)
        return action

    # ------------------------------------------------------------ perception

    def _perceive(self, ep: EpisodeState, obs: Mapping[str, Any]) -> None:
        """Scene + TaskSpec from the first request of an episode. Each stage degrades on its own."""
        from policy.perception.camera import camera_from_mujoco
        from policy.perception.fixture import estimate_fixture
        from policy.perception.parts import detect_parts
        from policy.taskspec import parse
        from policy.taskspec.goal_diff import goal_occupancy, reconcile

        step = obs.get("step") if isinstance(obs.get("step"), int) else 0
        q = _joint_pos(obs) or ep.tracker.q
        wrist = decode_jpeg(_view(obs, "images", "wrist"))
        goal = decode_jpeg(_view(obs, "goal", "wrist"))
        fixture, parts = None, ()
        if wrist is not None and self.kin is not None:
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
            fixture = self._nominal_fixture()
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

    def _nominal_fixture(self) -> FixtureEstimate:
        x, y = self.cfg.nominal_fixture_xy
        return FixtureEstimate(position=(x, y, self.cfg.nominal_fixture_z), yaw=self.cfg.nominal_fixture_yaw,
                               confidence=0.0)

    # ------------------------------------------------------------- control

    def _plan(self, ep: EpisodeState) -> list[Any]:
        if ep.controller is None or ep.scene is None or ep.spec is None or not ep.spec.placements:
            return []
        try:
            return list(ep.controller.plan(ep.scene, ep.spec, tuple(ep.tracker.q), ep.gripper))
        except Exception as exc:  # noqa: BLE001 - NotImplementedError included
            _log(f"controller failed, holding: {exc!r}")
            return []

    def _commit(self, ep: EpisodeState, actions: list[Any]) -> Action:
        """Validate the controller's actions, apply them to the tracked target, and build the reply.

        TODO(B06): move validation to `policy.safety` once it exists.
        """
        clean = [a for a in (self._sanitize(a, ep.gripper) for a in actions[:MAX_CHUNK]) if a is not None]
        if len(clean) != len(actions[:MAX_CHUNK]) or not clean:
            if actions:
                _log("controller returned a malformed action; holding")
            clean = [([0.0] * N_JOINTS, ep.gripper)]
        out = []
        for values, gripper in clean:
            out.append({"type": "joint_delta", "values": ep.tracker.apply(values), "gripper": gripper})
            ep.gripper = gripper
        if len(out) == 1:
            return out[0]
        return {"type": "action_chunk", "actions": out, "chunk_len": len(out)}

    @staticmethod
    def _sanitize(action: Any, gripper: float) -> tuple[list[float], float] | None:
        if not isinstance(action, Mapping):
            return None
        values = action.get("values")
        if not isinstance(values, (list, tuple)) or len(values) != N_JOINTS or not all(_finite(v) for v in values):
            return None
        g = action.get("gripper", gripper)
        g = max(0.0, min(1.0, float(g))) if _finite(g) else gripper
        return [max(-MAX_JOINT_STEP_RAD, min(MAX_JOINT_STEP_RAD, float(v))) for v in values], g
