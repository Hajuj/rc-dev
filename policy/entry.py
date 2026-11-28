"""TeamPolicy: the judged entry point (B24). `load()` builds and warms up; `act()` never raises.

Per episode, localize the fixture and refine coarse parts with wrist close looks (SceneEstimate), then bind
the instruction and goal picture (TaskSpec). The controller then plans 1-16 actions against
the commanded joint target, which is tracked exactly as the runner applies it (api.md "How actions move
the arm"). Any failure degrades to a hold: zero deltas with the last gripper target.
"""
from __future__ import annotations

import base64
import binascii
import collections
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping

from rc_sdk.policy import Policy

from policy.common.config import (
    CONTROL_HZ, ELBOW_INDEX, HOME_Q, JOINT_LIMIT_RAD, MAX_CHUNK, MAX_STEPS, MAX_TCP_SPEED_MPS, TABLE_Z_M,
)
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate, StartState, TaskSpec
from policy.config import (
    ACT_BUDGET_RESERVE_S, ACT_BUDGET_S, ACT_CALL_LIMIT_S, ACT_STEP0_LIMIT_S, DEFAULT_PARAMS, load_params,
)
from policy.entry_config import (
    CONFIG_FILE, FAR_SURVEY_DEDUP_M, FAR_SURVEY_HEIGHT_M, FAR_SURVEY_TARGETS_M,
    FIXTURE_DISAGREEMENT_M, FIXTURE_DISAGREEMENT_RAD, FIXTURE_LOOK_HEIGHT_M,
    FIXTURE_LOOK_OFFSETS_M, FIXTURE_RETRY_STEPS, LEARNED_FIXTURE_WEIGHTS_SUBDIRS,
    LOOK_ASSOCIATION_M, LOOK_JOINT_STEP_RAD, LOOK_SETTLE_STEPS, PART_LOOK_HEIGHT_M,
    EntryConfig, load_entry_config, weights_dir,
)
from policy.safety import hold

if TYPE_CHECKING:
    from policy.perception.learned_fixture import LearnedFixtureEstimator

N_JOINTS = 6
WARMUP_INSTRUCTION = "Move the bolt to the tray."
WARMUP_IMAGE_HW = (360, 640)
TIMING_WINDOW = 5000

Action = dict[str, Any]


class _ActBudgetExceeded(Exception):
    pass


def _log(message: str) -> None:
    print(f"[entry] {message}", flush=True)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _load_learned_fixture(directory: Path) -> LearnedFixtureEstimator | None:
    for subdir in LEARNED_FIXTURE_WEIGHTS_SUBDIRS:
        folder = directory / subdir
        if not (folder / "model.safetensors").is_file():
            continue
        try:
            from policy.perception.learned_fixture import LearnedFixtureEstimator

            return LearnedFixtureEstimator(folder)
        except Exception as exc:  # noqa: BLE001
            _log(f"learned fixture weights unavailable: {exc!r}")
    return None


def _fixture_estimates_disagree(primary: FixtureEstimate, classical: FixtureEstimate) -> bool:
    return (math.dist(primary.position, classical.position) > FIXTURE_DISAGREEMENT_M
            or abs(math.remainder(primary.yaw - classical.yaw, math.tau)) > FIXTURE_DISAGREEMENT_RAD)


@dataclass
class _FixtureFrame:
    step: int
    wrist: Any
    camera: Any
    side_images: dict[str, Any] = field(default_factory=dict)
    learned: FixtureEstimate | None = None
    classical: FixtureEstimate | None = None
    learned_done: bool = False
    classical_done: bool = False
    parts: tuple[PartEstimate, ...] | None = None


@dataclass
class EpisodeContext:
    """Scene, task and pre-grasp survey state for one episode."""

    episode_id: str
    controller: Any = None
    scene: SceneEstimate | None = None
    spec: TaskSpec | None = None
    coarse_parts: tuple[PartEstimate, ...] = ()
    inspected: set[str] = field(default_factory=set)
    look_actions: collections.deque[Action] = field(default_factory=collections.deque)
    look_part: PartEstimate | None = None
    pocket_look_started: bool = False
    pocket_search_push_end: bool = False
    look_ready_step: int = 0
    nut_rechecked: bool = False
    fixture_looks: int = 0
    next_fixture_step: int = 0
    act_s: float = 0.0
    stage_s: dict[str, float] = field(default_factory=dict)
    fixture_frame: _FixtureFrame | None = None
    initial_fixture_frame: _FixtureFrame | None = None
    far_surveyed: bool = False
    far_survey_pending: bool = False
    wrist_fallback: tuple[Any, Any, int] | None = None


def _missing_instructed_part(instruction: str, scene: SceneEstimate) -> bool:
    """True when the instruction names a part kind/size/count not yet satisfied by `scene.parts`."""
    from policy.taskspec import parse_text
    from policy.taskspec.config import SIZE_MATCH_TOL_MM
    from policy.taskspec.resolve import _dims

    program = parse_text(instruction)
    if not program.steps:
        return False
    if not scene.parts:
        return True

    kits = [part.kit for part in scene.parts if part.kit is not None]
    by_kind: collections.Counter[Any] = collections.Counter()
    by_task_kind: collections.Counter[Any] = collections.Counter()
    by_kind_metric: collections.Counter[tuple[Any, int]] = collections.Counter()
    for kit in kits:
        by_kind[kit.kind] += 1
        if kit.task_part:
            by_task_kind[kit.kind] += 1
        by_kind_metric[(kit.kind, kit.metric)] += 1

    def _has_length(kind: Any, length_mm: float) -> bool:
        return any(
            kit.kind is kind and any(abs(d - length_mm) <= SIZE_MATCH_TOL_MM for d in _dims(kit))
            for kit in kits
        )

    required_total: collections.Counter[Any] = collections.Counter()
    required_task: collections.Counter[Any] = collections.Counter()
    on_kinds: set[Any] = set()
    on_task_kinds: set[Any] = set()
    for step in program.steps:
        part_ref = step.part
        if not part_ref.pronoun and part_ref.kind is not None:
            if part_ref.metric is not None and by_kind_metric[(part_ref.kind, part_ref.metric)] == 0:
                return True
            if part_ref.length_mm is not None and not _has_length(part_ref.kind, part_ref.length_mm):
                return True
            if part_ref.size == "mid" and by_task_kind[part_ref.kind] < 3:
                return True
            if (part_ref.plural or part_ref.size or part_ref.near) and by_task_kind[part_ref.kind] < 2:
                return True
            required_total[part_ref.kind] += 1
            if part_ref.metric is None and part_ref.length_mm is None:
                required_task[part_ref.kind] += 1
        on_ref = step.on
        if on_ref is not None and not on_ref.pronoun and on_ref.kind is not None:
            if on_ref.metric is not None and by_kind_metric[(on_ref.kind, on_ref.metric)] == 0:
                return True
            if on_ref.length_mm is not None and not _has_length(on_ref.kind, on_ref.length_mm):
                return True
            on_kinds.add(on_ref.kind)
            if on_ref.metric is None and on_ref.length_mm is None:
                on_task_kinds.add(on_ref.kind)

    for kind in on_kinds:
        required_total[kind] = max(required_total[kind], 1)
    for kind in on_task_kinds:
        required_task[kind] = max(required_task[kind], 1)

    return (
        any(by_kind[kind] < count for kind, count in required_total.items())
        or any(by_task_kind[kind] < count for kind, count in required_task.items())
    )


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
        self.fixture_estimator: LearnedFixtureEstimator | None = None
        self.controller_cls: Any = None
        self.controller_params = DEFAULT_PARAMS
        self.state: Any = None                 # policy.episode.EpisodeState: commanded target, retries
        self.episode: EpisodeContext | None = None
        self.call_s: collections.deque[float] = collections.deque(maxlen=TIMING_WINDOW)
        self.first_call_s: list[float] = []
        self._act_deadline = math.inf
        self._act_stage_started = False

    # ------------------------------------------------------------------ load

    def load(self) -> None:
        t0 = time.perf_counter()
        directory = weights_dir()
        self.cfg = load_entry_config(directory)
        from policy.controller import Controller
        from policy.episode import EpisodeState
        from policy.kinematics import Kinematics
        from policy.perception.camera import camera_from_mujoco

        self.kin = Kinematics()
        self.state = EpisodeState(self.kin)
        pose = self.kin.wrist_camera(HOME_Q)
        self.goal_camera = camera_from_mujoco(pose.position, pose.rotation)
        self.controller_cls = Controller
        try:
            self.controller_params = load_params(directory / CONFIG_FILE)
        except (OSError, ValueError, TypeError, OverflowError, AttributeError) as exc:
            self.controller_params = DEFAULT_PARAMS
            _log(f"controller config unreadable ({exc!r}); using defaults")
        self.fixture_estimator = _load_learned_fixture(directory)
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
        ep = None
        try:
            first = self._start_or_continue(obs)
            ep = self.episode
            assert ep is not None
            limit = ACT_STEP0_LIMIT_S if first or obs.get("step") == 0 else ACT_CALL_LIMIT_S
            self._act_deadline = t0 + min(limit, ACT_BUDGET_S - ep.act_s)
            self._act_stage_started = False
            action = self._act(obs)
        except Exception as exc:  # noqa: BLE001 - act() must never raise
            _log(f"act failed, holding: {exc!r}")
            action = hold(self.state.gripper if self.state is not None else self.cfg.gripper_open)
        finally:
            self._act_deadline = math.inf
        elapsed = time.perf_counter() - t0
        self.call_s.append(elapsed)
        if first:
            self.first_call_s.append(elapsed)
            if elapsed > self.cfg.step0_warn_s:
                _log(f"slow first call: {elapsed * 1000:.0f} ms")
        elif elapsed > self.cfg.step_warn_s:
            _log(f"slow call: {elapsed * 1000:.0f} ms")
        if ep is not None:
            ep.act_s += time.perf_counter() - t0
        return action

    def _check_act_deadline(self) -> None:
        if time.perf_counter() >= self._act_deadline:
            raise _ActBudgetExceeded

    @contextmanager
    def _act_stage(self, ep: EpisodeContext, stage: str, *, optional: bool = False) -> Iterator[None]:
        """Use history to defer work within a call, not to abandon it for the episode."""
        start = time.perf_counter()
        remaining = self._act_deadline - start
        if remaining <= 0.0:
            raise _ActBudgetExceeded
        estimate = ep.stage_s.get(stage, 0.0)
        if (optional or self._act_stage_started) and estimate >= remaining:
            ep.stage_s[stage] = estimate / 2
            raise _ActBudgetExceeded
        self._act_stage_started = True
        try:
            yield
        finally:
            ep.stage_s[stage] = time.perf_counter() - start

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
        if ACT_BUDGET_S - ep.act_s <= ACT_BUDGET_RESERVE_S:
            ep.fixture_frame = None
            ep.initial_fixture_frame = None
            chunk = {"type": "action_chunk", "actions": [hold(state.gripper)] * MAX_CHUNK}
            return state.commit(ep.episode_id, step, chunk)
        try:
            self._check_act_deadline()
            waiting_for_nut = False
            if ep.spec is None:
                self._survey(ep, obs, step)
            else:
                if self._survey_moved_part(ep, obs, step):
                    return state.commit(ep.episode_id, step, hold(state.gripper))
                waiting_for_nut = self._refresh_pocket_nut(ep, obs, step)
            self._check_act_deadline()
            if ep.look_actions:
                actions = [ep.look_actions.popleft() for _ in range(min(MAX_CHUNK, len(ep.look_actions)))]
                if not ep.look_actions:
                    ep.look_ready_step = step + len(actions) + LOOK_SETTLE_STEPS
            elif not waiting_for_nut:
                actions = self._plan(ep, _observed_gripper(obs))[:MAX_CHUNK]
            else:
                actions = []
        except _ActBudgetExceeded:
            actions = []
        except Exception as exc:  # noqa: BLE001 - cache the fail-safe reply as well
            ep.fixture_frame = None
            ep.initial_fixture_frame = None
            _log(f"act failed, holding: {exc!r}")
            actions = []
        if not actions:
            raw: Any = hold(state.gripper)
        elif len(actions) == 1:
            raw = actions[0]
        else:
            raw = {"type": "action_chunk", "actions": actions}
        return state.commit(ep.episode_id, step, raw)   # sanitized: a malformed plan becomes a hold

    def _survey_moved_part(self, ep: EpisodeContext, obs: Mapping[str, Any], step: int) -> bool:
        bolt_xy = getattr(ep.controller, "bolt_regrasp_xy", None)
        xy = bolt_xy if bolt_xy is not None else getattr(ep.controller, "nut_refresh_xy", None)
        if xy is None or ep.look_actions:
            return False
        if ep.look_part is not None:
            if step < ep.look_ready_step:
                return True
            with self._act_stage(ep, "classify"):
                expected = StartState.LYING if bolt_xy is not None else None
                if self._classify(ep, obs, ep.look_part, moved=True, expected=expected):
                    if bolt_xy is not None:
                        ep.controller.confirm_bolt_regrasp()
                    else:
                        ep.controller.confirm_nut_refresh()
                elif bolt_xy is None and not ep.nut_rechecked:
                    ep.nut_rechecked = True
                    ep.look_ready_step = step + 1
                    return True
                ep.look_part = None
                ep.nut_rechecked = False
            return False
        placement = ep.spec.placements[ep.controller.state.placement_index]
        part = ep.scene.part(placement.part_track_id)
        if part is not None:
            with self._act_stage(ep, "look"):
                if self._queue_look(ep, xy, PART_LOOK_HEIGHT_M):
                    ep.look_part = replace(part, position=(*xy, part.position[2]))
        return False

    # ------------------------------------------------------------ perception

    def _wrist(self, obs: Mapping[str, Any]) -> tuple[Any, Any]:
        from policy.perception.camera import camera_from_mujoco

        q = _joint_pos(obs)
        wrist = decode_jpeg(_view(obs, "images", "wrist"))
        if wrist is None or q is None:
            return None, None
        pose = self.kin.wrist_camera(q)
        return wrist, camera_from_mujoco(pose.position, pose.rotation)

    def _survey(self, ep: EpisodeContext, obs: Mapping[str, Any], step: int) -> None:
        if ep.look_actions or step < ep.look_ready_step:
            return
        if ep.scene is None:
            if ep.fixture_frame is None:
                if step < ep.next_fixture_step:
                    return
                ep.next_fixture_step = step + FIXTURE_RETRY_STEPS
            self._perceive(ep, obs)
            if ep.scene is None:
                return
        if ep.far_survey_pending:
            with self._act_stage(ep, "far_survey"):
                ep.far_survey_pending = False
                try:
                    self._scan_far_table(ep, obs, step)
                except _ActBudgetExceeded:
                    ep.far_survey_pending = True
                    raise
        if ep.look_part is not None:
            with self._act_stage(ep, "classify"):
                part, ep.look_part = ep.look_part, None
                try:
                    self._classify(ep, obs, part)
                except _ActBudgetExceeded:
                    ep.look_part = part
                    raise
        for part in ep.scene.parts:
            if part.kit is not None or part.track_id in ep.inspected:
                continue
            with self._act_stage(ep, "look"):
                ep.inspected.add(part.track_id)
                try:
                    queued = self._queue_look(ep, part.position[:2], PART_LOOK_HEIGHT_M)
                except _ActBudgetExceeded:
                    ep.inspected.remove(part.track_id)
                    raise
            if queued:
                ep.look_part = part
                return
        if not ep.far_surveyed and (ep.wrist_fallback is None or any(p.kit is not None for p in ep.scene.parts)):
            instruction = obs.get("instruction")
            if isinstance(instruction, str) and _missing_instructed_part(instruction, ep.scene):
                with self._act_stage(ep, "look"):
                    ep.far_surveyed = True
                    try:
                        queued = any(
                            self._queue_look(ep, target, FAR_SURVEY_HEIGHT_M)
                            for target in FAR_SURVEY_TARGETS_M
                        )
                    except _ActBudgetExceeded:
                        ep.far_surveyed = False
                        raise
                if queued:
                    ep.far_survey_pending = True
                    return
        with self._act_stage(ep, "bind"):
            self._bind(ep, obs, step)

    def _perceive(self, ep: EpisodeContext, obs: Mapping[str, Any]) -> None:
        from policy.perception.fixture import estimate_fixture
        from policy.perception.config import PART_MERGE_RADIUS_M

        frame = ep.fixture_frame
        if frame is None:
            self._check_act_deadline()
            wrist, camera = self._wrist(obs)
            if wrist is None:
                return
            side_images = {f"{role}_bgr": _view(obs, "images", role) for role in ("left", "right")}
            frame = ep.fixture_frame = _FixtureFrame(obs["step"], wrist, camera, side_images=side_images)
        if not frame.learned_done:
            if self.fixture_estimator is not None:
                try:
                    with self._act_stage(ep, "learned_fixture", optional=True):
                        frame.learned = self.fixture_estimator.estimate(frame.wrist, frame.camera)
                except _ActBudgetExceeded:
                    pass
                except Exception as exc:  # noqa: BLE001
                    _log(f"learned fixture estimate failed: {exc!r}")
            frame.learned_done = True
        if not frame.classical_done:
            with self._act_stage(ep, "fixture"):
                try:
                    frame.classical = estimate_fixture(frame.wrist, frame.camera)
                except Exception as exc:  # noqa: BLE001
                    _log(f"fixture estimate failed: {exc!r}")
            frame.classical_done = True
        learned, classical = frame.learned, frame.classical
        fixture = learned if learned is not None else classical
        if learned is not None and classical is not None and _fixture_estimates_disagree(learned, classical):
            fixture = None
        if fixture is None:
            if ep.initial_fixture_frame is None:
                ep.initial_fixture_frame = frame
            with self._act_stage(ep, "recover"):
                self._recover_fixture(ep, frame.wrist, frame.camera)
        else:
            if not ep.coarse_parts:
                parts = self._detect_fixture_parts(ep, frame, fixture)
                initial = ep.initial_fixture_frame
                if initial is not None:
                    for part in self._detect_fixture_parts(ep, initial, fixture):
                        if any(math.dist(part.position[:2], p.position[:2]) < PART_MERGE_RADIUS_M for p in parts):
                            continue
                        parts += (replace(part, track_id=f"initial_{part.track_id}"),)
                ep.coarse_parts = parts
                if parts and frame.side_images and any(v is not None for v in frame.side_images.values()):
                    ep.wrist_fallback = frame.wrist, frame.camera, frame.step
            ep.scene = SceneEstimate(fixture=fixture, parts=ep.coarse_parts, step=frame.step)
            ep.initial_fixture_frame = None
        ep.fixture_frame = None

    def _detect_fixture_parts(self, ep: EpisodeContext, frame: _FixtureFrame,
                              fixture: FixtureEstimate) -> tuple[PartEstimate, ...]:
        from policy.perception.parts import detect_parts

        if frame.parts is None:
            with self._act_stage(ep, "parts"):
                try:
                    sides = {key: decoded for key, payload in frame.side_images.items()
                             if (decoded := decode_jpeg(payload)) is not None}
                    self._check_act_deadline()
                    if sides:
                        frame.parts = tuple(detect_parts(frame.wrist, frame.camera, frame.step,
                                                         fixture=fixture, **sides))
                    else:
                        frame.parts = tuple(detect_parts(frame.wrist, frame.camera, frame.step))
                except _ActBudgetExceeded:
                    raise
                except Exception as exc:  # noqa: BLE001
                    _log(f"part detection failed: {exc!r}")
                    frame.parts = ()
        return frame.parts

    def _recover_fixture(self, ep: EpisodeContext, wrist: Any, camera: Any) -> None:
        import numpy as np

        from policy.perception.config import FIXTURE_TOP_ABOVE_TABLE_M
        from policy.perception.fixture import bright_top_face

        if ep.fixture_looks >= len(FIXTURE_LOOK_OFFSETS_M):
            return
        y, x = np.nonzero(bright_top_face(wrist))
        if not len(x):
            return
        xy = camera.backproject_to_plane([[x.mean() + 0.5, y.mean() + 0.5]],
                                         TABLE_Z_M + FIXTURE_TOP_ABOVE_TABLE_M)[0, :2]
        offset = FIXTURE_LOOK_OFFSETS_M[ep.fixture_looks]
        if np.isfinite(xy).all():
            with self._act_stage(ep, "look"):
                ep.fixture_looks += 1
                try:
                    self._queue_look(ep, xy + offset, FIXTURE_LOOK_HEIGHT_M)
                except _ActBudgetExceeded:
                    ep.fixture_looks -= 1
                    raise
        else:
            ep.fixture_looks += 1

    def _queue_look(self, ep: EpisodeContext, xy: Any, height: float) -> bool:
        import mujoco
        import numpy as np

        from policy.common.kit import KIT
        from policy.controller.motion import joint_move, limit_flange_speed
        from policy.kinematics import CLEARANCE_MARGIN_M, GEOM_BOX
        from policy.perception.config import FIXTURE_TOP_ABOVE_TABLE_M
        from policy.safety import (
            FLANGE_SPEED_PLAN_MPS, J1_RANGE, J3_RANGE, SAFETY_BOX_MARGIN_M, SAFETY_JOINT_MARGIN_RAD, joint_delta,
        )

        start = self.state.target
        # The camera sits above the fingertips: a low camera pose can strike the fixture or loose parts.
        look = self.kin.look_pose(xy, max(height, FIXTURE_LOOK_HEIGHT_M), start)
        if not look.ok:
            return False

        travel = look.q - start
        if not np.any(travel):
            return False
        max_step = min(LOOK_JOINT_STEP_RAD, self.controller_params.max_joint_step_rad,
                       DEFAULT_PARAMS.max_joint_step_rad)
        # A quintic time law starts and ends at zero speed and acceleration.
        # Its peak slope is 15/8; increase the duration uniformly if the flange cap binds.
        steps = max(2, len(joint_move(start, look.q, max_step * 8 / 15)))
        while steps <= MAX_STEPS:
            self._check_act_deadline()
            fractions = np.linspace(0.0, 1.0, steps + 1)[1:]
            path = [start + travel * (t**3 * (10 + t * (-15 + 6 * t))) for t in fractions]
            limited = limit_flange_speed(self.kin, start, path, FLANGE_SPEED_PLAN_MPS / 2)
            if len(limited) == steps:
                break
            steps = len(limited)
        else:
            return False

        margin = SAFETY_JOINT_MARGIN_RAD
        previous = start
        actions = []
        model, data = self.kin.model, self.kin.data
        pads = [g for g in range(model.ngeom) if model.geom_contype[g]
                and model.geom_type[g] == GEOM_BOX and model.geom(g).name.startswith("gripper/")]
        obstacle_height = max(FIXTURE_TOP_ABOVE_TABLE_M, max((p.length + p.height) / 1000 for p in KIT.values()))
        pad_floor = TABLE_Z_M + obstacle_height + SAFETY_BOX_MARGIN_M
        for q in limited:
            self._check_act_deadline()
            if (not np.isfinite(q).all() or np.any(np.abs(q) > JOINT_LIMIT_RAD)
                    or not J1_RANGE[0] + margin <= q[0] <= J1_RANGE[1] - margin
                    or not J3_RANGE[0] + margin <= q[ELBOW_INDEX] <= J3_RANGE[1] - margin
                    or not self.kin.safety_box_margin(q) >= SAFETY_BOX_MARGIN_M):
                return False
            clearance, _ = self.kin.table_clearance(q)
            if not math.isfinite(clearance) or clearance < CLEARANCE_MARGIN_M:
                return False
            # The controller's table clearance intentionally excludes the fingertips.
            for pad in pads:
                z_radius = np.abs(data.geom_xmat[pad].reshape(3, 3)[2]) @ model.geom_size[pad]
                if data.geom_xpos[pad, 2] - z_radius < pad_floor:
                    return False
            mujoco.mj_fwdPosition(model, data)
            if data.ncon:
                return False
            delta = q - previous
            if max(self.kin.step_speeds(q, delta, 1 / CONTROL_HZ)) > MAX_TCP_SPEED_MPS:
                return False
            actions.append(joint_delta(delta.tolist(), self.cfg.gripper_open))
            previous = q
        ep.look_actions.extend(actions)
        return True

    def _scan_far_table(self, ep: EpisodeContext, obs: Mapping[str, Any], step: int) -> None:
        from policy.perception.parts import detect_parts

        wrist, camera = self._wrist(obs)
        if wrist is None or ep.scene is None:
            return
        self._check_act_deadline()
        detected = detect_parts(wrist, camera, step, fixture=ep.scene.fixture)
        existing = list(ep.scene.parts)
        used_ids = {p.track_id for p in existing}
        added: list[PartEstimate] = []
        next_idx = len(existing)
        for cand in detected:
            if any(math.dist(cand.position[:2], p.position[:2]) <= FAR_SURVEY_DEDUP_M for p in existing):
                continue
            while f"part_{next_idx}" in used_ids:
                next_idx += 1
            track_id = f"part_{next_idx}"
            used_ids.add(track_id)
            next_idx += 1
            part = replace(cand, track_id=track_id)
            existing.append(part)
            added.append(part)
        if added:
            ep.scene = replace(ep.scene, parts=tuple(existing))
            _log(f"{ep.episode_id} step {step}: far survey added {len(added)} part(s)")

    def _classify(self, ep: EpisodeContext, obs: Mapping[str, Any], part: PartEstimate, *,
                  moved: bool = False, expected: StartState | None = None) -> bool:
        from policy.perception.parts_classify import classify_part

        wrist, camera = self._wrist(obs)
        if wrist is None:
            return False
        self._check_act_deadline()
        refined = classify_part(wrist, camera, part.position[:2])
        if refined.kit is None or math.dist(refined.position[:2], part.position[:2]) > LOOK_ASSOCIATION_M:
            return False
        if moved and (refined.part_id != part.part_id or (expected is not None and refined.start_state != expected)):
            return False
        parts = tuple(replace(refined, track_id=p.track_id) if p.track_id == part.track_id else p
                      for p in ep.scene.parts)
        ep.scene = replace(ep.scene, parts=parts)
        return True

    def _refresh_pocket_nut(self, ep: EpisodeContext, obs: Mapping[str, Any], step: int) -> bool:
        xy = getattr(ep.controller, "pocket_refresh_xy", None)
        if xy is None or ep.scene is None or ep.spec is None:
            return False
        if ep.look_actions or step < ep.look_ready_step:
            return True
        if not ep.pocket_look_started:
            with self._act_stage(ep, "pocket_look"):
                queued = self._queue_look(ep, xy, PART_LOOK_HEIGHT_M)
            ep.pocket_look_started = True
            if queued:
                return True

        placement = ep.spec.placements[ep.controller.state.placement_index]
        part = ep.scene.part(placement.part_track_id)
        from policy.perception.parts_classify import classify_part

        with self._act_stage(ep, "pocket_classify"):
            wrist, camera = self._wrist(obs)
            if wrist is not None and part is not None and part.kit is not None:
                if ep.pocket_search_push_end:
                    from policy.controller.grasp import topple_push

                    # Sliding contact can carry the nut beyond the pivot-based landing estimate.
                    _, push_end, _ = topple_push(part, part.kit, self.controller_params)
                    priors = (push_end[:2],)
                else:
                    priors = (xy, part.position[:2])
                for prior in priors:
                    refined = classify_part(wrist, camera, prior)
                    if refined.part_id == part.part_id and math.dist(refined.position[:2], prior) <= LOOK_ASSOCIATION_M:
                        parts = tuple(replace(refined, track_id=p.track_id) if p.track_id == part.track_id else p
                                      for p in ep.scene.parts)
                        ep.scene = replace(ep.scene, parts=parts, step=step)
                        ep.pocket_look_started = False
                        ep.pocket_search_push_end = False
                        return False
                if not ep.pocket_search_push_end:
                    ep.pocket_search_push_end = True
                    return True
        ep.controller.abandon_pocket_refresh()
        ep.pocket_look_started = False
        ep.pocket_search_push_end = False
        return False

    def _bind(self, ep: EpisodeContext, obs: Mapping[str, Any], step: int) -> None:
        from policy.taskspec import parse
        from policy.taskspec.goal_diff import goal_occupancy, reconcile

        instruction = obs.get("instruction")
        spec = parse(instruction if isinstance(instruction, str) else "", ep.scene)
        parsed_count = len(spec.placements)
        self._check_act_deadline()
        goal = decode_jpeg(_view(obs, "goal", "wrist"))
        if goal is not None and self.goal_camera is not None:
            self._check_act_deadline()
            try:
                spec = reconcile(spec, goal_occupancy(goal, self.goal_camera, ep.scene.fixture), ep.scene)
                if parsed_count == 0 and spec.placements:
                    _log(f"{ep.episode_id} step {step}: parse gave 0 placements; "
                         f"built {len(spec.placements)} from goal_occupancy "
                         f"[{', '.join(f'{p.part_track_id}->{p.seat or p.on}' for p in spec.placements)}]")
            except Exception as exc:  # noqa: BLE001
                _log(f"goal cross-check failed: {exc!r}")
        if ep.wrist_fallback is not None and self._retry_wrist_only(ep, spec):
            return
        ep.spec = spec
        fixture, parts = ep.scene.fixture, ep.scene.parts
        _log(f"{ep.episode_id} step {step}: fixture ({fixture.position[0]:.3f}, {fixture.position[1]:.3f}) "
             f"yaw {fixture.yaw:.3f} conf {fixture.confidence:.2f}; "
             f"{sum(p.kit is not None for p in parts)}/{len(parts)} parts classified; "
             f"{len(spec.placements)} placements "
             f"[{', '.join(f'{p.part_track_id}->{p.seat or p.on}' for p in spec.placements)}] "
             f"conf {spec.confidence:.2f}; goal {'ok' if goal is not None else 'missing'}")

    def _retry_wrist_only(self, ep: EpisodeContext, spec: TaskSpec) -> bool:
        from policy.perception.parts import detect_parts

        assert ep.scene is not None and ep.wrist_fallback is not None
        bound = [part for p in spec.placements if (part := ep.scene.part(p.part_track_id)) is not None]
        if not bound or any(part.kit is not None for part in bound):
            ep.wrist_fallback = None
            return False
        self._check_act_deadline()
        wrist, camera, step = ep.wrist_fallback
        ep.wrist_fallback = None
        parts = list(ep.scene.parts)
        wrist_parts = detect_parts(wrist, camera, step)
        pairs = sorted((math.dist(side.position[:2], wrist_part.position[:2]), i, j)
                       for i, side in enumerate(parts) for j, wrist_part in enumerate(wrist_parts))
        matched_side: set[int] = set()
        matched_wrist: set[int] = set()
        bound_ids = {part.track_id for part in bound}
        retried: set[str] = set()
        for distance, i, j in pairs:
            if distance > LOOK_ASSOCIATION_M:
                break
            if i in matched_side or j in matched_wrist:
                continue
            matched_side.add(i)
            matched_wrist.add(j)
            side = parts[i]
            if side.track_id in bound_ids:
                parts[i] = replace(wrist_parts[j], track_id=side.track_id, in_seat=side.in_seat)
                retried.add(side.track_id)
        if not retried:
            return False
        ep.inspected.difference_update(retried)
        ep.coarse_parts = tuple(parts)
        ep.scene = replace(ep.scene, parts=ep.coarse_parts)
        return True

    # ------------------------------------------------------------- control

    def _plan(self, ep: EpisodeContext, observed_gripper: float | None) -> list[Any]:
        if ep.controller is None or ep.scene is None or ep.spec is None or not ep.spec.placements:
            return []
        return ep.controller.plan(ep.scene, ep.spec, tuple(float(v) for v in self.state.target),
                                  self.state.gripper, observed_gripper=observed_gripper)
