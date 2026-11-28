"""B24: TeamPolicy contract: never raises, well-formed holds, per-episode caching/reset, exact target tracking."""
from __future__ import annotations

import base64
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:  # the starter SDK package lives in rc_sdk/rc_sdk
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy import entry  # noqa: E402
from policy.common.config import HOME_Q, MAX_CHUNK, MAX_JOINT_STEP_RAD, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, StartState, TaskSpec  # noqa: E402
from policy.config import ACT_BUDGET_RESERVE_S, ACT_BUDGET_S, ACT_CALL_LIMIT_S, ACT_STEP0_LIMIT_S  # noqa: E402
from policy.entry import EpisodeContext, TeamPolicy  # noqa: E402
from policy.entry_config import FIXTURE_RETRY_STEPS  # noqa: E402

SAMPLE_DIR = ROOT / "scripts" / "sample_obs"
VIEWS = ("wrist", "left", "right")


def _jpeg(name: str) -> str:
    return base64.b64encode((SAMPLE_DIR / f"{name}.jpg").read_bytes()).decode()


def sample_obs(step: int = 0, episode_id: str = "ep-0") -> dict:
    return {
        "schema_version": 3, "episode_id": episode_id, "step": step, "task_id": "bolt_to_tray",
        "instruction": "Move the bolt to the tray.",
        "images": {v: _jpeg(v) for v in VIEWS},
        "goal": {v: _jpeg(f"goal-{v}") for v in VIEWS},
        "proprio": {"joint_pos": list(HOME_Q), "joint_vel": [0.0] * 6, "gripper": 0.9968,
                    "ee_pos": [0.8906, -0.0078, 0.2016], "ee_quat": [-0.0289, -0.6302, 0.7751, 0.0355]},
    }


def assert_well_formed(action: dict) -> None:
    """The runner's action rules (scripts/selftest.py local_check_action), without any clamping allowed."""
    if action["type"] == "action_chunk":
        assert set(action) <= {"type", "actions", "chunk_len"}
        items = action["actions"]
        assert 1 <= len(items) <= 16 and action.get("chunk_len", len(items)) == len(items)
    else:
        items = [action]
    for item in items:
        assert set(item) == {"type", "values", "gripper"} and item["type"] == "joint_delta"
        assert len(item["values"]) == 6
        assert all(type(v) is float and math.isfinite(v) and abs(v) <= MAX_JOINT_STEP_RAD for v in item["values"])
        assert type(item["gripper"]) is float and 0.0 <= item["gripper"] <= 1.0


def is_hold(action: dict) -> bool:
    return action["type"] == "joint_delta" and action["values"] == [0.0] * 6


# ------------------------------------------------------------------------- no mujoco needed

def test_unloaded_policy_holds() -> None:
    action = TeamPolicy().act(sample_obs())
    assert_well_formed(action)
    assert is_hold(action) and action["gripper"] == 1.0


@pytest.mark.parametrize("obs", [None, {}, {"episode_id": "x"}, {"episode_id": "x", "step": "zero"},
                                 {"episode_id": "x", "step": -3, "proprio": "bad"}])
def test_garbage_requests_hold(obs) -> None:
    action = TeamPolicy().act(obs)
    assert_well_formed(action)
    assert is_hold(action)


# --------------------------------------------------------------------------- loaded policy

@pytest.fixture(scope="module")
def policy() -> TeamPolicy:
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    p = TeamPolicy()
    t0 = time.perf_counter()
    p.load()
    print(f"\n[test_entry] load() {time.perf_counter() - t0:.2f} s")
    return p


def _fuzz_cases() -> list[tuple[str, dict]]:
    cases = []
    obs = sample_obs(episode_id="fz-badjpeg")
    obs["images"]["wrist"] = "/9j/" + "A" * 400
    cases.append(("bad jpeg", obs))
    obs = sample_obs(episode_id="fz-notb64")
    obs["images"]["wrist"] = "not base64 at all !!"
    cases.append(("not base64", obs))
    obs = sample_obs(episode_id="fz-noview")
    del obs["images"]["wrist"]
    cases.append(("missing wrist view", obs))
    obs = sample_obs(episode_id="fz-nogoal")
    del obs["goal"]
    cases.append(("missing goal", obs))
    obs = sample_obs(episode_id="fz-noimages")
    obs["images"] = None
    cases.append(("images None", obs))
    obs = sample_obs(episode_id="fz-nan")
    obs["proprio"]["joint_pos"] = [float("nan")] * 6
    cases.append(("NaN proprio", obs))
    obs = sample_obs(episode_id="fz-extreme")
    obs["proprio"]["joint_pos"] = [1e9, -1e9, 50.0, -50.0, 1e-300, float("inf")]
    obs["proprio"]["gripper"] = 7.0
    cases.append(("extreme proprio", obs))
    obs = sample_obs(episode_id="fz-finite-extreme")
    obs["proprio"]["joint_pos"] = [1e100] * 6
    cases.append(("finite out-of-range proprio", obs))
    obs = sample_obs(episode_id="fz-short")
    obs["proprio"]["joint_pos"] = [0.0, 1.0]
    cases.append(("short proprio", obs))
    obs = sample_obs(episode_id="fz-noinstr")
    obs["instruction"] = ""
    cases.append(("empty instruction", obs))
    obs = sample_obs(episode_id="fz-instrtype")
    obs["instruction"] = 12345
    cases.append(("non-string instruction", obs))
    obs = sample_obs(episode_id="fz-junk")
    obs["instruction"] = "\x00￿" * 500
    cases.append(("junk instruction", obs))
    return cases


@pytest.mark.parametrize("label,obs", _fuzz_cases(), ids=[c[0] for c in _fuzz_cases()])
def test_fuzzed_observations_give_well_formed_actions(policy: TeamPolicy, label: str, obs: dict) -> None:
    for step in (0, 1, 2):
        assert_well_formed(policy.act(dict(obs, step=step)))


def test_out_of_range_step_holds(policy: TeamPolicy) -> None:
    assert is_hold(policy.act(sample_obs(10**12, "bad-step")))


def test_repeated_step_returns_identical_action(policy: TeamPolicy) -> None:
    first = policy.act(sample_obs(0, "rep-1"))
    again = policy.act(sample_obs(0, "rep-1"))
    assert again == first
    nxt = policy.act(sample_obs(1, "rep-1"))
    assert policy.act(sample_obs(1, "rep-1")) == nxt
    assert policy.act(sample_obs(0, "rep-1")) == first


def test_new_episode_resets_state(policy: TeamPolicy) -> None:
    policy.act(sample_obs(0, "reset-a"))
    ctx_a = policy.episode
    policy.state.tracker.apply([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    policy.state.gripper = 0.2
    policy.act(sample_obs(0, "reset-b"))
    assert policy.episode is not ctx_a and policy.episode.episode_id == "reset-b"
    assert policy.state.episode_id == "reset-b"
    assert list(policy.state.target) == pytest.approx(list(HOME_Q), abs=1e-12) and policy.state.gripper == 1.0


def test_goal_camera_matches_home_pose(policy: TeamPolicy) -> None:
    pose = policy.kin.wrist_camera(HOME_Q)
    assert policy.goal_camera.position.tolist() == pytest.approx(pose.position.tolist())
    assert policy.goal_camera.rotation.ravel().tolist() == pytest.approx(pose.rotation.ravel().tolist())


class _ScriptedController:
    """Returns a fixed chunk; stands in for the real controller to exercise tracking and chunking."""

    chunk = [{"type": "joint_delta", "values": [0.01, -0.02, 0.5, 0.0, 0.0, float(i)], "gripper": 0.5}
             for i in range(3)]

    def plan(self, scene, spec, target_q, gripper, *, observed_gripper):
        return self.chunk


@pytest.fixture
def detected_fixture(monkeypatch: pytest.MonkeyPatch) -> FixtureEstimate:
    fixture = FixtureEstimate((0.58, 0.04, TABLE_Z_M), -1.3)
    monkeypatch.setattr("policy.perception.fixture.estimate_fixture", lambda *_: fixture)
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_, **__: [])
    return fixture


def test_primary_fixture_estimate_is_used(
    policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch, detected_fixture: FixtureEstimate,
) -> None:
    learned = FixtureEstimate((0.585, 0.04, TABLE_Z_M), -1.32)
    monkeypatch.setattr(policy, "fixture_estimator", SimpleNamespace(estimate=lambda *_: learned))
    detected = []
    monkeypatch.setattr("policy.perception.parts.detect_parts",
                        lambda *_, **views: detected.append(views["fixture"]) or [])
    assert_well_formed(policy.act(sample_obs(0, "learned-primary")))
    assert policy.episode.scene.fixture == learned
    assert detected == [learned]


def test_missing_learned_fixture_weights_use_classical(
    policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch, detected_fixture: FixtureEstimate, tmp_path: Path,
) -> None:
    from policy.entry import _load_learned_fixture

    (tmp_path / "model.safetensors").touch()
    estimator = _load_learned_fixture(tmp_path)
    assert estimator is None
    monkeypatch.setattr(policy, "fixture_estimator", estimator)
    assert_well_formed(policy.act(sample_obs(0, "learned-missing")))
    assert policy.episode.scene.fixture == detected_fixture


def test_learned_fixture_error_uses_classical(
    policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch, detected_fixture: FixtureEstimate,
) -> None:
    def estimate(*_):
        raise RuntimeError("fixture inference failed")

    monkeypatch.setattr(policy, "fixture_estimator", SimpleNamespace(estimate=estimate))
    assert_well_formed(policy.act(sample_obs(0, "learned-error")))
    assert policy.episode.scene.fixture == detected_fixture


@pytest.mark.parametrize(("dx", "yaw_offset"), [(0.011, 0.0), (0.0, math.radians(5.1))])
def test_fixture_disagreement_waits_for_safe_relook(
    policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch, detected_fixture: FixtureEstimate,
    dx: float, yaw_offset: float,
) -> None:
    from policy.entry_config import FIXTURE_RETRY_STEPS, LOOK_SETTLE_STEPS
    from policy.safety import joint_delta

    disagreement = FixtureEstimate((0.58 + dx, 0.04, TABLE_Z_M), -1.3 + yaw_offset)
    learned = FixtureEstimate((0.585, 0.04, TABLE_Z_M), -1.31)
    estimates = iter((disagreement, learned))
    monkeypatch.setattr(policy, "fixture_estimator", SimpleNamespace(estimate=lambda *_: next(estimates)))
    monkeypatch.setattr("policy.perception.fixture.bright_top_face", lambda wrist: wrist[..., 0])
    detected = []
    part = PartEstimate("side", "nut_m30", (0.6, 0.03, TABLE_Z_M), (1., 0., 0., 0.))
    initial_only = PartEstimate("side", "bolt_m16x50", (0.50, -0.20, TABLE_Z_M), (1., 0., 0., 0.))

    def detect(_wrist, _camera, step, **views):
        detected.append((step, views["fixture"]))
        return [part, initial_only] if step == 0 else [part]

    monkeypatch.setattr("policy.perception.parts.detect_parts", detect)

    def look(ep, xy, height):
        ep.look_actions.append(joint_delta([0.01, 0, 0, 0, 0, 0], 1.0))
        return True

    monkeypatch.setattr(policy, "_queue_look", look)
    obs = sample_obs(0, f"learned-disagree-{dx}-{yaw_offset}")
    assert not is_hold(policy.act(obs))
    assert policy.episode.fixture_looks == 1
    assert policy.episode.scene is None and policy.episode.spec is None
    assert not policy.episode.coarse_parts
    assert not detected
    assert is_hold(policy.act(dict(obs, step=1)))
    recovered_step = max(FIXTURE_RETRY_STEPS, 1 + LOOK_SETTLE_STEPS)
    assert_well_formed(policy.act(dict(obs, step=recovered_step)))
    assert policy.episode.scene.fixture == learned
    assert [(p.track_id, p.part_id) for p in policy.episode.scene.parts] == [
        (part.track_id, part.part_id), ("initial_side", initial_only.part_id),
    ]
    assert detected == [(recovered_step, learned), (0, learned)]


def test_real_controller_plans_from_grounded_scene(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.controller import Controller

    part = PartEstimate("detected-bolt", "bolt_m24x70", (0.52, -0.25, -0.173),
                        (1.0, 0.0, 0.0, 0.0), StartState.LYING)
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_, **__: [part])
    plan = Controller.plan

    def check_plan(controller, scene, spec, target_q, gripper, *, observed_gripper):
        assert controller.kin is policy.kin
        assert scene.fixture == detected_fixture and scene.parts == (part,)
        assert [(p.part_track_id, p.seat) for p in spec.placements] == [(part.track_id, "tray")]
        assert target_q == HOME_Q
        assert gripper == 1.0 and observed_gripper == 0.42
        return plan(controller, scene, spec, target_q, gripper, observed_gripper=observed_gripper)

    monkeypatch.setattr(Controller, "plan", check_plan)
    obs = sample_obs(0, "grounded")
    obs["proprio"]["joint_pos"][0] += 0.01
    obs["proprio"]["gripper"] = 0.42
    action = policy.act(obs)
    assert_well_formed(action)
    assert action["type"] == "action_chunk"
    assert any(any(a["values"]) for a in action["actions"])
    assert policy.act(obs) == action


def test_controller_chunks_are_clamped_and_tracked(policy: TeamPolicy, detected_fixture: FixtureEstimate) -> None:
    from policy.episode import TargetTracker

    policy.act(sample_obs(0, "track"))
    ep = policy.episode
    if ep.spec is None or not ep.spec.placements:
        pytest.skip("sample scene parsed to no placements; controller is not called")
    ep.controller = _ScriptedController()
    action = policy.act(sample_obs(1, "track"))
    assert_well_formed(action)
    assert action["type"] == "action_chunk" and len(action["actions"]) == 3
    assert policy.act(sample_obs(1, "track")) == action          # cached, not re-applied
    policy.act(sample_obs(4, "track"))                           # the chunk ran on steps 1-3
    replay = TargetTracker(policy.kin)
    for a in action["actions"]:
        replay.apply(a["values"])
    assert list(policy.state.target) == pytest.approx(list(replay.target), abs=1e-12)
    assert policy.state.gripper == 0.5


def test_malformed_controller_output_holds(policy: TeamPolicy, detected_fixture: FixtureEstimate) -> None:
    class Bad:
        def plan(self, *args, **kwargs):
            return [{"type": "joint_delta", "values": [float("nan")] * 6, "gripper": 1.0}]

    policy.act(sample_obs(0, "bad-ctrl"))
    policy.episode.look_actions.clear()
    policy.episode.far_survey_pending = False
    policy.episode.far_surveyed = True
    policy.episode.controller = Bad()
    action = policy.act(sample_obs(1, "bad-ctrl"))
    assert_well_formed(action)
    assert is_hold(action)


def test_perception_failure_is_cached(policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args):
        raise RuntimeError("perception failed")

    monkeypatch.setattr(policy, "_perceive", fail)
    obs = sample_obs(0, "perception-error")
    action = policy.act(obs)
    assert_well_formed(action)
    assert is_hold(action)
    assert policy.state._cache[("perception-error", 0)] == action
    assert policy.act(obs) == action


@pytest.mark.parametrize("learned", [False, True], ids=["classical", "learned"])
def test_step_zero_deadline_skips_remaining_perception(
    policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch, learned: bool, detected_fixture: FixtureEstimate,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(entry, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    estimate_s = (ACT_STEP0_LIMIT_S + ACT_CALL_LIMIT_S) / 2

    def slow_fixture(*args):
        clock.now += estimate_s
        return detected_fixture

    steps_detected = []

    def detect_parts(_wrist, _camera, step, *, left_bgr, right_bgr, fixture):
        assert left_bgr is not None and right_bgr is not None
        steps_detected.append(step)
        return []

    if learned:
        monkeypatch.setattr(policy, "fixture_estimator", SimpleNamespace(estimate=slow_fixture))
    else:
        monkeypatch.setattr("policy.perception.fixture.estimate_fixture", slow_fixture)
    monkeypatch.setattr("policy.perception.parts.detect_parts", detect_parts)

    episode_id = f"step-zero-deadline-{learned}"
    obs = sample_obs(0, episode_id)
    action = policy.act(obs)
    assert_well_formed(action)
    assert is_hold(action)
    assert policy.act(obs) == action
    assert steps_detected == []

    assert_well_formed(policy.act(dict(obs, step=1, images={})))
    assert steps_detected == [0]


def test_always_slow_classical_fixture_resumes_at_parts(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(entry, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    estimate_s = ACT_CALL_LIMIT_S + 0.25

    def slow_fixture(*args):
        clock.now += estimate_s
        return detected_fixture

    parts_steps = []

    def detect_parts(_wrist, _camera, step, **views):
        parts_steps.append((step, views.get("fixture"), "left_bgr" in views and "right_bgr" in views))
        return []

    monkeypatch.setattr("policy.perception.fixture.estimate_fixture", slow_fixture)
    monkeypatch.setattr("policy.perception.parts.detect_parts", detect_parts)

    obs = sample_obs(episode_id="slow-stage")
    action = policy.act(obs)
    assert_well_formed(action)
    assert is_hold(action)
    assert not parts_steps
    assert policy.episode.scene is None

    assert_well_formed(policy.act(dict(obs, step=1, images={})))
    assert parts_steps == [(0, detected_fixture, True)]
    assert policy.episode.act_s == estimate_s
    assert policy.episode.scene.fixture == detected_fixture
    assert policy.episode.spec is not None or policy.episode.far_survey_pending


def test_deferred_learned_fixture_falls_back_to_classical(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(entry, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    estimate_s = ACT_CALL_LIMIT_S + 0.25

    def slow_fixture(*_):
        clock.now += estimate_s

    monkeypatch.setattr(policy, "fixture_estimator", SimpleNamespace(estimate=slow_fixture))
    classical = iter((None, detected_fixture))
    monkeypatch.setattr("policy.perception.fixture.estimate_fixture", lambda *_: next(classical))
    monkeypatch.setattr(policy, "_recover_fixture", lambda *_: None)
    obs = sample_obs(0, "deferred-learned")
    action = policy.act(obs)
    assert_well_formed(action)
    assert is_hold(action)
    assert policy.episode.scene is None
    assert_well_formed(policy.act(dict(obs, step=1)))
    assert policy.episode.scene is None

    assert_well_formed(policy.act(dict(obs, step=FIXTURE_RETRY_STEPS)))
    assert policy.episode.act_s == estimate_s
    assert policy.episode.scene.fixture == detected_fixture
    assert policy.episode.spec is not None or policy.episode.far_survey_pending


def test_cumulative_budget_uses_hold_chunks_and_resets(policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(entry, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    seen = []

    def survey(ep, obs, step):
        seen.append(ep.episode_id)
        clock.now += 0.75

    monkeypatch.setattr(policy, "_survey", survey)
    move = {"type": "joint_delta", "values": [0.01] + [0.0] * 5, "gripper": 0.4}
    monkeypatch.setattr(policy, "_plan", lambda *_: [move])
    obs = sample_obs(episode_id="cumulative-budget")
    n = math.ceil((ACT_BUDGET_S - ACT_BUDGET_RESERVE_S) / 0.75)
    for step in range(n):
        assert policy.act(dict(obs, step=step)) == move
    assert policy.episode.act_s == n * 0.75

    guarded = policy.act(dict(obs, step=n))
    assert_well_formed(guarded)
    assert guarded["type"] == "action_chunk" and len(guarded["actions"]) == MAX_CHUNK
    assert all(is_hold(action) and action["gripper"] == 0.4 for action in guarded["actions"])
    assert policy.act(dict(obs, step=n)) == guarded
    assert policy.act(obs) == move
    assert len(seen) == n

    assert policy.act(dict(obs, episode_id="new-budget")) == move
    assert seen[-1] == "new-budget"
    assert policy.episode.act_s == 0.75


@pytest.mark.parametrize("side_resolves", [False, True], ids=["fallback", "keep-side"])
def test_wrist_only_retry_for_unclassified_bound_part(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch, side_resolves: bool,
) -> None:
    from policy.entry_config import LOOK_SETTLE_STEPS
    from policy.safety import joint_delta

    side_xy, wrist_xy = (0.65, -0.3), (0.60, -0.3)
    detections = []
    viewed = []

    def detect(_wrist, _camera, step, **side_views):
        detections.append((step, bool(side_views)))
        xy = side_xy if side_views else wrist_xy
        return [PartEstimate("p0", "", (*xy, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))]

    def classify(_wrist, _camera, xy):
        viewed.append(xy)
        part_id = "bolt_m24x70" if side_resolves or xy == wrist_xy else ""
        return PartEstimate("", part_id, (*xy, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))

    def look(ep, _xy, _height):
        ep.look_actions.append(joint_delta([0.01, 0, 0, 0, 0, 0], 1.0))
        return True

    monkeypatch.setattr("policy.perception.parts.detect_parts", detect)
    monkeypatch.setattr("policy.perception.parts_classify.classify_part", classify)
    monkeypatch.setattr(policy, "_queue_look", look)
    monkeypatch.setattr(policy, "_plan", lambda *_: [])
    obs = dict(sample_obs(episode_id=f"wrist-retry-{side_resolves}"), goal={})
    for step in range(2 * LOOK_SETTLE_STEPS + 4):
        assert_well_formed(policy.act(dict(obs, step=step)))
    assert detections == ([(0, True)] if side_resolves else [(0, True), (0, False)])
    assert viewed == ([side_xy] if side_resolves else [side_xy, wrist_xy])
    assert policy.episode.spec.placements[0].part_track_id == "p0"
    assert policy.episode.scene.part("p0").part_id == "bolt_m24x70"


def test_wrist_retry_does_not_substitute_a_longer_decoy(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.common.types import Placement, SceneEstimate, TaskSpec

    def part(track_id, x, part_id=""):
        return PartEstimate(track_id, part_id, (x, -0.3, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))

    short = part("p1", 0.55)
    longer = part("p0", 0.70)
    wrist_longer = part("p0", 0.71, "bolt_m30x100")
    scene = SceneEstimate(detected_fixture, (longer, short))
    ep = entry.EpisodeContext("short-bolt", scene=scene, inspected={"p0", "p1"},
                              coarse_parts=scene.parts, wrist_fallback=(None, None, 0))
    spec = TaskSpec(placements=(Placement(part_track_id="p1", seat="tray"),))
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_: [wrist_longer])

    assert not policy._retry_wrist_only(ep, spec)
    assert ep.scene.parts == (longer, short)
    assert ep.wrist_fallback is None


@pytest.mark.parametrize("slow_first", [False, True], ids=["normal", "slow-first"])
def test_close_looks_rebind_to_classified_track(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch, slow_first: bool,
) -> None:
    from policy.entry_config import LOOK_SETTLE_STEPS
    from policy.safety import joint_delta

    coarse = [PartEstimate(f"p{i}", "", (x, -0.3, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))
              for i, x in enumerate((0.55, 0.65))]
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_, **__: coarse)
    classes = iter(("washer_m33", "bolt_m24x70"))
    viewed = []
    clock = SimpleNamespace(now=0.0)
    if slow_first:
        monkeypatch.setattr(entry, "time", SimpleNamespace(perf_counter=lambda: clock.now))

    def classify(wrist, camera, xy):
        viewed.append(xy)
        if slow_first and len(viewed) == 1:
            clock.now += ACT_CALL_LIMIT_S + 0.25
        return PartEstimate("", next(classes), (*xy, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))

    def look(ep, xy, height):
        ep.look_actions.append(joint_delta([0.01, 0, 0, 0, 0, 0], 1.0))
        return True

    monkeypatch.setattr("policy.perception.parts_classify.classify_part", classify)
    monkeypatch.setattr(policy, "_queue_look", look)
    obs = sample_obs(0, f"look-rebind-{slow_first}")
    action = policy.act(obs)
    assert not is_hold(action)
    assert policy.act(obs) == action and not viewed
    assert is_hold(policy.act(dict(obs, step=1))) and not viewed
    second_look = 1 + LOOK_SETTLE_STEPS
    if slow_first:
        assert is_hold(policy.act(dict(obs, step=second_look)))
        second_look += 1
    assert not is_hold(policy.act(dict(obs, step=second_look)))
    assert policy.episode.spec is None
    assert_well_formed(policy.act(dict(obs, step=second_look + 1 + LOOK_SETTLE_STEPS)))
    assert viewed == [p.position[:2] for p in coarse]
    assert policy.episode.scene.part("p1").part_id == "bolt_m24x70"
    assert policy.episode.spec.placements[0].part_track_id == "p1"


@pytest.mark.parametrize("views", ["both", "missing", "invalid"])
def test_coarse_perception_passes_valid_side_views_once(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch, views: str,
) -> None:
    obs = sample_obs()
    if views != "both":
        for role in ("left", "right"):
            if views == "missing":
                del obs["images"][role]
            else:
                obs["images"][role] = "bad jpeg"
    captured = []
    part = PartEstimate("side", "", (0.6, 0.03, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))

    def detect(*args, **kwargs):
        captured.append(kwargs)
        return [part]

    monkeypatch.setattr("policy.perception.parts.detect_parts", detect)
    ep = EpisodeContext("side-views")
    policy._perceive(ep, obs)
    policy._perceive(ep, obs)
    assert len(captured) == 1
    assert ep.scene.parts == (part,)
    if views == "both":
        assert captured[0]["left_bgr"].ndim == captured[0]["right_bgr"].ndim == 3
        assert captured[0]["fixture"] is detected_fixture
    else:
        assert not captured[0]


@pytest.mark.parametrize("classified", ["match", "unknown", "wrong_size", "deferred"])
def test_laid_bolt_refresh_requires_a_matching_lying_part(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch, classified: str,
) -> None:
    from policy.controller import Controller

    controller = Controller(policy.kin)
    xy = (0.50, -0.25)
    controller.state.bolt_laid_xy = xy
    initial = PartEstimate("bolt", "bolt_m16x50", (0.6, -0.3, TABLE_Z_M), (1., 0., 0., 0.), StartState.ON_HEAD)
    ep = EpisodeContext("laid-bolt", controller, SceneEstimate(detected_fixture, (initial,)),
                        TaskSpec((Placement("bolt", "bore_m16"),)))
    obs = sample_obs()
    monkeypatch.setattr(policy, "_queue_look", lambda *_: True)
    assert not policy._survey_moved_part(ep, obs, 0)
    assert ep.look_part.position[:2] == xy
    ep.look_ready_step = 2
    assert policy._survey_moved_part(ep, obs, 1)
    if classified == "deferred":
        monkeypatch.setattr(policy, "_act_deadline", -math.inf)
        with pytest.raises(entry._ActBudgetExceeded):
            policy._survey_moved_part(ep, obs, 2)
        assert ep.look_part is not None and controller.bolt_regrasp_xy == xy
        monkeypatch.setattr(policy, "_act_deadline", math.inf)
    part_id = {"unknown": "", "wrong_size": "bolt_m24x70"}.get(classified, initial.part_id)
    lying = PartEstimate("", part_id, (*xy, TABLE_Z_M), initial.orientation, StartState.LYING)
    monkeypatch.setattr("policy.perception.parts_classify.classify_part", lambda *_: lying)
    assert not policy._survey_moved_part(ep, obs, 2)
    if classified in {"match", "deferred"}:
        assert controller.bolt_regrasp_xy is None
        assert ep.scene.part("bolt").position[:2] == xy
    else:
        assert controller.bolt_regrasp_xy == xy
        assert ep.scene.part("bolt") == initial


@pytest.mark.parametrize("classified", ["flat", "on_edge", "missing", "rechecked"])
def test_toppled_nut_refresh_replaces_stale_pose(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch, classified: str,
) -> None:
    from policy.controller import Controller

    controller = Controller(policy.kin)
    xy = (0.50, -0.25)
    controller.state.nut_toppled_xy = xy
    initial = PartEstimate("nut", "nut_m30", (0.51, -0.27, TABLE_Z_M), (1., 0., 0., 0.), StartState.ON_EDGE)
    ep = EpisodeContext("toppled-nut", controller, SceneEstimate(detected_fixture, (initial,)),
                        TaskSpec((Placement("nut", "hex_m30"),)))
    obs = sample_obs()
    monkeypatch.setattr(policy, "_queue_look", lambda *_: True)
    assert not policy._survey_moved_part(ep, obs, 0)
    assert ep.look_part.position[:2] == xy
    state = StartState.ON_EDGE if classified == "on_edge" else StartState.FLAT
    fresh = PartEstimate("", initial.part_id, (*xy, TABLE_Z_M), initial.orientation, state)
    missing = PartEstimate("", "", (*xy, TABLE_Z_M), initial.orientation, state)
    results = iter((missing, fresh) if classified == "rechecked" else
                   (missing, missing) if classified == "missing" else (fresh,))
    monkeypatch.setattr("policy.perception.parts_classify.classify_part", lambda *_: next(results))
    if classified in {"missing", "rechecked"}:
        assert policy._survey_moved_part(ep, obs, 1)
        assert controller.nut_refresh_xy == xy and ep.look_part.position[:2] == xy
        monkeypatch.setattr(policy, "_queue_look", lambda *_: pytest.fail("must recheck without another move"))
        assert not policy._survey_moved_part(ep, dict(obs, step=2), 2)
    else:
        assert not policy._survey_moved_part(ep, obs, 1)
    if classified == "missing":
        assert ep.scene.part("nut") == initial
        assert controller.nut_refresh_xy == xy
    else:
        assert ep.scene.part("nut").position[:2] == xy
        assert ep.scene.part("nut").start_state == state
        assert controller.nut_refresh_xy is None


def test_pocket_grasp_waits_for_a_fresh_camera_pose(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.common.types import Placement, SceneEstimate, TaskSpec
    from policy.entry_config import LOOK_SETTLE_STEPS
    from policy.safety import joint_delta

    old = PartEstimate("p0", "nut_m30", (0.6, -0.3, TABLE_Z_M), (0.5, 0.5, 0.5, 0.5), StartState.ON_EDGE)
    landing_xy = (0.64, -0.3)
    flat = PartEstimate("", old.part_id, (*landing_xy, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0), StartState.FLAT)
    obs = sample_obs(10, "pocket-refresh")
    policy._start_or_continue(obs)
    ep = policy.episode
    ep.scene = SceneEstimate(detected_fixture, (old,))
    ep.spec = TaskSpec((Placement(old.track_id, "hex_m30"),))
    ep.controller.state.pocket_refresh = (ep.scene.step, landing_xy)
    seen = []

    def look(context, xy, height):
        assert xy == landing_xy
        context.look_actions.append(joint_delta([0.01, 0, 0, 0, 0, 0], 1.0))
        return True

    def classify(wrist, camera, xy):
        assert xy == landing_xy
        return flat

    def plan(context, gripper):
        seen.append(context.scene.part(old.track_id))
        return []

    monkeypatch.setattr(policy, "_queue_look", look)
    monkeypatch.setattr("policy.perception.parts_classify.classify_part", classify)
    monkeypatch.setattr(policy, "_plan", plan)
    assert not is_hold(policy.act(obs))
    assert is_hold(policy.act(dict(obs, step=11)))
    assert not seen
    fresh_step = 11 + LOOK_SETTLE_STEPS
    assert is_hold(policy.act(dict(obs, step=fresh_step)))
    assert ep.scene.step == fresh_step
    assert len(seen) == 1 and seen[0].position == flat.position and seen[0].start_state == StartState.FLAT


def test_pocket_grasp_reacquires_a_nut_that_slid_past_the_landing_prior(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from policy.common.types import Placement, SceneEstimate, TaskSpec
    from policy.controller.grasp import topple_push
    from policy.entry_config import LOOK_ASSOCIATION_M

    old = PartEstimate("p0", "nut_m24", (0.6, -0.3, TABLE_Z_M), (0.5, 0.5, 0.5, 0.5), StartState.ON_EDGE)
    _, push_end, _ = topple_push(old, old.kit, policy.controller_params)
    landing_xy = (0.62875, -0.3)
    flat = replace(old, track_id="", position=(float(push_end[0]) + 0.02, float(push_end[1]), TABLE_Z_M),
                   orientation=(1.0, 0.0, 0.0, 0.0), start_state=StartState.FLAT)
    assert math.dist(flat.position[:2], landing_xy) > LOOK_ASSOCIATION_M
    obs = sample_obs(10, "pocket-refresh-slide")
    policy._start_or_continue(obs)
    ep = policy.episode
    ep.scene = SceneEstimate(detected_fixture, (old,))
    ep.spec = TaskSpec((Placement(old.track_id, "hex_m24"),))
    ep.controller.state.pocket_refresh = (ep.scene.step, landing_xy)
    ep.pocket_look_started = True
    searched = []
    planned = []

    def classify(wrist, camera, xy):
        searched.append(tuple(xy))
        return flat

    monkeypatch.setattr("policy.perception.parts_classify.classify_part", classify)
    monkeypatch.setattr(policy, "_plan", lambda context, _: planned.append(context.scene) or [])
    assert is_hold(policy.act(obs))
    assert searched == [landing_xy, old.position[:2]]
    assert not planned
    assert is_hold(policy.act(dict(obs, step=11)))
    assert searched[-1] == tuple(push_end[:2])
    assert len(planned) == 1 and planned[0].step == 11
    assert planned[0].part(old.track_id) == replace(flat, track_id=old.track_id)


def test_fixture_recovery_retries_after_wrist_move(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.entry_config import FIXTURE_RETRY_STEPS, LOOK_SETTLE_STEPS
    from policy.safety import joint_delta

    cameras = []

    def estimate(wrist, camera):
        cameras.append(camera.position.copy())
        return detected_fixture if len(cameras) == 2 else None

    def look(ep, xy, height):
        ep.look_actions.append(joint_delta([0.01, 0, 0, 0, 0, 0], 1.0))
        return True

    monkeypatch.setattr("policy.perception.fixture.estimate_fixture", estimate)
    monkeypatch.setattr("policy.perception.fixture.bright_top_face", lambda wrist: wrist[..., 0])
    monkeypatch.setattr(policy, "_queue_look", look)
    obs = sample_obs(0, "fixture-retry")
    assert not is_hold(policy.act(obs)) and policy.episode.scene is None
    assert is_hold(policy.act(dict(obs, step=1))) and len(cameras) == 1
    obs["proprio"]["joint_pos"][0] += 0.01
    assert_well_formed(policy.act(dict(obs, step=max(FIXTURE_RETRY_STEPS, 1 + LOOK_SETTLE_STEPS))))
    assert len(cameras) == 2 and list(cameras[0]) != list(cameras[1])
    assert policy.episode.scene.fixture == detected_fixture


def test_survey_path_respects_motion_limits_and_eases_to_rest(policy: TeamPolicy) -> None:
    import numpy as np

    from policy.common.config import CONTROL_HZ, ELBOW_INDEX
    from policy.config import DEFAULT_PARAMS
    from policy.entry import EpisodeContext
    from policy.entry_config import FIXTURE_LOOK_HEIGHT_M
    from policy.safety import FLANGE_SPEED_PLAN_MPS, J1_RANGE, J3_RANGE, SAFETY_BOX_MARGIN_M, SAFETY_JOINT_MARGIN_RAD

    ep = EpisodeContext("safe-look")
    policy.state.begin_step(ep.episode_id, 0)
    q = policy.state.target.copy()
    assert policy._queue_look(ep, (0.58, 0.04), FIXTURE_LOOK_HEIGHT_M)
    steps = []
    for action in ep.look_actions:
        delta = np.array(action["values"])
        next_q = q + delta
        assert np.max(np.abs(delta)) <= DEFAULT_PARAMS.max_joint_step_rad
        assert (np.linalg.norm(policy.kin.flange_position(next_q) - policy.kin.flange_position(q))
                * CONTROL_HZ <= FLANGE_SPEED_PLAN_MPS)
        for index, (lo, hi) in ((0, J1_RANGE), (ELBOW_INDEX, J3_RANGE)):
            assert lo + SAFETY_JOINT_MARGIN_RAD <= next_q[index] <= hi - SAFETY_JOINT_MARGIN_RAD
        assert policy.kin.safety_box_margin(next_q) >= SAFETY_BOX_MARGIN_M
        steps.append(float(np.max(np.abs(delta))))
        q = next_q
    assert 0 < steps[0] < max(steps) / 10
    assert 0 < steps[-1] < steps[-2] < max(steps)


@pytest.mark.parametrize("limit", ["joint", "box"])
def test_survey_rejects_unsafe_path_without_queueing(
    policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch, limit: str,
) -> None:
    from types import SimpleNamespace

    from policy.common.config import ELBOW_INDEX
    from policy.entry import EpisodeContext
    from policy.entry_config import FIXTURE_LOOK_HEIGHT_M
    from policy.safety import J3_RANGE, SAFETY_BOX_MARGIN_M, SAFETY_JOINT_MARGIN_RAD

    ep = EpisodeContext("unsafe-look")
    policy.state.begin_step(ep.episode_id, 0)
    start = policy.state.target.copy()
    end = start.copy()
    end[0] += 0.1
    if limit == "joint":
        end[ELBOW_INDEX] = J3_RANGE[1] - SAFETY_JOINT_MARGIN_RAD / 2
    else:
        box_margin = policy.kin.safety_box_margin
        monkeypatch.setattr(policy.kin, "safety_box_margin",
                            lambda q: 0.0 if start[0] + 0.04 < q[0] < start[0] + 0.06
                            else max(box_margin(q), SAFETY_BOX_MARGIN_M))
    monkeypatch.setattr(policy.kin, "look_pose", lambda *_: SimpleNamespace(ok=True, q=end))
    assert not policy._queue_look(ep, (0.58, 0.04), FIXTURE_LOOK_HEIGHT_M)
    assert not ep.look_actions


def test_survey_rejects_low_gripper_even_when_arm_clears_table(
    policy: TeamPolicy, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.entry import EpisodeContext
    from policy.entry_config import PART_LOOK_HEIGHT_M
    from policy.kinematics import CLEARANCE_MARGIN_M

    ep = EpisodeContext("low-gripper")
    policy.state.begin_step(ep.episode_id, 0)
    xy = (0.58, 0.04)
    low = policy.kin.look_pose(xy, PART_LOOK_HEIGHT_M, policy.state.target)
    assert low.ok and policy.kin.table_clearance(low.q)[0] >= CLEARANCE_MARGIN_M
    monkeypatch.setattr(policy.kin, "look_pose", lambda *_: low)
    assert not policy._queue_look(ep, xy, PART_LOOK_HEIGHT_M)
    assert not ep.look_actions


def test_step0_latency_and_steady_p95(policy: TeamPolicy) -> None:
    policy.call_s.clear()
    policy.first_call_s.clear()
    obs = [sample_obs(step, "latency") for step in range(201)]
    for o in obs:
        assert_well_formed(policy.act(o))
    step0 = policy.first_call_s[0]
    steady = sorted(list(policy.call_s)[1:])
    p95 = steady[int(0.95 * (len(steady) - 1))]
    print(f"\n[test_entry] step-0 {step0 * 1000:.1f} ms; steady p95 {p95 * 1000:.3f} ms "
          f"(median {statistics.median(steady) * 1000:.3f} ms) over {len(steady)} calls")
    assert step0 < 1.0
    assert p95 < 0.05


def test_first_call_p95_with_jpegs(policy: TeamPolicy) -> None:
    policy.first_call_s.clear()
    obs = sample_obs()
    for i in range(20):
        assert_well_formed(policy.act(dict(obs, episode_id=f"first-latency-{i}")))
    first = sorted(policy.first_call_s)
    assert len(first) == 20
    p95 = first[18]
    print(f"\n[test_entry] first-call p95 {p95 * 1000:.1f} ms over {len(first)} episodes")
    assert p95 < 1.0


def test_missing_instructed_part_checks_kind_count_size_and_metric(detected_fixture: FixtureEstimate) -> None:
    from policy.common.types import PartEstimate, SceneEstimate
    from policy.entry import _missing_instructed_part

    q = (1.0, 0.0, 0.0, 0.0)
    bolt = PartEstimate(part_id="bolt_m16x50", position=(0.55, -0.20, 0.0), orientation=q, track_id="part_0")
    nut24 = PartEstimate(part_id="nut_m24", position=(0.88, -0.10, 0.0), orientation=q, track_id="part_1")
    nut30 = PartEstimate(part_id="nut_m30", position=(0.75, -0.15, 0.0), orientation=q, track_id="part_2")
    clutter_nut = PartEstimate(part_id="nut_m16", position=(0.50, -0.10, 0.0), orientation=q, track_id="part_c")
    washer = PartEstimate(part_id="washer_m33", position=(0.60, -0.15, 0.0), orientation=q, track_id="part_3")

    scene_bolt = SceneEstimate(fixture=detected_fixture, parts=(bolt,), step=0)
    assert not _missing_instructed_part("Put the bolt in the tray.", scene_bolt)
    assert _missing_instructed_part("Put the bolt in its hole and the nut in its pocket.", scene_bolt)
    assert _missing_instructed_part("Put the larger bolt in the tray.", scene_bolt)

    # Clutter nut (task_part=False) must not satisfy an instructed nut.
    scene_bolt_clutter = SceneEstimate(fixture=detected_fixture, parts=(bolt, clutter_nut), step=0)
    assert _missing_instructed_part("Put the bolt in its hole and the nut in its pocket.", scene_bolt_clutter)

    scene_bolt_nut = SceneEstimate(fixture=detected_fixture, parts=(bolt, nut24), step=0)
    assert not _missing_instructed_part("Put the bolt in its hole and the nut in its pocket.", scene_bolt_nut)
    assert _missing_instructed_part("Put the M30 nut in its pocket.", scene_bolt_nut)
    assert _missing_instructed_part("Put the larger nut in its pocket.", scene_bolt_nut)

    scene_two_nuts = SceneEstimate(fixture=detected_fixture, parts=(nut24, nut30), step=0)
    assert not _missing_instructed_part("Put the larger nut in its pocket.", scene_two_nuts)
    assert not _missing_instructed_part("Put the M30 nut in its pocket.", scene_two_nuts)
    assert _missing_instructed_part("Put the middle-sized nut in its pocket.", scene_two_nuts)
    assert _missing_instructed_part("Put the bolt nearer the tray in the tray.", scene_bolt)
    assert _missing_instructed_part("Put the 100 mm bolt in the tray.", scene_bolt)
    assert not _missing_instructed_part("Put the 50 mm bolt in the tray.", scene_bolt)
    assert _missing_instructed_part("Put the 50 mm bolt in its hole and the other bolt in the tray.", scene_bolt)

    # `step.on` referencing the same bolt placed in step 1 must not double-count required bolts.
    scene_bolt_washer = SceneEstimate(fixture=detected_fixture, parts=(bolt, washer), step=0)
    assert not _missing_instructed_part(
        "Put the bolt in its hole, then put the washer on the bolt.", scene_bolt_washer,
    )


def test_far_survey_targets_pass_all_safety_checks_from_home(policy: TeamPolicy) -> None:
    from policy.entry import EpisodeContext
    from policy.entry_config import FAR_SURVEY_HEIGHT_M, FAR_SURVEY_TARGETS_M

    for idx, target in enumerate(FAR_SURVEY_TARGETS_M):
        ep = EpisodeContext(f"far-safe-{idx}")
        policy.state.begin_step(ep.episode_id, 0)
        assert policy._queue_look(ep, target, FAR_SURVEY_HEIGHT_M)
        assert ep.look_actions


def test_far_survey_skipped_when_instructed_parts_already_found(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.common.types import PartEstimate

    bolt = PartEstimate(part_id="bolt_m16x50", position=(0.55, -0.20, 0.0), orientation=(1.0, 0.0, 0.0, 0.0), track_id="part_0")
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_, **__: [bolt])

    obs = sample_obs(0, "far-skip")
    obs["instruction"] = "Put the bolt in the tray."
    action = policy.act(obs)
    assert_well_formed(action)
    assert not policy.episode.far_surveyed
    assert not policy.episode.far_survey_pending
    assert policy.episode.spec is not None


def test_far_survey_triggers_when_instructed_kind_missing_and_merges_dedup(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.common.types import PartEstimate

    q = (1.0, 0.0, 0.0, 0.0)
    bolt = PartEstimate(part_id="bolt_m16x50", position=(0.55, -0.20, 0.0), orientation=q, track_id="part_0")
    dup_bolt = PartEstimate(part_id="", position=(0.56, -0.21, 0.0), orientation=q, track_id="part_0")
    far_nut = PartEstimate(part_id="", position=(0.88, -0.10, 0.0), orientation=q, track_id="part_1")
    far_nut_classified = PartEstimate(part_id="nut_m24", position=(0.88, -0.10, 0.0), orientation=q, track_id="part_1")
    calls = {"n": 0}

    def fake_detect(*_args, **_kwargs):
        calls["n"] += 1
        return [bolt] if calls["n"] == 1 else [dup_bolt, far_nut]

    monkeypatch.setattr("policy.perception.parts.detect_parts", fake_detect)
    monkeypatch.setattr("policy.perception.parts_classify.classify_part", lambda *_, **__: far_nut_classified)

    obs = sample_obs(0, "far-trigger")
    obs["instruction"] = "Put the bolt in its hole and the nut in its pocket."
    action = policy.act(obs)
    assert_well_formed(action)
    assert policy.episode.far_surveyed
    assert policy.episode.far_survey_pending
    assert policy.episode.spec is None

    # Drain the far-survey look actions and settle, then trigger _scan_far_table.
    ep = policy.episode
    ep.look_actions.clear()
    ep.look_ready_step = 1
    action2 = policy.act(dict(obs, step=1))
    assert_well_formed(action2)
    assert not ep.far_survey_pending
    assert len(ep.scene.parts) == 2
    assert ep.scene.parts[1].track_id == "part_1"
    assert ep.look_part is not None and ep.look_part.track_id == "part_1"

    # Drain close-look on the discovered far nut and settle -> classify & bind.
    ep.look_actions.clear()
    ep.look_ready_step = 2
    action3 = policy.act(dict(obs, step=2))
    assert_well_formed(action3)
    assert ep.spec is not None
    assert sum(p.kit is not None for p in ep.scene.parts) == 2
