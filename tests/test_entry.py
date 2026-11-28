"""B24: TeamPolicy contract: never raises, well-formed holds, per-episode caching/reset, exact target tracking."""
from __future__ import annotations

import base64
import math
import statistics
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:  # the starter SDK package lives in rc_sdk/rc_sdk
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy.common.config import HOME_Q, MAX_JOINT_STEP_RAD, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, StartState  # noqa: E402
from policy.entry import TeamPolicy  # noqa: E402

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
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_: [])
    return fixture


def test_real_controller_plans_from_grounded_scene(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.controller import Controller

    part = PartEstimate("detected-bolt", "bolt_m24x70", (0.52, -0.25, -0.173),
                        (1.0, 0.0, 0.0, 0.0), StartState.LYING)
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_: [part])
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
    if not ep.spec.placements:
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


def test_failed_safety_check_returns_cached_hold(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy.act(sample_obs(0, "safety-failure"))
    calls = []

    def fail(*_):
        calls.append(1)
        raise ValueError("no kinematics")

    monkeypatch.setattr(policy, "_plan", lambda *_: _ScriptedController.chunk)
    monkeypatch.setattr(policy.governor, "apply", fail)
    obs = sample_obs(1, "safety-failure")
    assert is_hold(policy.act(obs))
    assert is_hold(policy.act(obs))
    assert calls == [1]


def test_malformed_controller_output_holds(policy: TeamPolicy, detected_fixture: FixtureEstimate) -> None:
    class Bad:
        def plan(self, *args, **kwargs):
            return [{"type": "joint_delta", "values": [float("nan")] * 6, "gripper": 1.0}]

    policy.act(sample_obs(0, "bad-ctrl"))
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


def test_close_looks_rebind_to_classified_track(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.entry_config import LOOK_SETTLE_STEPS
    from policy.safety import joint_delta

    coarse = [PartEstimate(f"p{i}", "", (x, -0.3, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))
              for i, x in enumerate((0.55, 0.65))]
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_: coarse)
    classes = iter(("washer_m33", "bolt_m24x70"))
    viewed = []

    def classify(wrist, camera, xy):
        viewed.append(xy)
        return PartEstimate("", next(classes), (*xy, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))

    def look(ep, xy, height):
        ep.look_actions.append(joint_delta([0.01, 0, 0, 0, 0, 0], 1.0))
        return True

    monkeypatch.setattr("policy.perception.parts_classify.classify_part", classify)
    monkeypatch.setattr(policy, "_queue_look", look)
    obs = sample_obs(0, "look-rebind")
    action = policy.act(obs)
    assert not is_hold(action)
    assert policy.act(obs) == action and not viewed
    assert is_hold(policy.act(dict(obs, step=1))) and not viewed
    assert not is_hold(policy.act(dict(obs, step=1 + LOOK_SETTLE_STEPS)))
    assert policy.episode.spec is None
    assert_well_formed(policy.act(dict(obs, step=2 + 2 * LOOK_SETTLE_STEPS)))
    assert viewed == [p.position[:2] for p in coarse]
    assert policy.episode.scene.part("p1").part_id == "bolt_m24x70"
    assert policy.episode.spec.placements[0].part_track_id == "p1"


def test_close_look_budget_binds_without_queuing_another_view(
    policy: TeamPolicy, detected_fixture: FixtureEstimate, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy.entry_config import MAX_PART_LOOKS

    part = PartEstimate("p0", "", (0.55, -0.3, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))
    monkeypatch.setattr("policy.perception.parts.detect_parts", lambda *_: [part])
    monkeypatch.setattr(policy, "_queue_look", lambda *_: True)
    obs = sample_obs(0, "look-budget")
    policy.act(obs)
    ep = policy.episode
    assert ep.spec is None
    ep.look_part = None
    ep.part_looks = MAX_PART_LOOKS
    ep.inspected.clear()
    policy.act(dict(obs, step=1))
    assert ep.spec is not None
    assert ep.part_looks == MAX_PART_LOOKS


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
