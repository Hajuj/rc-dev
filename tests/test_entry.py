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

from policy.common.config import ELBOW_INDEX, ELBOW_LIMIT_RAD, HOME_Q, MAX_JOINT_STEP_RAD  # noqa: E402
from policy.entry import TargetTracker, TeamPolicy  # noqa: E402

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


def test_tracker_clamps_like_the_runner() -> None:
    tracker = TargetTracker()
    applied = tracker.apply([0.2, -0.2, 0.0, 0.01, 0.0, 0.0])
    assert applied[:2] == [MAX_JOINT_STEP_RAD, -MAX_JOINT_STEP_RAD]
    assert tracker.q[0] == HOME_Q[0] + MAX_JOINT_STEP_RAD
    near = list(HOME_Q)
    near[ELBOW_INDEX] = -ELBOW_LIMIT_RAD + 0.01
    tracker = TargetTracker(near)
    applied = tracker.apply([0.0, 0.0, -0.05, 0.0, 0.0, 0.0])
    assert tracker.q[ELBOW_INDEX] == -ELBOW_LIMIT_RAD
    assert applied[ELBOW_INDEX] == pytest.approx(-0.01)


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


def test_repeated_step_returns_identical_action(policy: TeamPolicy) -> None:
    first = policy.act(sample_obs(0, "rep-1"))
    again = policy.act(sample_obs(0, "rep-1"))
    assert again == first
    nxt = policy.act(sample_obs(1, "rep-1"))
    assert policy.act(sample_obs(1, "rep-1")) == nxt
    assert policy.act(sample_obs(0, "rep-1")) == first


def test_new_episode_resets_state(policy: TeamPolicy) -> None:
    policy.act(sample_obs(0, "reset-a"))
    ep_a = policy.episode
    ep_a.tracker.q[0] += 0.3
    ep_a.gripper = 0.2
    policy.act(sample_obs(0, "reset-b"))
    ep_b = policy.episode
    assert ep_b is not ep_a and ep_b.episode_id == "reset-b"
    assert ep_b.tracker.q == list(HOME_Q) and ep_b.gripper == 1.0
    assert list(ep_b.cache) == [0]


class _ScriptedController:
    """Returns a fixed chunk; stands in for the real controller to exercise tracking and chunking."""

    chunk = [{"type": "joint_delta", "values": [0.01, -0.02, 0.5, 0.0, 0.0, float(i)], "gripper": 0.5}
             for i in range(3)]

    def plan(self, scene, spec, target_q, gripper):
        return self.chunk


def test_controller_chunks_are_clamped_and_tracked(policy: TeamPolicy) -> None:
    policy.act(sample_obs(0, "track"))
    ep = policy.episode
    if not ep.spec.placements:
        pytest.skip("sample scene parsed to no placements; controller is not called")
    ep.controller = _ScriptedController()
    start = list(ep.tracker.q)
    action = policy.act(sample_obs(1, "track"))
    assert_well_formed(action)
    assert action["type"] == "action_chunk" and action["chunk_len"] == 3
    assert ep.next_step == 4
    total = [sum(a["values"][j] for a in action["actions"]) for j in range(6)]
    assert ep.tracker.q == pytest.approx([s + t for s, t in zip(start, total)], abs=1e-12)
    assert ep.gripper == 0.5
    assert policy.act(sample_obs(1, "track")) == action          # cached, not re-applied
    assert ep.tracker.q == pytest.approx([s + t for s, t in zip(start, total)], abs=1e-12)


def test_malformed_controller_output_holds(policy: TeamPolicy) -> None:
    class Bad:
        def plan(self, *args):
            return [{"type": "joint_delta", "values": [float("nan")] * 6, "gripper": 1.0}]

    policy.act(sample_obs(0, "bad-ctrl"))
    policy.episode.controller = Bad()
    action = policy.act(sample_obs(1, "bad-ctrl"))
    assert_well_formed(action)
    assert is_hold(action)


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
