"""B06: commanded-target tracking reproduces the engine's `target`; actions leaving the policy are well-formed."""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, MAX_CHUNK  # noqa: E402
from policy.episode import EpisodeState  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402
from policy.safety import chunk, hold, joint_delta, sanitize, validate_action  # noqa: E402

PACK = Path(__file__).resolve().parents[1] / "pack"
VENUE_PACKS = ("f864e36", "a4979fcf")
N_STEPS = 300


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


@pytest.fixture()
def engine():
    """An in-process engine episode (bolt_to_tray, seed 0, rendering off) and its JointDelta type."""
    published = (PACK / "PUBLISHED_FROM").read_text(encoding="utf-8").strip() if (PACK / "PUBLISHED_FROM").is_file() else ""
    if not published.startswith(VENUE_PACKS):
        pytest.skip(f"needs a venue pack {VENUE_PACKS} unzipped in pack/")
    pytest.importorskip("PIL")
    sys.path.insert(0, str(PACK / "engine"))
    try:
        from rc_engine import schema
        from rc_engine.tasks import make_env
    finally:
        sys.path.remove(str(PACK / "engine"))
    env = make_env("bolt_to_tray")
    env.render = False
    env.reset(seed=0)
    return env, schema.JointDelta


def demanding_actions(n: int, seed: int = 0) -> list[dict]:
    """Full-speed moves (speed scaling), out-of-range increments (step clamp), a joint driven into its
    ±2π limit (target clamp), gripper outside [0, 1], and chunks of every length."""
    rng = np.random.default_rng(seed)
    actions, steps = [], 0
    while steps < n:
        size = int(rng.integers(1, MAX_CHUNK + 1))
        items = []
        for _ in range(size):
            values = rng.choice([-0.12, -0.05, 0.05, 0.12], size=6) * rng.uniform(0.3, 1.0, size=6)
            values[5] = 0.2  # wrist 3 runs into +2π and stays clamped
            items.append({"type": "joint_delta", "values": values.tolist(), "gripper": float(rng.uniform(-0.5, 1.5))})
        actions.append(items[0] if size == 1 else {"type": "action_chunk", "actions": items})
        steps += size
    return actions


def test_tracker_reproduces_engine_target(kin: Kinematics, engine) -> None:
    env, JointDelta = engine
    state = EpisodeState(kin)
    step, scaled, clamped = 0, 0, 0
    for raw in demanding_actions(N_STEPS):
        assert state.begin_step("ep", step) is None
        sent = state.commit("ep", step, raw)
        for values, gripper in validate_action(sent):  # what the runner applies, element by element
            result = env.step(JointDelta(tuple(values), gripper))
            limits = result.limits["speed_scaled"]
            scaled += limits["tcp_speed"] or limits["elbow_speed"]
            clamped += limits["joint_clamp"]
            step += 1
        state.begin_step("ep", step)
        np.testing.assert_allclose(state.target, env.target, rtol=0, atol=1e-12, err_msg=f"step {step}")
    assert step >= N_STEPS
    assert scaled > 0, "the sequence never exercised the speed limit"
    assert abs(state.target[5] - 2 * math.pi) < 1e-3 or abs(env.target[5]) > 6.2, "joint limit not exercised"


def test_clipped_chunk_only_applies_what_ran(kin: Kinematics) -> None:
    state = EpisodeState(kin)
    state.begin_step("ep", 0)
    state.commit("ep", 0, chunk([((0.05, 0, 0, 0, 0, 0), 1.0)] * 16))
    state.begin_step("ep", 5)  # the runner clipped the chunk to the last 5 steps of the budget
    assert state.target[0] == pytest.approx(HOME_Q[0] + 5 * 0.05, abs=1e-9)


def test_repeated_step_returns_identical_action_and_does_not_advance(kin: Kinematics) -> None:
    state = EpisodeState(kin)
    state.begin_step("ep", 0)
    first = state.commit("ep", 0, joint_delta([0.05] * 6, 0.3))
    assert state.begin_step("ep", 0) == first
    assert np.allclose(state.target, HOME_Q)


def test_new_episode_resets_target_and_gripper(kin: Kinematics) -> None:
    state = EpisodeState(kin)
    state.begin_step("a", 0)
    state.commit("a", 0, joint_delta([0.05] * 6, 0.0))
    state.begin_step("a", 1)
    assert not np.allclose(state.target, HOME_Q) and state.gripper == 0.0
    state.begin_step("b", 0)
    assert np.allclose(state.target, HOME_Q) and state.gripper == 1.0


GARBAGE = [None, 3, "joint_delta", [], {}, {"type": "joint_delta"},
           {"type": "joint_delta", "values": [0] * 5, "gripper": 1},
           {"type": "joint_delta", "values": [float("nan")] * 6, "gripper": 1},
           {"type": "joint_delta", "values": [0] * 6, "gripper": float("inf")},
           {"type": "joint_delta", "values": [0] * 6, "gripper": 1, "extra": 1},
           {"type": "joint_delta", "values": [True] * 6, "gripper": 1},
           {"type": "action_chunk", "actions": []},
           {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0] * 6, "gripper": 1}] * 17},
           {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0] * 6, "gripper": 1}], "chunk_len": 2},
           {"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [0] * 6, "gripper": 1}], "gripper": 1}]


def random_garbage(rng: random.Random, depth: int = 0) -> object:
    pool = [None, 0, -1e308, 1e308, float("nan"), float("-inf"), "x", True, [], {}, [0.0] * 6]
    if depth > 0 or rng.random() < 0.5:
        return {"type": "joint_delta", "values": [rng.choice(pool + [rng.uniform(-9, 9)]) for _ in range(rng.choice([5, 6, 7]))],
                "gripper": rng.choice(pool + [rng.uniform(-2, 2)])}
    return {"type": "action_chunk", "actions": [random_garbage(rng, depth + 1) for _ in range(rng.randint(0, 18))]}


def test_sanitize_always_well_formed() -> None:
    rng = random.Random(0)
    for raw in GARBAGE + [random_garbage(rng) for _ in range(2000)]:
        out = sanitize(raw, 0.4)
        steps = validate_action(out)  # raises if the runner would reject it
        assert 1 <= len(steps) <= MAX_CHUNK
        assert all(math.isfinite(v) for values, _ in steps for v in values)
    assert sanitize(None, 0.4) == hold(0.4)


def test_builders_clamp() -> None:
    out = joint_delta([1.0, -1.0, float("nan"), 0.0, 0.0, 0.0], 7.0)
    assert out == {"type": "joint_delta", "values": [0.05, -0.05, 0.0, 0.0, 0.0, 0.0], "gripper": 1.0}
    assert len(chunk([((0.0,) * 6, 1.0)] * 40)["actions"]) == MAX_CHUNK
