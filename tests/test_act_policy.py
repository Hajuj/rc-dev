"""B23: ActPolicy contract (never raises, holds without weights, caching/reset) and the safety governor's limits."""
from __future__ import annotations

import base64
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("safetensors")
pytest.importorskip("mujoco")
pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:  # the starter SDK package lives in rc_sdk/rc_sdk
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy.common.config import ELBOW_INDEX, HOME_Q, MAX_JOINT_STEP_RAD, TABLE_Z_M  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402
from policy.learned.act_config import CONFIG_FILE, SUBDIR, VIEWS, WEIGHTS_FILE, ActConfig, ActRuntime  # noqa: E402
from policy.learned.act_governor import govern, safety_margin  # noqa: E402
from policy.learned.act_policy import ActPolicy  # noqa: E402
from policy.safety import J1_RANGE, J3_RANGE, validate_action  # noqa: E402

SAMPLE_DIR = ROOT / "scripts" / "sample_obs"
TINY = ActConfig(image_width=96, image_height=64, chunk=16, dim=32, heads=2, encoder_layers=1, decoder_layers=1,
                 feedforward=64, dropout=0.0)
EPS = 1e-9


def _jpeg(name: str) -> str:
    return base64.b64encode((SAMPLE_DIR / f"{name}.jpg").read_bytes()).decode()


def sample_obs(step: int = 0, episode_id: str = "ep-0") -> dict:
    return {"schema_version": 3, "episode_id": episode_id, "step": step, "task_id": "bolt_to_tray",
            "instruction": "Move the bolt to the tray.",
            "images": {v: _jpeg(v) for v in VIEWS}, "goal": {v: _jpeg(f"goal-{v}") for v in VIEWS},
            "proprio": {"joint_pos": list(HOME_Q), "joint_vel": [0.0] * 6, "gripper": 0.9968}}


def assert_well_formed(action: dict) -> None:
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


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny random network in the `<weights>/act/` layout; large offsets so the governor has work to do."""
    import torch
    from safetensors.torch import save_file

    from policy.learned.act_model import ActNet

    torch.manual_seed(0)
    net = ActNet(TINY)
    net.offset_std.fill_(1.0)
    root = tmp_path_factory.mktemp("weights")
    folder = root / SUBDIR
    folder.mkdir()
    save_file(dict(net.state_dict()), str(folder / WEIGHTS_FILE))
    (folder / CONFIG_FILE).write_text(json.dumps({"model": TINY.to_json(), "weights": WEIGHTS_FILE,
                                                  "runtime": {"execute_steps": 16}}))
    return root


@pytest.fixture()
def policy(weights: Path, monkeypatch: pytest.MonkeyPatch) -> ActPolicy:
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(weights))
    p = ActPolicy()
    p.load()
    assert p.net is not None
    return p


# ------------------------------------------------------------------------- policy contract

def test_holds_when_weights_are_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    p = ActPolicy()
    p.load()                                    # must not raise
    assert p.net is None
    for step in range(3):
        action = p.act(sample_obs(step))
        assert_well_formed(action)
        assert is_hold(action) and action["gripper"] == 1.0


def test_holds_before_load() -> None:
    action = ActPolicy().act(sample_obs())
    assert_well_formed(action)
    assert is_hold(action)


def test_returns_a_governed_chunk(policy: ActPolicy) -> None:
    action = policy.act(sample_obs())
    assert_well_formed(action)
    steps = validate_action(action)
    assert len(steps) == 16 and any(any(v != 0.0 for v in values) for values, _ in steps)
    q = np.array(HOME_Q)
    for values, _ in steps:                     # what the tracker will apply stays inside every limit
        nxt = q + np.array(values)
        travel = np.linalg.norm(policy.kin.flange_position(nxt) - policy.kin.flange_position(q))
        assert travel <= policy.runtime.flange_step_m + 1e-6
        assert safety_margin(policy.kin, nxt, policy.runtime) >= -EPS
        q = nxt
    policy.act(sample_obs(step=16))             # the tracker advanced by exactly the returned increments
    assert np.allclose(policy.state.target, q, atol=1e-12)


def test_repeated_step_is_identical_and_new_episode_resets(policy: ActPolicy) -> None:
    first = policy.act(sample_obs(0, "ep-a"))
    assert policy.act(sample_obs(0, "ep-a")) == first
    policy.act(sample_obs(16, "ep-a"))
    assert not np.allclose(policy.state.target, HOME_Q)
    again = policy.act(sample_obs(0, "ep-b"))
    assert_well_formed(again)
    assert again == first                       # same observation from HOME -> same chunk: state was reset


@pytest.mark.parametrize("mutate", [
    lambda o: o.pop("images"),
    lambda o: o["images"].pop("left"),
    lambda o: o["images"].update(wrist="not base64 !!"),
    lambda o: o["images"].update(right=base64.b64encode(b"not a jpeg").decode()),
    lambda o: o.pop("goal"),
    lambda o: o["goal"].update(wrist=None),
    lambda o: o.pop("proprio"),
    lambda o: o["proprio"].update(joint_pos=[float("nan")] * 6),
    lambda o: o["proprio"].update(joint_pos=[1e9] * 6),
    lambda o: o["proprio"].update(joint_pos=[0.0] * 5),
    lambda o: o["proprio"].update(gripper="open"),
    lambda o: o["proprio"].update(gripper=float("inf")),
    lambda o: o.update(step=-1),
    lambda o: o.update(step="3"),
    lambda o: o.update(step=10**9),
    lambda o: o.update(episode_id=None),
    lambda o: o.clear(),
])
def test_garbage_observations_get_well_formed_replies(policy: ActPolicy, mutate) -> None:
    obs = sample_obs(episode_id="fuzz")
    mutate(obs)
    assert_well_formed(policy.act(obs))
    assert_well_formed(policy.act(sample_obs(1, "fuzz")))       # and the policy still works afterwards


@pytest.mark.parametrize("obs", [None, [], "obs", 3.5])
def test_non_mapping_observations_hold(policy: ActPolicy, obs) -> None:
    action = policy.act(obs)
    assert_well_formed(action)
    assert is_hold(action)


def test_non_finite_network_output_holds(policy: ActPolicy) -> None:
    import torch

    with torch.no_grad():
        policy.net.head.bias.fill_(float("nan"))
    action = policy.act(sample_obs(episode_id="nan"))
    assert_well_formed(action)
    assert is_hold(action)


# ------------------------------------------------------------------------- governor

@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def _replay(kin: Kinematics, start, steps, runtime: ActRuntime) -> np.ndarray:
    """Apply governed steps; assert each respects the speed limit and never worsens a violated limit."""
    q = np.asarray(start, dtype=float).copy()
    for values, gripper in steps:
        assert len(values) == 6 and all(abs(v) <= MAX_JOINT_STEP_RAD + EPS for v in values)
        assert 0.0 <= gripper <= 1.0
        nxt = q + np.array(values)
        assert np.linalg.norm(kin.flange_position(nxt) - kin.flange_position(q)) <= runtime.flange_step_m + 1e-6
        q = nxt
    return q


def test_governor_limits_flange_speed(kin: Kinematics) -> None:
    runtime = ActRuntime()
    fastest = [[MAX_JOINT_STEP_RAD, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD, 0.0, 0.0, 0.0]] * 16
    raw = np.linalg.norm(kin.flange_position(np.array(HOME_Q) + fastest[0]) - kin.flange_position(HOME_Q))
    assert raw > runtime.flange_step_m          # the raw step would exceed 0.45 m/s
    steps = govern(kin, HOME_Q, fastest, [1.0] * 16, runtime)
    assert len(steps) == 16
    end = _replay(kin, HOME_Q, steps, runtime)
    assert not np.allclose(end, HOME_Q)         # scaled down, not stopped


def test_governor_leaves_slow_steps_untouched(kin: Kinematics) -> None:
    slow = [[0.002, -0.001, 0.001, 0.003, -0.002, 0.004]] * 8
    steps = govern(kin, HOME_Q, slow, [0.0] * 8, ActRuntime())
    assert np.allclose([values for values, _ in steps], slow, atol=1e-12)
    assert all(gripper == 0.0 for _, gripper in steps)


@pytest.mark.parametrize("direction", [
    [MAX_JOINT_STEP_RAD, 0, 0, 0, 0, 0],                    # swing J1 towards a side plane and its range limit
    [-MAX_JOINT_STEP_RAD, 0, 0, 0, 0, 0],
    [0, MAX_JOINT_STEP_RAD, 0, 0, 0, 0],                    # shoulder down: the bottom plane
    [0, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD, 0, 0, 0],  # reach out and straighten the elbow: front plane, J3
    [0, 0, -MAX_JOINT_STEP_RAD, 0, 0, 0],                   # fold the elbow: J3's other limit
])
def test_governor_never_leaves_the_safety_box_or_joint_ranges(kin: Kinematics, direction) -> None:
    runtime = ActRuntime()
    q = np.array(HOME_Q)
    assert safety_margin(kin, q, runtime) > 0
    for _ in range(40):                                     # 640 steps of the same push
        steps = govern(kin, q, [direction] * 16, [1.0] * 16, runtime)
        for values, _ in steps:
            q = q + np.array(values)
            assert kin.safety_box_margin(q) >= runtime.box_margin_m - EPS
            assert J1_RANGE[0] + runtime.joint_margin_rad - EPS <= q[0] <= J1_RANGE[1] - runtime.joint_margin_rad + EPS
            assert (J3_RANGE[0] + runtime.joint_margin_rad - EPS <= q[ELBOW_INDEX]
                    <= J3_RANGE[1] - runtime.joint_margin_rad + EPS)
        _replay(kin, q - sum(np.array(v) for v, _ in steps), steps, runtime)


def test_governor_keeps_the_gripper_off_the_table(kin: Kinematics) -> None:
    runtime = ActRuntime()
    q = np.array(HOME_Q)
    lowest = np.inf
    for _ in range(80):                                     # drive the TCP straight down, 1 cm per step
        down = np.linalg.pinv(kin.tcp_jacobian(q)[:3]) @ np.array([0.0, 0.0, -0.01])
        steps = govern(kin, q, [down] * 4, [0.0] * 4, runtime)
        for values, _ in steps:
            q = q + np.array(values)
            lowest = min(lowest, kin.tcp(q).position[2] - TABLE_Z_M)
    assert runtime.min_tcp_height_m - EPS <= lowest < runtime.min_tcp_height_m + 0.02    # went down, then held


def test_governor_random_chunks_stay_safe(kin: Kinematics) -> None:
    runtime, rng = ActRuntime(), np.random.default_rng(0)
    q = np.array(HOME_Q)
    for _ in range(60):
        drift = rng.uniform(-MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD, 6)
        chunk = drift + rng.normal(0, 0.02, (16, 6))
        steps = govern(kin, q, chunk, rng.uniform(-0.5, 1.5, 16), runtime)
        q = _replay(kin, q, steps, runtime)
        assert safety_margin(kin, q, runtime) >= -EPS


def test_governor_lets_the_arm_back_in_from_outside_the_margin(kin: Kinematics) -> None:
    runtime = ActRuntime()
    q = np.array(HOME_Q)
    q[0] = J1_RANGE[1] - 0.2 * runtime.joint_margin_rad      # inside the range, inside the margin band
    assert safety_margin(kin, q, runtime) < 0
    outward = govern(kin, q, [[MAX_JOINT_STEP_RAD, 0, 0, 0, 0, 0]], [1.0], runtime)
    inward = govern(kin, q, [[-0.01, 0, 0, 0, 0, 0]], [1.0], runtime)
    assert outward[0][0] == (0.0,) * 6
    assert inward[0][0][0] == pytest.approx(-0.01)


def test_governor_replaces_non_finite_steps_with_holds(kin: Kinematics) -> None:
    steps = govern(kin, HOME_Q, [[float("nan")] * 6, [float("inf"), 0, 0, 0, 0, 0], [0.01] * 6],
                   [float("nan"), 0.0, 2.0], ActRuntime())
    assert steps[0] == ((0.0,) * 6, 1.0)
    assert steps[1][0] == (0.0,) * 6
    assert steps[2][1] == 1.0 and any(v != 0.0 for v in steps[2][0])
