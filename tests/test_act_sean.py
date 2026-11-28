import base64
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy.common.config import HOME_Q, MAX_JOINT_STEP_RAD  # noqa: E402
from policy.learned.act_sean import ACTION_DIM, CAMERAS, CHUNK, IMAGE_KEYS, SeanACTPolicy, safe_chunk  # noqa: E402
from policy.safety import hold, validate_action  # noqa: E402
from tools.train.act_sean.dataset import Demo, normalization  # noqa: E402
from tools.train.act_sean.train import checkpoint_due, load_warm_start, verify_action  # noqa: E402


def test_dart_labels_anchor_clean_targets_to_executed_state():
    state = np.zeros((4, 14), dtype=np.float32)
    state[1, 7:13] = 0.025
    intended = np.repeat(np.arange(4, dtype=np.float32)[:, None] / 10, 6, axis=1)
    demo = Demo(state, intended, np.linspace(1.0, 0.0, 4, dtype=np.float32), np.array([0, 1]), {}, {}, {})
    labels, padded = demo.labels(1)
    np.testing.assert_allclose(labels[:3, :6], intended[1:] - state[1, 7:13])
    assert padded.tolist() == [False] * 3 + [True] * 13
    assert labels[2, -1] == 0
    stats = normalization([demo])
    assert len(stats["state_mean"]) == 14
    assert len(stats["action_std"]) == ACTION_DIM
    assert all(scale > 0 for scale in stats["action_std"])


def test_speed_joint_and_box_governor():
    pytest.importorskip("mujoco")
    from policy.kinematics import Kinematics, joints_in_safety_ranges

    kin = Kinematics()
    start = np.asarray(HOME_Q)
    prediction = np.full((CHUNK, ACTION_DIM), 9.0)
    previous = start.copy()
    steps = validate_action(safe_chunk(kin, start, start, 1.0, prediction))
    assert 0 < len(steps) <= CHUNK
    assert any(np.any(values) for values, _ in steps)
    for values, _ in steps:
        end = previous + values
        assert np.max(np.abs(values)) <= MAX_JOINT_STEP_RAD + 1e-12
        assert np.linalg.norm(kin.flange_position(end) - kin.flange_position(previous)) * 20 <= 0.45 + 1e-9
        assert joints_in_safety_ranges(end)
        assert kin.safety_box_margin(end) > 0
        previous = end
    unsafe = start.copy()
    unsafe[2] = 0.0
    assert safe_chunk(kin, start, unsafe, 0.3, prediction) == hold(0.3)


def test_act_contract_bad_frames_retries_and_episode_reset(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from policy.episode import EpisodeState
    from policy.kinematics import Kinematics

    assert SeanACTPolicy().act(None) == hold(1.0)
    agent = SeanACTPolicy()
    agent.episode = EpisodeState(Kinematics())
    script = ROOT / "scripts" / "sample_obs"
    live = {cam: base64.b64encode((script / f"{cam}.jpg").read_bytes()).decode() for cam in CAMERAS}
    goal = {cam: base64.b64encode((script / f"goal-{cam}.jpg").read_bytes()).decode() for cam in CAMERAS}
    obs = {"episode_id": "a", "step": 0, "images": live, "goal": goal,
           "proprio": {"joint_pos": list(HOME_Q), "gripper": 1.0}}
    inputs = []

    def predict(state, images):
        assert set(images) == set(IMAGE_KEYS)
        inputs.append(state)
        prediction = np.zeros((CHUNK, ACTION_DIM))
        prediction[:, 0] = -0.002 * np.arange(1, CHUNK + 1)
        prediction[:, 6] = 0.4
        return prediction

    monkeypatch.setattr(agent, "_predict", predict)
    action = agent.act(obs)
    assert len(validate_action(action)) == CHUNK
    assert agent.act({**obs, "images": {}}) == action
    assert len(inputs) == 1
    failed = {**obs, "step": CHUNK, "images": {**live, "right": "bad"}}
    assert agent.act(failed) == hold(0.4)
    assert agent.act({**failed, "images": live}) == hold(0.4)
    assert agent.episode.target[0] == pytest.approx(HOME_Q[0] - 0.032)
    assert agent.act({**obs, "episode_id": "b"}) == action
    np.testing.assert_array_equal(inputs[0], inputs[1])


def test_offline_verify_rejects_inference_error_without_rejecting_safety_hold(monkeypatch):
    agent = SeanACTPolicy()
    agent.episode = SimpleNamespace(gripper=0.4, begin_step=lambda *_: None,
                                    commit=lambda _ep, _step, action: action)
    obs = {"episode_id": "offline", "step": 0}
    monkeypatch.setattr(agent, "_act", lambda *_: hold(0.4))
    assert verify_action(agent, obs) == 1

    def failed_inference(*_):
        raise RuntimeError("inference failed")

    monkeypatch.setattr(agent, "_act", failed_inference)
    with pytest.raises(RuntimeError, match="fell back to a hold"):
        verify_action(agent, obs)


def test_continuation_checkpoints_absolute_steps_and_final_partial_interval():
    assert not checkpoint_due(8_001, 14_001, False)
    assert checkpoint_due(10_000, 14_001, False)
    assert checkpoint_due(14_001, 14_001, False)
    assert checkpoint_due(10_022, 14_001, True)


def test_warm_start_uses_strict_checkpoint_loading_and_same_normalization(monkeypatch, tmp_path):
    (tmp_path / "normalization.json").write_text('{"state_mean": [0.5]}')
    calls = []
    monkeypatch.setitem(sys.modules, "safetensors.torch",
                        SimpleNamespace(load_model=lambda *args, **kwargs: calls.append((args, kwargs))))
    model = object()
    load_warm_start(model, tmp_path, {"state_mean": [0.5]}, "cuda")
    assert calls == [((model, str(tmp_path / "model.safetensors")), {"strict": True, "device": "cuda"})]
    with pytest.raises(ValueError, match="normalization does not match"):
        load_warm_start(model, tmp_path, {"state_mean": [0.3]}, "cuda")
    assert len(calls) == 1
