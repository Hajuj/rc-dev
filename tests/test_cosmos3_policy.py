from pathlib import Path
import os

import numpy as np
import pytest

from policy.common.config import HOME_Q, MAX_CHUNK
from policy.episode import EpisodeState
from policy.kinematics import Kinematics
from policy.learned.cosmos3_policy import Cosmos3Policy
from policy.safety import hold, validate_action
from scripts.selftest import sample_observation


def test_cosmos3_action_boundary(monkeypatch):
    policy = Cosmos3Policy()
    state = policy._state = EpisodeState(Kinematics())
    obs = sample_observation()
    calls = []

    def predict(instruction, proprio, images):
        assert instruction == obs["instruction"]
        assert proprio == (*obs["proprio"]["joint_pos"], obs["proprio"]["gripper"])
        assert len(images) == 3
        assert all(image.shape == (180, 320, 3) for image in images)
        calls.append(state.target.copy())
        return np.tile((0.01, 0, 0, 0, 0, 0, 0.25), (MAX_CHUNK, 1))

    monkeypatch.setattr(policy, "_predict", predict)
    action = policy.act(obs)
    assert len(validate_action(action)) == MAX_CHUNK
    assert policy.act(obs) == action
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], HOME_Q)
    assert policy.act(dict(obs, step=3, images={})) == hold(0.25)
    np.testing.assert_allclose(state.target, np.asarray(HOME_Q) + [0.03, 0, 0, 0, 0, 0])
    assert policy.act(dict(obs, episode_id="next", images={})) == hold(1.0)
    np.testing.assert_allclose(state.target, HOME_Q)


def test_cosmos3_local_snapshot():
    weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
    if not (weights / "adapter" / "adapter_model.safetensors").is_file():
        pytest.skip("local B42 checkpoint unavailable")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Cosmos3-Edge requires CUDA")
    policy = Cosmos3Policy()
    policy.load()
    action = policy.act(sample_observation())
    assert action["type"] == "action_chunk"
    assert len(validate_action(action)) == MAX_CHUNK
