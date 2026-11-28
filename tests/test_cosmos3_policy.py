from pathlib import Path
import os

import numpy as np
import pytest

from policy.common.config import CONTROL_HZ, HOME_Q, MAX_CHUNK
from policy.config import (COSMOS3_FLANGE_LEAD_M, COSMOS3_JOINT_LEAD_RAD, COSMOS3_MAX_AXIS_DELTA_RAD,
                           COSMOS3_SELF_COLLISION_MARGIN_M,
                           FLANGE_SPEED_PLAN_MPS, J1_RANGE, J3_RANGE, SAFETY_BOX_MARGIN_M, SAFETY_JOINT_MARGIN_RAD)
from policy.episode import EpisodeState, TargetTracker
from policy.kinematics import Kinematics
from policy.learned.cosmos3_policy import Cosmos3Policy, _TrackingLead, _guarded_delta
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


def test_cosmos3_limits_flange_speed_at_each_commanded_target(monkeypatch):
    policy = Cosmos3Policy()
    kin = Kinematics()
    policy._state = EpisodeState(kin)
    request = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    monkeypatch.setattr(policy, "_predict", lambda *_: np.tile([*request, 0.25], (MAX_CHUNK, 1)))
    obs = sample_observation()
    obs["proprio"]["joint_pos"] = list(HOME_Q)
    steps = validate_action(policy.act(obs))
    target = np.array(HOME_Q)
    assert len(steps) == MAX_CHUNK
    assert 0 < np.linalg.norm(steps[0][0]) < np.linalg.norm(request)
    for delta, grip in steps:
        next_target = target + delta
        speed = np.linalg.norm(kin.flange_position(next_target) - kin.flange_position(target)) * CONTROL_HZ
        assert speed <= FLANGE_SPEED_PLAN_MPS + 1e-9
        assert kin.safety_box_margin(next_target) >= SAFETY_BOX_MARGIN_M
        assert grip == 0.25
        target = next_target


@pytest.mark.parametrize(("joint", "limits", "sign"), [(0, J1_RANGE, -1), (2, J3_RANGE, 1)])
def test_cosmos3_holds_a_step_past_joint_safety_margin(joint, limits, sign):
    start = np.array(HOME_Q)
    start[joint] = limits[0 if sign < 0 else 1] - sign * (SAFETY_JOINT_MARGIN_RAD + 0.001)
    tracker = TargetTracker(Kinematics(), start)
    delta = np.zeros(6)
    delta[joint] = sign * 0.02
    np.testing.assert_array_equal(_guarded_delta(tracker, delta), np.zeros(6))
    np.testing.assert_array_equal(tracker.target, start)


def test_cosmos3_holds_a_step_past_box_margin(monkeypatch):
    kin = Kinematics()
    start = np.array(HOME_Q)
    tracker = TargetTracker(kin, start)
    monkeypatch.setattr(kin, "safety_box_margin", lambda _: SAFETY_BOX_MARGIN_M - 0.001)
    np.testing.assert_array_equal(_guarded_delta(tracker, np.full(6, 0.01)), np.zeros(6))
    np.testing.assert_array_equal(tracker.target, start)


def test_cosmos3_caps_tracking_lead_for_the_entire_chunk(monkeypatch):
    policy = Cosmos3Policy()
    kin = Kinematics()
    policy._state = EpisodeState(kin)
    obs = sample_observation()
    obs["proprio"]["joint_pos"] = list(HOME_Q)
    measured = np.array(HOME_Q)
    flange = kin.flange_position(measured)
    request = np.array([0.07, 0.06, 0.02, 0.04, 0.04, 0.04])
    monkeypatch.setattr(policy, "_predict", lambda *_: np.tile([*request, 0.25], (MAX_CHUNK, 1)))

    steps = validate_action(policy.act(obs))
    assert len(steps) == MAX_CHUNK
    initial = np.array(HOME_Q)
    target = initial.copy()
    for delta, _ in steps:
        target += delta
        assert np.max(np.abs(delta)) <= COSMOS3_MAX_AXIS_DELTA_RAD + 1e-9
        assert np.max(np.abs(target - measured)) <= COSMOS3_JOINT_LEAD_RAD + 1e-9
        assert np.linalg.norm(kin.flange_position(target) - flange) <= COSMOS3_FLANGE_LEAD_M + 1e-9
    assert 0 < np.linalg.norm(target - initial) < np.linalg.norm(request) * MAX_CHUNK


def test_cosmos3_does_not_worsen_existing_tracking_lead():
    kin = Kinematics()
    start = np.array(HOME_Q)
    measured = start.copy()
    measured[0] -= 2 * COSMOS3_JOINT_LEAD_RAD
    tracker = TargetTracker(kin, start)
    lead = _TrackingLead(kin, tuple(measured))
    away = np.array([0.01, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(_guarded_delta(tracker, away, lead), np.zeros(6))
    assert _guarded_delta(tracker, -away, lead)[0] < 0


def test_cosmos3_rejects_steps_that_bring_the_gripper_near_the_arm():
    kin = Kinematics()
    start = np.array([-3.96269, 2.95689, -2.60747, 2.17929, -2.09205, -2.68981])
    request = np.array([0.02304, -0.03144, -0.00250, -0.02814, 0.00501, -0.03313])
    tracker = TargetTracker(kin, start)
    lead = _TrackingLead(kin, tuple(start))
    target = start + request

    assert kin.has_self_clearance(start, COSMOS3_SELF_COLLISION_MARGIN_M)
    assert not kin.has_self_clearance(target, COSMOS3_SELF_COLLISION_MARGIN_M)
    assert kin.safety_box_margin(target) >= SAFETY_BOX_MARGIN_M
    np.testing.assert_allclose(lead.shrink(tracker, target), target)
    np.testing.assert_array_equal(_guarded_delta(tracker, request, lead), np.zeros(6))
    np.testing.assert_array_equal(tracker.target, start)
    np.testing.assert_allclose(_guarded_delta(tracker, -request, lead), -request)
