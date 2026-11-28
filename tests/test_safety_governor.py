from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mink")

from policy.common.config import HOME_Q
from policy.config import SAFETY_BOX_BODIES, SAFETY_J1_RADIUS_RAD, SAFETY_J3_RANGE_RAD
from policy.safety import chunk, joint_delta, validate_action
from policy.safety_governor import SafetyGovernor


class LinearKinematics:
    def __init__(self, right_edge=False):
        self.right_edge = right_edge
        self.model = SimpleNamespace(body=lambda name: SimpleNamespace(
            id=SAFETY_BOX_BODIES.index(name) if name in SAFETY_BOX_BODIES else -1))

    def step_speeds(self, target, delta, dt):
        return (0.0, 0.0)

    def body_origins(self, q, body_ids, base_id):
        points = np.zeros((len(body_ids), 3))
        points[-1, 0] = q[1] - HOME_Q[1]
        if self.right_edge:
            points[1, 1] = -0.56 + q[1] - HOME_Q[1]
        return points


@pytest.mark.parametrize("j1_sign,j3_end", [(1, 0), (-1, 1)])
def test_governor_clamps_joint_targets(j1_sign, j3_end):
    start = list(HOME_Q)
    j3_sign = 2 * j3_end - 1
    start[0] += j1_sign * (SAFETY_J1_RADIUS_RAD - 0.01)
    start[2] = SAFETY_J3_RANGE_RAD[j3_end] - j3_sign * 0.01
    governor = SafetyGovernor(LinearKinematics())
    action = governor.apply(joint_delta([0.05 * j1_sign, 0, 0.05 * j3_sign, 0, 0, 0], 0.4), start, 1.0)
    assert action["values"] == pytest.approx([0.01 * j1_sign, 0, 0.01 * j3_sign, 0, 0, 0])
    assert action["gripper"] == 0.4


def test_governor_scales_the_whole_delta_for_each_chunk_step():
    governor = SafetyGovernor(LinearKinematics())
    values = (0.02, 0.05, 0.0, 0.0, 0.0, 0.0)
    action = governor.apply(chunk([(values, 0.8), (values, 0.4)]), HOME_Q, 1.0)
    for delta, gripper in validate_action(action):
        assert delta == pytest.approx(tuple(0.49 * v for v in values))
    assert [gripper for _, gripper in validate_action(action)] == [0.8, 0.4]


def test_governor_holds_the_remainder_when_a_joint_origin_leaves_margin():
    governor = SafetyGovernor(LinearKinematics(right_edge=True))
    towards = (0.0, -0.015, 0.0, 0.0, 0.0, 0.0)
    away = (0.0, 0.015, 0.0, 0.0, 0.0, 0.0)
    action = governor.apply(chunk([(towards, 0.8), (towards, 0.4), (away, 0.0)]), HOME_Q, 1.0)
    steps = validate_action(action)
    assert steps[0][0] == pytest.approx(towards)
    assert steps[1:] == [((0.0,) * 6, 0.8)] * 2
