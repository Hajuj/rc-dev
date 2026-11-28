from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q  # noqa: E402
from policy.common.kit import PartKind  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.state_machine import Controller, Phase  # noqa: E402
from policy.controller.washer_stack import stack_kind, washer_on_bolt  # noqa: E402


@pytest.mark.parametrize("bolt_id", ["bolt_m24x70", "bolt_m30x100"])
def test_washer_approach_clears_tip_and_targets_bearing_face(bolt_id: str) -> None:
    c = np.sqrt(0.5)
    bolt = PartEstimate("base", bolt_id, (0.6, -0.1, -0.13), (c, 0.0, c, 0.0))
    washer = PartEstimate("ring", "washer_m33", (0.7, -0.3, -0.18), (1.0, 0.0, 0.0, 0.0))
    assert bolt.kit is not None
    assert stack_kind(washer, bolt, Placement("ring", "", on="base")) == PartKind.WASHER
    assert stack_kind(bolt, washer, Placement("base", "bore_m30", on="ring")) == PartKind.BOLT
    p = DEFAULT_PARAMS
    release, approach = washer_on_bolt(bolt, 0.0, p.washer_grasp_height_m, p)
    bearing_z = bolt.position[2] - (bolt.kit.length - bolt.kit.height) / 2000
    np.testing.assert_allclose(release.position[:2], bolt.position[:2])
    assert release.position[2] == pytest.approx(bearing_z + p.washer_grasp_height_m + p.washer_bore_clearance_m)
    assert approach[2] > bearing_z + bolt.kit.length / 1000 + p.washer_grasp_height_m


def test_bolt_stack_holds_when_pose_has_not_refreshed_after_lift() -> None:
    controller = Controller()
    controller.state.phase = Phase.REORIENT
    controller.state.stack_lift_scene_step = 10
    bolt = PartEstimate("bolt", "bolt_m30x100", (0.6, -0.1, 0.0), (1.0, 0.0, 0.0, 0.0))
    washer = PartEstimate("ring", "washer_m33", (0.6, 0.0, -0.07), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.6, 0.0, -0.187), yaw=0.3), (bolt, washer), step=10)
    spec = TaskSpec((Placement("bolt", "bore_m30", on="ring"),))
    actions = controller.plan(scene, spec, HOME_Q, 0.0)
    assert controller.done
    assert all(action["gripper"] == 0.0 and not any(action["values"]) for action in actions)


def test_camera_bolt_stack_uses_held_pose_and_checks_before_releasing(monkeypatch) -> None:
    from dataclasses import replace

    controller = Controller(visual_recovery=True)
    controller.state.phase = Phase.REORIENT
    bolt = PartEstimate("bolt", "bolt_m30x100", (0.6, -0.1, 0.0), (1.0, 0.0, 0.0, 0.0))
    washer = PartEstimate("ring", "washer_m33", (0.6, 0.0, -0.07), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.6, 0.0, -0.187), yaw=0.3), (bolt, washer))
    spec = TaskSpec((Placement("bolt", "bore_m30", on="ring"),))
    held = replace(bolt, position=(0.6, -0.1, 0.25))
    q = np.asarray(HOME_Q)

    def motion(_kin, _target, part, *_args):
        assert part == held
        return [q], [q], False

    monkeypatch.setattr("policy.controller.state_machine.bolt_stack_motion", motion)
    monkeypatch.setattr(controller, "_check_bolt_path", lambda *_: None)
    controller.observe_held_part(held)
    carry = controller.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.3)
    assert controller.state.phase is Phase.STACK_RELEASE
    assert all(a["gripper"] == 0.0 for a in carry)
    release = controller.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.3)
    assert all(a["gripper"] == 1.0 for a in release)
    assert controller.state.placement_index == 1
