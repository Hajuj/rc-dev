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
    drop = 0.135                                  # TCP above the held washer's underside
    release, approach = washer_on_bolt(bolt, 0.0, drop, p)
    bearing_z = bolt.position[2] - (bolt.kit.length - bolt.kit.height) / 2000
    np.testing.assert_allclose(release.position[:2], bolt.position[:2])
    assert release.position[2] == pytest.approx(bearing_z + drop + p.washer_on_bolt_clearance_m)
    assert approach[2] > bearing_z + bolt.kit.length / 1000 + drop


def test_bolt_stack_holds_when_pose_has_not_refreshed_after_lift() -> None:
    from dataclasses import replace

    controller = Controller(params=replace(DEFAULT_PARAMS, bolt_through_washer_by_insert=0))   # the stack skill
    controller.state.phase = Phase.REORIENT
    controller.state.stack_lift_scene_step = 10
    bolt = PartEstimate("bolt", "bolt_m30x100", (0.6, -0.1, 0.0), (1.0, 0.0, 0.0, 0.0))
    washer = PartEstimate("ring", "washer_m33", (0.6, 0.0, -0.07), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.6, 0.0, -0.187), yaw=0.3), (bolt, washer), step=10)
    spec = TaskSpec((Placement("bolt", "bore_m30", on="ring"),))
    actions = controller.plan(scene, spec, HOME_Q, 0.0)
    assert controller.done
    assert all(action["gripper"] == 0.0 and not any(action["values"]) for action in actions)


def test_bolt_through_washer_uses_the_insert_skill_by_default() -> None:
    """A bolt through a washer over a bore is planned as a bolt into that hole (no observed held pose needed)."""
    controller = Controller()
    bolt = PartEstimate("bolt", "bolt_m24x70", (0.62, -0.30, -0.1715), (0.968, 0.0, -0.041, 0.247))
    washer = PartEstimate("ring", "washer_m33", (0.7, -0.35, -0.1845), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.559, 0.019, -0.187), yaw=-1.338), (bolt, washer))
    spec = TaskSpec((Placement("bolt", "bore_m24", on="ring"),))
    actions = controller.plan(scene, spec, HOME_Q, 1.0)
    assert controller.state.bolt_hole and controller.state.phase == Phase.DESCEND and not controller.state.notes
    assert any(any(action["values"]) for action in actions)
