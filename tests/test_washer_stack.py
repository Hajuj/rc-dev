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


# ------------------------------------------------- a standing base bolt whose lean the scene reader misjudges

FIXTURE = FixtureEstimate((0.559, 0.019, -0.187), yaw=-1.338)
BASE_XY, BASE_YAW = (0.62, -0.30), 0.7


def _read_bolt(bolt_id: str, tilt_deg: float) -> PartEstimate:
    """The base bolt exactly as the scene reader hands it over when it reads `tilt_deg` of lean."""
    import math

    from policy.common.config import TABLE_Z_M
    from policy.learned.scene_geometry import MIN_TILT_RAD, part_orientation, rest_height, standing_state

    tilt = math.radians(tilt_deg)
    tilt = tilt if tilt >= MIN_TILT_RAD else 0.0
    state = standing_state(tilt)
    z = TABLE_Z_M + rest_height(bolt_id, state, tilt)
    return PartEstimate("base", bolt_id, (*BASE_XY, z), part_orientation(bolt_id, state, BASE_YAW, tilt))


def _washer() -> PartEstimate:
    return PartEstimate("ring", "washer_m33", (0.70, -0.35, -0.1845), (1.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize("bolt_id", ["bolt_m24x70", "bolt_m30x100"])
@pytest.mark.parametrize("tilt_deg", [0.0, 4.0, 6.0, 11.0, 12.0, 15.0, 25.0, 36.0])
def test_a_base_bolt_on_its_head_takes_a_washer_at_any_read_lean(bolt_id: str, tilt_deg: float) -> None:
    """Up to f37b174 a read lean of 11.5 degrees or more made this None, and the placement was skipped."""
    assert stack_kind(_washer(), _read_bolt(bolt_id, tilt_deg), Placement("ring", "", on="base")) == PartKind.WASHER


@pytest.mark.parametrize("orientation", [
    None,                                # read as leaning past the controller's on-head limit (about 37 degrees)
    (1.0, 0.0, 0.0, 0.0),                # lying
    (np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0),   # head up
])
def test_a_base_bolt_that_is_not_on_its_head_takes_no_washer(orientation) -> None:
    from dataclasses import replace

    bolt = _read_bolt("bolt_m30x100", 38.0)
    if orientation is not None:
        bolt = replace(bolt, orientation=orientation)
    assert stack_kind(_washer(), bolt, Placement("ring", "", on="base")) is None


@pytest.mark.parametrize("bolt_id", ["bolt_m24x70", "bolt_m30x100"])
@pytest.mark.parametrize("tilt_deg", [12.0, 15.0, 25.0, 36.0])
def test_washer_goes_straight_down_over_a_base_bolt_read_as_leaning(bolt_id: str, tilt_deg: float) -> None:
    """A free-standing bolt is upright, so the washer comes down over where the bolt stands, not over where a
    misread lean would put its tip. The release is never lower than for the same bolt read upright."""
    p, drop = DEFAULT_PARAMS, 0.135
    release, approach = washer_on_bolt(_read_bolt(bolt_id, tilt_deg), 0.0, drop, p)
    upright_release, upright_approach = washer_on_bolt(_read_bolt(bolt_id, 0.0), 0.0, drop, p)
    np.testing.assert_allclose(release.position[:2], BASE_XY)
    np.testing.assert_allclose(approach[:2], BASE_XY)
    assert 0.0 <= release.position[2] - upright_release.position[2] < 0.005
    assert 0.0 <= approach[2] - upright_approach[2] < 0.005


@pytest.mark.parametrize("tilt_deg", [6.0, 11.0])
def test_washer_still_follows_a_small_read_lean(tilt_deg: float) -> None:
    """Leans the old limit already accepted are handled as before: down along the read axis, tip first."""
    import math

    bolt = _read_bolt("bolt_m30x100", tilt_deg)
    release, approach = washer_on_bolt(bolt, 0.0, 0.135, DEFAULT_PARAMS)
    lean = np.array([math.cos(BASE_YAW), math.sin(BASE_YAW)])            # the head's side; the tip is opposite
    half = (bolt.kit.length + bolt.kit.height) / 2000
    tip_offset = half * math.sin(math.radians(tilt_deg))
    np.testing.assert_allclose(approach[:2], np.array(BASE_XY) - lean * tip_offset, atol=1e-9)
    bearing_offset = (bolt.kit.length - bolt.kit.height) / 2000 * math.sin(math.radians(tilt_deg))
    np.testing.assert_allclose(release.position[:2], np.array(BASE_XY) + lean * bearing_offset, atol=1e-9)


@pytest.mark.parametrize("tilt_deg", [0.0, 12.0, 15.0, 30.0])
def test_controller_picks_the_washer_for_a_base_bolt_read_as_leaning(tilt_deg: float) -> None:
    """The whole decision: with the base read 12 degrees or more off upright the controller used to note
    'skipped unsupported placement' and move on, which scores nothing for the washer."""
    controller = Controller()
    scene = SceneEstimate(FIXTURE, (_washer(), _read_bolt("bolt_m30x100", tilt_deg)))
    spec = TaskSpec((Placement("ring", "", on="base"),))
    actions = controller.plan(scene, spec, HOME_Q, 1.0)
    state = controller.state
    assert not state.notes and state.placement_index == 0 and state.phase == Phase.DESCEND
    assert any(any(action["values"]) for action in actions)


def _release_tcp(tilt_deg: float) -> tuple[np.ndarray, float, list[str]]:
    """Plan the whole washer placement with perfect tracking: TCP where the gripper first reopens, the lowest TCP
    height on the way, and the controller's notes."""
    controller = Controller()
    scene = SceneEstimate(FIXTURE, (_washer(), _read_bolt("bolt_m30x100", tilt_deg)))
    spec = TaskSpec((Placement("ring", "", on="base"),))
    q, gripper, closed, release, lowest = np.asarray(HOME_Q, float), 1.0, False, None, np.inf
    for _ in range(400):
        for action in controller.plan(scene, spec, tuple(q), gripper):
            if closed and release is None and action["gripper"] > gripper:
                release = controller.kin.tcp(q).position.copy()
            q, gripper = q + np.asarray(action["values"]), action["gripper"]
            closed = closed or gripper == 0.0
            lowest = min(lowest, float(controller.kin.tcp(q).position[2]))
        if controller.done:
            break
    assert controller.done and release is not None
    return release, lowest, controller.state.notes


@pytest.mark.parametrize("tilt_deg", [12.0, 15.0, 30.0, 36.0])
def test_placement_onto_a_base_read_as_leaning_is_the_upright_one_slightly_higher(tilt_deg: float) -> None:
    """No new motion: the washer is released over the same spot as for the bolt read upright, at most 5 mm
    higher, and the TCP never goes lower on the way."""
    upright, upright_lowest, _ = _release_tcp(0.0)
    release, lowest, notes = _release_tcp(tilt_deg)
    assert not notes
    np.testing.assert_allclose(release[:2], upright[:2], atol=5e-4)
    assert -1e-4 <= release[2] - upright[2] < 0.005
    assert lowest >= upright_lowest - 1e-4
