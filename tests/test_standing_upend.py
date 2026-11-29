"""A lying bolt is turned head-down in the hand and stood in the tray (policy/controller/standing_tray.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.kit import KIT, TRAY_FLOOR_Z, TRAY_INNER_X, TRAY_INNER_Y  # noqa: E402
from policy.common.types import FixtureEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS as P  # noqa: E402
from policy.controller.grasp import MM, bolt_axis_points, quat_to_matrix  # noqa: E402
from policy.controller.standing_tray import (  # noqa: E402
    bolt_near_tip_grasp, standing_in_tray, upend_grip_height, upend_in_tray, upend_pick_rotation, upend_releases,
    upend_rotation)
from policy.controller.state_machine import CLOSED, Controller, Phase  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402
from policy.learned.scene_geometry import rest_height  # noqa: E402
from policy.learned.scene_reader import PartDetection, scene_estimate  # noqa: E402
from policy.safety import SAFETY_BOX_MARGIN_M  # noqa: E402

FIXTURE = FixtureEstimate((0.559, 0.019, TABLE_Z_M), -1.338)
STAND = Placement("part0", "tray", pose="standing")
BOLTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def _scene(kit: str, state: str = "lying", yaw_deg: float = 90.0) -> SceneEstimate:
    part = PartDetection(kit, state, 0.9, (0.72, -0.22, TABLE_Z_M + rest_height(kit, state)),
                         math.radians(yaw_deg), (0.0, 0.0))
    return scene_estimate(FIXTURE, [part])


def test_only_a_bolt_that_does_not_stand_yet_is_upended() -> None:
    lying, standing = _scene("bolt_m24x70").part("part0"), _scene("bolt_m24x70", "on_head").part("part0")
    assert upend_in_tray(STAND, lying) and not standing_in_tray(STAND, lying)
    assert standing_in_tray(STAND, standing) and not upend_in_tray(STAND, standing)
    assert not upend_in_tray(Placement("part0", "tray"), lying)              # no pose asked: it may lie
    assert not upend_in_tray(STAND, _scene("nut_m24").part("part0"))
    assert not upend_in_tray(STAND, None)


@pytest.mark.parametrize("kit", BOLTS)
def test_the_pick_is_near_the_tip_with_tcp_x_towards_the_head(kit: str) -> None:
    part = _scene(kit, yaw_deg=30.0).part("part0")
    grasp = bolt_near_tip_grasp(part, P)
    axis = quat_to_matrix(part.orientation)[:, 0]
    assert grasp.yaws == (pytest.approx(math.atan2(axis[1], axis[0])),)
    face = np.asarray(part.position) + axis * bolt_axis_points(part.kit)["head_top"]
    along = float((face[:2] - grasp.position[:2]) @ axis[:2] / np.linalg.norm(axis[:2]))
    height = upend_grip_height(part.kit, P)
    assert along == pytest.approx(height * float(np.linalg.norm(axis[:2])), abs=1e-6)
    total = (part.kit.length + part.kit.height) * MM
    assert P.upend_min_grip_height_m <= height <= P.upend_max_grip_height_m
    assert height - P.pad_half_width_m > 0.0 and height < total                # the pads are on the shank
    assert grasp.position[2] >= TABLE_Z_M + P.fingertip_clear_tcp_m


def test_release_rotation_points_the_head_down_and_the_pitched_pick_lowers_the_approach() -> None:
    flat = np.array([1.0, 0.0, 0.0])                                             # bolt across a straight-down grasp
    pitched = upend_pick_rotation(0.2).T @ flat                                  # the same bolt in a pitched grasp
    for head_in_tcp, pitch in ((flat, 0.0), (pitched, 0.2)):
        r = upend_rotation(head_in_tcp, 0.7, 0.0)
        np.testing.assert_allclose(r @ head_in_tcp, [0.0, 0.0, -1.0], atol=1e-9)
        np.testing.assert_allclose(r[:2, 2] / np.linalg.norm(r[:2, 2]), [math.cos(0.7), math.sin(0.7)], atol=1e-9)
        assert r[2, 2] == pytest.approx(-math.sin(pitch), abs=1e-9)             # approach pitched down by the pick
    leaning = upend_rotation(flat, 0.7, 0.15)
    head = leaning @ flat
    assert math.acos(-head[2]) == pytest.approx(0.15, abs=1e-9)
    assert head[:2] @ np.array([math.cos(0.7), math.sin(0.7)]) < 0.0             # head back, tip away from the wrist
    assert leaning[2, 2] == pytest.approx(-math.sin(0.15), abs=1e-9)


def test_release_spots_keep_the_head_inside_the_tray() -> None:
    for kit in BOLTS:
        releases = upend_releases(FIXTURE, KIT[kit], P)
        assert releases[0][1:] == (FIXTURE.yaw, P.upend_leans_rad[0])           # square to the outer wall first
        assert [lean for _, _, lean in releases] == sorted(lean for _, _, lean in releases)
        corner = KIT[kit].across_flats * MM / math.sqrt(3.0)
        c, s = math.cos(FIXTURE.yaw), math.sin(FIXTURE.yaw)
        for floor, _, _ in releases:
            dx, dy = floor[0] - FIXTURE.position[0], floor[1] - FIXTURE.position[1]
            local = np.array([c * dx + s * dy, -s * dx + c * dy]) / MM
            assert TRAY_INNER_X[0] + corner / MM < local[0] < TRAY_INNER_X[1] - corner / MM
            assert TRAY_INNER_Y[0] + corner / MM < local[1] < TRAY_INNER_Y[1] - corner / MM
            assert floor[2] == pytest.approx(TABLE_Z_M + TRAY_FLOOR_Z * MM)


def _run(kin: Kinematics, scene: SceneEstimate, until: Phase | None = None):
    """Roll the controller's own commands forward (no physics): targets, the TCP at the closure and at the
    release, and the notes."""
    controller = Controller(kin, visual_recovery=True)
    spec = TaskSpec((STAND,))
    target, grip, steps = np.array(HOME_Q), 1.0, 0
    grasp_tcp = release_q = None
    while steps < 900 and controller.state.phase != Phase.DONE and controller.state.placement_index < 1:
        if until is not None and controller.state.phase == until:
            break
        for action in controller.plan(scene, spec, tuple(target), grip, observed_gripper=0.2 if grip < 0.5 else 1.0):
            delta = np.asarray(action["values"])
            assert np.max(np.abs(delta)) <= 0.05 + 1e-9
            target = target + delta
            steps += 1
            if action["gripper"] == CLOSED and grip != CLOSED and grasp_tcp is None:
                grasp_tcp = kin.tcp(target)
            if grip == CLOSED and action["gripper"] > CLOSED and release_q is None:
                release_q = target.copy()
            grip = action["gripper"]
    return controller, target, grasp_tcp, release_q


@pytest.mark.parametrize("kit", BOLTS)
def test_a_lying_bolt_is_released_upright_on_the_tray_floor(kin: Kinematics, kit: str) -> None:
    scene = _scene(kit)
    part = scene.part("part0")
    controller, _, grasp_tcp, release_q = _run(kin, scene)
    assert controller.state.placement_index == 1 and not controller.state.notes
    assert grasp_tcp is not None and release_q is not None
    assert math.acos(-grasp_tcp.rotation[2, 2]) == pytest.approx(P.upend_pick_pitches_rad[0], abs=1e-3)
    release = kin.tcp(release_q)
    turn = release.rotation @ grasp_tcp.rotation.T                              # the bolt rides with the hand
    head = turn @ quat_to_matrix(part.orientation)[:, 0]
    centre = release.position + turn @ (np.asarray(part.position) - grasp_tcp.position)
    face = centre + head * bolt_axis_points(part.kit)["head_top"]
    assert math.degrees(math.acos(-head[2])) < 0.1                              # upright: nothing left to rock
    assert face[2] - (TABLE_Z_M + TRAY_FLOOR_Z * MM) == pytest.approx(P.standing_release_gap_m, abs=5e-4)
    c, s = math.cos(FIXTURE.yaw), math.sin(FIXTURE.yaw)
    dx, dy = face[0] - FIXTURE.position[0], face[1] - FIXTURE.position[1]
    local = np.array([c * dx + s * dy, -s * dx + c * dy]) / MM
    corner = part.kit.across_flats / math.sqrt(3.0)
    assert TRAY_INNER_X[0] + corner < local[0] < TRAY_INNER_X[1] - corner
    assert TRAY_INNER_Y[0] + corner < local[1] < TRAY_INNER_Y[1] - corner
    assert release.rotation[2, 2] < 0.0                                         # approach pitched down, wrist up
    assert kin.safety_box_margin(release_q) >= SAFETY_BOX_MARGIN_M
    assert kin.table_clearance(release_q)[0] >= 0.01


def test_the_upend_decision_holds_once_the_bolt_is_in_the_hand(kin: Kinematics) -> None:
    """With ground truth the held bolt reads as standing on its head as soon as it is turned: the placement must
    not switch to the standing-start skill half way."""
    scene = _scene("bolt_m24x70")
    controller, target, _, _ = _run(kin, scene, until=Phase.OVER_SEAT)
    assert controller.state.bolt_upend and controller.state.phase == Phase.OVER_SEAT
    upright = _scene("bolt_m24x70", "on_head")
    assert standing_in_tray(STAND, upright.part("part0"))
    controller.plan(upright, TaskSpec((STAND,)), tuple(target), CLOSED, observed_gripper=0.2)
    assert controller.state.bolt_upend and not controller.state.standing_tray and controller.state.bolt_hole
