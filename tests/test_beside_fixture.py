"""A part a re-look finds against the fixture: its new pose is kept, and the planner makes the pick safe."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:  # the starter SDK package lives in rc_sdk/rc_sdk
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, Placement, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.motion import PlanningError  # noqa: E402
from policy.controller.state_machine import Controller, Phase  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402
from policy.learned.scene_geometry import rest_height  # noqa: E402
from policy.learned.scene_policy import Episode, ScenePolicy  # noqa: E402
from policy.learned.scene_reader import PartDetection, ViewReading, fixture_distance, scene_estimate  # noqa: E402

FIXTURE = FixtureEstimate((0.56, 0.02, TABLE_Z_M), -1.34, 0.95)
FAR_XY = (0.66, -0.30)
# 20 mm outside the block's -y face (fixture frame), where a leaning bolt stands.
BESIDE_XY = (0.56 + 0.135 * np.sin(-1.34), 0.02 - 0.135 * np.cos(-1.34))


def _detection(kit: str, state: str, xy: tuple[float, float]) -> PartDetection:
    return PartDetection(kit, state, 0.9, (xy[0], xy[1], TABLE_Z_M + rest_height(kit, state)), 0.3, (300.0, 100.0))


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


class _Reader:
    def __init__(self, detection: PartDetection) -> None:
        self.detection = detection

    def read(self, image, camera) -> ViewReading:
        return ViewReading(FIXTURE, 8, 0.0005, (self.detection,))


def _episode(kin: Kinematics, kit: str, state: str, params=DEFAULT_PARAMS) -> Episode:
    ep = Episode("beside")
    ep.scene = scene_estimate(FIXTURE, [_detection(kit, state, FAR_XY)])
    ep.spec = TaskSpec((Placement("part0", "tray"),))
    ep.controller = Controller(kin, params, visual_recovery=True)
    return ep


def test_the_test_spot_is_inside_the_keep_out() -> None:
    assert 0.0 < fixture_distance(FIXTURE, BESIDE_XY) < DEFAULT_PARAMS.fixture_keepout_m
    assert fixture_distance(FIXTURE, FAR_XY) > DEFAULT_PARAMS.fixture_keepout_m


@pytest.mark.parametrize("kit,state", [("bolt_m16x50", "on_head"), ("washer_m33", "flat")])
def test_relook_keeps_the_pose_of_a_part_against_the_fixture(kin: Kinematics, kit: str, state: str) -> None:
    policy = ScenePolicy()
    policy.scene_reader = _Reader(_detection(kit, state, BESIDE_XY))
    ep = _episode(kin, kit, state)
    assert policy._refresh_part(ep, "part0", None, None, 0.45)                 # noqa: SLF001
    assert ep.scene.part("part0").position[:2] == pytest.approx(BESIDE_XY)      # never a pose known to be wrong
    assert "part0" in ep.controller._beside_fixture                             # noqa: SLF001
    policy.scene_reader = _Reader(_detection(kit, state, FAR_XY))               # found away from it again
    assert policy._refresh_part(ep, "part0", None, None, 0.45)                 # noqa: SLF001
    assert "part0" not in ep.controller._beside_fixture                         # noqa: SLF001


def test_switched_off_the_relook_is_refused_as_before(kin: Kinematics) -> None:
    policy = ScenePolicy()
    policy.scene_reader = _Reader(_detection("bolt_m16x50", "on_head", BESIDE_XY))
    ep = _episode(kin, "bolt_m16x50", "on_head", replace(DEFAULT_PARAMS, refresh_beside_fixture=0))
    before = ep.scene
    assert not policy._refresh_part(ep, "part0", None, None, 0.45)             # noqa: SLF001
    assert ep.scene is before and not ep.controller._beside_fixture             # noqa: SLF001


def test_a_washer_against_the_fixture_is_skipped_with_a_note(kin: Kinematics) -> None:
    scene = scene_estimate(FIXTURE, [_detection("washer_m33", "flat", BESIDE_XY), _detection("nut_m24", "flat", FAR_XY)])
    spec = TaskSpec((Placement("part0", "tray"), Placement("part1", "tray")))
    controller = Controller(kin, visual_recovery=True)
    controller.set_beside_fixture("part0", True)
    actions = controller.plan(scene, spec, tuple(HOME_Q), 1.0, observed_gripper=1.0)
    st = controller.state
    assert st.notes == ["skipped part0: it lies against the fixture"]
    assert st.placement_index == 1 and st.phase != Phase.DONE and actions      # the nut goes on at once
    controller.reset()
    assert not controller._beside_fixture                                       # noqa: SLF001


def test_another_part_against_the_fixture_needs_a_clear_closing_sweep(kin: Kinematics, monkeypatch) -> None:
    scene = scene_estimate(FIXTURE, [_detection("nut_m24", "flat", BESIDE_XY)])
    spec = TaskSpec((Placement("part0", "tray"),))
    checked: list[float] = []

    def plan(marked: bool, blocked: bool) -> Controller:
        controller = Controller(kin, visual_recovery=True)
        controller.set_beside_fixture("part0", marked)

        def check(scene_, path, opening, finger_clearance=None):
            checked.append(opening)
            if blocked:
                raise PlanningError("bolt motion lacks fixture, arm or finger clearance")

        monkeypatch.setattr(controller, "_check_bolt_path", check)
        controller.plan(scene, spec, tuple(HOME_Q), 1.0, observed_gripper=1.0)
        return controller

    assert plan(marked=False, blocked=True).state.phase == Phase.DESCEND and not checked   # as before: no check
    clear = plan(marked=True, blocked=False)
    assert clear.state.phase == Phase.DESCEND and not clear.state.notes
    assert checked[0] == 1.0 and checked[-1] == 0.0 and len(checked) >= 9       # open descent, then the closure
    blocked = plan(marked=True, blocked=True)
    assert blocked.state.phase == Phase.PREGRASP and blocked.state.retries == 1
    assert blocked.state.notes == ["pregrasp: no reachable grasp for part0"]


def _leaning_bolt():
    """bolt_and_nut_to_fixture seed 3 (public), traced: the M16 on its head, leaning 35 degrees on the block."""
    from policy.common.types import PartEstimate

    fixture = FixtureEstimate((0.57974, -0.01748, TABLE_Z_M), -1.77495, 1.0)
    x = np.array([-0.12, -0.56, -0.82]) / np.linalg.norm([-0.12, -0.56, -0.82])     # head direction
    y = np.cross([0.0, 0.0, 1.0], x) / np.linalg.norm(np.cross([0.0, 0.0, 1.0], x))
    r = np.column_stack((x, y, np.cross(x, y)))
    w = np.sqrt(1.0 + r[0, 0] + r[1, 1] + r[2, 2]) / 2.0
    quat = (w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w))
    return fixture, PartEstimate("bolt", "bolt_m16x50", (0.609, -0.175, TABLE_Z_M + 0.031), quat), x


def test_a_bolt_leaning_on_the_block_is_gripped_where_the_fingers_clear_it(kin: Kinematics) -> None:
    from policy.common.types import SceneEstimate
    from policy.controller.grasp import bolt_axis_points, bolt_standing_grasp, fixture_gap

    fixture, bolt, head = _leaning_bolt()
    grasp = bolt_standing_grasp(bolt, bolt.kit, fixture, DEFAULT_PARAMS)
    assert fixture_gap(fixture, grasp.position[:2]) >= DEFAULT_PARAMS.bolt_lean_finger_room_m - 1e-6
    # The shank still passes between the pads: within their width of the TCP's centre line at the pads' height.
    along = (grasp.position[2] - DEFAULT_PARAMS.fingertip_below_tcp_m + 0.02 - bolt.position[2]) / head[2]
    on_shank = np.asarray(bolt.position) + head * along
    points = bolt_axis_points(bolt.kit)
    assert points["tip"] < along < points["under_head"]
    assert np.linalg.norm(on_shank[:2] - grasp.position[:2]) < DEFAULT_PARAMS.pad_half_width_m

    controller = Controller(kin, visual_recovery=True)
    scene = SceneEstimate(fixture=fixture, parts=(bolt,), privileged=False)
    controller.plan(scene, TaskSpec((Placement("bolt", "bore_m16"),)), tuple(HOME_Q), 1.0, observed_gripper=1.0)
    st = controller.state
    assert st.phase == Phase.DESCEND and not st.notes
    assert st.bolt_grasp_tcp.rotation[2, 2] == pytest.approx(-1.0, abs=1e-6)    # straight down, not the tip grasp
    np.testing.assert_allclose(st.bolt_grasp_tcp.position[:2], grasp.position[:2], atol=1e-4)


def test_an_upright_bolt_beside_the_block_keeps_its_grasp_point() -> None:
    from policy.controller.grasp import bolt_axis_points, bolt_standing_grasp

    fixture, bolt, _ = _leaning_bolt()
    upright = replace(bolt, orientation=(0.70710678, 0.0, 0.70710678, 0.0))      # body +x straight down
    grasp = bolt_standing_grasp(upright, upright.kit, fixture, DEFAULT_PARAMS)
    np.testing.assert_allclose(grasp.position[:2], upright.position[:2], atol=1e-9)
    assert bolt_axis_points(upright.kit)["under_head"] > 0.0
