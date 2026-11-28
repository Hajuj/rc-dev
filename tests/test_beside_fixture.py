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
