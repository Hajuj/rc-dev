from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, Placement, TaskSpec  # noqa: E402
from policy.controller.grasp import head_clear_tcp_z  # noqa: E402
from policy.controller.motion import PlanningError  # noqa: E402
from policy.controller.pads import fingertip_depth, fingertip_low_point  # noqa: E402
from policy.controller.state_machine import GRASP_CLOSURE_SAMPLES, Controller, Phase  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402
from policy.learned.scene_geometry import rest_height  # noqa: E402
from policy.learned.scene_policy import FIXTURE_KEEPOUT_M, PART_LOOK, Episode, ScenePolicy  # noqa: E402
from policy.learned.scene_reader import PartDetection, ViewReading, fixture_distance, scene_estimate  # noqa: E402

FIXTURE = FixtureEstimate((0.57974, -0.01748, TABLE_Z_M), -1.77495)
LEANING_XY = (0.609, -0.175)
FAR_XY = (0.61, -0.24)
BOLT = "bolt_m16x50"


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def _seen(kit: str, state: str, xy: tuple[float, float], tilt: float = 0.0) -> PartDetection:
    return PartDetection(kit, state, 0.95, (*xy, TABLE_Z_M + rest_height(kit, state, tilt)),
                         math.atan2(-0.56, -0.12), (300.0, 100.0), tilt=tilt)


def _episode(kin: Kinematics, kit: str, initial: str, seat: str) -> Episode:
    scene = scene_estimate(FIXTURE, [_seen(kit, initial, FAR_XY)])
    spec = TaskSpec((Placement("part0", seat),))
    return Episode("relook", Controller(kin, visual_recovery=True), scene=scene, spec=spec,
                   look_purpose=PART_LOOK, relook_track="part0", relook_xy=FAR_XY)


def _policy(seen: PartDetection) -> ScenePolicy:
    policy = ScenePolicy()
    policy.scene_reader = SimpleNamespace(read=lambda *_: ViewReading(FIXTURE, 8, 0.0005, (seen,)))
    return policy


@pytest.mark.parametrize("blocked", [False, True])
def test_leaning_bolt_relook_uses_guarded_shank_pick(kin: Kinematics, monkeypatch: pytest.MonkeyPatch,
                                                     blocked: bool) -> None:
    ep = _episode(kin, BOLT, "on_head", "bore_m16")
    controller = ep.controller
    policy = _policy(_seen(BOLT, "on_head", LEANING_XY, math.radians(35)))
    assert 0.0 < fixture_distance(FIXTURE, LEANING_XY) < FIXTURE_KEEPOUT_M
    controller.state.retries = controller.state.empty_bolt_grasps = 1
    monkeypatch.setattr(policy, "_camera", lambda _: object())
    monkeypatch.setattr(policy, "_rgb", lambda *_: object())
    checked = []
    check = controller._check_bolt_path

    def check_path(scene, path, opening, *args, **kwargs):
        if len(path) == 1:
            checked.append(opening)
            if blocked and opening not in (controller.params.bolt_standing_preopen / 2, 0.0):
                raise PlanningError("a jaw crosses the fixture during closure")
        check(scene, path, opening, *args, **kwargs)

    monkeypatch.setattr(controller, "_check_bolt_path", check_path)
    assert not policy._after_look(ep, {})
    bolt = ep.scene.part("part0")
    assert bolt.position[:2] == pytest.approx(LEANING_XY)
    controller.plan(ep.scene, ep.spec, HOME_Q, 1.0, observed_gripper=1.0)
    assert any(0 < width < controller.params.bolt_standing_preopen and
               width != controller.params.bolt_standing_preopen / 2 for width in checked)
    if blocked:
        assert controller.state.phase == Phase.DONE
        assert controller.state.notes == ["pregrasp: no reachable grasp for part0"]
    else:
        assert controller.state.phase == Phase.DESCEND
        grasp = controller.state.bolt_grasp_tcp
        assert controller.state.bolt_pick_opening == controller.params.bolt_standing_preopen
        gap_m = bolt.kit.shank_diameter * 1e-3
        head_z = head_clear_tcp_z(bolt, bolt.kit, controller.params) - fingertip_depth(gap_m, controller.params)
        assert grasp.position[2] + fingertip_low_point(grasp.rotation, gap_m, controller.params) >= head_z - 1e-4


def test_guarded_closure_rejects_tilted_grasp_that_strikes_table(kin: Kinematics) -> None:
    ep = _episode(kin, BOLT, "on_head", "bore_m16")
    controller = ep.controller
    seen = replace(_seen(BOLT, "lying", (0.66691, -0.20053)), yaw=-2.14857)
    policy = _policy(seen)
    assert policy._refresh_part(ep, "part0", None, None, 0.45)
    assert controller.state.fixture_pick_track == "part0"
    controller.state.retries = controller.state.empty_bolt_grasps = 1

    controller.plan(ep.scene, ep.spec, HOME_Q, 1.0, observed_gripper=1.0)

    st = controller.state
    if st.phase == Phase.DONE:
        assert st.notes == ["pregrasp: no reachable grasp for part0"]
    else:
        assert st.phase == Phase.DESCEND
        for aperture in np.linspace(st.bolt_pick_opening, 0.0, GRASP_CLOSURE_SAMPLES + 1)[1:]:
            assert controller._bolt_clearance.clear(
                [st.bolt_descent[-1]], ep.scene.fixture, aperture, -controller.params.bolt_grip_table_interference_m,
                allow_pad_contact=aperture != 0.0)


@pytest.mark.parametrize(("kit", "state", "seat", "xy", "accepted"), [
    (BOLT, "lying", "bore_m16", LEANING_XY, True),
    (BOLT, "lying", "bore_m16", FIXTURE.position[:2], False),
    (BOLT, "on_head", "bore_m16", LEANING_XY, False),
    (BOLT, "lying", "tray", LEANING_XY, False),
    ("washer_m33", "flat", "tray", LEANING_XY, False),
])
def test_keepout_only_admits_guarded_bolts_outside_the_fixture(
        kin: Kinematics, kit: str, state: str, seat: str, xy: tuple[float, float], accepted: bool) -> None:
    ep = _episode(kin, kit, state, seat)
    policy = _policy(_seen(kit, state, xy))
    before = ep.scene
    assert policy._refresh_part(ep, "part0", None, None, 0.45) == accepted
    assert (ep.scene is not before) == accepted
    if accepted:
        policy.scene_reader = _policy(_seen(kit, state, FAR_XY)).scene_reader
        assert policy._refresh_part(ep, "part0", None, None, 0.45)
        assert ep.controller.state.fixture_pick_track is None
