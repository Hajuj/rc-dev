"""A nut on edge bound for the tray is gripped as it stands; for a pocket it is still pushed over first."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.kit import KIT  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.grasp import classify_nut, quat_to_matrix  # noqa: E402
from policy.controller.nut_on_edge import nut_edge_grasp, tray_slot_offset  # noqa: E402
from policy.controller.pads import fingertip_depth  # noqa: E402
from policy.controller.state_machine import CLOSED, OPEN, Controller, Phase  # noqa: E402
from policy.common.types import StartState  # noqa: E402
from policy.kinematics import Kinematics, down_rotation  # noqa: E402

MM = 1e-3
FIXTURE = FixtureEstimate((0.62, 0.05, TABLE_Z_M), 0.2)
AXIS_YAW = 0.7


def _nut_on_edge(kit_id: str) -> PartEstimate:
    """A nut standing on a flat with its axis horizontal, heading AXIS_YAW."""
    half = AXIS_YAW / 2
    yaw = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
    tip = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])          # body z onto the horizontal
    w1, x1, y1, z1 = yaw
    w2, x2, y2, z2 = tip
    quat = (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    z = TABLE_Z_M + 0.5 * KIT[kit_id].across_flats * MM
    return PartEstimate("nut", kit_id, (0.62, -0.3, z), tuple(float(v) for v in quat), start_state=StartState.ON_EDGE)


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


@pytest.mark.parametrize("kit_id", ["nut_m20", "nut_m24", "nut_m36"])
def test_edge_grasp_closes_across_the_faces_just_above_the_table(kit_id: str) -> None:
    nut, kit = _nut_on_edge(kit_id), KIT[kit_id]
    rot = quat_to_matrix(nut.orientation)
    assert classify_nut(rot) == StartState.ON_EDGE
    grasp = nut_edge_grasp(nut, kit, DEFAULT_PARAMS)
    axis = rot[:2, 2] / np.linalg.norm(rot[:2, 2])
    for yaw in grasp.yaws:
        fingers = down_rotation(yaw)[:2, 1]                           # TCP +y: the fingers open along it
        assert abs(float(fingers @ axis)) == pytest.approx(1.0, abs=1e-6)
    tips = grasp.position[2] - fingertip_depth(kit.height * MM, DEFAULT_PARAMS) - TABLE_Z_M
    assert tips == pytest.approx(DEFAULT_PARAMS.nut_edge_tip_clearance_m)
    assert grasp.drop_m == pytest.approx(grasp.position[2] - TABLE_Z_M)
    np.testing.assert_allclose(grasp.position[:2], nut.position[:2])


@pytest.mark.parametrize(("seat", "after_pushes", "direct"), [
    ("tray", 0, True), ("hex_m24", 0, False), ("tray", 1, False), ("tray", 99, False)])
def test_only_tray_placements_skip_the_push(kin: Kinematics, seat: str, after_pushes: int, direct: bool) -> None:
    controller = Controller(kin, replace(DEFAULT_PARAMS, nut_edge_grasp_after_pushes=after_pushes))
    nut = _nut_on_edge("nut_m24")
    controller._plan_start = np.array(HOME_Q)
    scene, spec = SceneEstimate(FIXTURE, (nut,), privileged=True), TaskSpec((Placement("nut", seat),))
    controller._advance(scene, spec, np.array(HOME_Q), OPEN, observed_gripper=1.0)
    st = controller.state
    grips = {grip for _, grip in controller._queue}
    if direct:
        assert st.phase == Phase.DESCEND and st.topples == 0 and grips == {OPEN}
        np.testing.assert_allclose(st.grasp.position, nut_edge_grasp(nut, nut.kit, controller.params).position)
    else:
        assert st.topples == 1 and CLOSED in grips                    # the push is made with closed fingers


def test_tray_placements_get_separate_spots() -> None:
    p = DEFAULT_PARAMS
    two = TaskSpec((Placement("a", "tray"), Placement("b", "tray")))
    assert tray_slot_offset(two, 0, p) == pytest.approx(-0.5 * p.nut_edge_tray_spacing_m)
    assert tray_slot_offset(two, 1, p) == pytest.approx(0.5 * p.nut_edge_tray_spacing_m)
    assert tray_slot_offset(TaskSpec((Placement("a", "tray"),)), 0, p) == 0.0
    mixed = TaskSpec((Placement("a", "hex_m24"), Placement("b", "tray"), Placement("c", "tray"), Placement("d", "tray")))
    assert tray_slot_offset(mixed, 0, p) == 0.0
    assert [tray_slot_offset(mixed, i, p) for i in (1, 2, 3)] == pytest.approx(
        [-p.nut_edge_tray_reach_m, 0.0, p.nut_edge_tray_reach_m])


def test_second_nut_on_edge_is_released_beside_the_first(kin: Kinematics) -> None:
    """Two nuts on edge dropped at the same spot stay stacked (recorded: ho_twin_nuts_to_tray seeds 0, 3, 6)."""
    from policy.controller.grasp import tray_release

    controller = Controller(kin, replace(DEFAULT_PARAMS, nut_edge_grasp_after_pushes=0))
    nut = _nut_on_edge("nut_m36")
    spec = TaskSpec((Placement("other", "tray"), Placement("nut", "tray")))
    scene = SceneEstimate(FIXTURE, (nut,), privileged=True)
    st = controller.state
    st.placement_index = 1
    controller._plan_start = np.array(HOME_Q)
    controller._advance(scene, spec, np.array(HOME_Q), OPEN, observed_gripper=1.0)
    assert st.phase == Phase.DESCEND and st.tray_shift_m == pytest.approx(0.5 * controller.params.nut_edge_tray_spacing_m)
    start = controller._queue[-1][0]
    controller._queue.clear()
    st.phase = Phase.OVER_SEAT
    controller._plan_start = start
    controller._advance(scene, spec, start, CLOSED, observed_gripper=0.3)
    centre = tray_release(FIXTURE, st.grasp.drop_m, False, controller.params).position
    along = np.array([math.cos(FIXTURE.yaw + math.pi / 2), math.sin(FIXTURE.yaw + math.pi / 2)])
    assert float((st.release.position[:2] - centre[:2]) @ along) == pytest.approx(st.tray_shift_m, abs=1e-3)
