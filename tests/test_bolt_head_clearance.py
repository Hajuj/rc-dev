"""A lying bolt is gripped with the whole pad on the shank, and a grip nearer the tip is not pushed deeper for it."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.kit import FIXTURE_TOP_Z, KIT  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.grasp import bolt_axis_points, bolt_near_head_grasp  # noqa: E402
from policy.controller.motion import PlanningError  # noqa: E402
from policy.controller.state_machine import Controller  # noqa: E402
from policy.kinematics import Kinematics, Pose  # noqa: E402

MM = 1e-3


def _lying(kit_id: str) -> PartEstimate:
    kit = KIT[kit_id]
    return PartEstimate("bolt", kit_id, (0.6, -0.3, TABLE_Z_M + 0.5 * kit.shank_diameter * MM), (1.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize("kit_id", ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"])
def test_pads_stay_clear_of_the_head(kit_id: str) -> None:
    p = DEFAULT_PARAMS
    bolt = _lying(kit_id)
    grasp = bolt_near_head_grasp(bolt, bolt.kit, p)
    under_head = bolt.position[0] + bolt_axis_points(bolt.kit)["under_head"]      # the bolt lies along +x
    pad_edge_to_head = under_head - (grasp.position[0] + p.pad_half_width_m)
    assert pad_edge_to_head >= 1.0 * MM - 1e-9


def test_only_the_short_bolt_moves() -> None:
    """Against the 11 mm gap of before: the M16x50 grip moves 3.5 mm down the shank, M24 and M30 stay put."""
    old = replace(DEFAULT_PARAMS, bolt_upright_min_head_gap_m=0.011)
    shift = {kit_id: bolt_near_head_grasp(_lying(kit_id), KIT[kit_id], old).position[0]
             - bolt_near_head_grasp(_lying(kit_id), KIT[kit_id], DEFAULT_PARAMS).position[0]
             for kit_id in ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")}
    assert shift["bolt_m16x50"] == pytest.approx(3.5 * MM)
    assert shift["bolt_m24x70"] == pytest.approx(0.0) and shift["bolt_m30x100"] == pytest.approx(0.0)


@pytest.mark.parametrize("kit_id", ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"])
def test_lying_grasp_clears_the_table_even_if_the_gripper_closes_empty(kit_id: str) -> None:
    from policy.controller.grasp import grasp_candidate
    from policy.controller.pads import fingertip_depth

    bolt = _lying(kit_id)
    p = DEFAULT_PARAMS
    grasp = grasp_candidate(bolt, bolt.kit, p)
    assert grasp.position[2] - TABLE_Z_M - fingertip_depth(0.0, p) >= p.bolt_lying_grasp_table_clearance_m - 1e-9
    assert grasp.drop_m == pytest.approx(grasp.position[2] - TABLE_Z_M)


@pytest.mark.parametrize("kit_id", ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"])
def test_regrasp_increases_head_clearance_if_the_pad_is_close(kit_id: str) -> None:
    p = DEFAULT_PARAMS
    bolt = _lying(kit_id)
    first = bolt_near_head_grasp(bolt, bolt.kit, p)
    regrasp = bolt_near_head_grasp(bolt, bolt.kit, p, regrasp=True)
    under_head = bolt.position[0] + bolt_axis_points(bolt.kit)["under_head"]
    margin = under_head - regrasp.position[0] - p.pad_half_width_m
    assert margin >= p.bolt_regrasp_extra_head_clearance_m - 1e-9
    assert regrasp.position[0] <= first.position[0]


def test_repeated_regrasp_plans_a_larger_head_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = Controller(Kinematics())
    controller.state.bolt_hole = True
    bolt = _lying("bolt_m16x50")
    scene = SceneEstimate(FixtureEstimate((0.62, 0.25, TABLE_Z_M), 0.0), (bolt,))
    placement = Placement(bolt.track_id, "bore_m16")
    positions = []
    monkeypatch.setattr(controller, "_plan_bolt_grasp", lambda *args: positions.append(args[-1].position[0]))
    for attempt in (0, 1, 2):
        controller.state.retries = attempt
        controller._pregrasp(scene, bolt, placement, np.array(HOME_Q))
    assert positions[0] == positions[1]
    assert positions[2] < positions[1]


@pytest.mark.parametrize(("span_mm", "depth_mm", "tilt_rad"), [
    (39.0, 14.0, 0.0), (35.5, 10.5, 0.0), (57.0, 14.0, 0.0), (39.9, 14.0, 0.1), (35.5, 10.5, 0.1)])
def test_short_grip_span_is_seated_less_deep(monkeypatch: pytest.MonkeyPatch, span_mm: float, depth_mm: float,
                                             tilt_rad: float) -> None:
    """Depth = 14 mm less whatever the grip span lacks to 39 mm, whether the gripper is level or pitched."""
    kin = Kinematics()
    controller = Controller(kin)
    fixture = FixtureEstimate((0.62, 0.05, TABLE_Z_M), 0.0)
    top = TABLE_Z_M + FIXTURE_TOP_Z * MM
    start = np.array(HOME_Q)
    tcp = kin.tcp(start)
    c, s = np.cos(tilt_rad), np.sin(tilt_rad)
    level = np.column_stack([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [c, 0.0, -s]])        # pad width upright, approach pitched
    # Arithmetic of the depth only: no reachability or scene checks.
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *args, **kwargs: [start.copy()])
    monkeypatch.setattr(controller, "_check_bolt_path", lambda *args, **kwargs: None)
    controller.state.bolt_hole = True
    controller.state.bolt_tip_span_m = span_mm * MM
    tip_height = tcp.position[2] - 0.060                                              # tip 60 mm under the TCP
    insert, _, _ = controller._plan_bolt_insert(SceneEstimate(fixture, (), privileged=True), start,
                                                np.array([0.0, 0.0, top - tip_height]), level)
    assert (top - (insert[2] - 0.060)) / MM == pytest.approx(depth_mm, abs=0.05)


@pytest.mark.parametrize("span_mm, depths_mm", [(39.0, (14.0, 9.0, 6.0)), (35.5, (10.5, 5.5, 2.5))])
def test_every_insert_depth_tried_follows_the_grip_span(monkeypatch: pytest.MonkeyPatch, span_mm: float,
                                                        depths_mm: tuple[float, ...]) -> None:
    """Refused depths step down to a floor that is lower by the same span deficit: same gripper heights."""
    kin = Kinematics()
    controller = Controller(kin)
    fixture = FixtureEstimate((0.62, 0.05, TABLE_Z_M), 0.0)
    top = TABLE_Z_M + FIXTURE_TOP_Z * MM
    start = np.array(HOME_Q)
    tcp = kin.tcp(start)
    level = np.column_stack([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
    tried: list[float] = []

    def line(_kin, _start, pose, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        tried.append(float(pose.position[2]))
        return [start.copy()]

    def refuse(*args, **kwargs) -> None:  # noqa: ANN002, ANN003
        raise PlanningError("bolt motion lacks fixture, arm or finger clearance")

    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", line)
    monkeypatch.setattr(controller, "_check_bolt_path", refuse)
    controller.state.bolt_hole = True
    controller.state.bolt_tip_span_m = span_mm * MM
    tip_height = tcp.position[2] - 0.060
    with pytest.raises(PlanningError):
        controller._plan_bolt_insert(SceneEstimate(fixture, (), privileged=True), start,
                                     np.array([0.0, 0.0, top - tip_height]), level)
    depths = sorted({round((top - (z - 0.060)) / MM, 1) for z in tried if top - (z - 0.060) > 0.5 * MM}, reverse=True)
    assert depths == pytest.approx(list(depths_mm), abs=0.05)


def test_grasp_planning_records_the_tip_span() -> None:
    kin = Kinematics()
    controller = Controller(kin)
    controller.state.bolt_hole = True
    controller._plan_start = np.array(HOME_Q)
    bolt = _lying("bolt_m16x50")
    scene = SceneEstimate(FixtureEstimate((0.62, 0.25, TABLE_Z_M), 0.0), (bolt,), privileged=True)
    controller._plan_bolt_grasp(scene, bolt, np.array(HOME_Q), bolt_near_head_grasp(bolt, bolt.kit, controller.params))
    assert controller.state.bolt_tip_span_m == pytest.approx(0.0355, abs=1e-4)


def _standing(kit_id: str, lean_rad: float = 0.0) -> PartEstimate:
    """A bolt on its head (body +x pointing down), leaning by `lean_rad` about the base y axis."""
    kit = KIT[kit_id]
    half = 0.25 * np.pi + 0.5 * lean_rad
    quat = (float(np.cos(half)), 0.0, float(np.sin(half)), 0.0)
    return PartEstimate("bolt", kit_id, (0.6, -0.3, TABLE_Z_M + 0.5 * (kit.length + kit.height) * MM), quat)


@pytest.mark.parametrize("kit_id", ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"])
def test_fingertips_end_above_the_head_of_a_standing_bolt(kit_id: str) -> None:
    """Three grasps take a bolt standing on its head: for a hole (lay-down), for the tray, for the tray standing."""
    from policy.controller.grasp import bolt_standing_grasp, grasp_candidate
    from policy.controller.pads import fingertip_depth
    from policy.controller.standing_tray import standing_bolt_grasp

    p = DEFAULT_PARAMS
    bolt, kit = _standing(kit_id), KIT[kit_id]
    fixture = FixtureEstimate((0.62, 0.05, TABLE_Z_M), 0.0)
    head_top = TABLE_Z_M + kit.height * MM
    reach = fingertip_depth(kit.shank_diameter * MM, p)
    off = replace(p, bolt_head_clear_margin_m=-1.0)
    for grasp_of in (lambda params: bolt_standing_grasp(bolt, kit, fixture, params),
                     lambda params: grasp_candidate(bolt, kit, params),
                     lambda params: standing_bolt_grasp(bolt, params)):
        grasp = grasp_of(p)
        assert grasp.position[2] - reach >= head_top + p.bolt_head_clear_margin_m - 1e-9
        assert grasp.position[2] - reach <= TABLE_Z_M + (kit.length + kit.height) * MM - 0.02   # still 20 mm of shank
        assert grasp.drop_m == pytest.approx(grasp.position[2] - TABLE_Z_M)
        if kit_id == "bolt_m16x50":
            assert grasp_of(off).position[2] - reach < head_top                                  # as before: beside it


def test_lying_and_head_up_bolts_are_not_raised() -> None:
    from policy.controller.grasp import grasp_candidate, head_clear_tcp_z

    p = DEFAULT_PARAMS
    lying = _lying("bolt_m16x50")
    assert head_clear_tcp_z(lying, lying.kit, p) == -np.inf
    off = replace(p, bolt_head_clear_margin_m=-1.0)
    np.testing.assert_allclose(grasp_candidate(lying, lying.kit, p).position, grasp_candidate(lying, lying.kit, off).position)
    leaning = _standing("bolt_m16x50", lean_rad=0.5)
    assert head_clear_tcp_z(leaning, leaning.kit, p) > head_clear_tcp_z(_standing("bolt_m16x50"), leaning.kit, p) - 0.01


@pytest.mark.parametrize("kit_id", ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"])
def test_tray_release_from_raised_pick_shortens_fall_above_block(kit_id: str) -> None:
    from policy.controller.grasp import grasp_candidate, head_clear_tcp_z, tray_release
    from policy.controller.pads import fingertip_depth

    p = DEFAULT_PARAMS
    bolt, kit = _standing(kit_id, lean_rad=0.5), KIT[kit_id]
    fixture = FixtureEstimate((0.62, 0.05, TABLE_Z_M), 0.0)
    grasp = grasp_candidate(bolt, kit, p)
    assert grasp.position[2] == pytest.approx(head_clear_tcp_z(bolt, kit, p))
    assert grasp.head_clearance_raise_m >= 0.010

    standard_release = tray_release(fixture, grasp.drop_m, True, p)
    raised_pick_release = tray_release(fixture, grasp.drop_m, True, p,
                                      head_clearance_raise_m=grasp.head_clearance_raise_m)
    assert standard_release.position[2] - raised_pick_release.position[2] == pytest.approx(0.010)
    top = TABLE_Z_M + FIXTURE_TOP_Z * MM
    assert raised_pick_release.position[2] - grasp.drop_m == pytest.approx(top + 0.005)
    assert raised_pick_release.position[2] - fingertip_depth(0.0, p) >= top + 0.005
    np.testing.assert_allclose(raised_pick_release.position[:2], standard_release.position[:2])
    assert raised_pick_release.yaws == standard_release.yaws
