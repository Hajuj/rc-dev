"""A lying bolt is gripped with the whole pad on the shank, and a grip nearer the tip is not pushed deeper for it."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.kit import FIXTURE_TOP_Z, KIT  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.grasp import bolt_axis_points, bolt_near_head_grasp  # noqa: E402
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


@pytest.mark.parametrize(("span_mm", "depth_mm"), [(39.0, 14.0), (35.5, 10.5), (57.0, 14.0)])
def test_short_grip_span_is_seated_less_deep(monkeypatch: pytest.MonkeyPatch, span_mm: float, depth_mm: float) -> None:
    """The TCP ends 25 mm above the top face whatever the span below 39 mm; longer spans keep the full depth."""
    kin = Kinematics()
    controller = Controller(kin)
    p = controller.params
    fixture = FixtureEstimate((0.62, 0.05, TABLE_Z_M), 0.0)
    top = TABLE_Z_M + FIXTURE_TOP_Z * MM
    start = np.array(HOME_Q)
    tcp = kin.tcp(start)
    level = np.column_stack([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])     # gripper level, pad width upright
    # Arithmetic of the depth only: no reachability or scene checks.
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *args, **kwargs: [start.copy()])
    monkeypatch.setattr(controller, "_check_bolt_path", lambda *args, **kwargs: None)
    controller.state.bolt_hole = True
    tip_to_mouth = np.array([0.0, 0.0, top - (tcp.position[2] - span_mm * MM)])        # tip straight under the grip
    insert, _, _ = controller._plan_bolt_insert(SceneEstimate(fixture, (), privileged=True), start, tip_to_mouth, level)
    tip_below_top = top - (insert[2] - span_mm * MM)
    assert tip_below_top / MM == pytest.approx(depth_mm, abs=0.05)
    assert insert[2] - top >= p.bolt_insert_min_tcp_height_m - 1e-6
