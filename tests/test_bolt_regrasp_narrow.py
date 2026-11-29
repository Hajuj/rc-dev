"""A lying bolt close to the fixture is picked with the fingers just wide of its shank when wide open does not fit."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.grasp import bolt_near_head_grasp, tcp_rotation  # noqa: E402
from policy.controller.motion import PlanningError  # noqa: E402
from policy.controller.pads import opening_for_gap  # noqa: E402
from policy.controller.state_machine import OPEN, Controller, Phase  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402

# ex_bolt_through_washer seed 3 (eval profile), camera run of arch/scene-washer@17cc97d at the step the re-grasp of
# the laid-down M30x100 bolt was planned: it came to rest about 70 mm from the block's far face, at 45 degrees to it.
FIXTURE = FixtureEstimate((0.57261, -0.03072, TABLE_Z_M), -2.04715)
BOLT = PartEstimate("bolt", "bolt_m30x100", (0.57602, -0.25408, -0.1674),
                    (0.34600684, -0.15718073, -0.47548409, 0.79340303))
TARGET = np.array([-3.541756, -2.676972, -1.026254, -2.579958, 1.971198, -2.748894])
SCENE = SceneEstimate(fixture=FIXTURE, parts=(BOLT,), privileged=True)


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def _plan(kin: Kinematics, margin_m: float) -> Controller:
    controller = Controller(kin, replace(DEFAULT_PARAMS, bolt_narrow_pregrasp_margin_m=margin_m))
    controller.state.bolt_hole = True
    controller._plan_start = TARGET
    controller._plan_bolt_grasp(SCENE, BOLT, TARGET, bolt_near_head_grasp(BOLT, BOLT.kit, controller.params))
    return controller


def test_wide_open_fingers_do_not_fit_beside_the_fixture(kin: Kinematics) -> None:
    with pytest.raises(PlanningError):
        _plan(kin, 0.0)


def test_narrow_pregrasp_reaches_the_bolt(kin: Kinematics) -> None:
    controller = _plan(kin, DEFAULT_PARAMS.bolt_narrow_pregrasp_margin_m)
    st, p = controller.state, controller.params
    narrow = opening_for_gap(BOLT.kit.shank_diameter * 1e-3 + 2 * p.bolt_narrow_pregrasp_margin_m, p)
    assert st.phase == Phase.DESCEND and st.bolt_descent and st.bolt_lift_path
    assert st.bolt_pick_opening == pytest.approx(narrow) and 0.3 < narrow < OPEN
    assert all(grip == pytest.approx(narrow) for _, grip in controller._queue)
    assert controller._bolt_clearance.clear(list(st.bolt_descent), FIXTURE, narrow)
    assert not controller._bolt_clearance.clear(list(st.bolt_descent), FIXTURE, OPEN)


# ho_bolt_m24_to_bore_m30 seed 6 (public), privileged run of arch/scene-washer@5baed2f: the laid-down M24x70 bolt
# is picked with a 17 degree tilt; closed on the shank the lower fingertip would end 4 mm inside the table (the
# arm pressed on it with 143 N).
TILT_FIXTURE = FixtureEstimate((0.63068, -0.0013, TABLE_Z_M), -1.33283)
TILT_BOLT = PartEstimate("bolt", "bolt_m24x70", (0.51889, -0.18502, -0.17089),
                         (-0.00767642, 0.55782208, 0.82623364, 0.07818937))
TILT_TARGET = np.array([-3.642156, -2.478609, -1.458888, -2.332732, 2.2087, -2.741223])


def _fingertips_above_table(controller: Controller, q: np.ndarray, gap_m: float) -> np.ndarray:
    """Height of each pad's lowest corner above the table with the pads `gap_m` apart (embedded model)."""
    import mujoco

    model = controller._bolt_clearance
    angle = (1.0 - opening_for_gap(gap_m, controller.params)) * model.gripper_range
    model.data.qpos[model.jaws] = (angle, angle, -angle) * 2
    model.data.qpos[:6] = q
    mujoco.mj_fwdPosition(model.model, model.data)
    pads = model.finger_pads
    reach = np.sum(np.abs(model.data.geom_xmat[pads, 6:]) * model.model.geom_size[pads], axis=1)
    return model.data.geom_xpos[pads, 2] - reach - TABLE_Z_M


@pytest.mark.parametrize(("interference_m", "deepest_mm"), [(1.0, -4.0), (DEFAULT_PARAMS.bolt_grip_table_interference_m, -1.5)])
def test_tilted_grasp_keeps_the_fingertips_out_of_the_table(kin: Kinematics, interference_m: float,
                                                            deepest_mm: float) -> None:
    """Without the limit (first case) the recorded grasp is planned 4 mm into the table; with it the same grasp
    is taken just high enough (2.5 mm) to keep within the allowed 1.5 mm."""
    controller = Controller(kin, replace(DEFAULT_PARAMS, bolt_grip_table_interference_m=interference_m,
                                         bolt_upright_grasp_first=0))      # the tilted wide grasp of the record
    controller.state.bolt_hole = True
    controller._plan_start = TILT_TARGET
    scene = SceneEstimate(fixture=TILT_FIXTURE, parts=(TILT_BOLT,), privileged=True)
    controller._plan_bolt_grasp(scene, TILT_BOLT, TILT_TARGET,
                                bolt_near_head_grasp(TILT_BOLT, TILT_BOLT.kit, controller.params))
    tips = _fingertips_above_table(controller, controller.state.bolt_descent[-1], TILT_BOLT.kit.shank_diameter * 1e-3)
    assert float(tips.min()) * 1e3 == pytest.approx(deepest_mm, abs=0.2)
    assert float(tips.min()) >= -interference_m


# ho_bolt_m24_through_washer seed 3 (public), camera run of arch/scene-washer@6983482 at the step the re-grasp of the
# laid-down M24x70 bolt was planned. Wide open only a tilted grasp is clear of the fixture; with it the bolt ended
# 9 mm off in the hand and was set down on the washer instead of through it.
UPRIGHT_FIXTURE = FixtureEstimate((0.57974, -0.01748, TABLE_Z_M), -1.77495)
UPRIGHT_BOLT = PartEstimate("bolt", "bolt_m24x70", (0.57369, -0.24317, -0.17149),
                            (0.32484491, -0.1414995, -0.48050496, 0.80222731))
UPRIGHT_TARGET = np.array([-3.519131, -2.661881, -1.068946, -2.552357, 1.974464, -2.748894])


@pytest.mark.parametrize(("upright_first", "tilt_deg", "narrow"), [(0, 17.2, False), (1, 0.0, True)])
def test_upright_narrow_grasp_is_preferred_to_a_tilted_wide_one(kin: Kinematics, upright_first: int,
                                                                tilt_deg: float, narrow: bool) -> None:
    controller = Controller(kin, replace(DEFAULT_PARAMS, bolt_upright_grasp_first=upright_first))
    controller.state.bolt_hole = True
    controller._plan_start = UPRIGHT_TARGET
    scene = SceneEstimate(fixture=UPRIGHT_FIXTURE, parts=(UPRIGHT_BOLT,), privileged=True)
    controller._plan_bolt_grasp(scene, UPRIGHT_BOLT, UPRIGHT_TARGET,
                                bolt_near_head_grasp(UPRIGHT_BOLT, UPRIGHT_BOLT.kit, controller.params))
    st = controller.state
    approach = kin.tcp(st.bolt_descent[-1]).rotation[:, 2]
    assert np.degrees(np.arccos(-approach[2])) == pytest.approx(tilt_deg, abs=0.3)
    assert (st.bolt_pick_opening < OPEN) == narrow

def test_forced_negative_tilt_is_used_after_two_empty_picks(kin: Kinematics) -> None:
    controller = Controller(kin)
    controller.state.bolt_hole = True
    controller.state.empty_bolt_grasps = 2
    controller._plan_start = UPRIGHT_TARGET
    scene = SceneEstimate(fixture=UPRIGHT_FIXTURE, parts=(UPRIGHT_BOLT,), privileged=True)
    controller._plan_bolt_grasp(scene, UPRIGHT_BOLT, UPRIGHT_TARGET,
                                bolt_near_head_grasp(UPRIGHT_BOLT, UPRIGHT_BOLT.kit, controller.params))
    st = controller.state
    tilt = tcp_rotation(st.grasp_yaw).T @ st.bolt_grasp_tcp.rotation
    assert tilt[2, 1] == pytest.approx(-np.sin(DEFAULT_PARAMS.bolt_pick_tilt_rad), abs=1e-3)
