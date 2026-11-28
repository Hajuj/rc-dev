"""A lying bolt close to the fixture is picked with the fingers just wide of its shank when wide open does not fit."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.grasp import bolt_near_head_grasp  # noqa: E402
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
