"""Lay-down of a standing bolt: when the usual spot leaves no reachable heading, a spot round the fixture is used."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.motion import PlanningError  # noqa: E402
from policy.controller.state_machine import CLOSED, Controller, Phase  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402

# ex_bolt_through_washer seed 1 (public), privileged run of arch/scene-washer@17cc97d at the step the lay-down was
# planned: the M30x100 bolt is held upright by its shank, the washer already lies over its bore.
FIXTURE = FixtureEstimate((0.60094, -0.00826, TABLE_Z_M), -1.3774)
BOLT = PartEstimate("bolt", "bolt_m30x100", (0.61461, -0.25224, -0.0181),
                    (-0.30683184, -0.63486537, -0.31154551, 0.63697691))
WASHER = PartEstimate("washer", "washer_m33", (0.52063, -0.03127, 0.1175 + TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))
TARGET = np.array([-3.266902, -1.763883, -2.162847, -0.785658, 1.570796, -1.4968])


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def _scene(*extra: PartEstimate) -> SceneEstimate:
    return SceneEstimate(fixture=FIXTURE, parts=(BOLT, WASHER, *extra), privileged=True)


def test_lay_spots_start_beside_the_fixture_and_go_round_it(kin: Kinematics) -> None:
    controller = Controller(kin)
    p = controller.params
    spots = controller._lay_spots(_scene(), BOLT)
    centre = np.asarray(FIXTURE.position[:2])
    assert len(spots) == 1 + 2 * p.bolt_lay_spot_turns
    for spot in spots:
        assert np.linalg.norm(spot - centre) == pytest.approx(p.bolt_lay_clearance_m)
    outward = (np.asarray(BOLT.position[:2]) - centre) / np.linalg.norm(np.asarray(BOLT.position[:2]) - centre)
    np.testing.assert_allclose(spots[0], centre + outward * p.bolt_lay_clearance_m)       # the spot used so far
    turns = sorted(round(float(np.degrees(np.arccos(np.clip((spot - centre) @ outward / p.bolt_lay_clearance_m,
                                                           -1, 1)))), 1) for spot in spots)
    assert turns == [0.0, 30.0, 30.0, 60.0, 60.0, 90.0, 90.0]
    reach = [float(np.linalg.norm(spot)) for spot in spots[1:]]
    assert reach == sorted(reach)                                           # the other spots: nearest the robot first

    blocker = PartEstimate("nut", "nut_m30", (*spots[1], TABLE_Z_M + 0.012), (1.0, 0.0, 0.0, 0.0))
    kept = controller._lay_spots(_scene(blocker), BOLT)
    assert len(kept) < len(spots) and not any(np.allclose(spot, spots[1]) for spot in kept)


def test_lay_down_moves_on_to_the_next_spot_when_the_first_has_no_heading(kin: Kinematics) -> None:
    """Recorded case: at the first spot every heading fails (camera housing 9 mm over the table, fixture in the
    way, or the retreat leaves the safety box). The controller holds one step per spot and lays it at the next."""
    controller = Controller(kin)
    st = controller.state
    st.phase, st.bolt_hole, st.bolt_lay = Phase.LAY_DOWN, True, True
    controller._plan_start = TARGET
    scene = _scene()
    controller._lay_bolt(scene, BOLT, TARGET)
    assert st.lay_spot == 1 and st.phase == Phase.LAY_DOWN
    assert [grip for _, grip in controller._queue] == [CLOSED]
    np.testing.assert_allclose(controller._queue[0][0], TARGET)
    spots = controller._lay_spots(scene, BOLT)
    for _ in range(len(spots)):
        if st.phase != Phase.LAY_DOWN:
            break
        controller._queue.clear()
        controller._lay_bolt(scene, BOLT, TARGET)
    assert st.phase == Phase.LAY_RELEASE and st.lay_spot >= 1
    np.testing.assert_allclose(st.bolt_laid_xy, spots[st.lay_spot])
    assert st.lay_exit and all(grip == CLOSED for _, grip in controller._queue)


def test_lay_down_still_fails_once_every_spot_is_spent(kin: Kinematics, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = Controller(kin, DEFAULT_PARAMS)
    monkeypatch.setattr(controller.kin, "solve_ik", lambda *a, **k: type("R", (), {"ok": False})())
    st = controller.state
    st.phase, st.bolt_hole, st.bolt_lay = Phase.LAY_DOWN, True, True
    scene = _scene()
    for _ in range(len(controller._lay_spots(scene, BOLT)) - 1):
        controller._lay_bolt(scene, BOLT, TARGET)
    with pytest.raises(PlanningError):
        controller._lay_bolt(scene, BOLT, TARGET)
