"""Lay-down of a standing bolt: when the usual spot leaves no reachable heading, a spot round the fixture is used."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.motion import PlanningError  # noqa: E402
from policy.controller.state_machine import CLOSED, OPEN, Controller, Phase  # noqa: E402
from policy.kinematics import Kinematics, Pose  # noqa: E402
from policy.safety import FLANGE_SPEED_PLAN_MPS  # noqa: E402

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


@pytest.mark.parametrize("enabled, slow_retry, clear", [(False, False, True), (True, True, True),
                                                       (True, False, False), (True, False, True)])
def test_fast_lay_retreat_requires_open_clear_suffix(monkeypatch, enabled, slow_retry, clear) -> None:
    kin = SimpleNamespace(flange_position=lambda q: q[:3], tcp=lambda q: Pose(q[:3], np.eye(3)))
    baseline = Controller(kin)
    candidate = Controller(kin, replace(DEFAULT_PARAMS, bolt_fast_lay_retreat=int(enabled)))
    start = np.zeros(6)
    retreat = tuple(np.array([0.0, 0.0, z, 0.0, 0.0, 0.0]) for z in np.linspace(0.01, 0.1, 10))
    for controller in (baseline, candidate):
        controller._plan_start = start
        controller.state.bolt_hole = True
        controller.state.lay_exit = retreat
    candidate.state.slow_retry = slow_retry
    fast_checked = []

    def check(_scene, path, opening, floor):
        assert opening == OPEN and floor > 0.115
        if min(q[2] for q in path) < 0.039:
            raise PlanningError("fingers not clear")
        if len(path) > 3:
            fast_checked.extend(path)
            if not clear:
                raise PlanningError("faster path not clear")

    def line(_kin, begin, end, speed, joint_step):
        assert speed == FLANGE_SPEED_PLAN_MPS and joint_step == DEFAULT_PARAMS.bolt_joint_step_rad
        return list(np.linspace(begin, np.r_[end.position, [0.0] * 3], 4)[1:])

    monkeypatch.setattr(candidate, "_check_bolt_path", check)
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", line)
    baseline._push_lay_retreat(_scene(), BOLT)
    candidate._push_lay_retreat(_scene(), BOLT)
    actual = [q for q, grip in candidate._queue if grip == OPEN]
    expected = [q for q, _ in baseline._queue]
    assert len(actual) == len(candidate._queue)
    if enabled and not slow_retry and clear:
        assert len(actual) < len(expected)
        np.testing.assert_array_equal(actual[:4], expected[:4])
        np.testing.assert_array_equal(actual[-1], expected[-1])
        np.testing.assert_array_equal(actual[4:], fast_checked[2::2])
    else:
        np.testing.assert_array_equal(actual, expected)
