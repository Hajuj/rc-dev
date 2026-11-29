"""Washer pick and place in the state machine: slow closure, fast carry, low and slow release over a bore."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.kit import FIXTURE_TOP_Z, KIT  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS  # noqa: E402
from policy.controller.grasp import tcp_rotation  # noqa: E402
from policy.controller.pads import opening_for_gap  # noqa: E402
from policy.controller.state_machine import CLOSED, OPEN, Controller, Phase  # noqa: E402
from policy.controller.washer_place import bore_centre, washer_grasp, washer_hold, washer_release  # noqa: E402
from policy.kinematics import Kinematics, Pose  # noqa: E402

MM = 1e-3
FIXTURE = FixtureEstimate((0.62, 0.05, TABLE_Z_M), 0.2)
WASHER = PartEstimate("washer", "washer_m33", (0.62, -0.3, TABLE_Z_M + 2.5 * MM), (1.0, 0.0, 0.0, 0.0))
PARAMS = replace(DEFAULT_PARAMS, washer_close_steps=8, washer_preclose_steps=4, washer_grip_settle_steps=5,
                 washer_release_steps=6, washer_release_wait_steps=6, washer_carry_speed_mps=0.25,
                 washer_cart_speed_mps=0.12)


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def _controller(kin: Kinematics, phase: Phase, placement: Placement) -> tuple[Controller, np.ndarray, TaskSpec]:
    controller = Controller(kin, PARAMS)
    grasp = washer_grasp(WASHER, FIXTURE, PARAMS)
    yaw = grasp.yaws[0]
    start = kin.solve_ik(Pose(grasp.position, tcp_rotation(yaw)), HOME_Q)
    assert start.ok
    controller.state.phase, controller.state.grasp, controller.state.grasp_yaw = phase, grasp, yaw
    controller._plan_start = start.q
    return controller, start.q, TaskSpec((placement,))


def _within_speed(step_m: float, speed_mps: float) -> bool:
    """A straight line is cut into equal steps no longer than the speed allows (and not much shorter)."""
    return 0.75 * speed_mps * 0.05 <= step_m <= speed_mps * 0.05 + 1e-9


def _queued(controller: Controller) -> tuple[np.ndarray, list[float]]:
    return np.array([q for q, _ in controller._queue]), [grip for _, grip in controller._queue]


def test_washer_closure_is_slow_at_the_rim_and_ends_fully_closed(kin: Kinematics) -> None:
    controller, q, spec = _controller(kin, Phase.GRASP, Placement("washer", "tray"))
    controller._advance(SceneEstimate(FIXTURE, (WASHER,)), spec, q, OPEN, observed_gripper=1.0)
    targets, grips = _queued(controller)
    np.testing.assert_allclose(targets, np.tile(q, (len(targets), 1)), atol=1e-12)   # the arm holds still
    rim = KIT["washer_m33"].outer_diameter * MM
    fast, slow = PARAMS.washer_preclose_steps, PARAMS.washer_close_steps
    assert grips[:fast] == [pytest.approx(opening_for_gap(rim + PARAMS.washer_preclose_margin_m, PARAMS))] * fast
    ramp = grips[fast:fast + slow]
    assert all(b < a for a, b in zip(grips[fast - 1:], ramp))
    assert max(a - b for a, b in zip(grips[fast - 1:], ramp)) < 0.02           # a snap closure moves ~0.13 a step
    assert ramp[-1] < opening_for_gap(rim, PARAMS)                            # ... and it ends inside the rim
    assert grips[fast + slow:] == [CLOSED] * PARAMS.washer_grip_settle_steps
    assert controller.state.phase == Phase.LIFT


def test_other_parts_still_snap_shut(kin: Kinematics) -> None:
    nut = PartEstimate("nut", "nut_m30", (0.62, -0.3, TABLE_Z_M + 0.012), (1.0, 0.0, 0.0, 0.0))
    controller, q, _ = _controller(kin, Phase.GRASP, Placement("nut", "tray"))
    controller._advance(SceneEstimate(FIXTURE, (nut,)), TaskSpec((Placement("nut", "tray"),)), q, OPEN, 1.0)
    assert _queued(controller)[1] == [CLOSED] * PARAMS.grasp_wait_steps


def test_washer_is_carried_faster_than_it_is_set_down(kin: Kinematics) -> None:
    placement = Placement("washer", "bore_m30")
    controller, q, spec = _controller(kin, Phase.LIFT, placement)
    scene = SceneEstimate(FIXTURE, (WASHER,))
    controller._advance(scene, spec, q, CLOSED, observed_gripper=0.45)
    lift, grips = _queued(controller)
    assert set(grips) == {CLOSED} and controller.state.phase == Phase.OVER_SEAT
    heights = np.array([kin.tcp(x).position[2] for x in [q, *lift]])
    assert _within_speed(np.max(np.diff(heights)), PARAMS.washer_carry_speed_mps)

    controller._queue.clear()
    controller._plan_start = lift[-1]
    controller._advance(scene, spec, lift[-1], CLOSED, observed_gripper=0.45)        # over the bore
    carry, _ = _queued(controller)
    controller._queue.clear()
    controller._plan_start = carry[-1]
    controller._advance(scene, spec, carry[-1], CLOSED, observed_gripper=0.45)       # down onto it
    down, grips = _queued(controller)
    assert set(grips) == {CLOSED} and controller.state.phase == Phase.RELEASE
    heights = np.array([kin.tcp(x).position[2] for x in [carry[-1], *down]])
    assert _within_speed(np.max(-np.diff(heights)), PARAMS.washer_cart_speed_mps)
    release = washer_release(FIXTURE, placement, controller.state.grasp_yaw, controller.state.grasp.drop_m, PARAMS)
    np.testing.assert_allclose(kin.tcp(down[-1]).position, release.position, atol=1e-3)
    underside = release.position[2] - controller.state.grasp.drop_m
    assert underside - bore_centre(FIXTURE, placement)[2] == pytest.approx(PARAMS.washer_bore_clearance_m)
    assert bore_centre(FIXTURE, placement)[2] == pytest.approx(TABLE_Z_M + FIXTURE_TOP_Z * MM)


def test_washer_release_over_a_bore_opens_slowly(kin: Kinematics) -> None:
    controller, q, spec = _controller(kin, Phase.RELEASE, Placement("washer", "bore_m30"))
    controller._advance(SceneEstimate(FIXTURE, (WASHER,)), spec, q, CLOSED, observed_gripper=0.45)
    _, grips = _queued(controller)
    ramp = grips[:PARAMS.washer_release_steps]
    rim = KIT["washer_m33"].outer_diameter * MM
    assert all(b > a for a, b in zip(ramp, ramp[1:]))
    assert ramp[0] < opening_for_gap(rim, PARAMS) < ramp[-1]
    assert grips[PARAMS.washer_release_steps:] == [OPEN] * PARAMS.washer_release_wait_steps
    assert controller.state.phase == Phase.RETREAT


def test_washer_release_into_the_tray_snaps_open(kin: Kinematics) -> None:
    controller, q, spec = _controller(kin, Phase.RELEASE, Placement("washer", "tray"))
    controller._advance(SceneEstimate(FIXTURE, (WASHER,)), spec, q, CLOSED, observed_gripper=0.45)
    assert _queued(controller)[1] == [OPEN] * PARAMS.release_wait_steps


def _pregrasp_heading(kin: Kinematics, washer: PartEstimate) -> float | None:
    """Heading the controller picks for `washer` (None when it finds no grasp)."""
    controller = Controller(kin, PARAMS)
    controller._plan_start = np.array(HOME_Q)
    spec = TaskSpec((Placement("washer", "tray"),))
    controller._advance(SceneEstimate(FIXTURE, (washer,)), spec, np.array(HOME_Q), OPEN, observed_gripper=1.0)
    return controller.state.grasp_yaw if controller.state.phase == Phase.DESCEND else None


def _beside_block(along_mm: float, off_mm: float, height_mm: float = 2.5) -> PartEstimate:
    """A washer `off_mm` outside the block's far face (fixture +x), `along_mm` along it."""
    from policy.controller.grasp import fixture_point

    x, y, z = fixture_point(FIXTURE, 125.0 + off_mm, along_mm, height_mm)
    return PartEstimate("washer", "washer_m33", (float(x), float(y), float(z)), (1.0, 0.0, 0.0, 0.0))


def test_washer_beside_the_block_is_gripped_along_its_face(kin: Kinematics) -> None:
    """45 mm from the block the open fingers (70 mm to either side) cannot straddle the washer across the face:
    the controller takes a heading that brings both down clear of the block."""
    from policy.controller.bolt_clearance import BoltClearance

    washer = _beside_block(0.0, 45.0)
    heading = _pregrasp_heading(kin, washer)
    assert heading is not None
    fingers = np.array([-np.sin(heading), np.cos(heading)])            # TCP +y, the direction the fingers open in
    block_normal = np.array([np.cos(FIXTURE.yaw), np.sin(FIXTURE.yaw)])
    assert abs(float(fingers @ block_normal)) < 0.5                    # within 30 degrees of the face
    grasp = washer_grasp(washer, FIXTURE, PARAMS)
    down = kin.solve_ik(Pose(grasp.position + [0.0, 0.0, 0.006], tcp_rotation(heading)), HOME_Q)
    across = kin.solve_ik(Pose(grasp.position + [0.0, 0.0, 0.006], tcp_rotation(FIXTURE.yaw + np.pi / 2)), HOME_Q)
    clearance = BoltClearance(PARAMS)
    assert clearance.clear([down.q], FIXTURE, OPEN)
    assert across.ok and not clearance.clear([across.q], FIXTURE, OPEN)


def test_washer_on_the_block_and_far_from_it_keep_their_grasp(kin: Kinematics) -> None:
    from policy.controller.grasp import fixture_point

    assert _pregrasp_heading(kin, WASHER) == pytest.approx(washer_grasp(WASHER, FIXTURE, PARAMS).yaws[0])
    x, y, z = fixture_point(FIXTURE, 50.0, 40.0, FIXTURE_TOP_Z + 2.5)   # lying on the top face, off its bore
    on_block = PartEstimate("washer", "washer_m33", (float(x), float(y), float(z)), (1.0, 0.0, 0.0, 0.0))
    assert _pregrasp_heading(kin, on_block) is not None


def test_shipped_washer_parameters_keep_the_measured_recipe() -> None:
    """Slow closure, carry faster than the set-down, release a few millimetres above the face (runs/2110-washer)."""
    p = DEFAULT_PARAMS
    assert p.washer_close_steps >= 6 and p.washer_preclose_margin_m >= 0.004
    assert p.washer_carry_speed_mps > p.washer_cart_speed_mps
    assert 0.002 <= p.washer_bore_clearance_m <= 0.004
    assert p.washer_release_steps > 0


def test_thin_washer_is_held_without_closing_fully(kin: Kinematics) -> None:
    """Up to the configured thickness the hold is the end of the slow closure, through lift and carry."""
    params = replace(PARAMS, washer_light_grip_max_thickness_m=0.004)
    thin = PartEstimate("washer", "washer_m20", (0.62, -0.3, TABLE_Z_M + 1.5 * MM), (1.0, 0.0, 0.0, 0.0))
    rim = KIT["washer_m20"].outer_diameter * MM
    hold = washer_hold(thin, params)
    assert hold == pytest.approx(opening_for_gap(rim - params.washer_squeeze_m, params))
    assert washer_hold(WASHER, params) == CLOSED
    assert washer_hold(thin, replace(PARAMS, washer_light_grip_max_thickness_m=0.0)) == CLOSED
    assert washer_hold(WASHER, DEFAULT_PARAMS) == CLOSED and washer_hold(thin, DEFAULT_PARAMS) > CLOSED

    controller = Controller(kin, params)
    grasp = washer_grasp(thin, FIXTURE, params)
    start = kin.solve_ik(Pose(grasp.position, tcp_rotation(grasp.yaws[0])), HOME_Q)
    st = controller.state
    st.phase, st.grasp, st.grasp_yaw = Phase.GRASP, grasp, grasp.yaws[0]
    controller._plan_start = start.q
    scene, spec = SceneEstimate(FIXTURE, (thin,)), TaskSpec((Placement("washer", "tray"),))
    controller._advance(scene, spec, start.q, OPEN, observed_gripper=1.0)
    _, grips = _queued(controller)
    assert grips[-params.washer_grip_settle_steps:] == [pytest.approx(hold)] * params.washer_grip_settle_steps
    assert min(grips) == pytest.approx(hold)
    for _ in range(2):                                   # lift, then the carry over the tray: never an empty-grip retry
        controller._queue.clear()
        controller._advance(scene, spec, start.q, hold, observed_gripper=hold)
        assert all(grip == pytest.approx(hold) for _, grip in controller._queue) and controller._queue
    assert st.phase == Phase.INSERT and st.retries == 0
