"""B07: motion primitives stay inside the action boundary; the privileged expert completes bolt_to_tray."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, MAX_CHUNK, MAX_JOINT_STEP_RAD, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS, load_params  # noqa: E402
from policy.controller.grasp import grasp_candidate, retry_grasp  # noqa: E402
from policy.controller.motion import PlanningError, cartesian_line, joint_move  # noqa: E402
from policy.controller.state_machine import Controller, Phase  # noqa: E402
from policy.controller.washer_place import bore_centre  # noqa: E402
from policy.kinematics import Kinematics, Pose, down_rotation  # noqa: E402
from policy.safety import validate_action  # noqa: E402

PACK = Path(__file__).resolve().parents[1] / "pack"
VENUE_PACKS = ("f864e36", "a4979fcf")


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def test_joint_move_respects_step_limit() -> None:
    path = joint_move(HOME_Q, np.array(HOME_Q) + [1.0, -0.5, 0.3, 0.0, 2.0, -1.0], 0.045)
    steps = np.diff(np.vstack([HOME_Q, *path]), axis=0)
    assert np.max(np.abs(steps)) <= 0.045 + 1e-12
    np.testing.assert_allclose(path[-1], np.array(HOME_Q) + [1.0, -0.5, 0.3, 0.0, 2.0, -1.0])


def test_retry_grasp_changes_contact_along_shank_without_lowering_pads() -> None:
    bolt = PartEstimate("b", "bolt_m16x50", (0.52, -0.2, TABLE_Z_M + 0.01), (1, 0, 0, 0))
    initial = grasp_candidate(bolt, bolt.kit, DEFAULT_PARAMS)
    lifted = retry_grasp(bolt, initial, 1, DEFAULT_PARAMS)
    shifted = retry_grasp(bolt, initial, 2, DEFAULT_PARAMS)
    assert lifted.position[2] == pytest.approx(TABLE_Z_M + DEFAULT_PARAMS.fingertip_clear_tcp_m)
    np.testing.assert_allclose(lifted.position[:2], bolt.position[:2])
    assert shifted.position[0] < lifted.position[0]
    assert shifted.position[1] == lifted.position[1]
    assert shifted.yaws == initial.yaws
    assert initial.position[2] < lifted.position[2]


@pytest.mark.parametrize("phase", [Phase.INSERT, Phase.RELEASE, Phase.LAY_RELEASE])
def test_visual_carry_loss_discards_remaining_loaded_path(kin, monkeypatch, phase) -> None:
    controller = Controller(kin, visual_recovery=True)
    q = np.asarray(HOME_Q)
    monkeypatch.setattr(kin, "tcp", lambda _q: Pose(np.array([0.5, -0.2, TABLE_Z_M + 0.6]), np.eye(3)))
    controller.state.phase = phase
    controller._queue.append((q + 0.01, 0.0))
    part = PartEstimate("b", "bolt_m16x50", (0.52, -0.2, TABLE_Z_M + 0.01), (1, 0, 0, 0))
    scene = SceneEstimate(FixtureEstimate((0.62, 0.0, TABLE_Z_M), 0.0), (part,))
    spec = TaskSpec((Placement("b", "tray"),))
    assert controller.plan(scene, spec, tuple(q), 0.0, observed_gripper=0.3)[0]["values"] != [0.0] * 6
    controller._queue.append((q + 0.01, 0.0))
    actions = controller.plan(scene, spec, tuple(q), 0.0, observed_gripper=0.07)
    assert all(a["values"] == [0.0] * 6 and a["gripper"] == 1.0 for a in actions)
    assert controller.state.retries == 1
    assert controller.drop_recovery_xy == (0.5, -0.2)
    controller.resolve_drop_recovery(True, ordered=False)
    assert controller.state.phase is Phase.PREGRASP and controller.state.placement_index == 0


def test_regrasp_descent_checks_fixture_before_queueing(kin, monkeypatch) -> None:
    from policy.controller.grasp import GraspCandidate

    controller = Controller(kin, visual_recovery=True)
    target = np.asarray(HOME_Q, float)
    collision = target + 0.01
    part = PartEstimate("ring", "washer_m33", (0.52, -0.2, TABLE_Z_M + 0.01), (1, 0, 0, 0))
    scene = SceneEstimate(FixtureEstimate((0.62, 0.0, TABLE_Z_M), 0.0), (part,))
    spec = TaskSpec((Placement("ring", "tray"),))
    controller.state.phase = Phase.DESCEND
    controller.state.retries = 1
    controller.state.grasp = GraspCandidate(np.array([0.52, -0.2, TABLE_Z_M + 0.14]), (0.0,), 0.14)
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *_: [collision])

    def block_contact(observed_scene, path, grip):
        assert observed_scene is scene and grip == 1.0
        np.testing.assert_allclose(path, [target, collision])
        raise PlanningError("fixture contact")

    monkeypatch.setattr(controller, "_check_bolt_path", block_contact)
    actions = controller.plan(scene, spec, tuple(target), 1.0)
    assert all(a["values"] == [0.0] * 6 for a in actions)
    assert controller.state.phase is Phase.PREGRASP and controller.state.retries == 2
    assert "descend: fixture contact" in controller.state.notes


def test_laydown_drop_allows_fresh_upright_bolt_to_be_replanned(kin, monkeypatch) -> None:
    controller = Controller(kin, visual_recovery=True)
    st = controller.state
    target = np.asarray(HOME_Q)
    upright = PartEstimate("b", "bolt_m16x50", (0.48, -0.2, TABLE_Z_M + 0.025),
                           (2 ** -0.5, 0, -2 ** -0.5, 0))
    fixture = FixtureEstimate((0.62, 0.0, TABLE_Z_M), 0.0)
    spec = TaskSpec((Placement("b", "bore_m16"),))
    scene = SceneEstimate(fixture, (upright,))
    monkeypatch.setattr(kin, "tcp", lambda _: Pose(np.array([0.48, -0.2, TABLE_Z_M + 0.6]), np.eye(3)))
    monkeypatch.setattr(controller, "_check_bolt_path", lambda *_: None)
    monkeypatch.setattr(controller, "_held_bolt", lambda *_: (np.array(upright.position), np.array([0, 0, 1])))
    monkeypatch.setattr(kin, "solve_ik", lambda *_: type("Result", (), {"ok": True, "q": target})())
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *_: [target])
    st.phase, st.bolt_hole = Phase.LAY_DOWN, True
    controller.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.3)
    assert st.phase is Phase.LAY_RELEASE and st.bolt_laid_xy is not None

    controller.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.0)
    assert st.retries == 1 and st.bolt_laid_xy is None and st.pre_move_part is None
    assert controller.drop_recovery_xy == (0.48, -0.2)
    controller.resolve_drop_recovery(True, ordered=False)
    refreshed = PartEstimate(upright.track_id, upright.part_id, (0.49, -0.2, upright.position[2]), upright.orientation)
    planned = []
    monkeypatch.setattr(controller, "_plan_bolt_grasp", lambda *args: planned.append(args[1]))
    controller._pregrasp(SceneEstimate(fixture, (refreshed,)), refreshed, spec.placements[0], target)
    assert st.bolt_lay and planned == [refreshed]


def test_regrasp_descent_rejects_fixture_contact_during_jaw_closure(kin, monkeypatch) -> None:
    from policy.controller.bolt_clearance import BoltClearance
    from policy.controller.grasp import GraspCandidate

    controller = Controller(kin, visual_recovery=True)
    controller._bolt_clearance = BoltClearance(DEFAULT_PARAMS)
    target = np.asarray(HOME_Q)
    end = target + 0.01
    washer = PartEstimate("ring", "washer_m33", (0.62, 0.0, TABLE_Z_M + 0.1), (1, 0, 0, 0))
    scene = SceneEstimate(FixtureEstimate((0.62, 0.0, TABLE_Z_M), 0.0), (washer,))
    controller.state.phase = Phase.DESCEND
    controller.state.retries = 1
    controller.state.grasp = GraspCandidate(np.array([*washer.position[:2], 0.14]), (0.0,), 0.14)
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *_: [end])

    def fixture_clearance(observed_scene, path, opening):
        assert observed_scene is scene
        if 0.25 < opening < 0.75:
            np.testing.assert_allclose(path, [end])
            raise PlanningError("jaw sweep hits fixture")

    monkeypatch.setattr(controller, "_check_bolt_path", fixture_clearance)
    actions = controller.plan(scene, TaskSpec((Placement("ring", "tray"),)), HOME_Q, 1.0)
    assert all(not any(a["values"]) and a["gripper"] == 1.0 for a in actions)
    assert "descend: jaw sweep hits fixture" in controller.state.notes


def test_washer_regrasp_aborts_if_empty_jaws_could_hit_fixture(kin, monkeypatch) -> None:
    from policy.common.kit import FIXTURE_TOP_Z, SEATS
    from policy.controller.bolt_clearance import BoltClearance
    from policy.controller.washer_place import washer_grasp

    fixture = FixtureEstimate((0.62, 0.0, TABLE_Z_M), 0.0)
    x, y = np.array(fixture.position[:2]) + np.array(SEATS["hex_m36"].xy) / 1000
    washer = PartEstimate("ring", "washer_m33", (x, y, TABLE_Z_M + (FIXTURE_TOP_Z + 2.5) / 1000),
                          (1, 0, 0, 0))
    scene = SceneEstimate(fixture, (washer,))
    controller = Controller(kin, visual_recovery=True)
    controller.state.phase = Phase.DESCEND
    controller.state.retries = 1
    grasp = washer_grasp(washer, fixture, DEFAULT_PARAMS)
    grasp.position[2] += 0.003
    controller.state.grasp = grasp
    end = kin.solve_ik(Pose(grasp.position, down_rotation(0.0)), HOME_Q)
    assert end.ok
    clearance = BoltClearance(DEFAULT_PARAMS)
    assert not clearance.clear([end.q], fixture, 0.0)
    pinch = clearance.washer_contact_opening(end.q, washer, 1.0, 8)
    assert 0.45 < pinch < 0.55
    assert all(clearance.clear([end.q], fixture, opening) for opening in np.linspace(1.0, pinch, 9))
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *_: [end.q])

    actions = controller.plan(scene, TaskSpec((Placement("ring", "tray"),)), tuple(end.q), 1.0)
    assert all(not any(a["values"]) and a["gripper"] == 1.0 for a in actions)
    assert controller.state.phase is Phase.PREGRASP and controller.state.retries == 2
    assert "descend: cannot safely close if the washer is absent" in controller.state.notes


def test_cartesian_line_is_straight_and_bounded(kin: Kinematics) -> None:
    start = kin.solve_ik(Pose(np.array([0.6, -0.3, -0.0]), down_rotation(0.3)), HOME_Q).q
    end = Pose(np.array([0.6, -0.3, -0.1]), down_rotation(0.3))
    path = cartesian_line(kin, start, end, speed=0.25, max_step=0.045)
    steps = np.diff(np.vstack([start, *path]), axis=0)
    assert np.max(np.abs(steps)) <= 0.045 + 1e-12
    xy = np.array([kin.tcp(q).position[:2] for q in path])
    assert np.max(np.linalg.norm(xy - [0.6, -0.3], axis=1)) < 1e-3
    np.testing.assert_allclose(kin.tcp(path[-1]).position, end.position, atol=1e-3)


def test_cartesian_line_rejects_a_wrist_flip(kin: Kinematics, monkeypatch: pytest.MonkeyPatch) -> None:
    flipped = np.array([-3.30, -2.14, -1.68, 2.25, 1.5 * np.pi, -0.55])
    end = kin.tcp(flipped)
    monkeypatch.setattr(kin, "_solve_from", lambda *_: (flipped, 0.0, 0.0))
    assert kin.solve_ik(end, HOME_Q, local=True).ok
    with pytest.raises(PlanningError):
        cartesian_line(kin, HOME_Q, end, speed=0.25, max_step=0.045)


def test_insert_routes_through_flange_speed_governor(kin: Kinematics, monkeypatch) -> None:
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
    from policy.controller.grasp import GraspCandidate
    from policy.controller.state_machine import Controller, Phase
    from policy.safety import FLANGE_SPEED_PLAN_MPS

    controller = Controller(kin)
    controller.state.phase = Phase.INSERT
    pose = kin.tcp(HOME_Q)
    q = np.asarray(HOME_Q)
    controller.state.release = GraspCandidate(pose.position - [0.0, 0.0, 0.01], (0.0,), 0.0)
    fixture = FixtureEstimate((0.6, -0.3, -0.187), 0.0)
    part = PartEstimate("nut", "nut_m30", (0.6, -0.3, -0.17), (1.0, 0.0, 0.0, 0.0))
    spec = TaskSpec((Placement(part.track_id, "hex_m30"),))
    seen = []
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *_: [q.copy()])

    def record(_kin, start, path, speed):
        seen.append(speed)
        np.testing.assert_array_equal(start, q)
        return path

    monkeypatch.setattr("policy.controller.state_machine.limit_flange_speed", record)
    controller.plan(SceneEstimate(fixture, (part,)), spec, HOME_Q, 0.0, observed_gripper=0.2)
    assert seen == [FLANGE_SPEED_PLAN_MPS]
    assert controller.state.phase == Phase.RELEASE


def test_retreat_clears_fixture_before_next_placement(kin: Kinematics) -> None:
    from policy.common.config import TABLE_Z_M
    from policy.common.kit import FIXTURE_TOP_Z
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
    from policy.controller.grasp import GraspCandidate, tcp_rotation
    from policy.controller.state_machine import Controller, Phase

    yaw = 0.0
    position = np.array([0.60, -0.3, TABLE_Z_M + 0.16])
    start = kin.solve_ik(Pose(position, tcp_rotation(yaw)), HOME_Q)
    assert start.ok
    part = PartEstimate("washer", "washer_m33", (0.6, -0.3, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.6, -0.3, TABLE_Z_M), 0.0), (part,))
    spec = TaskSpec((Placement(part.track_id, "tray"), Placement("nut", "tray")))
    controller = Controller(kin)
    controller.state.phase = Phase.RETREAT
    controller.state.release = GraspCandidate(position, (yaw,), 0.0)
    controller.state.release_yaw = yaw

    controller._plan_start = start.q
    controller._advance(scene, spec, start.q, 1.0, None)

    targets = [q for q, _ in controller._queue]
    assert controller.state.placement_index == 1
    height = kin.tcp(targets[-1]).position[2] - controller.params.fingertip_below_tcp_m
    assert height >= TABLE_Z_M + FIXTURE_TOP_Z / 1000 + controller.params.carry_clearance_m - 1e-3
    settle = targets[-controller.params.settle_over_seat_steps:]
    np.testing.assert_allclose(settle, np.tile(targets[-1], (len(settle), 1)), atol=1e-9)


@pytest.mark.parametrize("privileged", [False, True])
def test_bolt_retreat_clears_fixture_while_backing_off_in_camera_mode(kin, monkeypatch, privileged) -> None:
    from policy.common.types import FixtureEstimate, SceneEstimate
    from policy.controller.state_machine import Controller

    controller = Controller(kin)
    q = np.asarray(HOME_Q)
    rotation = np.eye(3)[:, [2, 0, 1]]
    correction = np.array([0.0, 0.0, 0.0])
    poses = []

    def line(_kin, start, end, *_):
        poses.append(end)
        return [np.asarray(start)]

    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", line)
    monkeypatch.setattr(controller, "_check_bolt_path", lambda *_: None)
    scene = SceneEstimate(FixtureEstimate((0.56, 0.01, -0.187), 0.0), (), privileged=privileged)
    insert, _, _ = controller._plan_bolt_insert(scene, q, correction, rotation)
    p = controller.params
    rise = 0.0 if privileged else p.bolt_camera_retreat_rise_m
    np.testing.assert_allclose(poses[-2].position, insert - rotation[:, 2] * p.bolt_retreat_back_m + [0, 0, rise])
    np.testing.assert_allclose(poses[-1].position, insert - rotation[:, 2] * p.bolt_retreat_back_m
                               + [0, 0, p.retreat_height_m])


@pytest.mark.parametrize("on_edge", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
def test_hex_pickup_checks_transit_before_queuing_motion(kin, monkeypatch, on_edge, blocked) -> None:
    from types import SimpleNamespace

    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
    from policy.controller.motion import PlanningError
    from policy.controller.state_machine import Controller

    q = np.asarray(HOME_Q)
    goal = q + [0.0, 0.01, 0.0, 0.0, 0.0, 0.0]
    controller = Controller(kin)
    controller._plan_start = q
    orientation = (2 ** -0.5, 2 ** -0.5, 0.0, 0.0) if on_edge else (1.0, 0.0, 0.0, 0.0)
    part = PartEstimate("nut", "nut_m30", (0.6, -0.3, -0.16), orientation)
    scene = SceneEstimate(FixtureEstimate((0.56, 0.01, -0.187), 0.0), (part,))
    spec = TaskSpec((Placement("nut", "hex_m30"),))
    original_solve = kin.solve_ik
    monkeypatch.setattr(kin, "solve_ik", lambda *_, **__: SimpleNamespace(ok=True, q=goal))
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *_: [goal])
    checks = []

    def check(_scene, path, opening):
        np.testing.assert_array_equal(path[0], q)
        np.testing.assert_array_equal(path[-1], goal)
        assert opening == (0.0 if on_edge else 1.0)
        checks.append(path)
        if blocked:
            raise PlanningError("unsafe transit")

    monkeypatch.setattr(controller, "_check_bolt_path", check)
    controller._advance(scene, spec, q, 1.0, None)
    assert checks
    assert any(np.array_equal(target, goal) for target, _ in controller._queue) is not blocked
    assert bool(controller.state.notes) is blocked
    if on_edge and not blocked:
        assert controller.nut_refresh_xy is None
        controller._queue.clear()
        assert controller.nut_refresh_xy is not None
        checked = len(checks)
        controller._advance(scene, spec, q, 1.0, None)
        assert len(checks) == checked
        assert controller.state.notes[-1] == "pregrasp: no fresh pose after toppling nut"
    monkeypatch.setattr(kin, "solve_ik", original_solve)


@pytest.mark.parametrize("bolt", [False, True])
@pytest.mark.parametrize("fresh", [False, True])
def test_moved_part_accepts_updated_controller_observation(kin, monkeypatch, bolt, fresh) -> None:
    from dataclasses import replace

    controller = Controller(kin)
    st = controller.state
    q = np.asarray(HOME_Q)
    seat, kit = ("bore_m16", "bolt_m16x50") if bolt else ("hex_m30", "nut_m30")
    half = 2 ** -0.5
    orientation = (half, 0.0, half, 0.0) if bolt else (half, half, 0.0, 0.0)
    original = PartEstimate("p0", kit, (0.6, -0.3, -0.16), orientation)
    updated = replace(original, orientation=(1.0, 0.0, 0.0, 0.0)) if fresh else replace(original, confidence=0.9)
    st.pre_move_part = original
    if bolt:
        st.bolt_laid_xy = original.position[:2]
    else:
        st.nut_toppled_xy = original.position[:2]
    scene = SceneEstimate(FixtureEstimate((0.56, 0.01, -0.187), 0.0), (updated,))
    attempted = []
    if bolt:
        monkeypatch.setattr(controller, "_plan_bolt_grasp", lambda *_: attempted.append(True))
    else:
        monkeypatch.setattr(controller, "_choose_approach", lambda *_: attempted.append(True) or ([q], 0.0))
    controller._advance(scene, TaskSpec((Placement("p0", seat),)), q, 1.0, None)
    assert bool(attempted) is fresh
    assert (st.pre_move_part is None) is fresh
    assert (st.bolt_laid_xy if bolt else st.nut_toppled_xy) == (None if fresh else original.position[:2])


@pytest.mark.parametrize("on_edge", [False, True])
@pytest.mark.parametrize("safe_overhead", [False, True])
def test_hex_pickup_falls_back_to_checked_overhead_approach(kin, monkeypatch, on_edge, safe_overhead) -> None:
    from types import SimpleNamespace

    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate
    from policy.controller.state_machine import Controller, Phase

    start = np.asarray(HOME_Q)
    goal = start + [0.0, 0.01, 0.0, 0.0, 0.0, 0.0]
    raised = start + [0.0, -0.01, 0.0, 0.0, 0.0, 0.0]
    orientation = (2 ** -0.5, 2 ** -0.5, 0.0, 0.0) if on_edge else (1.0, 0.0, 0.0, 0.0)
    part = PartEstimate("nut", "nut_m30", (0.6, -0.3, -0.16), orientation)
    scene = SceneEstimate(FixtureEstimate((0.56, 0.01, -0.187), 0.0), (part,))
    placement = Placement(part.track_id, "hex_m30")
    controller = Controller(kin)
    controller._plan_start = start
    monkeypatch.setattr(kin, "solve_ik", lambda *_, **__: SimpleNamespace(ok=True, q=goal))
    monkeypatch.setattr("policy.controller.state_machine.cartesian_line", lambda *_: [goal])
    monkeypatch.setattr(controller, "_overhead_approach", lambda *_: [raised, goal])
    checked, governed = [], []

    def check(_scene, path, opening):
        checked.append(path)
        assert opening == (0.0 if on_edge else 1.0)
        np.testing.assert_array_equal(path[0], start)
        np.testing.assert_array_equal(path[-1], goal)
        if not np.array_equal(path[1], raised) or not safe_overhead:
            raise PlanningError("unsafe transit")
        assert len(path) == (6 if on_edge else 3)

    def govern(_kin, _start, path, _limit):
        governed.extend(path)
        return path

    monkeypatch.setattr(controller, "_check_bolt_path", check)
    monkeypatch.setattr("policy.controller.state_machine.limit_flange_speed", govern)
    pickup = controller._topple if on_edge else controller._pregrasp
    if safe_overhead:
        pickup(scene, part, placement, start)
        assert any(np.array_equal(q, raised) for q in governed)
        assert controller.state.phase is (Phase.PREGRASP if on_edge else Phase.DESCEND)
    else:
        with pytest.raises(PlanningError, match="no reachable"):
            pickup(scene, part, placement, start)
        assert not governed
        assert not controller._queue
    n_headings = 4 if on_edge else 6
    assert all(np.array_equal(path[1], goal) for path in checked[:n_headings])
    assert len(checked) == n_headings + (1 if safe_overhead else n_headings)


def test_approach_without_feasible_goals_does_not_plan_overhead(kin, monkeypatch) -> None:
    from policy.common.types import FixtureEstimate, SceneEstimate
    from policy.controller.state_machine import Controller

    controller = Controller(kin)
    scene = SceneEstimate(FixtureEstimate((0.56, 0.01, -0.187), 0.0), ())

    def unexpected(*_):
        pytest.fail("overhead approach needs a feasible goal")

    monkeypatch.setattr(controller, "_overhead_approach", unexpected)
    assert controller._choose_approach(scene, np.asarray(HOME_Q), 1.0, iter(())) is None


def test_tray_bolt_can_use_overhead_approach(kin, monkeypatch) -> None:
    from types import SimpleNamespace

    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate
    from policy.controller.state_machine import Controller, Phase

    start = np.asarray(HOME_Q)
    goal = start + [0.0, 0.01, 0.0, 0.0, 0.0, 0.0]
    raised = start + [0.0, -0.01, 0.0, 0.0, 0.0, 0.0]
    part = PartEstimate("bolt", "bolt_m16x50", (0.6, -0.3, -0.16), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.56, 0.01, -0.187), 0.0), (part,))
    controller = Controller(kin)
    controller._plan_start = start
    monkeypatch.setattr(kin, "solve_ik", lambda *_, **__: SimpleNamespace(ok=True, q=goal))
    monkeypatch.setattr(controller, "_overhead_approach", lambda *_: [raised, goal])

    def check(_scene, path, _opening):
        if not np.array_equal(path[1], raised):
            raise PlanningError("unsafe transit")

    monkeypatch.setattr(controller, "_check_bolt_path", check)
    controller._pregrasp(scene, part, Placement(part.track_id, "tray"), start)
    assert controller.state.phase is Phase.DESCEND
    assert any(np.array_equal(q, raised) for q, _ in controller._queue)


@pytest.mark.parametrize("drop_m", [0.105, 0.18])
def test_tray_release_clears_fixture_with_gripper_and_part(drop_m: float) -> None:
    from policy.common.config import TABLE_Z_M
    from policy.common.kit import FIXTURE_TOP_Z
    from policy.common.types import FixtureEstimate
    from policy.controller.grasp import tray_center, tray_release

    fixture = FixtureEstimate((0.6, -0.3, TABLE_Z_M), 0.4)
    release = tray_release(fixture, drop_m, False, DEFAULT_PARAMS)
    centre, _ = tray_center(fixture)
    np.testing.assert_allclose(release.position[:2], centre[:2])
    lowest_point = release.position[2] - max(drop_m, DEFAULT_PARAMS.fingertip_below_tcp_m)
    assert lowest_point == pytest.approx(TABLE_Z_M + FIXTURE_TOP_Z / 1000 + DEFAULT_PARAMS.release_clearance_m)


def test_load_params_overrides_known_keys(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"carry_height_m": 0.3, "grasp_wait_steps": 12, "unknown": 1}', encoding="utf-8")
    params = load_params(path)
    assert params.carry_height_m == 0.3 and params.grasp_wait_steps == 12
    assert load_params(tmp_path / "missing.json") == DEFAULT_PARAMS


@pytest.mark.parametrize(("fresh", "off_centre", "exhausted", "retry"), [
    (True, True, False, True),
    (True, True, True, False),
    (True, False, False, False),
    (False, True, False, False),
])
def test_washer_bore_verify_retries_only_fresh_off_centre_pose(
    kin: Kinematics, fresh: bool, off_centre: bool, exhausted: bool, retry: bool,
) -> None:
    controller = Controller(kin)
    st, p = controller.state, controller.params
    st.phase = Phase.VERIFY
    st.retreat_scene_step = 10
    st.bore_retries = p.washer_bore_max_retries if exhausted else 0
    placement = Placement("washer", "bore_m30")
    fixture = FixtureEstimate((0.55, -0.04, -0.187), yaw=0.7)
    position = bore_centre(fixture, placement)
    position[0] += p.washer_bore_position_tol_m * (1.5 if off_centre else 0.5)
    washer = PartEstimate("washer", "washer_m33", tuple(position), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(fixture, (washer,), step=11 if fresh else 10)
    controller._advance(scene, TaskSpec((placement,)), np.array(HOME_Q), gripper=1.0, observed_gripper=None)
    assert st.phase == Phase.PREGRASP
    assert st.placement_index == (0 if retry else 1)
    assert st.bore_retries == int(retry)


def test_bolt_rotation_aligns_axis_and_preserves_handedness() -> None:
    from policy.controller.grasp import rotation_for_axis

    local_axis = np.array([0.8, 0.0, 0.6])
    world_axis = np.array([0.0, 0.0, 1.0])
    rotation = rotation_for_axis(local_axis, world_axis, np.eye(3)[1], np.eye(3)[0])
    np.testing.assert_allclose(rotation @ local_axis, world_axis, atol=1e-12)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


@pytest.mark.parametrize(("kit_id", "length_mm", "expected_gap_m"), [
    ("bolt_m16x50", 50, 0.0145),
    ("bolt_m16x50", 45, 0.0145),
    ("bolt_m24x70", 70, 0.0301),
    ("bolt_m30x100", 100, 0.043),
])
def test_bolt_grasp_preserves_tip_span_without_overlapping_the_head(kit_id, length_mm, expected_gap_m) -> None:
    from dataclasses import replace

    from policy.controller.grasp import bolt_axis_points, bolt_near_head_grasp

    part = PartEstimate("bolt", kit_id, (0.62, 0.10, -0.17), (0.0, 0.0, 0.0, 1.0))
    kit = replace(part.kit, length=length_mm)
    grasp = bolt_near_head_grasp(part, kit, DEFAULT_PARAMS)
    grasp_along_axis = part.position[0] - grasp.position[0]
    head_gap = bolt_axis_points(kit)["under_head"] - grasp_along_axis
    assert head_gap == pytest.approx(expected_gap_m)
    assert head_gap + 1e-12 >= DEFAULT_PARAMS.pad_half_width_m + DEFAULT_PARAMS.bolt_pad_head_clearance_m


def test_bolt_clearance_blocks_arm_through_fixture(kin: Kinematics) -> None:
    from policy.common.config import TABLE_Z_M
    from policy.common.types import FixtureEstimate
    from policy.controller.bolt_clearance import BoltClearance

    clearance = BoltClearance(DEFAULT_PARAMS)
    fixture = FixtureEstimate((0.6, -0.3, TABLE_Z_M), 0.0)
    low = kin.solve_ik(Pose(np.array([0.6, -0.3, -0.1]), down_rotation(0.3)), HOME_Q)
    assert low.ok
    assert clearance.clear([], fixture, 1.0)
    assert clearance.clear([np.asarray(HOME_Q)], fixture, 1.0)
    assert not clearance.clear([low.q], fixture, 1.0)


def test_bolt_clearance_blocks_open_linkage_against_forearm() -> None:
    from policy.common.config import TABLE_Z_M
    from policy.common.types import FixtureEstimate
    from policy.controller.bolt_clearance import BoltClearance

    clearance = BoltClearance(DEFAULT_PARAMS)
    fixture = FixtureEstimate((0.56, 0.01, TABLE_Z_M), 0.0)
    retreat = np.array([-3.032134, -3.062250, -2.571839, 2.408808, 1.875220, -2.774032])
    assert not clearance.clear([retreat], fixture, 1.0)


@pytest.fixture(scope="module")
def engine_path():
    published = (PACK / "PUBLISHED_FROM").read_text(encoding="utf-8").strip() if (PACK / "PUBLISHED_FROM").is_file() else ""
    if not published.startswith(VENUE_PACKS):
        pytest.skip(f"needs a venue pack {VENUE_PACKS} unzipped in pack/")
    pytest.importorskip("PIL")
    sys.path.insert(0, str(PACK / "engine"))
    yield
    sys.path.remove(str(PACK / "engine"))


@pytest.mark.parametrize("case", ["independent", "already_high", "ordered", "dependent", "unsafe_retract",
                                  "loaded", "empty", "empty_unsafe", "empty_ordered"])
def test_bolt_pick_failure_continues_only_after_safe_retraction(
    kin: Kinematics, engine_path, monkeypatch, case: str,
) -> None:
    from dataclasses import replace

    from policy.controller import Controller
    from policy.controller.motion import PlanningError
    from policy.controller.state_machine import Phase
    from tools.expert.expert import make_task_env, scene_from_engine, task_spec_from_engine

    env = make_task_env("ex_bolt_and_nut_any_order")
    env.reset(0)
    scene, spec = scene_from_engine(env), task_spec_from_engine(env.task)
    if case in {"ordered", "empty_ordered"}:
        spec = replace(spec, ordered=True)
    elif case == "dependent":
        bolt, nut = spec.placements
        spec = replace(spec, placements=(bolt, replace(nut, on=bolt.part_track_id)))

    controller = Controller(kin)
    attempted_at = []

    def fail(*_args, **_kwargs):
        raise PlanningError("no safe path")

    def attempt_nut(_part, q, *_args):
        attempted_at.append(kin.tcp(q).position.copy())
        controller.state.phase = Phase.DONE

    pregrasp = controller._pregrasp
    monkeypatch.setattr(controller, "_pregrasp",
                        lambda scene, part, placement, q, washer_grasp=None: attempt_nut(part, q)
                        if part.track_id == "nut" else pregrasp(scene, part, placement, q, washer_grasp))
    monkeypatch.setattr(controller, "_topple", attempt_nut)
    monkeypatch.setattr(controller, "_plan_bolt_grasp", fail)
    if case in {"unsafe_retract", "empty_unsafe"}:
        monkeypatch.setattr(controller, "_check_bolt_path", fail)
    if case == "loaded" or case.startswith("empty"):
        controller.state.phase = Phase.OVER_SEAT
        monkeypatch.setattr(controller, "_over_seat", fail)

    start = kin.solve_ik(Pose(np.array([0.48, -0.32, 0.10]), down_rotation(0.3)), HOME_Q)
    assert start.ok
    initial_q = np.asarray(HOME_Q if case == "already_high" else start.q)
    q = initial_q
    for _ in range(30):
        for action in controller.plan(scene, spec, tuple(q), 0.0 if case.startswith("empty") else 1.0,
                                      observed_gripper=0.0 if case.startswith("empty") else None):
            q = q + action["values"]
        if controller.done:
            break
    assert controller.done
    if case in {"independent", "empty"}:
        assert len(attempted_at) == 1
        np.testing.assert_allclose(attempted_at[0], [0.48, -0.32, 0.143], atol=1e-3)
    elif case == "already_high":
        assert len(attempted_at) == 1
        np.testing.assert_array_equal(q, initial_q)
    else:
        assert not attempted_at
        np.testing.assert_array_equal(q, initial_q)


@pytest.mark.parametrize(("size", "seed"), [(16, 0), (30, 12), (16, 18)])
def test_expert_seats_bolt_head_up(kin: Kinematics, engine_path, monkeypatch, size: int, seed: int) -> None:
    if not (PACK / "PUBLISHED_FROM").read_text(encoding="utf-8").startswith("a4979fcf"):
        pytest.skip("B08 regression uses the a4979fcf pack")
    from policy.controller import Controller
    from tools.expert.expert import run_episode

    monkeypatch.setenv("RC_SAFETY_STOP", "enforce")
    result = run_episode(f"ex_bolt_m{size}_to_hole", seed, Controller(kin))
    assert result.success, result


@pytest.mark.parametrize("case", ["safe", "blocked_opening", "unbound_nut", "different_pose"])
def test_loaded_bolt_returns_to_pickup_before_independent_nut(kin: Kinematics, monkeypatch, case: str) -> None:
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
    from policy.controller import Controller
    from policy.controller.motion import PlanningError
    from policy.controller.state_machine import Phase

    controller = Controller(kin)
    fixture = FixtureEstimate((0.6, 0.0, -0.187), 0.0)
    bolt = PartEstimate("bolt", "bolt_m16x50", (0.48, -0.32, -0.175), (1.0, 0.0, 0.0, 0.0))
    nut = PartEstimate("nut", "nut_m30", (0.7, -0.25, -0.174), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(fixture, (bolt,) if case == "unbound_nut" else (bolt, nut))
    spec = TaskSpec((Placement("bolt", "bore_m16"), Placement("nut", "hex_m30")))
    q = np.asarray(HOME_Q)
    path = [q + np.array([0.0, 0.0, i * 0.01, 0.0, 0.0, 0.0]) for i in range(1, 6)]
    controller.state.phase = Phase.OVER_SEAT
    controller.state.bolt_descent = (q,)
    controller.state.bolt_lift_path = tuple(path)

    def fail(*_args):
        raise PlanningError("no upright pose")

    def check(_scene, _path, opening):
        if case == "blocked_opening" and opening > 0:
            raise PlanningError("finger clearance")

    monkeypatch.setattr(controller, "_over_seat", fail)
    monkeypatch.setattr(controller, "_check_bolt_path", check)
    monkeypatch.setattr(kin, "tcp", lambda joints: Pose(np.array([0., 0., 3 * (joints[2] - q[2])]), np.eye(3)))
    target = path[-2] if case == "different_pose" else path[-1]
    controller._plan_start = target
    controller._advance(scene, spec, target, 0.0, 0.3)

    if case == "safe":
        assert controller.state.placement_index == 1
        assert controller.state.phase == Phase.PREGRASP
        first_open, _ = next((pose, grip) for pose, grip in controller._queue if grip > 0)
        np.testing.assert_array_equal(first_open, path[0])
        np.testing.assert_array_equal(controller._queue[-1][0], target)
        assert controller._queue[-1][1] == 1.0
    else:
        assert controller.state.placement_index == 0
        assert controller.done


def test_held_bolt_transforms_camera_pose_but_preserves_privileged_pose(kin: Kinematics) -> None:
    from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate
    from policy.controller import Controller
    from policy.controller.motion import PlanningError

    part = PartEstimate("bolt", "bolt_m16x50", (0.55, -0.3, -0.17), (1.0, 0.0, 0.0, 0.0))
    fixture = FixtureEstimate((0.6, -0.3, -0.187), 0.0)
    controller = Controller(kin)
    tcp = Pose(np.array([0.5, -0.1, 0.2]), np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
    with pytest.raises(PlanningError, match="missing bolt grasp pose"):
        controller._held_bolt(SceneEstimate(fixture), part, tcp)
    origin = np.array([0.55, -0.3, 0.0])
    controller.state.bolt_grasp_tcp = Pose(origin, np.eye(3))
    pos, axis = controller._held_bolt(SceneEstimate(fixture), part, tcp)
    np.testing.assert_allclose(pos, [0.5, -0.1, 0.03])
    np.testing.assert_array_equal(axis, [0.0, 1.0, 0.0])
    pos, axis = controller._held_bolt(SceneEstimate(fixture, privileged=True), part, tcp)
    np.testing.assert_array_equal(pos, part.position)
    np.testing.assert_array_equal(axis, [1.0, 0.0, 0.0])


def test_expert_completes_bolt_to_tray(kin: Kinematics, engine_path) -> None:
    """B07 done-when: >= 8/10 public seeds complete with privileged state."""
    from policy.controller import Controller
    from tools.expert.expert import run_episode

    controller = Controller(kin)
    results = [run_episode("bolt_to_tray", seed, controller) for seed in range(10)]
    done = [r for r in results if r.success]
    assert len(done) >= 8, [(r.seed, r.steps, r.notes) for r in results]


@pytest.mark.parametrize("task", ["ex_nut_m24_to_pocket", "ex_nut_m30_to_pocket", "ex_nut_m36_to_pocket"])
def test_expert_seats_nuts(kin: Kinematics, engine_path, task: str) -> None:
    """B09 done-when: >= 80% nut -> pocket (flats aligned), flat and on-edge starts, every nut size."""
    from policy.controller import Controller
    from tools.expert.expert import run_episode

    controller = Controller(kin)
    results = [run_episode(task, seed, controller) for seed in range(10)]
    done = [r for r in results if r.success]
    assert len(done) >= 8, [(r.seed, r.steps, r.notes) for r in results]


@pytest.mark.parametrize("task_id", ["ex_washer_to_tray", "ex_washer_over_bore_m30"])
def test_expert_places_washer(kin: Kinematics, engine_path, task_id: str) -> None:
    from policy.controller import Controller
    from tools.expert.expert import run_episode

    controller = Controller(kin)
    results = [run_episode(task_id, seed, controller) for seed in range(4)]
    assert sum(r.success for r in results) >= 3, results
    assert not any(count for r in results for count in r.clamps.values()), results


def test_controller_actions_are_valid(kin: Kinematics, engine_path) -> None:
    from rc_engine.tasks import make_env

    from policy.controller import Controller
    from tools.expert.expert import scene_from_engine, task_spec_from_engine

    env = make_env("bolt_to_tray")
    env.render = False
    env.reset(seed=0)
    controller = Controller(kin)
    actions = controller.plan(scene_from_engine(env), task_spec_from_engine(env.task), HOME_Q, 1.0)
    assert 1 <= len(actions) <= MAX_CHUNK
    for action in actions:
        (values, _gripper), = validate_action(action)
        assert max(abs(v) for v in values) <= MAX_JOINT_STEP_RAD
