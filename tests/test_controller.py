"""B07: motion primitives stay inside the action boundary; the privileged expert completes bolt_to_tray."""
from __future__ import annotations

import sys
from pathlib import Path

from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, MAX_CHUNK, MAX_JOINT_STEP_RAD  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS, load_params  # noqa: E402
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
    ("bolt_m16x50", 50, 0.0145),     # the whole pad on the shank: half-width 13.5 mm + 1 mm
    ("bolt_m16x50", 45, 0.0145),
    ("bolt_m24x70", 70, 0.0301),
])
def test_bolt_grasp_keeps_the_pads_off_the_head_and_the_tip_span(kit_id, length_mm, expected_gap_m) -> None:
    from dataclasses import replace

    from policy.controller.grasp import bolt_axis_points, bolt_near_head_grasp

    part = PartEstimate("bolt", kit_id, (0.62, 0.10, -0.17), (0.0, 0.0, 0.0, 1.0))
    kit = replace(part.kit, length=length_mm)
    grasp = bolt_near_head_grasp(part, kit, DEFAULT_PARAMS)
    grasp_along_axis = part.position[0] - grasp.position[0]
    assert bolt_axis_points(kit)["under_head"] - grasp_along_axis == pytest.approx(expected_gap_m)


def test_guarded_first_pick_does_not_inherit_near_head_offset(kin: Kinematics, monkeypatch) -> None:
    controller = Controller(kin, visual_recovery=True)
    controller.state.bolt_hole = True
    controller.state.near_head_pick = True
    part = PartEstimate("bolt", "bolt_m16x50", (0.60, -0.20, -0.16),
                        (np.cos(np.pi / 6), 0.0, np.sin(np.pi / 6), 0.0))
    scene = SceneEstimate(FixtureEstimate((0.60, -0.30, -0.187), 0.0), (part,))
    monkeypatch.setattr("policy.controller.state_machine.leaning_bolt_needs_edge_grasp", lambda *_: True)
    monkeypatch.setattr(controller, "_plan_bolt_grasp", lambda *_: None)
    controller._pregrasp(scene, part, Placement(part.track_id, "bore_m16"), np.asarray(HOME_Q))
    assert controller.state.fixture_pick_track == part.track_id
    assert not controller.state.near_head_pick


def test_guarded_first_pick_uses_shank_clearance_not_bolt_centre(kin: Kinematics, monkeypatch) -> None:
    from policy.controller.grasp import bolt_fixture_gap, bolt_standing_grasp

    controller = Controller(kin, visual_recovery=True)
    controller.state.bolt_hole = True
    p = controller.params
    fixture = FixtureEstimate((0.450, -0.300, -0.187), 0.0)
    pitch = np.arccos(0.244)
    part = PartEstimate("bolt", "bolt_m16x50", (0.609, -0.300, -0.160),
                        (np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0))
    nominal = bolt_standing_grasp(part, part.kit, fixture, p)
    assert bolt_fixture_gap(fixture, np.asarray(part.position[:2]), p) * 1000 == pytest.approx(34.00)
    assert bolt_fixture_gap(fixture, nominal.position[:2], p) * 1000 == pytest.approx(30.62, abs=0.005)
    assert p.bolt_lean_finger_room_m == pytest.approx(0.032)
    checks = []

    def plan(*args, sweep_closure, **kwargs):
        checks.append(sweep_closure)
        return True

    monkeypatch.setattr(controller, "_try_bolt_grasp", plan)
    controller._pregrasp(SceneEstimate(fixture, (part,)), part, Placement(part.track_id, "bore_m16"),
                         np.asarray(HOME_Q))
    assert checks == [True]


@pytest.mark.parametrize("reject_guarded", [False, True])
def test_guarded_fastempty_approach_stays_slow_and_can_fall_back(
    kin: Kinematics, monkeypatch: pytest.MonkeyPatch, reject_guarded: bool,
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    import policy.controller.state_machine as sm

    params = replace(DEFAULT_PARAMS, bolt_slow_only_when_held=1, bolt_fast_empty_step=1)
    controller = Controller(kin, params, visual_recovery=True)
    controller.state.bolt_hole = True
    fixture = FixtureEstimate((0.450, -0.300, -0.187), 0.0)
    pitch = np.arccos(0.244)
    part = PartEstimate("bolt", "bolt_m16x50", (0.609, -0.300, -0.160),
                        (np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0))
    home = np.array(HOME_Q)
    approach = home + np.array([0.18, 0.0, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(kin, "solve_ik", lambda *_args: SimpleNamespace(ok=True, q=approach))
    monkeypatch.setattr(sm, "cartesian_line", lambda _kin, start, *_args: [start])
    joint_move, push = sm.joint_move, controller._push
    joint_steps, fast_pushes, guarded_checks = [], [], []

    def move(start, end, step):
        joint_steps.append(step)
        return joint_move(start, end, step)

    def check(_scene, _path, _opening, _clearance=None, *, allow_pad_contact=False):
        if allow_pad_contact:
            guarded_checks.append(True)
            if reject_guarded:
                raise PlanningError("guarded sweep blocked")

    def record_push(path, opening, *, fast_empty=False):
        fast_pushes.append(fast_empty)
        push(path, opening, fast_empty=fast_empty)

    monkeypatch.setattr(sm, "joint_move", move)
    monkeypatch.setattr(controller, "_check_bolt_path", check)
    monkeypatch.setattr(controller, "_push", record_push)
    controller._pregrasp(SceneEstimate(fixture, (part,)), part, Placement(part.track_id, "bore_m16"), home)

    assert guarded_checks
    assert controller.state.phase == Phase.DESCEND
    assert controller.state.fixture_pick_track == (None if reject_guarded else part.track_id)
    assert fast_pushes == [reject_guarded]
    waypoints = [home, *(q for q, _ in controller._queue)]
    np.testing.assert_allclose(waypoints[-1], approach)
    if reject_guarded:
        assert joint_steps[-1] == params.max_joint_step_rad
        assert all(step == params.bolt_joint_step_rad for step in joint_steps[:-1])
    else:
        assert joint_steps == [params.bolt_joint_step_rad]
        assert np.max(np.abs(np.diff(waypoints, axis=0))) <= params.bolt_joint_step_rad + 1e-9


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
                        lambda scene, part, placement, q, grasp=None: attempt_nut(part, q)
                        if part.track_id == "nut" else pregrasp(scene, part, placement, q, grasp))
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
    if case in {"independent", "empty", "ordered", "empty_ordered"}:  # B44: "then" doesn't block the next part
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


def test_retry_grasp_lifts_a_lying_bolt_off_the_table_only_on_retries() -> None:
    from policy.common.config import TABLE_Z_M
    from policy.common.types import PartEstimate
    from policy.controller.grasp import grasp_candidate, retry_grasp

    p = DEFAULT_PARAMS
    bolt = PartEstimate("bolt", "bolt_m16x50", (0.6, -0.3, TABLE_Z_M + 0.010), (1.0, 0.0, 0.0, 0.0))
    first = grasp_candidate(bolt, bolt.kit, p)
    assert retry_grasp(bolt, first, 0, p) is first
    second = retry_grasp(bolt, first, 1, p)
    assert second.position[2] == pytest.approx(TABLE_Z_M + p.fingertip_clear_tcp_m) and second.position[2] > first.position[2]
    np.testing.assert_allclose(second.position[:2], first.position[:2])
    third = retry_grasp(bolt, first, 2, p)
    assert np.linalg.norm(third.position[:2] - first.position[:2]) > 0.004
    nut = PartEstimate("nut", "nut_m24", (0.6, -0.3, TABLE_Z_M + 0.011), (1.0, 0.0, 0.0, 0.0))
    grasp = grasp_candidate(nut, nut.kit, p)
    np.testing.assert_allclose(retry_grasp(nut, grasp, 2, p).position, grasp.position)


def _held_nut_scene():
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec

    fixture = FixtureEstimate((0.6, -0.05, -0.187), 0.0)
    nut = PartEstimate("nut", "nut_m30", (0.6, -0.35, -0.174), (1.0, 0.0, 0.0, 0.0))
    other = PartEstimate("nut2", "nut_m24", (0.7, -0.35, -0.176), (1.0, 0.0, 0.0, 0.0))
    spec = TaskSpec((Placement("nut", "hex_m30"), Placement("nut2", "hex_m24")))
    return SceneEstimate(fixture, (nut, other)), spec


@pytest.mark.parametrize("visual", [False, True])
def test_lost_grip_during_carry_asks_for_a_look_only_with_visual_recovery(kin: Kinematics, visual: bool) -> None:
    """With visual recovery a closed, empty gripper mid-insert stops the motion, opens and waits for the policy
    to find the part; without it (TeamPolicy's default) the controller behaves as before."""
    from policy.controller.grasp import GraspCandidate
    from policy.controller.state_machine import Controller, Phase

    scene, spec = _held_nut_scene()
    controller = Controller(kin, visual_recovery=visual)
    controller.state.phase = Phase.INSERT
    pose = kin.tcp(HOME_Q)
    controller.state.release = GraspCandidate(pose.position - [0.0, 0.0, 0.02], (0.0,), 0.0)
    controller.state.grasp = GraspCandidate(pose.position, (0.0,), 0.14)
    actions = controller.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.02)
    if not visual:
        assert controller.drop_recovery_xy is None and controller.state.phase == Phase.PREGRASP
        assert controller.state.retries == 1 and not controller.state.notes
        return
    assert controller.state.notes == ["grip lost during carry; reacquiring"] and controller.state.retries == 1
    assert actions and all(a["gripper"] == 1.0 for a in actions)                # rises if needed, then opens
    controller._queue.clear()                                                   # noqa: SLF001 - opening played
    np.testing.assert_allclose(controller.drop_recovery_xy, pose.position[:2], atol=1e-6)
    hold = controller.plan(scene, spec, HOME_Q, 1.0, observed_gripper=1.0)
    assert hold == [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}]             # waits for the look
    controller.resolve_drop_recovery(False, ordered=False)
    assert controller.drop_recovery_xy is None and controller.state.placement_index == 1
    assert controller.state.notes[-1] == "could not reacquire dropped part"


def test_drop_recovery_found_restarts_the_pick_slowly(kin: Kinematics, monkeypatch: pytest.MonkeyPatch) -> None:
    from policy.controller.grasp import GraspCandidate
    from policy.controller.state_machine import Controller, Phase
    from policy.safety import FLANGE_SPEED_PLAN_MPS

    scene, spec = _held_nut_scene()
    controller = Controller(kin, visual_recovery=True)
    controller.state.phase = Phase.INSERT
    pose = kin.tcp(HOME_Q)
    controller.state.release = GraspCandidate(pose.position - [0.0, 0.0, 0.02], (0.0,), 0.0)
    controller.state.grasp = GraspCandidate(pose.position, (0.0,), 0.14)
    controller.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.02)
    controller._queue.clear()                                                   # noqa: SLF001
    controller.resolve_drop_recovery(True, ordered=False)
    assert controller.state.placement_index == 0 and controller.state.phase == Phase.PREGRASP
    speeds = []
    real = __import__("policy.controller.state_machine", fromlist=["limit_flange_speed"]).limit_flange_speed
    monkeypatch.setattr("policy.controller.state_machine.limit_flange_speed",
                        lambda k, start, path, speed: speeds.append(speed) or real(k, start, path, speed))
    controller.plan(scene, spec, HOME_Q, 1.0, observed_gripper=1.0)
    assert controller.state.phase == Phase.DESCEND
    assert speeds and max(speeds) < FLANGE_SPEED_PLAN_MPS                       # every move after a retry is slow


def test_lay_down_counts_its_retry_when_it_completes(kin: Kinematics) -> None:
    from policy.controller.state_machine import Controller, Phase

    scene, spec = _held_nut_scene()
    controller = Controller(kin, visual_recovery=True)
    controller.state.phase = Phase.LAY_RELEASE
    controller.state.lay_exit = (np.asarray(HOME_Q, float),)
    controller.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.4)             # still holding: the lay-down ends
    assert controller.state.retries == 1 and controller.state.phase == Phase.PREGRASP
    cancelled = Controller(kin, visual_recovery=True)
    cancelled.state.phase = Phase.LAY_RELEASE
    cancelled.state.lay_exit = (np.asarray(HOME_Q, float),)
    cancelled.state.bolt_laid_xy = (0.6, -0.2)
    cancelled.plan(scene, spec, HOME_Q, 0.0, observed_gripper=0.02)             # lost before it was laid down
    assert cancelled.state.retries == 1 and cancelled.state.bolt_laid_xy is None and cancelled.state.lay_exit == ()


def test_empty_bolt_grasp_is_retried_before_the_bolt_is_given_up(kin: Kinematics) -> None:
    """With visual recovery a bolt for a hole that the gripper closed on nothing is picked again (twice at
    most); without it the controller skips to the next independent placement at once, as on main."""
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
    from policy.controller.state_machine import Controller, Phase

    fixture = FixtureEstimate((0.6, -0.05, -0.187), 0.0)
    bolt = PartEstimate("bolt", "bolt_m16x50", (0.6, -0.35, -0.157), (0.707107, 0.0, 0.707107, 0.0))
    nut = PartEstimate("nut", "nut_m30", (0.7, -0.35, -0.174), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(fixture, (bolt, nut))
    spec = TaskSpec((Placement("bolt", "bore_m16"), Placement("nut", "hex_m30")))
    for visual, expected in ((True, [(0, 1), (0, 2), (1, 0)]), (False, [(1, 0)])):
        controller = Controller(kin, visual_recovery=visual)
        seen = []
        for _ in expected:
            controller._queue.clear()                                           # noqa: SLF001
            controller.state.phase, controller.state.bolt_hole = Phase.LAY_DOWN, True
            controller._missed_grasp(scene, spec, np.asarray(HOME_Q, float), 0.0)   # noqa: SLF001
            seen.append((controller.state.placement_index, controller.state.empty_bolt_grasps))
            if controller.state.placement_index:
                break
        assert seen == expected, (visual, seen)


@pytest.mark.parametrize("home_branch", [True, False])
def test_nut_pregrasp_returns_to_home_wrist_branch(kin: Kinematics, monkeypatch, home_branch: bool) -> None:
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate
    from policy.controller import Controller
    from policy.controller.motion import PlanningError
    from policy.controller.state_machine import Phase
    from policy.kinematics import wrist_branch

    # Public fixture s15: after the bolt insert the arm sits on the other wrist branch, where the far flat nut
    # has no grasp IK on any yaw.
    target = np.array([-3.547, -1.934, -2.462, -2.1, 3.528, 0.194])
    controller = Controller(kin)
    nut = PartEstimate("nut", "nut_m30", (0.8168, -0.2232, -0.1742), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.6, 0.0, -0.187), 0.0), (nut,))
    placement = Placement("nut", "hex_m30")
    assert wrist_branch(target) != wrist_branch(HOME_Q)
    if not home_branch:
        def blocked(*_args):
            raise PlanningError("blocked")
        monkeypatch.setattr(controller, "_home_branch_path", blocked)
        with pytest.raises(PlanningError, match="no reachable grasp"):
            controller._pregrasp(scene, nut, placement, target)
        return
    controller._pregrasp(scene, nut, placement, target)
    assert controller.state.phase == Phase.DESCEND
    queued = [q for q, _grip in controller._queue]
    assert any(np.allclose(q, HOME_Q) for q in queued)
    assert wrist_branch(queued[-1]) == wrist_branch(HOME_Q)


@pytest.mark.parametrize("home_branch", [True, False])
def test_nut_topple_returns_to_home_wrist_branch(kin: Kinematics, monkeypatch, home_branch: bool) -> None:
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate
    from policy.controller import Controller
    from policy.controller.motion import PlanningError
    from policy.controller.state_machine import Phase
    from policy.kinematics import wrist_branch

    target = np.array([-3.547, -1.934, -2.462, -2.1, 3.528, 0.194])
    controller = Controller(kin)
    edge = (0.7071068, 0.7071068, 0.0, 0.0)  # nut axis horizontal: standing on a flat
    nut = PartEstimate("nut", "nut_m30", (0.8168, -0.2232, -0.17), edge)
    scene = SceneEstimate(FixtureEstimate((0.6, 0.0, -0.187), 0.0), (nut,))
    placement = Placement("nut", "hex_m30")
    assert wrist_branch(target) != wrist_branch(HOME_Q)
    if not home_branch:
        def blocked(*_args):
            raise PlanningError("blocked")
        monkeypatch.setattr(controller, "_home_branch_path", blocked)
        with pytest.raises(PlanningError, match="no reachable push"):
            controller._topple(scene, nut, placement, target)
        return
    controller._topple(scene, nut, placement, target)
    assert controller.state.phase == Phase.PREGRASP
    assert any(np.allclose(q, HOME_Q) for q, _grip in controller._queue)
    assert controller.state.crossed_to_home_branch


@pytest.mark.parametrize("skill", ["grasp", "topple"])
@pytest.mark.parametrize("blocked_at", ["start", "home", "approach"])
@pytest.mark.parametrize("seat", ["hex_m30", "tray"])
def test_home_wrist_branch_fallback_refuses_a_path_without_bolt_clearance(
    kin: Kinematics, monkeypatch, skill: str, blocked_at: str, seat: str,
) -> None:
    """The move to HOME, and the approach (and push) after it, are checked for every seat."""
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate
    from policy.controller import Controller
    from policy.controller.bolt_clearance import BoltClearance
    from policy.controller.motion import PlanningError

    target = np.array([-3.547, -1.934, -2.462, -2.1, 3.528, 0.194])
    controller = Controller(kin)
    orientation = (0.7071068, 0.7071068, 0.0, 0.0) if skill == "topple" else (1.0, 0.0, 0.0, 0.0)
    nut = PartEstimate("nut", "nut_m30", (0.8168, -0.2232, -0.17 if skill == "topple" else -0.1742), orientation)
    scene = SceneEstimate(FixtureEstimate((0.6, 0.0, -0.187), 0.0), (nut,))
    placement = Placement("nut", seat)
    checked: list[float] = []

    def clear(self, path, fixture, opening, *args, **kwargs):
        checked.append(opening)
        if blocked_at == "start":
            return not np.allclose(path[0], target)
        if blocked_at == "home":
            return not any(np.allclose(q, HOME_Q) for q in path)
        return not np.allclose(path[0], HOME_Q)

    monkeypatch.setattr(BoltClearance, "clear", clear)
    with pytest.raises(PlanningError, match="no reachable push" if skill == "topple" else "no reachable grasp"):
        if skill == "topple":
            controller._topple(scene, nut, placement, target)
        else:
            controller._pregrasp(scene, nut, placement, target)
    assert checked


def _topple_queue(kin: Kinematics, monkeypatch, *, blocked_opening: float | None = None, low: bool = False,
                  on_the_way: int = 1, privileged: bool = False, guarded_relook: bool = True,
                  blocked_fingers: bool = False) -> tuple[list, Any]:
    """The queue of one nut push from HOME, optionally with an unclear opening or a path that is low early on."""
    from dataclasses import replace

    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate
    from policy.controller import Controller
    from policy.controller.motion import PlanningError

    controller = Controller(kin, guarded_nut_relook=guarded_relook)
    controller.params = replace(controller.params, topple_close_on_the_way=on_the_way,
                                topple_close_min_height_m=1.0 if low else controller.params.topple_close_min_height_m)
    nut = PartEstimate("nut", "nut_m30", (0.72, -0.30, -0.164), (0.7071068, 0.7071068, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.6, 0.0, -0.187), -1.57), (nut,), privileged=privileged)
    check = controller._check_bolt_path

    def blocked(scene_, path, opening, *args, **kwargs):
        if blocked_opening is not None and abs(opening - blocked_opening) < 1e-9:
            raise PlanningError("blocked")
        if blocked_fingers and opening == 0.875 and args == (controller.params.topple_transit_finger_clearance_m,):
            raise PlanningError("fingertip clearance")
        return check(scene_, path, opening, *args, **kwargs)

    monkeypatch.setattr(controller, "_check_bolt_path", blocked)
    controller._topple(scene, nut, Placement("nut", "tray"), np.array(HOME_Q, dtype=float))
    return list(controller._queue), controller.params


def _first_hold(queue: list) -> int:
    return next(i for i, (q, _grip) in enumerate(queue) if not np.allclose(q, HOME_Q))


def test_the_gripper_closes_on_the_way_to_a_push(kin: Kinematics, monkeypatch) -> None:
    queue, p = _topple_queue(kin, monkeypatch)
    before, _ = _topple_queue(kin, monkeypatch, on_the_way=0)
    assert _first_hold(queue) == 0 and _first_hold(before) == p.grasp_wait_steps
    assert len(before) - len(queue) == p.grasp_wait_steps
    moves, old_moves = queue, before[p.grasp_wait_steps:]
    assert all(np.allclose(a[0], b[0]) and a[1] == b[1] for a, b in zip(moves, old_moves, strict=True))


@pytest.mark.parametrize("kwargs", [{"blocked_opening": 1.0}, {"blocked_opening": 0.5}, {"low": True},
                                    {"blocked_fingers": True}])
def test_the_gripper_closes_first_when_the_way_is_not_clear(kin: Kinematics, monkeypatch, kwargs) -> None:
    queue, p = _topple_queue(kin, monkeypatch, **kwargs)
    assert _first_hold(queue) == p.grasp_wait_steps


@pytest.mark.parametrize("privileged,guarded", [(True, True), (False, True), (False, False)])
def test_the_long_settle_after_a_push_stays_without_cameras(kin: Kinematics, monkeypatch, privileged, guarded) -> None:
    queue, p = _topple_queue(kin, monkeypatch, privileged=privileged, guarded_relook=guarded)
    opened = [q for q, grip in queue if grip == 1.0]
    assert len(opened) == (p.settle_steps if privileged or not guarded else p.topple_camera_settle_steps)
    assert all(np.allclose(q, queue[-1][0]) for q in opened)


def test_home_wrist_branch_grasp_skips_a_yaw_whose_descent_hits_the_fixture(kin: Kinematics) -> None:
    """Fixture s95 (held-out): from HOME the first nut yaw lowers an open finger onto the fixture wall."""
    from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate
    from policy.controller import Controller
    from policy.controller.grasp import nut_grasp, tcp_rotation
    from policy.controller.motion import PlanningError

    controller = Controller(kin)
    p = controller.params
    nut = PartEstimate("part3", "nut_m30", (0.7392, -0.2025, -0.1742), (0.623, 0.0, 0.0, -0.783))
    scene = SceneEstimate(FixtureEstimate((0.6327, -0.0095, -0.187), -1.5529), (nut,))
    placement = Placement("part3", "hex_m30")
    grasp = nut_grasp(nut, nut.kit, 0.0, p).candidate
    above = grasp.position + np.array([0.0, 0.0, p.approach_height_m])
    home = np.array(HOME_Q, dtype=float)

    def descent_clear(yaw: float) -> bool:
        result = kin.solve_ik(Pose(above, tcp_rotation(yaw)), home, preserve_wrist_branch=True)
        try:
            controller._check_descent(scene, result.q, grasp.position, tcp_rotation(yaw))
        except PlanningError:
            return False
        return True

    unchecked = controller._reach_grasp(scene, nut, placement, home, grasp, grasp.yaws, above)
    assert unchecked is not None and not descent_clear(unchecked[1])
    checked = controller._reach_grasp(scene, nut, placement, home, grasp, grasp.yaws, above, check_descent=True)
    assert checked is None or descent_clear(checked[1])

    # A replan after the fallback (pre-grasp relook) starts on HOME's branch and keeps the check.
    controller.state.crossed_to_home_branch = True
    try:
        controller._pregrasp(scene, nut, placement, home)
    except PlanningError:
        return
    above = controller.state.grasp.position + np.array([0.0, 0.0, p.approach_height_m])
    grasp = controller.state.grasp
    assert descent_clear(controller.state.grasp_yaw)


def test_bolt_slow_only_when_held_config_default_and_load(tmp_path: Path) -> None:
    assert DEFAULT_PARAMS.bolt_slow_only_when_held == 0
    cfg = tmp_path / "config.json"
    cfg.write_text('{"bolt_slow_only_when_held": 1}', encoding="utf-8")
    loaded = load_params(cfg)
    assert loaded.bolt_slow_only_when_held == 1


@pytest.mark.parametrize("flag", [0, 1])
def test_bolt_slow_only_when_held_phase_speeds_and_guards(
    kin: Kinematics, monkeypatch: pytest.MonkeyPatch, flag: int,
) -> None:
    """Only collision-checked clear moves (PREGRASP approach + post-escape RETREAT rise) lift the flange cap
    when bolt_slow_only_when_held=1; descent, close, lift, carry, insert, release, first retreat and slow_retry
    stay at bolt_motion_speed_mps, and _joint_step() stays unchanged."""
    from dataclasses import replace

    from policy.common.config import TABLE_Z_M
    from policy.safety import FLANGE_SPEED_PLAN_MPS

    params = replace(DEFAULT_PARAMS, bolt_slow_only_when_held=flag)
    controller = Controller(kin, params)
    survey_q = np.array([-3.211, -1.452, -2.003, -0.865, 1.597, 0.329])
    fixture = FixtureEstimate((0.60, -0.30, TABLE_Z_M), 0.0)
    bolt = PartEstimate("part0", "bolt_m16x50", (0.48, -0.05, TABLE_Z_M + 0.012), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(fixture, (bolt,), step=19, privileged=False)
    spec = TaskSpec((Placement("part0", "bore_m16"),))

    recorded: list[tuple[Phase, float]] = []
    real_limit = __import__("policy.controller.state_machine", fromlist=["limit_flange_speed"]).limit_flange_speed

    def spy_limit(k, start, path, speed):
        recorded.append((controller.state.phase, speed))
        return real_limit(k, start, path, speed)

    monkeypatch.setattr("policy.controller.state_machine.limit_flange_speed", spy_limit)

    slow_cap = min(params.bolt_motion_speed_mps, FLANGE_SPEED_PLAN_MPS)
    fast_cap = FLANGE_SPEED_PLAN_MPS

    # 1. PREGRASP: high approach to above-bolt pose
    controller._plan_start = survey_q.copy()
    controller._plan_gripper = 1.0
    controller._advance(scene, spec, survey_q, 1.0, 1.0)
    assert controller.state.bolt_hole
    assert controller._joint_step() == params.bolt_joint_step_rad
    assert recorded[-1] == (Phase.PREGRASP, fast_cap if flag else slow_cap)
    q_above = controller._queue[-1][0]

    # 2. DESCEND: open gripper near bolt MUST stay slow even when flag=1
    recorded.clear()
    controller._queue.clear()
    controller._plan_start = q_above
    controller._advance(scene, spec, q_above, 1.0, 1.0)
    assert recorded and all(spd == slow_cap for _, spd in recorded)
    q_grasp = controller._queue[-1][0]

    # 3. GRASP + LIFT + OVER_SEAT + ALIGN_BOLT + INSERT + RELEASE: all stay slow (no carryover)
    q_cur = q_grasp
    for expected_phase, grip, obs_grip in [
        (Phase.GRASP, 1.0, 1.0),
        (Phase.LIFT, 0.0, 0.5),
        (Phase.OVER_SEAT, 0.0, 0.5),
        (Phase.ALIGN_BOLT, 0.0, 0.5),
    ]:
        assert controller.state.phase == expected_phase
        recorded.clear()
        controller._queue.clear()
        controller._plan_start = q_cur
        controller._advance(scene, spec, q_cur, grip, obs_grip)
        assert recorded and all(spd == slow_cap for _, spd in recorded), f"{expected_phase} used {recorded}"
        q_cur = controller._queue[-1][0]
    # Second ALIGN_BOLT check transitions to INSERT without pushing
    while controller.state.phase == Phase.ALIGN_BOLT:
        recorded.clear()
        controller._queue.clear()
        controller._plan_start = q_cur
        controller._advance(scene, spec, q_cur, 0.0, 0.5)
        assert all(spd == slow_cap for _, spd in recorded)
        if controller._queue:
            q_cur = controller._queue[-1][0]
    for expected_phase in (Phase.INSERT, Phase.RELEASE):
        assert controller.state.phase == expected_phase
        recorded.clear()
        controller._queue.clear()
        controller._plan_start = q_cur
        controller._advance(scene, spec, q_cur, 0.0, 0.5)
        assert recorded and all(spd == slow_cap for _, spd in recorded), f"{expected_phase} used {recorded}"
        q_cur = controller._queue[-1][0]

    # 4. RETREAT: first segment (escape off bolt) stays slow; second segment (clear rise) lifts cap when flag=1
    assert controller.state.phase == Phase.RETREAT
    assert controller.state.lay_exit and controller.state.lay_exit_fast
    recorded.clear()
    controller._queue.clear()
    controller._plan_start = q_cur
    controller._advance(scene, spec, q_cur, 1.0, 1.0)
    assert [spd for _, spd in recorded] == [slow_cap, fast_cap if flag else slow_cap]
    assert controller.state.lay_exit == ()
    assert controller.state.lay_exit_fast == ()

    # 5. slow_retry guard: after an empty closure (retries > 0, visual_recovery=True), even PREGRASP stays slow
    if flag:
        retry_ctrl = Controller(kin, params, visual_recovery=True)
        retry_ctrl.state.retries = 1
        recorded.clear()
        retry_ctrl._plan_start = survey_q.copy()
        retry_ctrl._plan_gripper = 1.0
        retry_ctrl._advance(scene, spec, survey_q, 1.0, 1.0)
        assert retry_ctrl.state.slow_retry
        assert recorded and all(spd == slow_cap for _, spd in recorded)


def test_bolt_fast_empty_step_config_default_and_load(tmp_path: Path) -> None:
    assert DEFAULT_PARAMS.bolt_fast_empty_step == 0
    cfg = tmp_path / "config.json"
    cfg.write_text('{"bolt_slow_only_when_held": 1, "bolt_fast_empty_step": 1}', encoding="utf-8")
    loaded = load_params(cfg)
    assert loaded.bolt_slow_only_when_held == 1
    assert loaded.bolt_fast_empty_step == 1


@pytest.mark.parametrize("step_flag", [0, 1])
def test_bolt_fast_empty_step_only_on_clear_empty_moves(
    kin: Kinematics, monkeypatch: pytest.MonkeyPatch, step_flag: int,
) -> None:
    """bolt_fast_empty_step uses max_joint_step_rad ONLY on clear PREGRASP approach and post-escape RETREAT rise;
    descent, lift, held-bolt moves, escape/first retreat, and slow_retry stay at bolt_joint_step_rad."""
    import policy.controller.state_machine as sm
    from dataclasses import replace
    from policy.common.config import TABLE_Z_M

    params = replace(DEFAULT_PARAMS, bolt_slow_only_when_held=1, bolt_fast_empty_step=step_flag)
    controller = Controller(kin, params, visual_recovery=False)
    survey_q = np.array([-3.211, -1.452, -2.003, -0.865, 1.597, 0.329])
    fixture = FixtureEstimate((0.60, -0.30, TABLE_Z_M), 0.0)
    bolt = PartEstimate("part0", "bolt_m16x50", (0.48, -0.05, TABLE_Z_M + 0.012), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(fixture, (bolt,), step=19, privileged=False)
    spec = TaskSpec((Placement("part0", "bore_m16"),))

    jm_steps: list[tuple[Phase, float]] = []
    cl_steps: list[tuple[Phase, float]] = []
    real_jm = sm.joint_move
    real_cl = sm.cartesian_line

    def spy_jm(a, b, max_step):
        jm_steps.append((controller.state.phase, max_step))
        return real_jm(a, b, max_step)

    def spy_cl(k, start, target_pose, speed_mps, max_step, *args, **kwargs):
        cl_steps.append((controller.state.phase, max_step))
        return real_cl(k, start, target_pose, speed_mps, max_step, *args, **kwargs)

    monkeypatch.setattr(sm, "joint_move", spy_jm)
    monkeypatch.setattr(sm, "cartesian_line", spy_cl)

    slow_step = params.bolt_joint_step_rad
    fast_step = params.max_joint_step_rad

    # 1. PREGRASP: joint_move uses fast_step iff step_flag=1; descent & lift cartesian_line stay at slow_step
    controller._plan_start = survey_q.copy()
    controller._plan_gripper = 1.0
    controller._advance(scene, spec, survey_q, 1.0, 1.0)
    assert controller.state.bolt_hole
    assert controller._joint_step() == slow_step
    assert jm_steps and all(s == (fast_step if step_flag else slow_step) for _, s in jm_steps)
    assert cl_steps and all(s == slow_step for _, s in cl_steps)
    q_cur = controller._queue[-1][0]

    # 2. Walk through DESCEND -> GRASP -> LIFT -> OVER_SEAT -> ALIGN_BOLT -> INSERT
    for grip, obs_grip in [(1.0, 1.0), (1.0, 1.0), (0.0, 0.5), (0.0, 0.5), (0.0, 0.5)]:
        phase_before = controller.state.phase
        jm_steps.clear()
        cl_steps.clear()
        controller._queue.clear()
        controller._plan_start = q_cur
        controller._advance(scene, spec, q_cur, grip, obs_grip)
        assert all(s == slow_step for _, s in jm_steps), f"held/descent joint_move used {jm_steps}"
        if phase_before is not Phase.OVER_SEAT:
            assert all(s == slow_step for _, s in cl_steps), f"{phase_before} cartesian_line used {cl_steps}"
        if controller._queue:
            q_cur = controller._queue[-1][0]
    while controller.state.phase == Phase.ALIGN_BOLT:
        jm_steps.clear()
        cl_steps.clear()
        controller._queue.clear()
        controller._plan_start = q_cur
        controller._advance(scene, spec, q_cur, 0.0, 0.5)
        assert all(s == slow_step for _, s in jm_steps + cl_steps)
        if controller._queue:
            q_cur = controller._queue[-1][0]

    # 3. INSERT plans [above_mouth (slow), descent (slow), escape (slow), rise (fast if step_flag else slow)]
    assert controller.state.phase == Phase.INSERT
    cl_steps.clear()
    controller._queue.clear()
    controller._plan_start = q_cur
    controller._advance(scene, spec, q_cur, 0.0, 0.5)
    assert len(cl_steps) >= 4
    assert [s for _, s in cl_steps[-3:]] == [slow_step, slow_step, fast_step if step_flag else slow_step]
    assert all(s == slow_step for _, s in cl_steps[:-1])

    # 4. slow_retry guard: even when step_flag=1, slow_retry keeps PREGRASP at slow_step
    if step_flag:
        retry_ctrl = Controller(kin, params, visual_recovery=True)
        retry_ctrl.state.retries = 1
        jm_steps.clear()
        retry_ctrl._plan_start = survey_q.copy()
        retry_ctrl._plan_gripper = 1.0
        retry_ctrl._advance(scene, spec, survey_q, 1.0, 1.0)
        assert retry_ctrl.state.slow_retry
        assert jm_steps and all(s == slow_step for _, s in jm_steps)


def test_bolt_fast_empty_step_densifies_collision_check_and_catches_mid_segment_collision(
    kin: Kinematics, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace
    from policy.kinematics import TABLE_Z_M
    from policy.controller.motion import PlanningError

    params = replace(DEFAULT_PARAMS, bolt_slow_only_when_held=1, bolt_fast_empty_step=1)
    controller = Controller(kin, params)
    fixture = FixtureEstimate((0.60, -0.30, TABLE_Z_M), 0.0)
    bolt = PartEstimate("part0", "bolt_m16x50", (0.48, -0.05, TABLE_Z_M + 0.012), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(fixture, (bolt,), step=19, privileged=False)
    spec = TaskSpec((Placement("part0", "bore_m16"),))

    # 1. Verify _check_bolt_path receives <= bolt_joint_step_rad spacing on the 0.045-rad PREGRASP approach.
    checked_paths: list[list[np.ndarray]] = []
    orig_check = controller._check_bolt_path

    def spy_check(sc: SceneEstimate, pts: list[np.ndarray], *args, **kwargs):
        checked_paths.append([np.asarray(q, dtype=float) for q in pts])
        return orig_check(sc, pts, *args, **kwargs)

    home = np.array(HOME_Q, dtype=float)
    monkeypatch.setattr(controller, "_check_bolt_path", spy_check)
    controller._plan_start = home.copy()
    controller._advance(scene, spec, home.copy(), 1.0, 1.0)
    assert controller.state.phase == Phase.DESCEND
    emitted_pregrasp = [q for q, _ in controller._queue]
    assert len(emitted_pregrasp) >= 2
    emitted_max_dq = max(float(np.max(np.abs(b - a))) for a, b in zip([home, *emitted_pregrasp], emitted_pregrasp))
    assert emitted_max_dq > params.bolt_joint_step_rad + 1e-4

    dense_pregrasp = checked_paths[0]
    assert len(dense_pregrasp) > len(emitted_pregrasp)
    dense_max_dq = max(float(np.max(np.abs(b - a))) for a, b in zip([home, *dense_pregrasp], dense_pregrasp))
    assert dense_max_dq <= params.bolt_joint_step_rad + 1e-9

    # 2. A collision strictly between two sparse 0.045-rad PREGRASP waypoints (both endpoints clear) must be caught.
    seg_a, seg_b = home.copy(), emitted_pregrasp[0]
    mid_q = 0.5 * (seg_a + seg_b)
    obs_radius = 0.006
    assert float(np.max(np.abs(seg_a - mid_q))) > obs_radius
    assert float(np.max(np.abs(seg_b - mid_q))) > obs_radius

    c2 = Controller(kin, params)
    caught = {"hits": 0}

    def fail_at_mid(sc: SceneEstimate, pts: list[np.ndarray], *args, **kwargs):
        for q in pts:
            if float(np.max(np.abs(np.asarray(q) - mid_q))) < obs_radius:
                caught["hits"] += 1
                raise PlanningError("mid-segment obstacle between sparse fast waypoints")
        return orig_check(sc, pts, *args, **kwargs)

    monkeypatch.setattr(c2, "_check_bolt_path", fail_at_mid)
    c2._plan_start = home.copy()
    c2._advance(scene, spec, home.copy(), 1.0, 1.0)
    assert caught["hits"] >= 1, "densified check failed to catch collision between sparse 0.045-rad PREGRASP waypoints"

    # 3. Also verify _plan_bolt_insert densifies rise_path to <= bolt_joint_step_rad for _check_bolt_path.
    q_cur = emitted_pregrasp[-1]
    for grip, obs_grip in [(1.0, 1.0), (1.0, 1.0), (0.0, 0.5), (0.0, 0.5), (0.0, 0.5)]:
        controller._queue.clear()
        controller._plan_start = q_cur
        controller._advance(scene, spec, q_cur, grip, obs_grip)
        if controller._queue:
            q_cur = controller._queue[-1][0]
    while controller.state.phase == Phase.ALIGN_BOLT:
        controller._queue.clear()
        controller._plan_start = q_cur
        controller._advance(scene, spec, q_cur, 0.0, 0.5)
        if controller._queue:
            q_cur = controller._queue[-1][0]
    assert controller.state.phase == Phase.INSERT
    checked_paths.clear()
    controller._queue.clear()
    controller._plan_start = q_cur
    controller._advance(scene, spec, q_cur, 0.0, 0.5)
    # Last _check_bolt_path call is [descent[-1], *escape_path, *check_rise]
    checked_retreat = checked_paths[-1]
    retreat_max_dq = max(
        float(np.max(np.abs(b - a))) for a, b in zip(checked_retreat[:-1], checked_retreat[1:])
    )
    assert retreat_max_dq <= params.bolt_joint_step_rad + 1e-9
    # Verify _densify_joint_path subdivides any 0.045-rad segment to <= 0.025 rad including its midpoint.
    q0 = np.zeros(6)
    q1 = np.array([0.045, 0.0, 0.0, 0.0, 0.0, 0.0])
    dense = Controller._densify_joint_path(q0, [q1], params.bolt_joint_step_rad)
    assert len(dense) == 2
    assert np.allclose(dense[0], 0.5 * (q0 + q1))
    assert np.allclose(dense[-1], q1)


