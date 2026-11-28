"""B07: motion primitives stay inside the action boundary; the privileged expert completes bolt_to_tray."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, MAX_CHUNK, MAX_JOINT_STEP_RAD  # noqa: E402
from policy.config import DEFAULT_PARAMS, load_params  # noqa: E402
from policy.controller.motion import cartesian_line, joint_move  # noqa: E402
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


def test_load_params_overrides_known_keys(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"carry_height_m": 0.3, "grasp_wait_steps": 12, "unknown": 1}', encoding="utf-8")
    params = load_params(path)
    assert params.carry_height_m == 0.3 and params.grasp_wait_steps == 12
    assert load_params(tmp_path / "missing.json") == DEFAULT_PARAMS


def test_bolt_rotation_aligns_axis_and_preserves_handedness() -> None:
    from policy.controller.grasp import rotation_for_axis

    local_axis = np.array([0.8, 0.0, 0.6])
    world_axis = np.array([0.0, 0.0, 1.0])
    rotation = rotation_for_axis(local_axis, world_axis, np.eye(3)[1], np.eye(3)[0])
    np.testing.assert_allclose(rotation @ local_axis, world_axis, atol=1e-12)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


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


@pytest.fixture(scope="module")
def engine_path():
    published = (PACK / "PUBLISHED_FROM").read_text(encoding="utf-8").strip() if (PACK / "PUBLISHED_FROM").is_file() else ""
    if not published.startswith(VENUE_PACKS):
        pytest.skip(f"needs a venue pack {VENUE_PACKS} unzipped in pack/")
    pytest.importorskip("PIL")
    sys.path.insert(0, str(PACK / "engine"))
    yield
    sys.path.remove(str(PACK / "engine"))


@pytest.mark.parametrize("case", ["independent", "already_high", "ordered", "dependent", "unsafe_retract", "loaded"])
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
    if case == "ordered":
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
                        lambda scene, part, placement, q: attempt_nut(part, q)
                        if part.track_id == "nut" else pregrasp(scene, part, placement, q))
    monkeypatch.setattr(controller, "_topple", attempt_nut)
    monkeypatch.setattr(controller, "_plan_bolt_grasp", fail)
    if case == "unsafe_retract":
        monkeypatch.setattr(controller, "_check_bolt_path", fail)
    elif case == "loaded":
        controller.state.phase = Phase.OVER_SEAT
        monkeypatch.setattr(controller, "_over_seat", fail)

    start = kin.solve_ik(Pose(np.array([0.48, -0.32, 0.10]), down_rotation(0.3)), HOME_Q)
    assert start.ok
    initial_q = np.asarray(HOME_Q if case == "already_high" else start.q)
    q = initial_q
    for _ in range(30):
        for action in controller.plan(scene, spec, tuple(q), 1.0):
            q = q + action["values"]
        if controller.done:
            break
    assert controller.done
    if case == "independent":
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
