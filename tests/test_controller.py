"""B07: motion primitives stay inside the action boundary; the privileged expert completes bolt_to_tray."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, MAX_CHUNK, MAX_JOINT_STEP_RAD  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.config import DEFAULT_PARAMS, load_params  # noqa: E402
from policy.controller.motion import cartesian_line, joint_move  # noqa: E402
from policy.controller.state_machine import Controller  # noqa: E402
from policy.kinematics import Kinematics, Pose, down_rotation  # noqa: E402
from policy.safety import validate_action  # noqa: E402

PACK = Path(__file__).resolve().parents[1] / "pack"
VENUE_PACKS = ("f864e36", "a4979fcf")


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


@dataclass(frozen=True)
class _UnboundPlacement(Placement):
    kind: str = ""
    size: int | None = None


def _part(track: str, part_id: str, confidence: float = 1.0) -> PartEstimate:
    return PartEstimate(track, part_id, (0.57, -0.18, -0.17), (1.0, 0.0, 0.0, 0.0), confidence=confidence)


@pytest.mark.parametrize("size,expected,seat", [(None, "likely", "hex_m30"), (36, "other", "hex_m36")])
def test_unbound_placement_uses_highest_confidence_unclaimed_nut(kin, capsys, size, expected, seat):
    scene = SceneEstimate(FixtureEstimate((0.64, 0.08, -0.187), 0.0), (
        _part("reserved", "nut_m24", 0.95), _part("unknown", ""),
        _part("likely", "nut_m30", 0.8), _part("other", "nut_m36", 0.7),
    ))
    bound = Placement("reserved", "tray")
    spec = TaskSpec((_UnboundPlacement("", "", kind="nut", size=size), bound))
    controller = Controller(kin)

    actions = controller.plan(scene, spec, HOME_Q, 1.0)
    assert any(any(action["values"]) for action in actions)
    target = tuple(np.array(HOME_Q) + np.sum([action["values"] for action in actions], axis=0))
    controller.plan(scene, spec, target, 1.0)

    assert capsys.readouterr().out.splitlines() == [
        f"[controller] unbound placement 1 ( -> ): no classified binding; fallback {expected} -> {seat}",
    ]


@pytest.mark.parametrize("kind,part_id,reason", [
    ("", "nut_m30", "no kind"),
    ("nut", "", "no classified candidate"),
    ("washer", "washer_m33", "no matching seat for washer_m33"),
])
def test_unresolved_placement_does_not_block_bound_tray_move(kin, capsys, kind, part_id, reason):
    scene = SceneEstimate(FixtureEstimate((0.64, 0.08, -0.187), 0.0), (
        _part("bolt", "bolt_m16x50"), _part("detected", part_id),
    ))
    spec = TaskSpec((_UnboundPlacement("", "", kind=kind), Placement("bolt", "tray")), ordered=True)
    controller = Controller(kin)

    actions = controller.plan(scene, spec, HOME_Q, 1.0)

    assert controller.state.placement_index == 1
    assert any(any(action["values"]) for action in actions)
    assert capsys.readouterr().out.splitlines() == [f"[controller] unbound placement 1 ( -> ): {reason}"]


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


@pytest.fixture(scope="module")
def engine_path():
    published = (PACK / "PUBLISHED_FROM").read_text(encoding="utf-8").strip() if (PACK / "PUBLISHED_FROM").is_file() else ""
    if not published.startswith(VENUE_PACKS):
        pytest.skip(f"needs a venue pack {VENUE_PACKS} unzipped in pack/")
    pytest.importorskip("PIL")
    sys.path.insert(0, str(PACK / "engine"))
    yield
    sys.path.remove(str(PACK / "engine"))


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
