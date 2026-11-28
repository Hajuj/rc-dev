"""ScenePolicy contract (policy/learned/scene_policy.py): never raises, well-formed actions under garbage
observations and missing weights, per-episode caching/reset, and the look -> bind -> control flow."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:  # the starter SDK package lives in rc_sdk/rc_sdk
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate  # noqa: E402
from policy.learned.scene_geometry import rest_height  # noqa: E402
from policy.learned.scene_policy import ScenePolicy  # noqa: E402
from policy.learned.scene_reader import PartDetection, ViewReading  # noqa: E402
from tests.test_entry import _fuzz_cases, assert_well_formed, is_hold, sample_obs  # noqa: E402


def test_unloaded_policy_holds() -> None:
    action = ScenePolicy().act(sample_obs())
    assert_well_formed(action)
    assert is_hold(action) and action["gripper"] == 1.0


@pytest.mark.parametrize("obs", [None, {}, {"episode_id": "x"}, {"episode_id": "x", "step": "zero"},
                                 {"episode_id": "x", "step": -3, "proprio": "bad"}, "text", 7])
def test_garbage_requests_hold_when_unloaded(obs) -> None:
    action = ScenePolicy().act(obs)
    assert_well_formed(action)
    assert is_hold(action)


@pytest.fixture(scope="module")
def policy(tmp_path_factory) -> ScenePolicy:
    """Loaded against an empty weights folder: both readers are missing, everything else works."""
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RC_WEIGHTS_DIR", str(tmp_path_factory.mktemp("weights")))
        p = ScenePolicy()
        p.load()
    assert p.scene_reader is None and p.goal_reader is None and p.survey_q is not None
    return p


@pytest.mark.parametrize("obs", [None, {}, {"episode_id": "x"}, {"episode_id": "x", "step": "zero"},
                                 {"episode_id": "x", "step": -3, "proprio": "bad"}, "text", 7])
def test_garbage_requests_hold_when_loaded(policy: ScenePolicy, obs) -> None:
    action = policy.act(obs)
    assert_well_formed(action)
    assert is_hold(action)


@pytest.mark.parametrize("label,obs", _fuzz_cases(), ids=[c[0] for c in _fuzz_cases()])
def test_fuzzed_observations_give_well_formed_actions(policy: ScenePolicy, label: str, obs: dict) -> None:
    for step in (0, 1, 2, 40, 41):
        assert_well_formed(policy.act(dict(obs, step=step)))


def test_missing_weights_never_grasp(policy: ScenePolicy) -> None:
    """Without a scene reader the policy surveys, finds nothing, and holds with the gripper open."""
    step, moved = 0, False
    while step < 120:
        action = policy.act(sample_obs(step, "no-weights"))
        assert_well_formed(action)
        items = action["actions"] if action["type"] == "action_chunk" else [action]
        assert all(item["gripper"] == 1.0 for item in items)
        moved = moved or any(any(item["values"]) for item in items)
        step += len(items)
    assert moved and is_hold(policy.act(sample_obs(step, "no-weights")))
    assert policy.episode.scene is None and policy.episode.spec is None


def test_repeated_step_returns_identical_action(policy: ScenePolicy) -> None:
    first = policy.act(sample_obs(0, "repeat"))
    assert policy.act(sample_obs(0, "repeat")) == first
    target = policy.state.target.copy()
    policy.act(sample_obs(0, "repeat"))
    assert (policy.state.target == target).all()


def test_new_episode_resets_state(policy: ScenePolicy) -> None:
    policy.act(sample_obs(0, "ep-a"))
    policy.act(sample_obs(16, "ep-a"))
    assert not (policy.state.target == HOME_Q).all()
    policy.act(sample_obs(0, "ep-b"))
    assert policy.episode.episode_id == "ep-b" and policy.episode.stage != "start"
    assert (policy.state.target == HOME_Q).all() and policy.state.gripper == 1.0


class _StubReader:
    """A scene reader that always sees the fixture and one lying bolt (stands in for trained weights)."""

    def __init__(self) -> None:
        self.calls = 0

    def read(self, image, camera) -> ViewReading:
        self.calls += 1
        bolt = PartDetection("bolt_m24x70", "lying", 0.9,
                             (0.62, -0.30, TABLE_Z_M + rest_height("bolt_m24x70", "lying")), 0.5, (300.0, 100.0))
        return ViewReading(FixtureEstimate((0.56, 0.02, TABLE_Z_M), -1.34, 0.95), 8, 0.0005, (bolt,))


def test_looks_then_binds_then_controls(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    """HOME read -> survey move -> second read -> TaskSpec -> the controller's plan, all well-formed and tracked."""
    reader = _StubReader()
    monkeypatch.setattr(policy, "scene_reader", reader)
    step, bound_at = 0, None
    while step < 200 and bound_at is None:
        obs = sample_obs(step, "flow")
        obs["proprio"]["joint_pos"] = [float(v) for v in policy.state.target] if step else list(HOME_Q)
        action = policy.act(obs)
        assert_well_formed(action)
        step += len(action["actions"]) if action["type"] == "action_chunk" else 1
        if policy.episode.spec is not None:
            bound_at = step
    ep = policy.episode
    assert bound_at is not None and reader.calls == 2 and ep.stage == "run"
    assert [p.part_id for p in ep.scene.parts] == ["bolt_m24x70"]            # the two views merged into one part
    assert [(p.part_track_id, p.seat) for p in ep.spec.placements] == [("part0", "tray")]
    assert not is_hold(action) or ep.controller.state.notes == []


def test_relook_only_when_the_same_pick_restarts(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    from policy.controller.state_machine import Phase

    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    step = 0
    while policy.episode is None or policy.episode.episode_id != "relook" or policy.episode.spec is None:
        action = policy.act(sample_obs(step, "relook"))
        step += len(action["actions"]) if action["type"] == "action_chunk" else 1
    ep = policy.episode
    controller = ep.controller
    controller._queue.clear()                                                   # noqa: SLF001
    controller.state.phase = Phase.PREGRASP
    ep.pick_key = policy._pick_key(controller)                                  # noqa: SLF001
    assert not policy._needs_relook(ep)                                         # noqa: SLF001 - nothing changed
    controller.state.retries += 1                                               # a grasp came up empty
    assert policy._needs_relook(ep)                                             # noqa: SLF001
    controller.state.placement_index += 1                                       # next placement: no look
    assert not policy._needs_relook(ep)                                         # noqa: SLF001


def test_laid_bolt_looks_at_set_down_site_before_regrasp(policy: ScenePolicy,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from policy.common.types import Placement, StartState, TaskSpec
    from policy.controller.motion import PlanningError
    from policy.controller.state_machine import Controller, Phase
    from policy.learned.scene_policy import Episode, LAID_BOLT_LOOK
    from policy.learned.scene_reader import scene_estimate

    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    old = PartDetection("bolt_m24x70", "on_head", 0.9, (0.58, -0.25, TABLE_Z_M), 0.0, (300, 100))
    laid = PartDetection("bolt_m24x70", "lying", 0.9, (0.60, 0.26, TABLE_Z_M), 0.5, (300, 100))
    still_upright = PartDetection("bolt_m24x70", "on_head", 0.95, (0.60, 0.25, TABLE_Z_M), 0.0, (300, 100))
    ctrl = Controller(policy.kin)
    ep = Episode("bolt-look", controller=ctrl, scene=scene_estimate(fixture, [old]),
                 spec=TaskSpec((Placement("part0", "bore_m24"),)))
    ctrl.state.pre_move_part = ep.scene.part("part0")
    ctrl.state.bolt_laid_xy = (0.60, 0.25)
    ep.pick_key = policy._pick_key(ctrl)
    def fixture_obstructs(*args):
        raise PlanningError("blocked fixture approach")

    with monkeypatch.context() as blocked:
        blocked.setattr(ctrl, "_check_bolt_path", fixture_obstructs)
        assert not policy._queue_look(ep, policy.state.target, bolt_relook=True)
        assert not ep.look_actions and ep.return_q is None

    monkeypatch.setattr(policy, "_look_joints", lambda xy, *args, **kwargs: xy)
    monkeypatch.setattr(policy, "_queue_look", lambda episode, q, *, bolt_relook: (
        bolt_relook and q == ctrl.state.bolt_laid_xy))
    monkeypatch.setattr(policy, "_camera", lambda obs: object())
    monkeypatch.setattr(policy, "_rgb", lambda *args: object())
    reader = _StubReader()
    monkeypatch.setattr(reader, "read", lambda *args: ViewReading(fixture, 8, 0.001, (old, still_upright, laid)))
    monkeypatch.setattr(policy, "scene_reader", reader)

    ctrl.state.phase = Phase.LAY_RELEASE
    assert not policy._queue_laid_bolt_look(ep)
    ctrl.state.retries += 1
    ctrl.state.phase = Phase.PREGRASP
    assert policy._queue_laid_bolt_look(ep) and ep.look_purpose == LAID_BOLT_LOOK
    assert not policy._after_look(ep, {})
    updated = ep.scene.part("part0")
    assert updated.position[:2] == laid.position[:2] and updated.start_state == StartState.LYING
    assert not policy._queue_laid_bolt_look(ep)
    assert not policy._needs_relook(ep)


def test_refused_laid_bolt_look_falls_back_to_normal_relook(
        policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    from policy.common.types import Placement, TaskSpec
    from policy.controller.state_machine import Controller, Phase
    from policy.learned.scene_policy import Episode, PART_LOOK
    from policy.learned.scene_reader import scene_estimate
    from policy.safety import hold

    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    old = PartDetection("bolt_m24x70", "on_head", 0.9, (0.58, -0.25, TABLE_Z_M), 0.0, (300, 100))
    scene = scene_estimate(fixture, [old])
    ctrl = Controller(policy.kin)
    ep = Episode("refused-bolt-look", controller=ctrl, stage="run", scene=scene,
                 spec=TaskSpec((Placement("part0", "bore_m24"),)))
    ep.pick_key = policy._pick_key(ctrl)
    ctrl.state.bolt_laid_xy = (0.60, 0.25)
    ctrl.state.phase = Phase.PREGRASP
    ctrl.state.retries += 1
    attempts = []
    action = hold(1.0)

    def queue_look(episode, xy, *, bolt_relook=False):
        attempts.append((xy, bolt_relook))
        if xy == ctrl.bolt_regrasp_xy:
            return False
        episode.look_actions.append(action)
        return True

    monkeypatch.setattr(policy, "_look_joints", lambda xy, *args, **kwargs: xy)
    monkeypatch.setattr(policy, "_queue_look", queue_look)
    assert policy._next_actions(ep, {}, 0) == [action]
    assert attempts == [(ctrl.bolt_regrasp_xy, True), (old.position[:2], True)]
    assert ep.look_purpose == PART_LOOK and ep.pick_key == policy._pick_key(ctrl) and ep.return_from_bolt_look

    decoy = PartDetection(old.kit_id, "lying", 0.9, old.position, 0.5, (300, 100))
    monkeypatch.setattr(policy, "_camera", lambda obs: object())
    monkeypatch.setattr(policy, "_rgb", lambda *args: object())
    reader = _StubReader()
    monkeypatch.setattr(reader, "read", lambda *args: ViewReading(fixture, 8, 0.001, (decoy,)))
    monkeypatch.setattr(policy, "scene_reader", reader)
    assert not policy._after_look(ep, {})
    assert ep.scene is scene


def test_same_pose_fallback_respects_laid_bolt_clearance(policy: ScenePolicy,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from policy.common.types import Placement, TaskSpec
    from policy.controller.motion import PlanningError
    from policy.controller.state_machine import Controller, Phase
    from policy.learned.scene_policy import Episode
    from policy.learned.scene_reader import scene_estimate

    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    old = PartDetection("bolt_m24x70", "on_head", 0.9, (0.58, -0.25, TABLE_Z_M), 0.0, (300, 100))
    ctrl = Controller(policy.kin)
    ep = Episode("blocked-bolt-look", controller=ctrl, stage="run", scene=scene_estimate(fixture, [old]),
                 spec=TaskSpec((Placement("part0", "bore_m24"),)), pick_key=policy._pick_key(ctrl))
    ctrl.state.bolt_laid_xy = old.position[:2]
    ctrl.state.phase = Phase.PREGRASP
    ctrl.state.retries += 1
    goal_q = np.asarray(policy.state.target).copy()
    goal_q[-1] += 0.01
    blocked_paths = []

    def fixture_obstructs(scene, path, opening):
        blocked_paths.append(path)
        raise PlanningError("blocked fixture approach")

    monkeypatch.setattr(ctrl, "_check_bolt_path", fixture_obstructs)
    monkeypatch.setattr(policy, "_look_joints", lambda *args, **kwargs: goal_q)
    monkeypatch.setattr(policy.kin, "table_clearance", lambda q: (1.0, None))
    monkeypatch.setattr(policy.kin, "safety_box_margin", lambda q: 1.0)
    monkeypatch.setattr(policy, "_lagging", lambda *args: False)
    monkeypatch.setattr(policy, "_plan", lambda *args: [])

    assert policy._next_actions(ep, {}, 0) == []
    assert len(blocked_paths) == 2
    np.testing.assert_allclose(blocked_paths[0], blocked_paths[1])
    np.testing.assert_allclose(blocked_paths[1][-1], goal_q)
    assert not ep.look_actions and ep.return_q is None


@pytest.mark.parametrize("tracked_id, decoy_id", [
    ("bolt_m24x70", "bolt_m24x70"),
    (None, "bolt_m30x100"),
    ("bolt_m16x50", "bolt_m24x70"),
], ids=["tracked-same-size", "untracked-different-size", "tracked-mislabeled"])
def test_laid_bolt_relook_rejects_decoy(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch,
                                       tracked_id: str | None, decoy_id: str) -> None:
    from policy.learned.scene_policy import Episode
    from policy.learned.scene_reader import scene_estimate

    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    old = PartDetection("bolt_m24x70", "on_head", 0.9, (0.58, -0.25, TABLE_Z_M), 0.0, (300, 100))
    decoy = PartDetection(decoy_id, "lying", 0.9, (0.61, 0.25, TABLE_Z_M), 0.5, (300, 100))
    detections = [old]
    if tracked_id is not None:
        detections.append(PartDetection(tracked_id, "lying", 0.9, (0.615, 0.25, TABLE_Z_M), 0.5, (300, 100)))
    scene = scene_estimate(fixture, detections)
    ep = Episode("decoy", scene=scene)
    reader = _StubReader()
    monkeypatch.setattr(reader, "read", lambda *args: ViewReading(fixture, 8, 0.001, (decoy,)))
    monkeypatch.setattr(policy, "scene_reader", reader)

    assert not policy._refresh_part(ep, "part0", None, None, laid_xy=(0.60, 0.25))
    assert ep.scene is scene


@pytest.mark.parametrize("neighbor_id, neighbor_state, neighbor_x", [
    ("bolt_m16x50", "lying", 0.625),
    ("bolt_m24x70", "lying", 0.625),
    ("washer_m33", "flat", 0.608),
    ("nut_m24", "flat", 0.608),
], ids=["different-size-bolt", "same-size-bolt", "closer-washer", "closer-nut"])
def test_laid_bolt_relook_accepts_target_near_other_track(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch,
                                                        neighbor_id: str, neighbor_state: str,
                                                        neighbor_x: float) -> None:
    from policy.learned.scene_policy import Episode
    from policy.learned.scene_reader import scene_estimate

    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    old = PartDetection("bolt_m24x70", "on_head", 0.9, (0.58, -0.25, TABLE_Z_M), 0.0, (300, 100))
    laid = PartDetection(old.kit_id, "lying", 0.9, (0.605, 0.25, TABLE_Z_M), 0.5, (300, 100))
    neighbor = PartDetection(neighbor_id, neighbor_state, 0.9, (neighbor_x, 0.25, TABLE_Z_M), 0.5, (300, 100))
    scene = scene_estimate(fixture, [old, neighbor])
    ep = Episode("nearby-target", scene=scene)
    reader = _StubReader()
    monkeypatch.setattr(reader, "read", lambda *args: ViewReading(fixture, 8, 0.001, (laid,)))
    monkeypatch.setattr(policy, "scene_reader", reader)

    assert policy._refresh_part(ep, "part0", None, None, laid_xy=(0.60, 0.25))
    assert ep.scene.part("part0").position[:2] == laid.position[:2]
    assert ep.scene.part("part1") is scene.part("part1")


def test_washer_over_bore_gets_a_block_look(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    """After the release over a bore the policy looks at the block once, and what it sees there becomes the
    washer's pose with a newer scene step (the controller's cue to compare it with the bore)."""
    from policy.common.types import Placement, TaskSpec
    from policy.controller.state_machine import Phase
    from policy.learned.scene_policy import VERIFY_LOOK
    from policy.learned.scene_reader import scene_estimate

    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    step = 0
    while policy.episode is None or policy.episode.episode_id != "verify" or policy.episode.spec is None:
        action = policy.act(sample_obs(step, "verify"))
        step += len(action["actions"]) if action["type"] == "action_chunk" else 1
    ep = policy.episode
    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), -1.34, 0.95)
    washer = PartDetection("washer_m33", "flat", 0.9, (0.62, -0.30, TABLE_Z_M + 0.0025), None, (300.0, 100.0))
    ep.scene = scene_estimate(fixture, [washer])
    ep.spec = TaskSpec((Placement("part0", "bore_m30"),))
    controller = ep.controller
    controller._queue.clear()                                                   # noqa: SLF001
    controller.state.placement_index, controller.state.phase = 0, Phase.PREGRASP
    assert not policy._needs_verify(ep)                                         # noqa: SLF001 - not released yet
    controller.state.phase, controller.state.retreat_scene_step = Phase.VERIFY, ep.scene.step
    assert policy._needs_verify(ep) and not policy._needs_verify(ep)            # noqa: SLF001 - once per release
    assert policy._queue_block_look(ep, VERIFY_LOOK) and ep.look_purpose == VERIFY_LOOK    # noqa: SLF001
    assert ep.look_actions and ep.return_q is not None
    monkeypatch.setattr("policy.learned.block_view.washer_on_block", lambda *args: (0.66, 0.05, TABLE_Z_M + 0.1175))
    policy._refresh_on_block(ep, "part0", None, None, verify=True)              # noqa: SLF001
    assert ep.scene.part("part0").position == (0.66, 0.05, TABLE_Z_M + 0.1175)
    assert ep.scene.step > controller.state.retreat_scene_step
    ep.spec = TaskSpec((Placement("part0", "tray"),))                           # a tray placement is never verified
    controller.state.bore_retries += 1
    assert not policy._needs_verify(ep)                                         # noqa: SLF001


def test_ordered_drop_recovery_checks_block_before_abandoning_washer(policy, monkeypatch) -> None:
    from types import SimpleNamespace
    from policy.common.types import PartEstimate, Placement, SceneEstimate, TaskSpec
    from policy.controller.state_machine import Controller, Phase
    from policy.learned.scene_policy import DROP_BLOCK_LOOK, DROP_LOOK, Episode

    controller = Controller(policy.kin, visual_recovery=True)
    controller.state.drop_xy = (0.66, 0.05)
    ep = Episode("drop-block", controller)
    washer = PartEstimate("ring", "washer_m33", (0.62, -0.30, TABLE_Z_M + 0.0025), (1, 0, 0, 0))
    ep.scene = SceneEstimate(FixtureEstimate((0.56, 0.02, TABLE_Z_M), -1.34), (washer,))
    ep.spec = TaskSpec((Placement("ring", "tray"),), ordered=True)
    ep.look_purpose, ep.relook_track = DROP_LOOK, washer.track_id
    monkeypatch.setattr(policy, "_camera", lambda *_: object())
    monkeypatch.setattr(policy, "_rgb", lambda *_: object())
    monkeypatch.setattr(policy, "_refresh_part", lambda *a, **kw: False)
    monkeypatch.setattr(policy, "_look_joints", lambda *a, **kw: HOME_Q)
    monkeypatch.setattr(policy, "_queue_look", lambda *_: True)
    monkeypatch.setattr(policy, "state", SimpleNamespace(target=HOME_Q))
    found = (0.66, 0.05, TABLE_Z_M + 0.1175)
    monkeypatch.setattr("policy.learned.block_view.washer_on_block", lambda *_: found)

    assert policy._after_look(ep, {})
    assert ep.look_purpose == DROP_BLOCK_LOOK and controller.drop_recovery_xy is not None
    assert not policy._after_look(ep, {})
    assert controller.drop_recovery_xy is None and controller.state.phase is Phase.PREGRASP
    assert controller.state.placement_index == 0 and ep.scene.part("ring").position == found


def test_drop_recovery_tries_block_height_when_table_look_cannot_queue(policy, monkeypatch) -> None:
    from types import SimpleNamespace
    from policy.common.types import PartEstimate, Placement, SceneEstimate, TaskSpec
    from policy.controller.state_machine import Controller
    from policy.learned.scene_policy import BLOCK_LOOK_HEIGHT_M, DROP_BLOCK_LOOK, RELOOK_HEIGHT_M, Episode

    controller = Controller(policy.kin, visual_recovery=True)
    controller.state.drop_xy = (0.66, 0.05)
    ep = Episode("drop-no-table-look", controller, stage="run")
    washer = PartEstimate("ring", "washer_m33", (0.62, -0.30, TABLE_Z_M + 0.0025), (1, 0, 0, 0))
    ep.scene = SceneEstimate(FixtureEstimate((0.56, 0.02, TABLE_Z_M), -1.34), (washer,))
    ep.spec = TaskSpec((Placement("ring", "tray"),), ordered=True)
    heights = []
    action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}

    def look_joints(xy, height, **kwargs):
        assert xy == controller.drop_recovery_xy
        heights.append(height)
        return HOME_Q if height == BLOCK_LOOK_HEIGHT_M else None

    def queue_look(episode, goal):
        if goal is None:
            return False
        episode.look_actions.append(action)
        return True

    monkeypatch.setattr(policy, "state", SimpleNamespace(target=HOME_Q))
    monkeypatch.setattr(policy, "_look_joints", look_joints)
    monkeypatch.setattr(policy, "_queue_look", queue_look)
    assert policy._next_actions(ep, {}, 0) == [action]
    assert heights == [RELOOK_HEIGHT_M, BLOCK_LOOK_HEIGHT_M]
    assert ep.look_purpose == DROP_BLOCK_LOOK and ep.relooks == 1
    assert controller.drop_recovery_xy is not None and controller.state.placement_index == 0
