"""ScenePolicy contract (policy/learned/scene_policy.py): never raises, well-formed actions under garbage
observations and missing weights, per-episode caching/reset, and the look -> bind -> control flow."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "rc_sdk") not in sys.path:  # the starter SDK package lives in rc_sdk/rc_sdk
    sys.path.insert(0, str(ROOT / "rc_sdk"))

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate  # noqa: E402
from policy.learned.scene_geometry import rest_height  # noqa: E402
from policy.learned.scene_policy import Episode, LOOK_SETTLE_STEPS, LOOK_TIMEOUT_STEPS, ScenePolicy  # noqa: E402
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


def _steps_until_bound(policy: ScenePolicy, episode: str) -> int:
    """The step at which the TaskSpec is bound, with an arm that is always exactly on its commanded target."""
    step = 0
    while step < 200:
        obs = sample_obs(step, episode)
        obs["proprio"]["joint_pos"] = [float(v) for v in policy.state.target] if step else list(HOME_Q)
        action = policy.act(obs)
        assert_well_formed(action)
        if policy.episode.spec is not None:
            return step
        step += len(action["actions"]) if action["type"] == "action_chunk" else 1
    raise AssertionError("never bound")


def test_only_the_way_back_from_a_look_skips_the_settle(policy: ScenePolicy,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """A look settles before its frame is read; the move back reads none and does not wait."""
    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    old = replace(policy.controller_params, settle_after_look_return=1)
    new = replace(policy.controller_params, settle_after_look_return=0)
    monkeypatch.setattr(policy, "controller_params", new)
    policy.act(sample_obs(0, "settle-look"))
    ep = policy.episode
    for params, returning, settles in ((new, False, True), (new, True, False), (old, True, True)):
        monkeypatch.setattr(policy, "controller_params", params)
        ep.look_actions.clear()
        ep.look_actions.extend([{"values": [0.0] * 6, "gripper": 1.0}] * 5)
        ep.returning = returning
        policy._pop_look(ep, 100)
        assert ep.look_ready_step == 105 + (LOOK_SETTLE_STEPS if settles else 0)
        assert ep.look_deadline_step == (ep.look_ready_step + LOOK_TIMEOUT_STEPS if settles else 0)
        assert not ep.returning


def test_the_first_pick_is_planned_from_the_survey_pose(policy: ScenePolicy,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """Binding at the survey pose saves the way back to HOME (and its settle); the frames read are the same."""
    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    bound = {}
    for back, settle in ((1, 1), (1, 0), (0, 0)):
        reader = _StubReader()
        monkeypatch.setattr(policy, "scene_reader", reader)
        monkeypatch.setattr(policy, "controller_params", replace(
            policy.controller_params, return_after_survey=back, settle_after_look_return=settle))
        bound[back, settle] = _steps_until_bound(policy, f"survey-{back}-{settle}")
        assert reader.calls == 2 and policy.episode.stage == "run" and policy.episode.return_path is None
    assert bound == {(1, 1): 38, (1, 0): 32, (0, 0): 19}


def test_the_survey_goes_back_when_it_is_on_another_wrist_branch(policy: ScenePolicy,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    monkeypatch.setattr(policy, "controller_params", replace(policy.controller_params, return_after_survey=0))
    monkeypatch.setattr(policy, "_on_home_branch", lambda: False)
    assert _steps_until_bound(policy, "other-branch") == 32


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


@pytest.fixture
def toppled_episode(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch) -> Episode:
    from policy.common.types import SceneEstimate, TaskSpec
    from policy.controller import Controller

    policy.state.begin_step("toppled", 0)
    ep = Episode("toppled", Controller(policy.kin), stage="run", spec=TaskSpec(()),
                 scene=SceneEstimate(FixtureEstimate((0.6, 0.0, TABLE_Z_M), 0.0), ()))
    ep.controller.state.nut_toppled_xy = (0.6, 0.1)
    monkeypatch.setattr(policy, "episode", ep)
    return ep


def test_topple_relook_waits_for_actual_opening_and_joint_arrival(
        policy: ScenePolicy, toppled_episode: Episode, monkeypatch: pytest.MonkeyPatch) -> None:
    from policy.common.types import Placement, TaskSpec

    ep = toppled_episode
    ep.spec = TaskSpec((Placement("nut", "tray"),))
    openings = []

    def queue(ep, *, wide, opening_from):
        openings.append(opening_from)
        ep.look_actions.append({"type": "joint_delta", "values": [0.01] * 6, "gripper": 1.0})
        return True

    monkeypatch.setattr(policy, "_queue_relook", queue)
    obs = sample_obs()
    obs["proprio"].update(gripper=0.5, joint_pos=list(HOME_Q))
    assert is_hold(policy._next_actions(ep, obs, 1)[0])
    assert not openings and not ep.hint_tries
    obs["proprio"].update(gripper=0.99, joint_pos=[q + 0.1 for q in HOME_Q])
    assert is_hold(policy._next_actions(ep, obs, 2)[0])
    assert not openings and not ep.hint_tries
    obs["proprio"]["joint_pos"] = list(HOME_Q)
    assert not is_hold(policy._next_actions(ep, obs, 3)[0])
    assert openings == [0.99]


@pytest.mark.parametrize("ordered", [False, True])
def test_unreachable_topple_relook_never_replans_from_the_stale_pose(
        policy: ScenePolicy, toppled_episode: Episode, monkeypatch: pytest.MonkeyPatch, ordered: bool) -> None:
    from policy.common.types import Placement, TaskSpec
    from policy.controller.state_machine import Phase

    ep = toppled_episode
    ep.spec = TaskSpec((Placement("nut", "tray"), Placement("next", "tray")), ordered=ordered)
    monkeypatch.setattr(policy, "_queue_relook", lambda *args, **kwargs: False)
    obs = sample_obs()
    obs["proprio"].update(gripper=1.0, joint_pos=list(HOME_Q))
    assert is_hold(policy._next_actions(ep, obs, 1)[0])
    assert ep.controller.state.placement_index == 1
    assert ep.controller.nut_refresh_xy is None
    assert ep.controller.state.phase == (Phase.DONE if ordered else Phase.PREGRASP)


def test_topple_relook_checks_measured_and_intermediate_opening(
        policy: ScenePolicy, toppled_episode: Episode, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    checks = []

    def clear(path, fixture, opening, finger_clearance):
        checks.append((opening, finger_clearance))
        return opening != 0.995

    monkeypatch.setattr(policy, "clearance", SimpleNamespace(clear=clear))
    assert not policy._clear_of_arm_and_fixture([HOME_Q], opening_from=0.99)
    margin = policy.controller_params.topple_transit_finger_clearance_m
    assert checks == [(0.99, margin), (0.995, margin)]


@pytest.mark.parametrize("enabled, arrived, safe_look", [(False, True, True), (True, False, True),
                                                        (True, True, False), (True, True, True)])
def test_post_lay_overlap_preserves_frame_settle_and_return(policy, monkeypatch, enabled, arrived, safe_look):
    from policy.controller.state_machine import Phase
    from policy.learned.scene_policy import PART_LOOK
    from policy.safety import joint_delta

    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    params = replace(policy.controller_params, bolt_overlap_lay_relook_settle=int(enabled))
    monkeypatch.setattr(policy, "controller_params", params)
    episode_id = f"lay-overlap-{enabled}-{arrived}-{safe_look}"
    _steps_until_bound(policy, episode_id)
    ep = policy.episode
    ep.look_actions.clear()
    ep.look_ready_step = ep.look_deadline_step = 0
    ep.look_purpose = ""
    controller = ep.controller
    controller._queue.clear()
    q = np.asarray(policy.state.target)
    controller.state.phase = Phase.PREGRASP
    controller.state.lay_exit = (q,)
    controller.state.bolt_laid_xy = xy = (0.62, -0.30)
    remaining = params.bolt_settle_laid_steps
    controller._queue.extend((q.copy(), 1.0) for _ in range(remaining))
    obs = sample_obs(100, episode_id)
    obs["proprio"]["joint_pos"] = q.tolist() if arrived else (q + 0.1).tolist()
    step = 100
    outgoing = [joint_delta([0.01, 0, 0, 0, 0, 0], 1.0)]
    incoming = [joint_delta([-0.01, 0, 0, 0, 0, 0], 1.0)]
    calls = []
    monkeypatch.setattr(policy, "_look_joints", lambda *a, **kw: q)
    monkeypatch.setattr(policy, "_plan_look", lambda *a: calls.append("plan") or ((outgoing, [q]) if safe_look else None))
    monkeypatch.setattr(policy, "_path_actions", lambda path: incoming if np.array_equal(path, [q]) else None)

    def read_frame(episode, _obs):
        calls.append("frame")
        assert episode.look_purpose == PART_LOOK
        assert controller.bolt_regrasp_xy == xy
        controller.confirm_bolt_regrasp()
        episode.look_purpose = ""
        return False

    monkeypatch.setattr(policy, "_after_look", read_frame)
    actions = policy._next_actions(ep, obs, step)
    if not (enabled and arrived and safe_look):
        assert all(is_hold(a) for a in actions)
        assert controller.state.bolt_laid_xy == xy
        assert len(controller._queue) == remaining - len(actions)
        assert calls == (["plan", "plan"] if enabled and arrived else [])
        return

    assert actions == outgoing and not controller._queue
    assert calls == ["plan"]
    assert ep.look_ready_step == step + remaining
    assert all(is_hold(a) for a in policy._next_actions(ep, obs, step + LOOK_SETTLE_STEPS + 1))
    assert calls == ["plan"]
    assert policy._next_actions(ep, obs, step + remaining) == incoming
    assert calls == ["plan", "frame"]
    assert controller.bolt_regrasp_xy is None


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
    assert ep.look_actions and ep.return_path
    monkeypatch.setattr("policy.learned.block_view.washer_on_block", lambda *args: (0.66, 0.05, TABLE_Z_M + 0.1175))
    policy._refresh_on_block(ep, "part0", None, None, verify=True)              # noqa: SLF001
    assert ep.scene.part("part0").position == (0.66, 0.05, TABLE_Z_M + 0.1175)
    assert ep.scene.step > controller.state.retreat_scene_step
    ep.spec = TaskSpec((Placement("part0", "tray"),))                           # a tray placement is never verified
    controller.state.bore_retries += 1
    assert not policy._needs_verify(ep)                                         # noqa: SLF001


def test_no_relook_after_a_planning_failure(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    """A retry that the controller noted (no reachable grasp) leaves the part where it was: no look."""
    from policy.controller.state_machine import Phase

    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    step = 0
    while policy.episode is None or policy.episode.episode_id != "noted" or policy.episode.spec is None:
        action = policy.act(sample_obs(step, "noted"))
        step += len(action["actions"]) if action["type"] == "action_chunk" else 1
    ep = policy.episode
    controller = ep.controller
    assert controller.visual_recovery
    controller._queue.clear()                                                   # noqa: SLF001
    controller.state.phase = Phase.PREGRASP
    assert not policy._needs_relook(ep)                                         # noqa: SLF001 - settles the keys
    controller.state.retries += 1
    controller.state.notes.append("pregrasp: no reachable grasp for part0")
    assert not policy._needs_relook(ep)                                         # noqa: SLF001
    controller.state.retries += 1                                               # an empty closure: no note
    assert policy._needs_relook(ep)                                             # noqa: SLF001


def test_controller_notes_are_logged_once_and_restart_with_a_new_list(capsys: pytest.CaptureFixture[str]) -> None:
    from types import SimpleNamespace

    from policy.learned.scene_policy import Episode, log_new_notes

    controller = SimpleNamespace(state=SimpleNamespace(notes=["pregrasp: no safe path"]))
    ep = Episode("ep-notes", controller)
    log_new_notes(ep)
    log_new_notes(ep)  # nothing new: no second line
    controller.state.notes.append("skipping failed bolt")
    log_new_notes(ep)
    controller.state = SimpleNamespace(notes=[])  # a reset controller state starts a fresh list
    log_new_notes(ep)
    controller.state.notes.append("verify: nut not seated")
    log_new_notes(ep)
    lines = [line for line in capsys.readouterr().out.splitlines() if "controller:" in line]
    assert lines == ["[scene_policy] ep-notes: controller: pregrasp: no safe path",
                     "[scene_policy] ep-notes: controller: skipping failed bolt",
                     "[scene_policy] ep-notes: controller: verify: nut not seated"]
    log_new_notes(Episode("no-controller"))  # never raises without a controller


def test_drop_recovery_look_and_resolution(policy: ScenePolicy, monkeypatch: pytest.MonkeyPatch) -> None:
    """A part lost mid-carry: the policy looks where it fell, tells the controller, and does not look twice."""
    from policy.learned.scene_policy import DROP_LOOK

    monkeypatch.setattr(policy, "scene_reader", _StubReader())
    step = 0
    while policy.episode is None or policy.episode.episode_id != "drop" or policy.episode.spec is None:
        action = policy.act(sample_obs(step, "drop"))
        step += len(action["actions"]) if action["type"] == "action_chunk" else 1
    ep = policy.episode
    controller = ep.controller
    controller._queue.clear()                                                   # noqa: SLF001
    controller.state.drop_xy = (0.62, -0.30)
    controller.state.retries = 1
    controller.state.notes.append("grip lost during carry; reacquiring")
    assert policy._queue_drop_look(ep) and ep.look_purpose == DROP_LOOK and ep.look_actions    # noqa: SLF001
    ep.look_actions.clear()
    obs = sample_obs(step, "drop")
    obs["proprio"]["joint_pos"] = [float(v) for v in policy.state.target]
    assert policy._after_look(ep, obs) is False                                 # noqa: SLF001 - found by the stub
    assert controller.drop_recovery_xy is None and controller.state.placement_index == 0
    assert not policy._needs_relook(ep)                                         # noqa: SLF001 - no second look
    controller.state.drop_xy = (0.62, -0.30)
    policy._resolve_drop(ep, found=False)                                       # noqa: SLF001
    assert controller.state.placement_index == 1 and controller.state.notes[-1] == "could not reacquire dropped part"
