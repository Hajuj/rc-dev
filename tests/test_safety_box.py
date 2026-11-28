"""Pack a4979fcf safety box: the expert's arm stays inside the box and joint ranges, flange < 0.6 m/s.

Checked on the commanded target and on the engine's actual joint positions at every 50 ms step. The engine
comparison needs a contestant pack in pack/ (skipped without one).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.kinematics import Kinematics, joints_in_safety_ranges  # noqa: E402
from policy.safety import FLANGE_SPEED_LIMIT_MPS  # noqa: E402

PACK = Path(__file__).resolve().parents[1] / "pack"
DT = 0.05


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


@pytest.fixture(scope="module")
def engine_path():
    if not (PACK / "engine" / "rc_engine").is_dir():
        pytest.skip("needs a contestant pack unzipped in pack/")
    pytest.importorskip("PIL")
    sys.path.insert(0, str(PACK / "engine"))
    yield
    sys.path.remove(str(PACK / "engine"))


def test_flange_speed_limit_subdivides_fast_moves(kin: Kinematics) -> None:
    from policy.common.config import HOME_Q
    from policy.controller.motion import joint_move, limit_flange_speed

    start = np.array(HOME_Q)
    path = joint_move(start, start + np.array([0.8, -0.4, 0.3, 0.0, 0.0, 0.0]), 0.045)
    safe = limit_flange_speed(kin, start, path, 0.45)
    flanges = [kin.flange_position(q) for q in [start, *safe]]
    speeds = [np.linalg.norm(b - a) / DT for a, b in zip(flanges, flanges[1:])]
    assert max(speeds) <= 0.45 + 1e-6
    np.testing.assert_allclose(safe[-1], path[-1])


def test_flux_rollout_governs_absolute_targets_on_the_commanded_path(kin: Kinematics) -> None:
    from policy.common.config import HOME_Q
    from policy.episode import TargetTracker
    from policy.safety import FLANGE_SPEED_PLAN_MPS, SAFETY_BOX_MARGIN_M, hold, validate_action
    from tools.train.flux.modal_rollout import governed_chunk

    q = np.array(HOME_Q)
    goal = q + np.array([2., -1., 2., 0., 0., 0.])
    plan = np.tile([*goal, 0.8], (32, 1))
    actions = validate_action(governed_chunk(kin, q, 1., plan))
    assert 1 < len(actions) <= 16
    tracker = TargetTracker(kin, q)
    for values, gripper in actions:
        flange = kin.flange_position(tracker.target)
        assert 0 < np.max(np.abs(values)) <= 0.05
        assert gripper == pytest.approx(0.2)
        tracker.apply(values)
        assert joints_in_safety_ranges(tracker.target)
        assert kin.safety_box_margin(tracker.target) >= SAFETY_BOX_MARGIN_M
        assert np.linalg.norm(kin.flange_position(tracker.target) - flange) / DT <= FLANGE_SPEED_PLAN_MPS
    plan[-1, -1] = np.nan
    assert governed_chunk(kin, q, 0.5, plan) == hold(0.5)


def test_flux_split_plan_reuses_only_the_next_reply_in_the_same_episode(kin: Kinematics) -> None:
    from policy.common.config import HOME_Q
    from policy.episode import TargetTracker
    from tools.train.flux.modal_rollout import SplitPlan

    target = np.array(HOME_Q)
    tracker = TargetTracker(kin, target)
    splitter = SplitPlan()
    calls = []

    def predict():
        calls.append(None)
        plan = np.tile([*target, 0.8], (32, 1))
        plan[16:, 4] += 0.01
        return plan

    def reply(episode, step):
        actions = splitter.actions({"episode_id": episode, "step": step}, kin, tracker.target, 1., predict)
        assert len(actions) == 16
        for values, _ in actions:
            tracker.apply(values)
        return actions

    assert reply("first", 0)[0][0][4] == pytest.approx(0)
    assert reply("first", 16)[0][0][4] == pytest.approx(0.01)
    assert len(calls) == 1
    reply("first", 32)
    reply("second", 16)
    reply("second", 33)
    assert len(calls) == 4


def test_flux_split_plan_stops_before_a_disallowed_step(kin: Kinematics) -> None:
    from policy.common.config import HOME_Q
    from tools.train.flux.modal_rollout import SplitPlan

    splitter = SplitPlan()
    target = np.array(HOME_Q)
    plan = np.tile([*target, 1.], (32, 1))
    plan[:, 4] += np.arange(32) * 0.001
    actions = splitter.actions({"episode_id": "contact", "step": 0}, kin, target, 1., lambda: plan,
                               lambda mid, end: end[4] < target[4] + 0.0035)
    assert len(actions) == 4
    assert all(gripper == 1. for _, gripper in actions)
    assert splitter.pending is None


def test_flux_hybrid_hands_off_after_approach_timeout(monkeypatch):
    from types import SimpleNamespace

    from tools.train.flux.modal_rollout import HANDOFF_TIMEOUT_STEPS, HybridRolloutPolicy, TeamPolicy

    def scripted(self, ep, gripper):
        return ep.episode_id, gripper

    monkeypatch.setattr(TeamPolicy, "_plan", scripted)
    policy = HybridRolloutPolicy(core=None)
    ep = SimpleNamespace(episode_id="first", spec=None)
    policy._live_obs = {"step": HANDOFF_TIMEOUT_STEPS - 1}
    policy._plan(ep, 1.)
    assert not policy.handoffs
    policy._live_obs["step"] = HANDOFF_TIMEOUT_STEPS
    assert policy._plan(ep, 1.) == ("first", 1.)
    assert policy.handoffs == {"first": {"step": HANDOFF_TIMEOUT_STEPS, "reason": "approach_timeout"}}
    policy._live_obs["step"] += 1
    policy._handoff_at = ("first", policy._live_obs["step"])
    policy._plan(ep, 1.)
    assert policy.handoffs["first"]["reason"] == "approach_timeout"


def test_flux_hybrid_truncates_learned_chunk_at_timeout(kin, monkeypatch):
    from types import SimpleNamespace

    from policy.common.config import HOME_Q
    from policy.common.types import FixtureEstimate, SceneEstimate
    from tools.train.flux import modal_rollout as rollout

    target = np.array(HOME_Q)
    part = SimpleNamespace(kit=object())
    grasp = SimpleNamespace(position=kin.tcp(target).position - [0., 0., 0.10])
    plan = np.tile([*target, 0.8], (32, 1))
    monkeypatch.setattr(rollout, "grasp_candidate", lambda *_: grasp)
    monkeypatch.setattr(rollout, "policy_inputs", lambda _: ())
    monkeypatch.setattr(rollout, "decode_jpegs", lambda _: {})
    scripted = object()
    monkeypatch.setattr(rollout.TeamPolicy, "_plan", lambda *_: scripted)
    policy = rollout.HybridRolloutPolicy(core=SimpleNamespace(predict=lambda _: plan))
    policy.kin = kin
    policy.state = SimpleNamespace(target=target, gripper=1.)
    class Scene(SceneEstimate):
        def part(self, track_id):
            return part

    ep = SimpleNamespace(episode_id="episode", scene=Scene(FixtureEstimate((0.9, 0.3, -0.187), 0.)),
                         spec=SimpleNamespace(placements=[SimpleNamespace(part_track_id=1)]))
    policy._live_obs = {"episode_id": ep.episode_id, "step": rollout.HANDOFF_TIMEOUT_STEPS - 2,
                        "proprio": {"joint_pos": target}, "images": {}}
    assert len(policy._plan(ep, 1.)) == 2
    assert policy.split.pending is None
    assert not policy.handoffs
    policy._live_obs["step"] += 2
    assert policy._plan(ep, 1.) is scripted
    assert policy.handoffs[ep.episode_id]["reason"] == "approach_timeout"


def test_waypoint_hybrid_waits_for_clear_pose_and_bounds_learned_window(monkeypatch):
    from types import SimpleNamespace

    from tools.train.flux import modal_rollout as rollout

    class WaypointHybrid(rollout.HybridRolloutPolicy):
        waypoint_trial = True

    policy = WaypointHybrid(None)
    scripted = object()
    monkeypatch.setattr(rollout.TeamPolicy, "_plan", lambda *_: scripted)
    monkeypatch.setattr(rollout, "grasp_candidate", lambda *_: SimpleNamespace(position=np.zeros(3)))
    monkeypatch.setattr(rollout, "approach_clear", lambda tcp, *_: tcp[2] > .1)
    monkeypatch.setattr(policy, "_waypoint_actions", lambda grasp, clear: [rollout.hold(1.)])
    policy.kin = SimpleNamespace(tcp=lambda q: SimpleNamespace(position=q[:3]), table_clearance=lambda _: (.2, ""))
    target = np.zeros(6)
    policy.state = SimpleNamespace(target=target, gripper=1.)
    learned = []

    def actions(*args, chunk_len):
        learned.append(chunk_len)
        return [([0.] * 6, 1.)] * chunk_len

    monkeypatch.setattr(policy.split, "actions", actions)
    part = SimpleNamespace(kit=object())
    ep = SimpleNamespace(episode_id="episode", scene=SimpleNamespace(part=lambda _: part),
                         spec=SimpleNamespace(placements=[SimpleNamespace(part_track_id=1)]))
    obs = {"step": 80, "proprio": {"joint_pos": target.copy()}}
    policy._live_obs = obs
    assert policy._plan(ep, 1.) == [rollout.hold(1.)]
    assert policy.waypoint_steps == {"episode": 1}
    target[2] = .2
    obs["step"] += 1
    assert policy._plan(ep, 1.) == [rollout.hold(1.)]
    assert learned == []
    obs["proprio"]["joint_pos"][2] = .2
    obs["step"] += 1
    for _ in range(2):
        assert len(policy._plan(ep, 1.)) == rollout.CHUNK_SIZE
        obs["step"] += rollout.CHUNK_SIZE
    assert policy._plan(ep, 1.) is scripted
    assert learned == [16, 16]
    assert policy.handoffs["episode"]["reason"] == "learned_window"


def test_flux_hybrid_handoff_envelope_covers_fixture_other_parts_and_table():
    from dataclasses import replace

    from policy.common.config import TABLE_Z_M
    from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate
    from policy.config import ControllerParams
    from tools.train.flux.modal_rollout import approach_clear

    fixture = FixtureEstimate((0.5, 0., TABLE_Z_M), np.pi / 2)
    scene = SceneEstimate(fixture)
    grasp = np.array([0.3, -0.3, -0.07])
    drop = ControllerParams().fingertip_below_tcp_m
    assert approach_clear(np.array([0.5, 0.1, 0.14]), scene, grasp, drop)
    assert not approach_clear(np.array([0.5, 0.1, 0.09]), scene, grasp, drop)
    assert not approach_clear(np.array([0.3, 0.1, 0.06]), scene, grasp, drop)
    other = PartEstimate("other", "", (0.7, -0.3, -0.16), (1., 0., 0., 0.))
    tcp = np.array([0.7, -0.3, 0.12])
    assert approach_clear(tcp, scene, grasp, drop)
    assert not approach_clear(tcp, replace(scene, parts=(other,)), grasp, drop)


def test_flux_rollout_includes_scripted_only_control():
    from tools.train.flux.modal_rollout import HybridRolloutPolicy, TeamPolicy, rollout_candidates

    core = object()
    candidates = dict(rollout_candidates(core))
    assert tuple(candidates) == ("flux", "hybrid", "scripted")
    assert candidates["flux"] is core
    assert isinstance(candidates["hybrid"], HybridRolloutPolicy)
    assert candidates["hybrid"].core is core
    assert type(candidates["scripted"]) is TeamPolicy


def test_flux_probe_counts_engine_force_events_and_pairs_http_timings():
    import io

    from tools.train.flux.rollout_engine import capture_repetitions, install_trajectory_capture

    class Meter:
        def measure(self, force):
            return force, 0, 0

    class Manager:
        def response(self, step):
            return {"episode_id": "probe", "step": step, "simulator_state": {"target": [0.0] * 6},
                    "observation": {"proprio": {"ee_pos": [0.1, 0.2, 0.3]}}}

        def reset(self, body):
            return self.response(0)

        def step(self, body):
            for sample in body["samples"]:
                Meter().measure(sample)
            return {**self.response(body["step"]), "info": {"applied": 1}}

    stream = io.StringIO()
    install_trajectory_capture(Manager, Meter, stream)
    engine = Manager()
    engine.reset({"task_id": "tray", "seed": 1})
    for step, samples in enumerate(([190, 130], [180, 150], [100, 200], [170, 170]), 1):
        engine.step({"step": step, "samples": samples})
    row = {"task": "tray", "seed": 1, "steps": 4, "safety_peaks": {"tcp_force_n": 170.0}}
    artifact, = capture_repetitions([row], stream.getvalue(), {("probe", 0): 10.5},
                                    {("probe", 0): {"policy_ms": 9, "model_ms": 8}})
    assert row["force_events_gt_150_n"] == 2
    assert row["force_steps_gt_150_n"] == 3
    assert row["force_steps_ge_150_n"] == 4
    assert row["stage_p95_ms"]["http_overhead_ms"] == 1.5
    assert [step["tcp_force_n"] for step in artifact["trajectory"]] == [None, 160, 165, 150, 170]
    assert artifact["trajectory"][-1]["tcp_m"] == [0.1, 0.2, 0.3]


@pytest.mark.parametrize("task", ["bolt_to_tray", "ex_nut_m30_to_pocket"])
def test_expert_stays_inside_safety_box(kin: Kinematics, engine_path, task: str) -> None:
    import importlib

    from policy.controller import Controller
    from policy.episode import EpisodeState
    from policy.safety import validate_action
    from tools.expert.expert import make_task_env, scene_from_engine, task_spec_from_engine

    JointDelta = importlib.import_module("rc_engine.schema").JointDelta
    worst_cmd = worst_actual = 0.0
    for seed in range(3):
        env = make_task_env(task)
        obs = env.reset(seed=seed)
        controller = Controller(kin)
        state = EpisodeState(kin)
        spec = task_spec_from_engine(env.task)
        step, prev_cmd, prev_act = 0, kin.flange_position(state.target), kin.flange_position(obs.joint_pos)
        while step < 600 and not controller.done:
            state.begin_step("s", step)
            actions = controller.plan(scene_from_engine(env, step), spec, tuple(state.target), state.gripper,
                                      observed_gripper=float(obs.gripper))
            sent = state.commit("s", step, actions[0] if len(actions) == 1 else
                                {"type": "action_chunk", "actions": actions})
            for values, gripper in validate_action(sent):
                state.tracker.apply(values)  # mirror the target as the runner does
                cmd = state.target
                assert joints_in_safety_ranges(cmd), (task, seed, step, cmd)
                assert kin.safety_box_margin(cmd) > 0.0, (task, seed, step)
                obs = env.step(JointDelta(tuple(values), gripper)).obs
                step += 1
                f_cmd, f_act = kin.flange_position(cmd), kin.flange_position(obs.joint_pos)
                worst_cmd = max(worst_cmd, float(np.linalg.norm(f_cmd - prev_cmd)) / DT)
                worst_actual = max(worst_actual, float(np.linalg.norm(f_act - prev_act)) / DT)
                prev_cmd, prev_act = f_cmd, f_act
            state.tracker.reset(state.target)  # begin_step re-applies from last_step; keep them consistent
            state.last_step, state._pending = step, []  # noqa: SLF001 - test drives the episode directly
    assert worst_cmd < FLANGE_SPEED_LIMIT_MPS, worst_cmd
    assert worst_actual < FLANGE_SPEED_LIMIT_MPS, worst_actual
