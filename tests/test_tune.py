import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import policy.controller
from policy.config import DEFAULT_PARAMS, load_params
from tools.expert import expert
from tools.expert.expert import EpisodeResult
from tools.tune import diagnose, rollout
from tools.tune.cem import BOUNDS, CEM, Outcome, Scenario, scenario_split, summarize
from tools.tune.diagnose import jobs_for_diagnosis, supported_tasks, yaw_delta_deg
from tools.tune.rollout import Batch, summarize_protective_stops
from tools.tune.search import SearchSpec, held_out_gate, tune


@pytest.mark.parametrize(("caller", "profile"), [("tune", "eval"), ("diagnose", "eval"), ("diagnose", "public")])
def test_rollout_resets_with_requested_profile_and_stops_on_limit(monkeypatch, caller, profile):
    obs = SimpleNamespace(gripper=0.0)
    stop = {"limit": "speed:tcp", "step": 1, "value": 1.6}
    env = SimpleNamespace(
        render=True, task=None, episode=SimpleNamespace(room="test"),
        reset=Mock(return_value=obs), close=Mock(),
        step=Mock(return_value=SimpleNamespace(obs=obs, done=False, success=True, quality=1.0,
                                             quality_limit=None, limits={"protective_stop": stop})),
    )

    class Controller:
        def __init__(self, kin=None, **kwargs):
            self.kin = kin
            self.state = SimpleNamespace(notes=[])

        def reset(self):
            pass

        def plan(self, *args, **kwargs):
            return [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0}] * 2

    catalog = lambda: SimpleNamespace(make=lambda task: env)
    monkeypatch.setattr(rollout, "_catalog", catalog)
    monkeypatch.setattr(diagnose, "_catalog", catalog)
    monkeypatch.setattr(diagnose, "_kinematics", lambda revision: None)
    monkeypatch.setattr(diagnose.DiagnosticTrace, "unsuccessful_pose", lambda self, stopped: None)
    monkeypatch.setattr(policy.controller, "Controller", Controller)
    monkeypatch.setattr(expert, "scene_from_engine", lambda env, step: None)
    monkeypatch.setattr(expert, "task_spec_from_engine", lambda task: None)
    monkeypatch.setitem(sys.modules, "rc_engine.schema", SimpleNamespace(JointDelta=lambda *args: args))

    if caller == "tune":
        result = rollout.evaluate(rollout.Job(DEFAULT_PARAMS, (Scenario("test", 7),))).rows[0].__dict__
    else:
        result = diagnose.diagnose_batch(diagnose.DiagnosticJob("test", profile, (7,), rollout.VENUE_REVISION))[0]
    env.reset.assert_called_once_with(seed=7, options={"profile": profile})
    env.step.assert_called_once()
    env.close.assert_called_once()
    assert env.render is False
    assert result["steps"] == 1
    assert result["protective_stop"] == stop
    assert result["success"] is False


def test_lexicographic_objective():
    fast = summarize([Outcome(True, 0.4, 80), Outcome(True, 0.4, 100)])
    slow = summarize([Outcome(True, 0.4, 100), Outcome(True, 0.4, 120)])
    precise = summarize([Outcome(True, 0.5, 200), Outcome(True, 0.5, 220)])
    incomplete = summarize([Outcome(True, 1.0, 30), Outcome(False, None, 1200)])
    assert precise.rank > fast.rank > slow.rank > incomplete.rank
    assert fast.median_steps == 90


def test_cem_updates_from_ranked_elites_and_preserves_types():
    search = CEM(seed=2, population=4, elite=2)
    samples = np.array([[0.1], [0.2], [0.4], [0.9]]) * np.ones(len(BOUNDS))
    metrics = [summarize([Outcome(True, q, 100)]) for q in [0.1, 0.3, 0.9, 0.8]]
    search.update(samples, metrics)
    np.testing.assert_allclose(search.mean, 0.65)
    np.testing.assert_allclose(search.sigma, 0.25)
    for row in search.sample():
        assert np.all((0 <= row) & (row <= 1))
        assert isinstance(search.decode(row).grasp_wait_steps, int)


def test_seed_split_pairs_all_tasks_with_disjoint_seeds():
    train, held_out = scenario_split(("a", "b"), range(2), range(100, 103))
    assert len(train) == 4 and len(held_out) == 6
    assert {s.seed for s in train} == {0, 1}
    assert {s.seed for s in held_out} == {100, 101, 102}
    with pytest.raises(ValueError, match="disjoint"):
        scenario_split(("a", "b"), range(2), range(1, 3))


@pytest.mark.parametrize("held_out_win", [False, True])
def test_search_validates_only_training_winner_and_exports_only_on_win(
    monkeypatch, tmp_path, held_out_win
):
    monkeypatch.setattr("tools.tune.search.venue_revision", lambda: "a4979fcf")
    seen = []

    def dispatch(jobs):
        for job in jobs:
            is_held_out = job.scenarios[0].seed >= 10000
            seen.append((job.params, is_held_out))
            q = 0.5 if job.params == DEFAULT_PARAMS else job.params.cart_speed_mps + 0.5
            if is_held_out and not held_out_win and job.params != DEFAULT_PARAMS:
                q = 0.4
            steps = 100 if job.params == DEFAULT_PARAMS else 90
            yield Batch([EpisodeResult(case.seed, True, steps, q, [], 0.01)
                         for case in job.scenarios], 0.01)

    spec = SearchSpec(tasks="ex_bolt_m16_to_tray")
    out = tmp_path / "search"
    report = tune(spec, dispatch, out, backend="test")
    assert not any(is_held_out for _, is_held_out in seen[:-2])
    train_candidates = [params for params, held_out in seen[1:-2] if not held_out]
    winner = max(train_candidates, key=lambda p: p.cart_speed_mps)
    assert seen[-2:] == [(DEFAULT_PARAMS, True), (winner, True)]
    path = out / "config.json"
    assert path.is_file() == report["exported_config"] == held_out_win
    assert report["held_out_paired"] == {"wins": 0, "losses": 0}
    assert report["protective_stops"]["held_out_tuned"]["overall"] == {}
    if held_out_win:
        assert load_params(path) == winner


def test_diagnosis_jobs_pair_tasks_and_seeds_across_packs():
    venue = jobs_for_diagnosis("f864e36a", 512)
    old = jobs_for_diagnosis("d2d6c871", 512)
    assert [j.seeds for j in jobs_for_diagnosis("a4979fcf", 512)] == [j.seeds for j in venue]
    assert [(j.task, j.profile, j.seeds) for j in venue] == [(j.task, j.profile, j.seeds) for j in old]
    assert {j.task for j in venue} == set(supported_tasks())
    assert {j.task for j in venue} >= {"bolt_to_tray", "ex_washer_to_tray", "ex_nut_m24_to_tray"}
    assert not {"ex_bolt_standing_in_tray", "ex_nut_m24_to_pocket"} & {j.task for j in venue}
    assert {s for j in venue if j.profile == "public" for s in j.seeds} == set(range(256))
    assert {s for j in venue if j.profile == "eval" for s in j.seeds} == set(range(256, 512))
    with pytest.raises(ValueError, match="even"):
        jobs_for_diagnosis("f864e36a", 511)


@pytest.mark.parametrize(("cmd", "actual", "delta"), [(179, -179, -2), (-179, 179, 2), (90, 80, 10)])
def test_diagnosis_yaw_error_wraps(cmd, actual, delta):
    assert yaw_delta_deg(cmd, actual) == delta


def test_protective_stop_breakdown_counts_only_terminal_limits():
    rows = [
        {"task": "bolt", "profile": "public", "protective_stop": {"limit": "speed:tcp", "step": 5}},
        {"task": "bolt", "profile": "eval", "protective_stop": {"limit": "speed:tcp", "step": 4}},
        {"task": "washer", "profile": "eval", "protective_stop": {"limit": "joint:J3", "step": 7}},
        {"task": "washer", "profile": "public", "protective_stop": None, "clamps": {"tcp_speed": 1}},
    ]
    assert summarize_protective_stops(iter(rows)) == {
        "overall": {"speed:tcp": 2, "joint:J3": 1},
        "by_task_profile": {
            "bolt": {"public": {"speed:tcp": 1}, "eval": {"speed:tcp": 1}},
            "washer": {"eval": {"joint:J3": 1}, "public": {}},
        },
    }


@pytest.mark.parametrize("has_run_meta", [False, True])
def test_modal_apps_run_with_or_without_run_meta(monkeypatch, tmp_path, has_run_meta):
    class LocalApp:
        app_id = "ap-test"

        def __init__(self, name, *, tags):
            self.tags = tags
            self.initial_tags = tags

        def function(self, **options):
            self.options = options

            def decorate(function):
                function.map = Mock()
                return function

            return decorate

        def local_entrypoint(self):
            return lambda function: function

        def set_tags(self, tags):
            self.tags = tags

    record = Mock()
    helpers = SimpleNamespace(
        app_tags=lambda name: {"run": name, "workspace": "hajuj"},
        max_gpus=lambda default: 40,
        record_run=record,
    )
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(App=LocalApp, Image=Mock()))
    monkeypatch.setitem(sys.modules, "tools.run_meta", helpers if has_run_meta else None)

    tune_app = runpy.run_module("tools.tune.modal_app")
    tune_app["tune"] = Mock()
    monkeypatch.setitem(sys.modules, "tools.tune.modal_app", SimpleNamespace(**tune_app))
    diagnose_app = runpy.run_module("tools.tune.diagnose_app")
    diagnose_app["pack_revision"] = lambda: "a4979fcf"
    diagnose_app["write_diagnosis"] = Mock()

    tune_app["run"](str(tmp_path / "tune"), tasks="ex_bolt_m16_to_tray")
    diagnose_app["diagnose"](str(tmp_path / "diagnose"))
    tune_app["tune"].assert_called_once()
    diagnose_app["write_diagnosis"].assert_called_once()

    for module in (tune_app, diagnose_app):
        app = module["app"]
        tags = helpers.app_tags(module["APP"]) if has_run_meta else {}
        assert app.initial_tags == tags
        assert app.tags == {**tags, "b32_run": app.app_id}
        assert app.options["max_containers"] == (40 if has_run_meta else 64)
        assert "gpu" not in app.options

    if not has_run_meta:
        record.assert_not_called()
        return
    assert len(record.call_args_list) == 2
    for call, app, containers in zip(record.call_args_list, (tune_app, diagnose_app), (4, 40), strict=True):
        assert call.args == (app["APP"], "ap-test")
        assert call.kwargs["gpus"] == containers
        assert call.kwargs["wall_s"] >= 0
        assert call.kwargs["est_usd"] > 0
        assert call.kwargs["extra"]["resource"] == "CPU"


@pytest.mark.parametrize(("wins", "losses", "q", "steps", "allowed"), [
    (3, 1, 0.4, 200, True),  # Exactly +2 percentage points, with exactly 1% paired losses.
    (4, 2, 0.6, 90, False),
    (2, 1, 0.6, 90, False),  # +1 point isn't enough, even with improved quality and speed.
    (1, 1, 0.5, 95, True),
    (1, 1, 0.5, 96, False),
    (1, 1, 0.4, 90, False),
    (0, 1, 0.6, 90, False),
])
def test_held_out_export_thresholds(wins, losses, q, steps, allowed):
    default = [seed < 50 for seed in range(100)]
    tuned = [losses <= seed < 50 + wins for seed in range(100)]

    def metrics(successes, quality, step_count):
        return summarize(Outcome(done, quality if done else None, step_count) for done in successes)

    def rows(successes):
        return [{"task": "a", "seed": seed, "success": done} for seed, done in enumerate(successes)]

    assert held_out_gate(metrics(default, 0.5, 100), metrics(tuned, q, steps), rows(default), rows(tuned)) == (
        allowed, {"wins": wins, "losses": losses},
    )
