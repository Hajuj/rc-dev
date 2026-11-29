"""Feature-evaluation gate helpers: paired comparisons and seed plans, no engine/Modal."""
from __future__ import annotations

import json

import pytest

from tools.eval.feature_gate import clustered_ci, compare_runs, load_run, main, normalize, seed_usage


def ep(task: str, seed: int, points: float, success: bool, steps: int = 500, quality: float | None = 1.0,
       profile: str = "public") -> dict:
    return {"task": task, "seed": seed, "profile": profile, "score": points, "success": success,
            "steps": steps, "quality": quality if success else None}


def write_run(tmp_path, name: str, rows: list[dict], profile: str = "public"):
    run = tmp_path / name
    run.mkdir()
    payload = {"config": {"profile": profile, "seeds": sorted({r["seed"] for r in rows}),
                          "tasks": sorted({r["task"] for r in rows})},
               "meta": {"pack": "a4979fcf", "image": "v13-learned", "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "weights": "JobSeekers/rc-policy-weights@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
               "episodes": rows}
    path = run / "episodes.json"
    path.write_text(json.dumps(payload))
    return path


def test_normalize_raw_runner_and_arena_rows() -> None:
    raw = normalize({"task": "t", "seed": 1, "success": True, "score": 80.0, "quality": 0.5, "steps": 300,
                     "end_reason": None, "policy_seconds": 2.0, "safety_peaks": {"tcp_force_n": 10.0}}, "public")
    arena = normalize({"task": "t", "seed": 2, "success": False, "points": 3.0, "steps": 1200,
                       "end": "step_limit", "act_s": 1.5, "peaks": {"tcp_force_n": 20.0}, "profile": "eval"}, None)
    assert raw.key == ("t", 1, "public") and raw.points == 80.0 and raw.act_s == 2.0
    assert arena.key == ("t", 2, "eval") and arena.points == 3.0 and arena.end == "step_limit"
    assert arena.peaks == {"tcp_force_n": 20.0}


def test_clustered_bootstrap_resamples_tasks_not_episodes() -> None:
    # Task a improves slightly on many correlated seeds; task b loses heavily. Independent-episode bootstrap would
    # overstate confidence in the average, while the task bootstrap spans the sign of the task-level effect.
    values = {("a", seed, "public"): 1.0 for seed in range(10)}
    values.update({("b", seed, "public"): -20.0 for seed in range(10)})
    out = clustered_ci(values, rounds=200)
    assert out.n == 20 and out.tasks == 2 and out.delta == -9.5
    assert out.lo < 0 and out.hi > 0


def test_compare_runs_reports_small_positive_gain_and_completion_loss(tmp_path) -> None:
    base_rows = [ep("a", 0, 80.0, True, 500, 0.8), ep("a", 1, 70.0, True, 600, 0.7),
                 ep("b", 0, 50.0, True, 700, 0.5)]
    cand_rows = [ep("a", 0, 82.0, True, 450, 0.85), ep("a", 1, 72.0, True, 550, 0.75),
                 ep("b", 0, 5.0, False, 1200, None)]
    base_path = write_run(tmp_path, "base", base_rows)
    cand_path = write_run(tmp_path, "cand", cand_rows)
    base = load_run(base_path, "base")
    cand = load_run(cand_path, "cand")
    out = compare_runs(cand, base)
    assert out["shared_episodes"] == 3
    assert out["points"]["delta"] == -21.5
    assert out["lost_completions"] == 1 and out["evidence"] == "mixed_completion_loss"
    by_a = next(row for row in out["per_task"] if row["task"] == "a")
    assert by_a["steps_delta"] == -50.0 and by_a["quality_delta"] == pytest.approx(0.05)


def test_compare_runs_marks_safety_regression(tmp_path) -> None:
    base_rows = [ep("a", 0, 50.0, True)]
    cand_rows = [ep("a", 0, 90.0, True)]
    cand_rows[0]["safety_peaks"] = {"tcp_force_n": 151.0}
    base = load_run(write_run(tmp_path, "base", base_rows), "base")
    cand = load_run(write_run(tmp_path, "cand", cand_rows), "cand")
    out = compare_runs(cand, base)
    assert out["evidence"] == "safety_regression" and out["new_over_safety_peaks"] == 1


def test_compare_command_writes_json_and_markdown(tmp_path) -> None:
    base = write_run(tmp_path, "base", [ep("a", 0, 50.0, True)])
    cand = write_run(tmp_path, "cand", [ep("a", 0, 52.0, True, 450)])
    out = tmp_path / "out"
    assert main(["compare", "--baseline", str(base), "--candidate", f"cand={cand}", "--out", str(out)]) == 0
    payload = json.loads((out / "feature_gate.json").read_text())
    assert payload["comparisons"][0]["candidate"] == "cand"
    assert "positive_unvalidated" in (out / "report.md").read_text()


def test_seed_usage_scans_config_seeds(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("tools.eval.feature_gate.RUNS", tmp_path)
    write_run(tmp_path, "0900-x", [ep("a", 200, 1.0, True)])
    write_run(tmp_path, "0901-y", [ep("a", 300, 1.0, True)])
    usage = seed_usage("200-209")
    assert list(usage) == [200] and usage[200] == ["0900-x"]


def test_exact_seed_plan_preserves_sparse_seeds_and_final_budget(capsys) -> None:
    assert main(["seed-plan", "--screening", "200,205,207-208", "--final", "300-319"]) == 0
    out = capsys.readouterr().out
    assert "--seeds 200,205,207-208" in out
    assert "--seeds 300-319" in out
    assert "--budget-usd 7.5" in out
    assert "200-209 --profiles" not in out


def test_rooms_do_not_pair_as_the_same_episode(tmp_path) -> None:
    default_rows = [ep("a", 0, 50.0, True)]
    real_rows = [ep("a", 0, 90.0, True)]
    base_path = write_run(tmp_path, "base", default_rows)
    real_payload = {"config": {"profile": "public", "room": "real_cell", "seeds": [0], "tasks": ["a"]},
                    "meta": {"pack": "a4979fcf", "image": "v13-learned"}, "episodes": real_rows}
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "episodes.json").write_text(json.dumps(real_payload))
    base = load_run(base_path, "base")
    real = load_run(real_dir / "episodes.json", "real")
    out = compare_runs(real, base)
    assert out["shared_episodes"] == 0 and out["only_candidate"] == 1 and out["only_baseline"] == 1


def _payload_rows(rows, **overrides):
    payload = {"config": {"profile": "public", "seeds": [0], "tasks": ["a"], "act_budget_s": 60.0},
               "meta": {"pack": "a4979fcf", "image": "v13-learned",
                        "commit": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                        "weights": "JobSeekers/rc-policy-weights@bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
               "episodes": rows}
    payload.update(overrides)
    return payload


def _write_payload(tmp_path, name, payload):
    run = tmp_path / name
    run.mkdir()
    path = run / "episodes.json"
    path.write_text(json.dumps(payload))
    return path


def test_compare_refuses_short_or_dirty_identity(tmp_path, capsys) -> None:
    rows = [ep("a", 0, 50.0, True)]
    base = _write_payload(tmp_path, "base", _payload_rows(rows))
    bad = _payload_rows(rows)
    bad["meta"]["commit"] = "abcdef1+dirty"
    cand = _write_payload(tmp_path, "cand", bad)
    with pytest.raises(SystemExit, match="exact clean full commit"):
        main(["compare", "--baseline", str(base), "--candidate", f"cand={cand}", "--out", str(tmp_path / "out")])


def test_compare_refuses_mismatched_run_settings(tmp_path) -> None:
    rows = [ep("a", 0, 50.0, True)]
    base = _write_payload(tmp_path, "base", _payload_rows(rows))
    changed = _payload_rows(rows)
    changed["config"]["act_budget_s"] = 30.0
    cand = _write_payload(tmp_path, "cand", changed)
    with pytest.raises(SystemExit, match="act_budget_s differs"):
        main(["compare", "--baseline", str(base), "--candidate", f"cand={cand}", "--out", str(tmp_path / "out")])


def test_incomplete_or_failed_blocks_positive_label_and_report_marks_contact(tmp_path) -> None:
    base_rows = [ep("a", 0, 50.0, True), ep("a", 1, 50.0, True)]
    cand_rows = [ep("a", 0, 90.0, True)]
    base = write_run(tmp_path, "base", base_rows)
    cand = write_run(tmp_path, "cand", cand_rows)
    out_dir = tmp_path / "out"
    assert main(["compare", "--baseline", str(base), "--candidate", f"cand={cand}", "--out", str(out_dir)]) == 0
    payload = json.loads((out_dir / "feature_gate.json").read_text())
    assert payload["comparisons"][0]["evidence"] == "incomplete_or_failed"
    report = (out_dir / "report.md").read_text()
    assert "contact not tested" in report and "macro task means" in report and "episode-weighted" in report
