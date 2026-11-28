"""B22 pre-submit gate: verdict and run-reuse rules (tools/eval/gate.py), no Modal."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.eval import gate
from tools.eval import run_eval
from tools.eval.gate import Arm, compare, keyed, matches, wanted
from tools.tasks_extra.skill_matrix import matrix_identity


def _rows(outcomes: list[tuple[bool, float, float | None, int]], task: str = "t") -> list[dict]:
    return [{"task": task, "seed": i, "success": ok, "score": pts, "quality": q, "steps": steps}
            for i, (ok, pts, q, steps) in enumerate(outcomes)]


def test_more_points_pass_and_ties_fall_through_to_completion_q_steps() -> None:
    base = keyed(_rows([(True, 80.0, 0.9, 300), (False, 5.0, None, 1200)]), "public")
    better = keyed(_rows([(True, 80.0, 0.9, 300), (True, 75.0, 0.8, 400)]), "public")
    assert compare(better, base, expected=2)["verdict"] == "PASS"
    assert compare(base, better, expected=2)["verdict"] == "FAIL"
    assert compare(base, base, expected=2)["verdict"] == "FAIL"  # equal is not better
    faster = keyed(_rows([(True, 80.0, 0.9, 250), (False, 5.0, None, 1200)]), "public")
    assert compare(faster, base, expected=2)["verdict"] == "PASS"  # same points/completion/Q, fewer steps


def test_paired_wins_losses_and_missing_episodes() -> None:
    base = keyed(_rows([(True, 80.0, 0.9, 300), (False, 0.0, None, 1200), (True, 70.0, 0.5, 900)]), "public")
    cand = keyed(_rows([(False, 0.0, None, 1200), (True, 85.0, 1.0, 200)]), "public")  # seed 2 lost (infra)
    result = compare(cand, base, expected=3)
    assert (result["wins"], result["losses"], result["episodes"], result["missing"]) == (1, 1, 2, 1)
    assert result["verdict"] == "INCONCLUSIVE"  # 1 of 3 missing > 5%


def test_profiles_are_separate_episodes() -> None:
    rows = _rows([(True, 80.0, 0.9, 300)])
    both = {**keyed(rows, "public"), **keyed(rows, "eval")}
    assert len(both) == 2


def test_reuse_runs_that_cover_the_request(monkeypatch) -> None:
    monkeypatch.delenv("RC_EVAL_IMAGE", raising=False)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True).stdout.strip()
    arm = Arm("baseline", head, "a67a2c5dee192e70")
    episodes = [{"task": t, "seed": s} for t in ("t", "u") for s in range(5)]
    payload = {"config": {"tasks": ["t", "u"], "seeds": [0, 1, 2, 3, 4], "profile": "public", "room": None},
               "meta": {"commit": head[:7], "weights": "JobSeekers/rc-policy-weights@a67a2c5", "pack": "f864e36a"},
               "errors": [], "episodes": episodes}
    assert matches(payload, arm, ["t", "u"], [0, 1, 2, 3, 4], "public", "f864e36a")
    assert matches(payload, arm, ["t"], [0, 1, 2], "public", "f864e36a")  # a 0-4 run serves a 0-2 gate
    assert not matches(payload, arm, ["t"], [0, 5], "public", "f864e36a")  # seed 5 never ran
    assert not matches(payload, arm, ["t", "v"], [0], "public", "f864e36a")
    assert not matches(payload, arm, ["t"], [0, 1], "eval", "f864e36a")
    assert not matches(payload, arm, ["t"], [0, 1], "public", "a4979fcf")
    assert not matches(payload, Arm("baseline", head, "b00000000"), ["t"], [0, 1], "public", "f864e36a")
    dirty = {**payload, "meta": {**payload["meta"], "commit": head[:7] + "+dirty"}}
    assert not matches(dirty, arm, ["t"], [0, 1], "public", "f864e36a")
    lost_two = {**payload, "errors": ["shard failed"], "episodes": episodes[2:]}  # 8 of 10: too many missing
    assert not matches(lost_two, arm, ["t", "u"], [0, 1, 2, 3, 4], "public", "f864e36a")
    big = {**payload, "config": {**payload["config"], "tasks": [f"t{i}" for i in range(40)]},
           "episodes": [{"task": f"t{i}", "seed": s} for i in range(40) for s in range(5)][8:]}  # a lost shard
    assert matches(big, arm, [f"t{i}" for i in range(40)], [0, 1, 2, 3, 4], "public", "f864e36a")
    assert wanted(episodes, ["u"], [1, 2]) == [{"task": "u", "seed": 1}, {"task": "u", "seed": 2}]
    learned_arm = Arm("baseline", head, "a67a2c5dee192e70", "v13-learned")
    learned_payload = {**payload, "meta": {**payload["meta"], "image": "v13-learned"}}
    assert matches(learned_payload, learned_arm, ["t"], [0, 1], "public", "f864e36a")
    assert not matches(payload, learned_arm, ["t"], [0, 1], "public", "f864e36a")
    assert not matches(learned_payload, arm, ["t"], [0, 1], "public", "f864e36a")

    monkeypatch.setenv("RC_EVAL_IMAGE", "v13-learned")
    assert not matches({**learned_payload, "evaluation_mode": "privileged"}, learned_arm, ["t"], [0],
                       "public", "f864e36a")
    assert matches(payload, arm, ["t"], [0], "public", "f864e36a")
    assert matches({**payload, "eval_image": "scripted"}, arm, ["t"], [0], "public", "f864e36a")
    legacy_learned = {**payload, "eval_image": "v13-learned"}
    assert not matches(legacy_learned, arm, ["t"], [0], "public", "f864e36a")
    assert matches(legacy_learned, learned_arm, ["t"], [0], "public", "f864e36a")
    assert matches({**learned_payload, "eval_image": "scripted"}, learned_arm, ["t"], [0], "public", "f864e36a")
    camera = {**learned_payload, "evaluation_mode": "camera"}
    for provenance in ({}, {"scene_trace": True}):
        assert not matches({**camera, **provenance}, learned_arm, ["t"], [0], "public", "f864e36a")
    assert matches({**camera, "scene_trace": False}, learned_arm, ["t"], [0], "public", "f864e36a")


def test_fixed_matrix_column_validates_policy_pin_and_schedule(monkeypatch) -> None:
    manifest = {"pack": "a4979fcf123", "seed": 62001, "tasks": {"t": []}}
    manifest["matrix_identity"] = matrix_identity(manifest)
    monkeypatch.setattr(gate, "FROZEN_IDENTITY", manifest["matrix_identity"])
    monkeypatch.setattr(gate, "_full_sha", lambda sha: sha)
    arm = Arm("candidate", "testcommit", "c5bf13442")
    payload = {"matrix_identity": manifest["matrix_identity"],
               "meta": {"pack": "a4979fcf", "commit": "testcommit", "weights": "Org/model@c5bf134",
                        "image": "v13-learned"},
               "config": {"tasks": ["t"], "seeds": [31001], "profile": "eval", "act_budget_s": 60},
               "episodes": [{"task": "t", "seed": 31001, "success": True, "score": 91.0}]}
    column = gate.matrix_column(manifest, payload, arm, "Org/model")
    assert (column["completed"], column["returned"], column["scheduled"], column["mean_points"]) == (1, 1, 1, 91)
    assert column["image"] == "v13-learned"
    result = {**compare({}, {}, expected=1), "skill_matrix": {"candidate": column}}
    assert "| 1/1; 91.00 |" in gate.report_md(result, {"candidate": arm, "baseline": arm}, {}, "")
    with pytest.raises(ValueError, match="policy pin"):
        gate.matrix_column(manifest, payload, arm, "Org/another")
    with pytest.raises(ValueError, match="camera-only"):
        gate.matrix_column(manifest, {**payload, "evaluation_mode": "privileged"}, arm, "Org/model")
    camera = {**payload, "evaluation_mode": "camera"}
    for provenance in ({}, {"scene_trace": True}):
        with pytest.raises(ValueError, match="tracing disabled"):
            gate.matrix_column(manifest, {**camera, **provenance}, arm, "Org/model")
    assert gate.matrix_column(manifest, {**camera, "scene_trace": False}, arm, "Org/model") == column
    payload["config"]["tasks"] = []
    with pytest.raises(ValueError, match="entire matrix"):
        gate.matrix_column(manifest, payload, arm, "Org/model")


@pytest.mark.parametrize("scene_trace", [False, True])
def test_save_run_records_trace_mode(tmp_path, monkeypatch, scene_trace) -> None:
    monkeypatch.setattr(run_eval, "REPO_ROOT", tmp_path)
    config = run_eval.EvalConfig(["t"], [0], "public")
    meta = {"commit": "candidate", "weights": "Org/model@abcdef0", "pack": "a4979fcf"}
    path = run_eval.save_run([], config, meta, "trace", scene_trace=scene_trace)
    assert json.loads((path / "episodes.json").read_text())["scene_trace"] is scene_trace


def test_cache_rejects_matrix_results_from_another_seed_set(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("RC_EVAL_IMAGE", raising=False)
    monkeypatch.setattr(gate, "_full_sha", lambda sha: sha)
    monkeypatch.setattr(gate, "RUNS", tmp_path)
    arm = Arm("candidate", "testcommit", "c5bf13442")
    frozen, dev = (matrix_identity({"seed_set": mode, "seed": seed}) for mode, seed in
                   (("frozen", 82001), ("dev", 72001)))
    payload = {"matrix_identity": dev,
               "meta": {"pack": "a4979fcf", "commit": arm.commit, "weights": "Org/model@c5bf134"},
               "config": {"tasks": ["mx_001"], "seeds": [31001], "profile": "eval"},
               "episodes": [{"task": "mx_001", "seed": 31001}]}
    run = tmp_path / "run"
    run.mkdir()
    path = run / "episodes.json"
    path.write_text(gate.json.dumps(payload))
    monkeypatch.setattr(gate, "requested_matrix_identity", lambda: frozen)
    assert gate.cached_run(arm, ["mx_001"], [31001], "eval", "a4979fcf") is None
    payload["matrix_identity"] = frozen
    path.write_text(gate.json.dumps(payload))
    assert gate.cached_run(arm, ["mx_001"], [31001], "eval", "a4979fcf") == run
    assert not matches(payload, arm, ["mx_001"], [31001], "eval", "a4979fcf")


@pytest.mark.parametrize(("flags", "image", "pairs"),
                         [([], "v13-learned", "1"), (["--image", "scripted"], "scripted", "4")])
def test_gate_uses_requested_image_for_both_cache_and_launch(tmp_path, monkeypatch, flags, image, pairs) -> None:
    seen_cache, seen_launch = [], []

    def cache_miss(arm, *args):
        seen_cache.append((arm.name, arm.image))
        return None

    def fake_popen(cmd, *, env, stdout, **kwargs):
        seen_launch.append((env["RC_EVAL_COMMIT"], env["RC_EVAL_IMAGE"], cmd[cmd.index("--pairs") + 1]))
        return SimpleNamespace(wait=lambda: 1)

    monkeypatch.setenv("RC_EVAL_IMAGE", "v13-learned")
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(gate, "_full_sha", lambda ref: ref)
    monkeypatch.setattr(gate, "LAUNCH_GAP_S", 0)
    monkeypatch.setattr(gate, "cached_run", cache_miss)
    monkeypatch.setattr(gate.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(run_eval, "_pack_revision", lambda: "a4979fcf")
    assert gate.main(["--candidate-commit", "candidate", "--candidate-revision", "abcdef1",
                      "--baseline-commit", "baseline", "--baseline-revision", "abcdef2",
                      "--tasks", "mx_001", "--seeds", "31001", "--profiles", "eval", *flags]) == 1
    assert sorted(seen_cache) == [("baseline", image), ("candidate", image)]
    assert sorted(seen_launch) == [("baseline", image, pairs), ("candidate", image, pairs)]


def test_gpu_budget_is_split_over_launched_arms_only() -> None:
    from tools.eval.gate import per_arm_gpus

    assert per_arm_gpus(40, 4) == 10  # every arm runs
    assert per_arm_gpus(40, 2) == 20  # last submission cached: only candidate public + eval
    assert per_arm_gpus(40, 0) == 40  # all cached: nothing launches
    assert per_arm_gpus(3, 4) == 1


def test_new_protective_stops_fail_even_with_more_points() -> None:
    base = keyed(_rows([(False, 0.0, None, 1200), (False, 0.0, None, 1200)]), "public")
    cand_rows = _rows([(False, 0.08, None, 251), (False, 0.0, None, 1200)])
    cand_rows[0]["end_reason"] = "protective_stop"
    result = compare(keyed(cand_rows, "public"), base, expected=2)
    assert result["verdict"] == "FAIL" and "safety regression" in result["reason"]
    assert (result["candidate"]["protective_stops"], result["new_stops"]) == (1, 1)
    forceful = _rows([(True, 80.0, 0.9, 300), (False, 0.0, None, 1200)])
    forceful[0]["safety_peaks"] = {"tcp_force_n": 151.0, "momentum_kg_m_s": 1.0, "power_w": 10.0}
    assert compare(keyed(forceful, "public"), base, expected=2)["verdict"] == "FAIL"
    fixed = compare(base, keyed(cand_rows, "public"), expected=2)  # fewer stops than the last submission
    assert fixed["verdict"] == "FAIL" and fixed["reason"].startswith("not better")


def test_act_budget_overrun_fails_and_ci_is_reported() -> None:
    from tools.eval.gate import bootstrap_ci

    base = keyed(_rows([(False, 0.0, None, 1200), (False, 0.0, None, 1200)]), "public")
    slow = _rows([(True, 80.0, 0.9, 300), (False, 5.0, None, 1200)])
    slow[1]["policy_seconds"] = 61.0
    result = compare(keyed(slow, "public"), base, expected=2)
    assert result["verdict"] == "FAIL" and result["reason"].startswith("/act budget")
    fast = _rows([(True, 80.0, 0.9, 300), (False, 5.0, None, 1200)])
    ok = compare(keyed(fast, "public"), base, expected=2)
    assert ok["verdict"] == "PASS" and ok["points_diff"] == 42.5
    lo, hi = ok["points_diff_ci95"]
    assert 5.0 <= lo <= hi <= 80.0
    assert bootstrap_ci([0.0, 0.0, 0.0]) == (0.0, 0.0)


def test_peaks_can_be_a_warning_but_stops_never_are() -> None:
    base = keyed(_rows([(False, 0.0, None, 1200), (False, 0.0, None, 1200)]), "public")
    forceful = _rows([(True, 80.0, 0.9, 300), (False, 0.0, None, 1200)])
    forceful[0]["safety_peaks"] = {"tcp_force_n": 435.0}
    assert compare(keyed(forceful, "public"), base, expected=2)["verdict"] == "FAIL"
    warned = compare(keyed(forceful, "public"), base, expected=2, peaks_as_warning=True)
    assert warned["verdict"] == "PASS" and "WARNING (sim only" in warned["reason"]
    forceful[1]["end_reason"] = "protective_stop"
    assert compare(keyed(forceful, "public"), base, expected=2, peaks_as_warning=True)["verdict"] == "FAIL"
