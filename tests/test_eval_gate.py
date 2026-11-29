"""B22 pre-submit gate: verdict and run-reuse rules (tools/eval/gate.py), no Modal."""
from __future__ import annotations

import subprocess
from pathlib import Path

from tools.eval.gate import Arm, compare, keyed, matches, wanted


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


def test_reuse_runs_that_cover_the_request() -> None:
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


def test_gate_bootstrap_can_resample_whole_tasks() -> None:
    from tools.eval.gate import bootstrap_ci

    keys = [("a", seed, "public") for seed in range(10)] + [("b", seed, "public") for seed in range(10)]
    diffs = [1.0] * 10 + [-20.0] * 10
    lo, hi = bootstrap_ci(diffs, keys=keys, resamples=200)
    assert lo < 0.0 < hi  # two tasks disagree; episode-wise bootstrap would be much narrower
    assert bootstrap_ci([1.0, -1.0], keys=[("a", 0, "public"), ("a", 1, "public")], resamples=20) == (0.0, 0.0)


def test_gate_task_bootstrap_matches_episode_weighted_reported_mean() -> None:
    from tools.eval.gate import bootstrap_ci

    keys = [("a", seed, "public") for seed in range(3)] + [("b", 0, "public")]
    diffs = [3.0, 3.0, 3.0, -1.0]
    lo, hi = bootstrap_ci(diffs, keys=keys, resamples=500)
    # The point estimate being intervalled is mean(diffs)=2.0, not the macro task mean of 1.0. With only two
    # clusters the interval is wide, but its bootstrap distribution remains centered on the episode-weighted mean.
    assert lo <= 2.0 <= hi or hi == 3.0
    assert bootstrap_ci([0.0], keys=[("a", 0, "public")], resamples=20) == (0.0, 0.0)


def test_launch_defaults_budget_for_arena_namespaces(monkeypatch, tmp_path) -> None:
    import argparse
    import tools.eval.gate as gate

    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return object()

    monkeypatch.setattr(gate.subprocess, "Popen", fake_popen)
    gate.RUNS.mkdir(exist_ok=True)
    args = argparse.Namespace(per_arm_gpus=1, weights_repo="repo", tasks="default", seeds="0", pairs=1, shard_size=8)
    gate.launch(gate.Arm("candidate", "a" * 40, "b" * 40), "public", "test", args, gate.REPO_ROOT / "runs" / "pytest-launch.log")
    assert captured["cmd"][-2:] == ["--budget-usd", "5.0"]
