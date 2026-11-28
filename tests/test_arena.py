"""Arena helpers (tools/eval/arena.py): candidate files, points, splits, paired bootstrap. No Modal, no engine."""
from __future__ import annotations

import math
import subprocess
import sys

import pytest

from tools.eval import arena


def test_ee_probe_imports_candidate_policy_after_weights_pull(tmp_path):
    common = tmp_path / "policy" / "common"
    common.mkdir(parents=True)
    (common.parent / "__init__.py").touch()
    (common / "__init__.py").touch()
    (common / "config.py").write_text("HOME_Q = [1.0] * 6\n")
    (common.parent / "candidate_only.py").write_text(
        "class Policy:\n"
        "    def load(self): pass\n"
        "    def act(self, obs):\n"
        "        assert obs['proprio']['joint_pos'][0] >= 1.0\n"
        "        return {'values': [0.01] * 6}\n"
    )
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "selftest.py").write_text("def sample_observation(*_): return {'proprio': {}}\n")
    (tmp_path / "manifest.json").write_text('{"entry_point": "policy.candidate_only:Policy"}')

    result = subprocess.run(
        [sys.executable, "-c",
         "from tools import hf_pull; from tools.eval import ee_probe; import sys; "
         "hf_pull.pull = lambda *args, **kwargs: (sys.argv[1], 'rev'); "
         "raise SystemExit(ee_probe.main(['--tree', sys.argv[1], '--weights-repo', 'org/model', '--revision', 'rev']))",
         str(tmp_path)],
        cwd=arena.REPO_ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "EE_PROBE PASS" in result.stdout


def ep(task: str, seed: int, profile: str, points: float, success: bool = False, steps: int = 1200,
       **extra) -> dict:
    return {"task": task, "seed": seed, "profile": profile, "points": points, "success": success, "steps": steps,
            "quality": extra.pop("quality", 1.0 if success else None), "limit": None, "end": extra.pop("end", None),
            "clamps": 0, "act_s": 1.0, "act_p95_ms": 5.0, "peaks": extra.pop("peaks", {}), **extra}


def test_flat_yaml_parses_comments_and_quotes():
    data = arena.parse_flat_yaml("# c\nname: x\nnotes: 'a: b'\n\nsha: abc1234\n")
    assert data == {"name": "x", "notes": "a: b", "sha": "abc1234"}
    with pytest.raises(ValueError):
        arena.parse_flat_yaml("no colon here")


def test_load_candidate_checks_name_and_shas(tmp_path):
    good = tmp_path / "act-v1.yaml"
    good.write_text("name: act-v1\nowner: Mohamad\nbranch: arch/act\nsha: abcdef1\n"
                    "weights_repo: JobSeekers/x\nrevision: 0123456789abcdef\nfoo: bar\n")
    cand = arena.load_candidate(good)
    assert cand.entrypoint == "policy.entry:TeamPolicy" and cand.extra == {"foo": "bar"}
    bad = tmp_path / "other.yaml"
    bad.write_text(good.read_text())
    with pytest.raises(ValueError, match="file name"):
        arena.load_candidate(bad)
    bad_sha = tmp_path / "act-v1.yaml"
    bad_sha.write_text(good.read_text().replace("abcdef1", "main"))
    with pytest.raises(ValueError, match="hex"):
        arena.load_candidate(bad_sha)


def test_estimated_points_matches_the_judged_formula():
    assert arena.estimated_points({"score": 12.5}) == 12.5
    row = {"success": True, "steps": 300, "quality": 0.8}
    assert arena.estimated_points(row) == pytest.approx(70 + 0.8 * (5 + 10 * math.log2(4)))
    assert arena.formula_points({"success": False}) is None


def test_splits_follow_task_and_profile():
    assert arena.split_of("bolt_to_tray", "public") == "public"
    assert arena.split_of("ex_washer_to_tray", "public") == "proxy"
    assert arena.split_of("bolt_to_tray", "eval") == "wider"


def test_summary_ranks_on_proxy_and_wider_only():
    eps = [ep("bolt_to_tray", 0, "public", 90.0, True), ep("ex_washer_to_tray", 0, "public", 0.0),
           ep("ex_washer_to_tray", 0, "eval", 10.0, end="protective_stop", peaks={"tcp_force_n": 200.0})]
    m = arena.summarize(eps)
    assert m["public"]["mean_points"] == 90.0
    assert m["ranked"]["n"] == 2 and m["ranked"]["mean_points"] == 5.0
    assert m["all"]["protective_stops"] == 1 and m["all"]["over_safety_peaks"] == 1


def test_compact_counts_nested_clamps():
    row = {"task": "t", "seed": "1", "success": False, "score": 3.0, "steps": 1200,
           "clamps": {"step": {"J1": 2, "J2": 1}, "speed": 4}, "policy_seconds": 2.5, "act": {"p95_ms": 7.0}}
    out = arena.compact(row, "eval")
    assert out["clamps"] == 7 and out["seed"] == 1 and out["profile"] == "eval" and out["act_s"] == 2.5


def test_paired_bootstrap_detects_a_real_gain_and_not_noise():
    tasks = arena.SUITE["proxy_tasks"][:10]
    base = {(t, s, "public"): ep(t, s, "public", 0.0) for t in tasks for s in range(3)}
    better = {k: ep(*k, 80.0 if i % 2 == 0 else 0.0) for i, k in enumerate(sorted(base))}
    ci = arena.paired_bootstrap(better, base, rounds=500)
    assert ci["lo"] > 0 and ci["delta"] == pytest.approx(40.0, abs=3)
    one_lucky = dict(base)
    one_lucky[(tasks[0], 0, "public")] = ep(tasks[0], 0, "public", 80.0)
    ci = arena.paired_bootstrap(one_lucky, base, rounds=500)
    assert ci["lo"] <= 0  # a single lucky episode is seed noise, not a promotion


def test_paired_bootstrap_ignores_the_public_split():
    base = {("bolt_to_tray", 0, "public"): ep("bolt_to_tray", 0, "public", 0.0)}
    cand = {("bolt_to_tray", 0, "public"): ep("bolt_to_tray", 0, "public", 90.0)}
    assert arena.paired_bootstrap(cand, base)["n"] == 0


def test_policy_failure_check_only_fails_on_a_significant_excess():
    noise = arena.policy_failure_check({"policy_failures": 6, "n": 186}, {"policy_failures": 2, "n": 176})
    assert noise["status"] == "WARN"
    real = arena.policy_failure_check({"policy_failures": 30, "n": 186}, {"policy_failures": 2, "n": 176})
    assert real["status"] == "FAIL"
    assert arena.policy_failure_check({"policy_failures": 1, "n": 186}, {"policy_failures": 2, "n": 176})["status"] == "PASS"
