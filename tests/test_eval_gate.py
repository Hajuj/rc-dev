"""B22 pre-submit gate: verdict and run-reuse rules (tools/eval/gate.py), no Modal."""
from __future__ import annotations

import subprocess
from pathlib import Path

from tools.eval.gate import Arm, compare, keyed, matches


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


def test_reuse_only_complete_runs_with_identical_setup() -> None:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True).stdout.strip()
    arm = Arm("baseline", head, "a67a2c5dee192e70")
    payload = {"config": {"tasks": ["t"], "seeds": [0, 1], "profile": "public", "room": None},
               "meta": {"commit": head[:7], "weights": "JobSeekers/rc-policy-weights@a67a2c5", "pack": "f864e36a"},
               "errors": []}
    assert matches(payload, arm, ["t"], [0, 1], "public", "f864e36a")
    assert not matches(payload, arm, ["t"], [0, 1], "eval", "f864e36a")
    assert not matches(payload, arm, ["t"], [0, 1, 2], "public", "f864e36a")
    assert not matches(payload, arm, ["t"], [0, 1], "public", "a4979fcf")
    assert not matches({**payload, "errors": ["shard failed"]}, arm, ["t"], [0, 1], "public", "f864e36a")
    assert not matches(payload, Arm("baseline", head, "b00000000"), ["t"], [0, 1], "public", "f864e36a")
    dirty = {**payload, "meta": {**payload["meta"], "commit": head[:7] + "+dirty"}}
    assert not matches(dirty, arm, ["t"], [0, 1], "public", "f864e36a")
