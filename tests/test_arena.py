"""Arena helpers (tools/eval/arena.py): candidate files, points, splits, paired bootstrap. No Modal, no engine."""
from __future__ import annotations

import json
import math

import pytest

from tools.eval import arena
from tools.eval.arm_sweep import CAMERA_CONDITIONS, ENVIRONMENT_CONDITIONS, STRESSES, TABLE_CONDITIONS
from tools.eval.shards import PUBLIC_TASKS


def passed_safety_checks():
    return {name: {"status": "PASS"} for name in arena.REQUIRED_SAFETY_CHECKS}


def ep(task: str, seed: int, profile: str, points: float, success: bool = False, steps: int = 1200,
       **extra) -> dict:
    return {"task": task, "seed": seed, "profile": profile, "points": points, "success": success, "steps": steps,
            "quality": extra.pop("quality", 1.0 if success else None), "limit": None, "end": extra.pop("end", None),
            "clamps": 0, "act_s": 1.0, "act_p95_ms": 5.0, "peaks": extra.pop("peaks", {}), **extra}


@pytest.mark.parametrize(("flags", "image"), [([], "scripted"), (["--image", "v13-learned"], "v13-learned")])
def test_eval_image_is_opt_in(monkeypatch, flags, image):
    seen = []
    monkeypatch.setattr(arena, "by_name", lambda name: name)
    monkeypatch.setattr(arena, "evaluate", lambda name, gpus, **kw: seen.append((name, gpus, kw["image"])))
    monkeypatch.setattr(arena, "board", lambda: None)
    assert arena.main(["eval", "candidate", "--gpus", "4", *flags]) == 0
    assert seen == [("candidate", 4, image)]


@pytest.mark.parametrize(("flags", "image", "other_image"),
                         [([], "scripted", "v13-learned"), (["--image", "v13-learned"], "v13-learned", "scripted")])
def test_eval_without_names_discovers_candidates_missing_requested_image(tmp_path, monkeypatch, flags, image,
                                                                       other_image):
    monkeypatch.setattr(arena, "RESULTS", tmp_path)
    other = arena.Candidate("other", "Devin", "branch", "abcdef1", "JobSeekers/model", "abcdef2")
    done = arena.Candidate("done", "Devin", "branch", "abcdef1", "JobSeekers/model", "abcdef2")
    base = {"sha": done.sha, "revision": done.revision, "suite_version": arena.SUITE["version"]}
    arena.save_result(other, {**base, "image": other_image})
    arena.save_result(done, {**base, "image": image})
    seen = []
    monkeypatch.setattr(arena, "candidates", lambda: [other, done])
    monkeypatch.setattr(arena, "evaluate", lambda cand, gpus, **kw: seen.append((cand.name, kw["image"])))
    monkeypatch.setattr(arena, "board", lambda: None)

    assert arena.main(["eval", *flags]) == 0
    assert seen == [("other", image)]


def test_learned_result_is_not_a_scripted_result(tmp_path, monkeypatch):
    monkeypatch.setattr(arena, "RESULTS", tmp_path)
    cand = arena.Candidate("candidate", "Devin", "branch", "abcdef1", "JobSeekers/model", "abcdef2")
    result = {"sha": cand.sha, "revision": cand.revision, "suite_version": arena.SUITE["version"],
              "image": "v13-learned"}
    arena.save_result(cand, result)
    assert arena.load_result(cand, "v13-learned") == result
    assert arena.load_result(cand, "scripted") is None


def test_result_modes_preserve_independent_gate_and_official_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(arena, "RESULTS", tmp_path)
    cand = arena.Candidate("candidate", "Devin", "branch", "abcdef1", "JobSeekers/model", "abcdef2")
    base = {"sha": cand.sha, "revision": cand.revision, "suite_version": arena.SUITE["version"]}
    official = {"official": 42.5, "official_id": "111", "official_public": 33.0}
    scripted = {**base, **official, "gate": {"verdict": "PASS"}}
    learned = {**base, "image": "v13-learned", "gate": {"verdict": "FAIL"}}
    arena.save_result(cand, scripted)
    arena.save_result(cand, learned)
    assert (tmp_path / "candidate.json").is_file()
    assert (tmp_path / "v13-learned" / "candidate.json").is_file()
    assert arena.load_result(cand) == scripted
    assert arena.load_result(cand, "v13-learned") == learned

    refresh = {**base, "image": "scripted", "gate": scripted["gate"], "evaluated": "Sun 11:00"}
    arena.save_result(cand, refresh)
    assert arena.load_result(cand, "scripted") == {**refresh, **official}
    assert arena.load_result(cand, "v13-learned") == learned


@pytest.mark.parametrize(("flags", "image", "other_image"),
                         [([], "scripted", "v13-learned"), (["--image", "v13-learned"], "v13-learned", "scripted")])
def test_gate_and_select_use_requested_result(tmp_path, monkeypatch, flags, image, other_image):
    monkeypatch.setattr(arena, "RESULTS", tmp_path)
    next_submission = tmp_path / "next.json"
    monkeypatch.setattr(arena, "NEXT", next_submission)
    cand = arena.Candidate("candidate", "Devin", "branch", "abcdef1", "JobSeekers/model", "abcdef2")
    base = {"sha": cand.sha, "revision": cand.revision, "suite_version": arena.SUITE["version"], "complete": True}
    for mode, score in [(image, 5.0), (other_image, 10.0)]:
        arena.save_result(cand, {**base, "image": mode, "metrics": {"ranked": {"mean_points": score}}})
    monkeypatch.setattr(arena, "by_name", lambda name: cand)
    monkeypatch.setattr(arena, "candidates", lambda: [cand])
    monkeypatch.setattr(arena, "board", lambda: None)
    monkeypatch.setattr(arena, "load_banked", lambda: None)
    monkeypatch.setattr(arena, "full_sha", lambda candidate: candidate.sha)
    monkeypatch.setattr(arena, "worktree", lambda sha: tmp_path)
    monkeypatch.setattr(arena, "on_origin", lambda sha: ["origin/main"])
    for check in ("run_prepare", "run_ee_probe", "judged_image_check"):
        monkeypatch.setattr(arena, check, lambda *args: {"status": "PASS"})
    checked = []
    monkeypatch.setattr(arena, "safety_checks", lambda result: checked.append(result["image"]) or passed_safety_checks())
    monkeypatch.setattr(arena, "arm_sweep_checks", lambda *args: {})

    assert arena.main(["gate", cand.name, "--skip-tests", *flags]) == 0
    assert checked == [image]
    assert arena.load_result(cand, image)["gate"]["verdict"] == "PASS"
    assert "gate" not in arena.load_result(cand, other_image)
    assert json.loads(next_submission.read_text())["ranked_points"] == 5.0

    other = arena.load_result(cand, other_image)
    arena.save_result(cand, {**other, "gate": {"verdict": "PASS"}})
    assert arena.main(["select", "--image", image]) == 0
    assert json.loads(next_submission.read_text())["ranked_points"] == 5.0


@pytest.mark.parametrize("has_scripted", [False, True])
def test_unrestricted_select_and_official_use_learned_winner(tmp_path, monkeypatch, has_scripted):
    monkeypatch.setattr(arena, "RESULTS", tmp_path)
    monkeypatch.setattr(arena, "NEXT", tmp_path / "next.json")
    monkeypatch.setattr(arena, "BANKED", tmp_path / "banked.json")
    cand = arena.Candidate("candidate", "Devin", "branch", "abcdef1", "JobSeekers/model", "abcdef2")
    base = {"name": cand.name, "sha": cand.sha, "weights_repo": cand.weights_repo, "revision": cand.revision,
            "suite_version": arena.SUITE["version"], "complete": True, "gate": {"verdict": "PASS"}, "episodes": []}
    base["gate"]["checks"] = passed_safety_checks()
    scripted = {**base, "metrics": {"ranked": {"mean_points": 5.0}}}
    if has_scripted:
        arena.save_result(cand, scripted)
    metrics = {"ranked": {"mean_points": 10.0}, "public": {"mean_points": 10.0}}
    arena.save_result(cand, {**base, "image": "v13-learned", "metrics": metrics})
    monkeypatch.setattr(arena, "candidates", lambda: [cand])
    monkeypatch.setattr(arena, "by_name", lambda name: cand)
    monkeypatch.setattr(arena, "on_origin", lambda sha: ["origin/main"])
    monkeypatch.setattr(arena, "board", lambda: None)

    assert arena.main(["select"]) == 0
    handoff = json.loads(arena.NEXT.read_text())
    assert (handoff["action"], handoff["image"], handoff["ranked_points"]) == ("submit", "v13-learned", 10.0)
    assert arena.main(["official", cand.name, "--score", "42.5", "--id", "111", "--public", "33"]) == 0

    learned = arena.load_result(cand, "v13-learned")
    assert (learned["official"], learned["official_id"], learned["official_public"]) == (42.5, "111", 33.0)
    assert arena.load_result(cand, "scripted") == (scripted if has_scripted else None)
    assert arena.load_banked()["image"] == "v13-learned"
    assert "| candidate (v13-learned) | 10.00 | 10.00 | 10.00 | 42.5 | 33.0 | +32.50 | 111 |" in arena.proxy_gap_lines()


def test_official_requires_image_if_handoff_was_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(arena, "RESULTS", tmp_path)
    monkeypatch.setattr(arena, "NEXT", tmp_path / "next.json")
    monkeypatch.setattr(arena, "BANKED", tmp_path / "banked.json")
    cand = arena.Candidate("candidate", "Devin", "branch", "abcdef1", "JobSeekers/model", "abcdef2")
    base = {"name": cand.name, "sha": cand.sha, "weights_repo": cand.weights_repo, "revision": cand.revision,
            "suite_version": arena.SUITE["version"], "metrics": {}, "episodes": []}
    arena.save_result(cand, base)
    arena.save_result(cand, {**base, "image": "v13-learned"})
    arena.NEXT.write_text(json.dumps({"action": "submit", "candidate": "another", "image": "scripted"}))
    monkeypatch.setattr(arena, "by_name", lambda name: cand)
    monkeypatch.setattr(arena, "board", lambda: None)
    args = ["official", cand.name, "--score", "42.5", "--id", "111"]

    with pytest.raises(SystemExit, match="no matching submission handoff; specify --image"):
        arena.main(args)
    for image in arena.IMAGES:
        assert "official" not in arena.load_result(cand, image)
    assert not arena.BANKED.exists()

    assert arena.main([*args, "--image", "v13-learned"]) == 0
    assert arena.load_result(cand, "v13-learned")["official"] == 42.5
    assert arena.load_result(cand, "scripted") == base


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


def test_fresh_enough_cutoff_is_scripted_only(tmp_path):
    import os

    run = tmp_path / "old"
    run.mkdir()
    (run / "episodes.json").write_text("{}")
    os.utime(run / "episodes.json", (0, 0))  # 1970: before the eval-image fix
    assert not arena.fresh_enough(run, "scripted")
    assert arena.fresh_enough(run, "v13-learned")


def _arena_tmp(tmp_path, monkeypatch):
    for name, sub in (("CANDIDATES", "candidates"), ("RESULTS", "results")):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(arena, name, tmp_path / sub)
    monkeypatch.setattr(arena, "BANKED", tmp_path / "banked.json")
    monkeypatch.setattr(arena, "NEXT", tmp_path / "NEXT_SUBMISSION.json")
    monkeypatch.setattr(arena, "on_origin", lambda sha: ["origin/main"])


def _register(tmp_path, name, sha="abcdef1234", rev="0123456789abcdef"):
    (tmp_path / "candidates" / f"{name}.yaml").write_text(
        f"name: {name}\nowner: T\nbranch: main\nsha: {sha}\nweights_repo: O/w\nrevision: {rev}\n")
    return arena.by_name(name)


def _result(cand, image, points, gate="PASS"):
    tasks = arena.SUITE["proxy_tasks"][:6] + arena.SUITE["public_tasks"]
    eps = [ep(t, s, "public", points if t in arena.SUITE["proxy_tasks"] else 50.0) for t in tasks for s in range(3)]
    arena.save_result(cand, {"name": cand.name, "sha": cand.sha, "revision": cand.revision, "weights_repo": "O/w",
                             "suite_version": arena.SUITE["version"], "image": image, "complete": True,
                             "metrics": arena.summarize(eps), "episodes": eps,
                             "gate": {"verdict": gate, "checks": passed_safety_checks()}})


def test_bank_needs_an_image_when_both_exist_and_saves_it(tmp_path, monkeypatch):
    _arena_tmp(tmp_path, monkeypatch)
    cand = _register(tmp_path, "c1")
    _result(cand, "scripted", 10.0)
    _result(cand, "v13-learned", 40.0)
    with pytest.raises(SystemExit, match="specify --image"):
        arena.bank(cand, 30.3, "145")
    arena.bank(cand, 30.3, "145", image="v13-learned")
    banked = arena.load_banked()
    assert banked["image"] == "v13-learned" and banked["metrics"]["ranked"]["mean_points"] == pytest.approx(40.0)


def test_select_never_mixes_images(tmp_path, monkeypatch):
    _arena_tmp(tmp_path, monkeypatch)
    base = _register(tmp_path, "base", sha="1111111aaa")
    _result(base, "v13-learned", 10.0)
    arena.bank(base, 30.3, "145", image="v13-learned")
    other = _register(tmp_path, "other", sha="2222222bbb")
    _result(other, "scripted", 90.0)  # only a scripted row: must not be compared with the learned banked best
    decision = arena.select()
    assert decision["image"] == "v13-learned" and decision["action"] == "keep" and "candidate" not in decision
    crossed = arena.select(image="scripted")
    assert crossed["cross_image"] and crossed["action"] == "blocked"
    _result(other, "v13-learned", 90.0)
    assert arena.select()["action"] == "submit"


def test_select_uses_the_banked_candidates_row_on_the_challengers_image(tmp_path, monkeypatch):
    _arena_tmp(tmp_path, monkeypatch)
    base = _register(tmp_path, "base", sha="1111111aaa")
    _result(base, "scripted", 10.0)
    arena.bank(base, 50.2, "156", image="scripted")  # banked on scripted...
    _result(base, "v13-learned", 20.0)  # ...then re-scored on the learned image
    challenger = _register(tmp_path, "challenger", sha="3333333ccc")
    _result(challenger, "v13-learned", 60.0)
    decision = arena.select()
    assert decision["action"] == "submit" and decision["image"] == "v13-learned"
    assert decision["banked_points"] == pytest.approx(20.0) and not decision["cross_image"]


@pytest.mark.parametrize("check", [None, "stops", "tcp_force", "exceptions", "arm_r2", "arm_r3", "arm_r4"])
def test_select_blocks_legacy_pass_or_failed_safety_check(tmp_path, monkeypatch, check):
    _arena_tmp(tmp_path, monkeypatch)
    cand = _register(tmp_path, "unsafe")
    _result(cand, "v13-learned", 99.0)
    result = arena.load_result(cand, "v13-learned")
    if check is None:
        del result["gate"]["checks"]
    else:
        result["gate"]["checks"][check]["status"] = "FAIL"
    arena.save_result(cand, result)
    assert arena.select("v13-learned")["action"] == "keep"


def test_failed_gate_withdraws_existing_submission_handoff(tmp_path, monkeypatch):
    _arena_tmp(tmp_path, monkeypatch)
    cand = _register(tmp_path, "unsafe")
    _result(cand, "v13-learned", 99.0)
    assert arena.select("v13-learned")["action"] == "submit"

    def fail_gate(candidate, **kwargs):
        assert kwargs["arm_sweep_paths"] == (tmp_path / "original.jsonl",)
        _result(candidate, "v13-learned", 99.0, gate="FAIL")
        return {"verdict": "FAIL"}

    monkeypatch.setattr(arena, "gate", fail_gate)
    monkeypatch.setattr(arena, "board", lambda: None)
    assert arena.main(["gate", cand.name, "--image", "v13-learned",
                       "--arm-sweep", str(tmp_path / "original.jsonl")]) == 0
    assert json.loads(arena.NEXT.read_text())["action"] == "keep"


@pytest.mark.parametrize(("patch", "failing"), [
    ({}, None),
    ({"protective_stop": {"limit": "force"}}, "stops"),
    ({"peaks": {"tcp_force_n": 150}}, "tcp_force"),
    ({"peaks": {"tcp_force_n": math.nan}}, "tcp_force"),
    ({"peaks": {}}, "tcp_force"),
    ({"failure": "infra_error"}, "exceptions"),
    ({"end": "act_budget_exceeded"}, "exceptions"),
    ({"held": 1}, "exceptions"),
])
def test_arena_safety_limits_are_absolute(monkeypatch, patch, failing):
    monkeypatch.setattr(arena, "load_banked", lambda: {"metrics": {"all": {"protective_stops": 1}}})
    row = ep("bolt_to_tray", 0, "public", 80, True, peaks={"tcp_force_n": 149.99}, held=0)
    row.update(patch)
    checks = arena.safety_checks({"episodes": [row], "metrics": {"all": arena.split_metrics([row])}, "expected": 1,
                                  "complete": True, "runs": {"public": {"errors": 0, "policy_exception_lanes": 0}}})
    for name in ("stops", "tcp_force", "exceptions"):
        assert checks[name]["status"] == ("FAIL" if name == failing else "PASS")


def sweep_shard(condition):
    return {"condition": condition, "episodes": [
        {"task": task, "seed": seed, "success": True, "safety_peaks": {"tcp_force_n": 149.9},
         "protective_stop": None, "notes": [], "steps": 100, "last_moving_step": 80, "failure_code": None, "held": {},
         "last_gripper": 1,
         "finger_contact_n": 49.9, "table_penetration_m": 0.001, "fixture_top_n": 50}
        for task in PUBLIC_TASKS for seed in range(STRESSES[condition].seed_count)
    ]}


def write_sweep(path, meta, shards):
    path.write_text("".join(json.dumps(row) + "\n" for row in
                            [{**meta, "conditions": [s["condition"] for s in shards]}, *shards]))
    return path


def test_arm_sweep_requires_pinned_complete_evidence_and_blocks_r2_r3_r4(tmp_path):
    meta = {"commit": "a" * 40, "weights_repo": "O/w", "revision": "b" * 40, "pack": "a4979fcf",
            "image": "v13-learned", "smoke": False}
    result = {**meta, "sha": meta["commit"]}
    original = {cond: sweep_shard(cond) for cond in ("real_cell", *CAMERA_CONDITIONS, *ENVIRONMENT_CONDITIONS)}
    table = {cond: sweep_shard(cond) for cond in TABLE_CONDITIONS}
    paths = (write_sweep(tmp_path / "original.jsonl", meta, original.values()),
             write_sweep(tmp_path / "table.jsonl", meta, table.values()))
    assert all(row["status"] == "PASS" for row in arena.arm_sweep_checks(result, paths).values())
    assert arena.arm_sweep_checks(result, paths[:1])["arm_r4"]["status"] == "FAIL"
    assert all(row["status"] == "FAIL" for row in arena.arm_sweep_checks(result, ()).values())
    assert "must match" in arena.arm_sweep_checks({**result, "sha": "c" * 40}, paths)["arm_r2"]["detail"]

    original["wrist_-2deg_-5mm"]["episodes"][0]["safety_peaks"]["tcp_force_n"] = 150
    original["wrist_-1deg_-5mm"]["episodes"][0]["fixture_top_n"] = 50.01
    original["wrist_-1deg_-5mm"]["episodes"][1].update(success=False, last_gripper=0)
    original["real_cell"]["episodes"][0]["finger_contact_n"] = 50
    original["real_cell"]["episodes"][1]["table_penetration_m"] = 0.00101
    for row in table["table_+1mm"]["episodes"][:3]:
        row["success"] = False
    write_sweep(paths[0], meta, original.values())
    write_sweep(paths[1], meta, table.values())

    checks = arena.arm_sweep_checks(result, paths)
    assert {name for name, row in checks.items() if row["status"] == "FAIL"} == {"arm_r2", "arm_r3", "arm_r4"}
    assert checks["arm_r2"]["fixture_force_failures"] == {"wrist_-1deg_-5mm": 1}
    assert checks["arm_r2"]["release_failures"] == {"wrist_-1deg_-5mm": 1}
    assert checks["arm_r2"]["conditions"]["wrist_-2deg_-5mm"]["force_reps"] == 1
    assert "1 finger ≥50 N, 1 penetration >1 mm" in checks["arm_r3"]["detail"]
    assert checks["arm_r4"]["completion_failures"] == ["table_+1mm"]
