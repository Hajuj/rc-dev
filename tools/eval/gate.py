"""Pre-submit gate (B22): score the candidate and the last submission on the same tasks, seeds and profiles on Modal,
and say whether the candidate is better. Submit only on PASS.

    MODAL_PROFILE=<you> python -m tools.eval.gate --baseline-commit <last submitted sha> \
        --baseline-revision <its model sha> --candidate-revision <model sha to submit> \
        [--candidate-commit HEAD] [--tasks default] [--seeds 0-2] [--profiles public,eval] [--gpus 40] [--image IMAGE]

Each (arm, profile) is one `modal run -m tools.eval.modal_eval` with `RC_EVAL_COMMIT` set, all started at once.
A complete earlier run with the same commit, weights, pack, tasks, seeds and profile (any runs/*/episodes.json without
infra errors) is reused instead, so the last submission's arm is usually free after the first gate. `--gpus` (default
40, the workspace limit) is split evenly over the arms that launch, started a few seconds apart.

Verdict: the candidate passes when it is strictly better on (mean points, completion, mean Q on completions, fewer
median steps on completions), compared in that order over the episodes both arms have, and has no more protective
stops and no more reps over the real arm's force/momentum/power limits than the last submission (else FAIL: the best
sim submission runs on the real arm), and no candidate rep reaches the 60 s `/act` budget. The report also gives the
paired bootstrap 95% CI of the per-episode points difference (for promotion decisions on top of the gate). More than
5% of episodes missing from either arm (infra errors) makes the gate INCONCLUSIVE. Writes runs/<HHMM>-gate/report.md
and gate.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.run_meta import max_gpus
from tools.tasks_extra.skill_matrix import FROZEN_IDENTITY, ROLLOUT_SEED, load_matrix_identity
from tools.tasks_extra.skill_matrix_report import metrics as matrix_metrics
from tools.tasks_extra.skill_matrix_report import result_index as matrix_result_index

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "runs"
MAX_MISSING = 0.05  # of the whole gate's expected episodes; more missing = INCONCLUSIVE
MAX_CACHED_MISSING = 0.10  # per cached run: one lost shard (8 of ~150) must not void it
POINTS_DECIMALS = 2  # the leaderboard rounds to 2 decimals; closer than that is a tie
# The UR12e's default safety limits (pack docs/api.md `notes.safety_stop`): a peak over one would stop the real arm.
SAFETY_PEAK_LIMITS = {"tcp_force_n": 150.0, "momentum_kg_m_s": 25.0, "power_w": 300.0}
ACT_BUDGET_S = 60.0  # cumulative /act seconds per rep (dashboard Run rules v7; the pack says 90)
BOOTSTRAP_RESAMPLES = 2000
LAUNCH_GAP_S = 5.0  # several `modal run`s at once hit Modal's app-create rate limit (15:18 gate)
GPU_BUDGET = max_gpus(40)  # GPUs at once in the active workspace, shared by every arm (RC_MODAL_MAX_GPUS overrides)
RATE_LIMITED = "rate limit exceeded"
RATE_LIMIT_RETRIES = 3
RETRY_WAIT_S = 20.0

Key = tuple[str, int, str]  # (task, seed, profile)


@dataclass(frozen=True)
class Arm:
    name: str  # "candidate" or "baseline"
    commit: str  # full sha
    revision: str  # model repo revision (full or prefix)
    image: str = "scripted"


@dataclass(frozen=True)
class ArmMetrics:
    n: int
    completed: int
    completion: float
    mean_points: float
    mean_q: float | None
    median_steps: float | None
    protective_stops: int = 0  # reps the simulator ended on the safety box / flange speed (pack a4979fcf+)
    over_safety_peaks: int = 0  # reps with a force/momentum/power peak over the real arm's limits
    act_overruns: int = 0  # reps whose cumulative /act time reached the budget (or the runner ended them for it)
    max_act_s: float = 0.0

    @property
    def rank(self) -> tuple[float, float, float, float]:
        return (round(self.mean_points, POINTS_DECIMALS), self.completion,
                self.mean_q if self.mean_q is not None else -1.0,
                -self.median_steps if self.median_steps is not None else -float("inf"))


def per_arm_gpus(budget: int, launched: int) -> int:
    """Each launched arm's container cap, so all arms together stay within the workspace's GPU budget
    (cached arms launch nothing and don't count): 40 over 2 arms = 20 each, over 4 = 10."""
    if budget < 1:
        raise ValueError("GPU budget must be positive")
    return max(1, budget // max(1, launched))


def keyed(rows: list[dict[str, Any]], profile: str) -> dict[Key, dict[str, Any]]:
    return {(row["task"], int(row["seed"]), profile): row for row in rows}


def stopped(row: dict[str, Any]) -> bool:
    return row.get("end_reason") == "protective_stop"


def over_peaks(row: dict[str, Any]) -> bool:
    peaks = row.get("safety_peaks") or {}
    return any(float(peaks.get(name) or 0.0) > limit for name, limit in SAFETY_PEAK_LIMITS.items())


def arm_metrics(rows: list[dict[str, Any]]) -> ArmMetrics:
    done = [r for r in rows if r.get("success")]
    q = [r["quality"] for r in done if r.get("quality") is not None]
    return ArmMetrics(len(rows), len(done), len(done) / len(rows) if rows else 0.0,
                      statistics.fmean(float(r.get("score") or 0.0) for r in rows) if rows else 0.0,
                      statistics.fmean(q) if q else None,
                      statistics.median(r["steps"] for r in done) if done else None,
                      sum(map(stopped, rows)), sum(map(over_peaks, rows)), sum(map(over_budget, rows)),
                      max((float(r.get("policy_seconds") or 0.0) for r in rows), default=0.0))


def over_budget(row: dict[str, Any]) -> bool:
    return row.get("end_reason") == "act_budget_exceeded" or float(row.get("policy_seconds") or 0.0) >= ACT_BUDGET_S


def bootstrap_ci(diffs: list[float], resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    """Paired bootstrap 95% CI of the mean per-episode points difference (fixed seed: reproducible reports)."""
    if not diffs:
        return 0.0, 0.0
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def compare(candidate: dict[Key, dict[str, Any]], baseline: dict[Key, dict[str, Any]],
            expected: int, peaks_as_warning: bool = False) -> dict[str, Any]:
    """Paired comparison over the episodes both arms have; verdict PASS / FAIL / INCONCLUSIVE.

    `peaks_as_warning`: force/momentum/power peaks over the real arm's limits are measured but neither scored nor
    enforced in judged sim (pack RULES.md, docs/api.md), so a sim-only decision may downgrade them to a warning. It is
    never real-arm clearance; protective stops (box, J1/J3, flange speed) always FAIL."""
    shared = sorted(set(candidate) & set(baseline))
    cand = arm_metrics([candidate[k] for k in shared])
    base = arm_metrics([baseline[k] for k in shared])
    wins = [k for k in shared if candidate[k].get("success") and not baseline[k].get("success")]
    losses = [k for k in shared if baseline[k].get("success") and not candidate[k].get("success")]
    new_stops = [k for k in shared if stopped(candidate[k]) and not stopped(baseline[k])]
    missing = expected - len(shared)
    if not shared or missing > MAX_MISSING * expected:
        verdict, reason = "INCONCLUSIVE", f"{missing} of {expected} episodes missing"
    elif cand.protective_stops > base.protective_stops or (
            cand.over_safety_peaks > base.over_safety_peaks and not peaks_as_warning):
        # The best sim submission runs on the real arm: more safety stops is a regression whatever the points say.
        verdict = "FAIL"
        reason = (f"safety regression: protective stops {base.protective_stops} -> {cand.protective_stops}, "
                  f"reps over force/momentum/power limits {base.over_safety_peaks} -> {cand.over_safety_peaks}")
    elif cand.act_overruns:
        verdict, reason = "FAIL", f"/act budget: {cand.act_overruns} reps at or over {ACT_BUDGET_S:.0f} s"
    elif cand.rank > base.rank:
        verdict, reason = "PASS", "better on (mean points, completion, Q, steps) with no new safety stops"
    else:
        verdict, reason = "FAIL", "not better on (mean points, completion, Q, steps)"
    if peaks_as_warning and cand.over_safety_peaks > base.over_safety_peaks and verdict != "INCONCLUSIVE":
        reason += (f"; WARNING (sim only, not real-arm clearance): reps over force/momentum/power limits "
                   f"{base.over_safety_peaks} -> {cand.over_safety_peaks}")
    diffs = [float(candidate[k].get("score") or 0.0) - float(baseline[k].get("score") or 0.0) for k in shared]
    ci = bootstrap_ci(diffs)
    return {"verdict": verdict, "reason": reason, "episodes": len(shared), "expected": expected, "missing": missing,
            "points_diff": statistics.fmean(diffs) if diffs else 0.0, "points_diff_ci95": list(ci),
            "candidate": asdict(cand), "baseline": asdict(base),
            "wins": len(wins), "losses": len(losses), "loss_examples": [list(k) for k in losses[:10]],
            "new_stops": len(new_stops), "new_stop_examples": [list(k) for k in new_stops[:10]]}


def wanted(rows: list[dict[str, Any]], tasks: list[str], seeds: list[int]) -> list[dict[str, Any]]:
    """The episodes of a run that this gate asked for (a cached run may cover more tasks or seeds)."""
    task_set, seed_set = set(tasks), set(seeds)
    return [row for row in rows if row["task"] in task_set and int(row["seed"]) in seed_set]


def requested_matrix_identity() -> dict | None:
    directory = os.environ.get("RC_EVAL_TASK_PACK_DIR")
    return load_matrix_identity(Path(directory)) if directory else None


def saved_image(payload: dict[str, Any]) -> str:
    return payload.get("meta", {}).get("image", payload.get("eval_image", "scripted"))


def untraced(payload: dict[str, Any]) -> bool:
    # The first producer that supported tracing also began writing evaluation_mode.
    return payload.get("scene_trace", "evaluation_mode" in payload) is False


def matches(payload: dict[str, Any], arm: Arm, tasks: list[str], seeds: list[int], profile: str, pack: str, *,
            matrix_identity: dict | None = None) -> bool:
    """A saved modal_eval run (episodes.json) that can stand in for this arm and profile: same commit, weights, pack
    profile, policy image and matrix identity. Its tasks and seeds cover the request, with at most
    MAX_CACHED_MISSING of those episodes missing. The comparison only pairs episodes both arms have."""
    config, meta = payload.get("config", {}), payload.get("meta", {})
    if payload.get("evaluation_mode", "camera") != "camera" or not untraced(payload):
        return False
    if payload.get("matrix_identity") != matrix_identity:
        return False
    if (saved_image(payload) != arm.image
            or not str(meta.get("weights", "")).endswith("@" + arm.revision[:7])):
        return False
    if not set(tasks) <= set(config.get("tasks", [])) or not set(seeds) <= set(config.get("seeds", [])):
        return False
    if config.get("profile") != profile or config.get("room") or meta.get("pack") != pack:
        return False
    if str(meta.get("commit", "")).endswith("+dirty"):
        return False
    have = len(wanted(payload.get("episodes", []), tasks, seeds))
    if have < (1 - MAX_CACHED_MISSING) * len(tasks) * len(seeds):
        return False
    return _full_sha(str(meta.get("commit", ""))) == arm.commit


def _full_sha(ref: str) -> str:
    out = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], cwd=REPO_ROOT,
                         capture_output=True, text=True)
    return out.stdout.strip()


def cached_run(arm: Arm, tasks: list[str], seeds: list[int], profile: str, pack: str) -> Path | None:
    identity = requested_matrix_identity()
    for path in sorted(RUNS.glob("*/episodes.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if matches(payload, arm, tasks, seeds, profile, pack, matrix_identity=identity):
            return path.parent
    return None


def launch(arm: Arm, profile: str, label: str, args: argparse.Namespace, log: Path) -> subprocess.Popen[bytes]:
    env = {**os.environ, "RC_EVAL_COMMIT": arm.commit, "RC_EVAL_MAX_CONTAINERS": str(args.per_arm_gpus),
           "RC_EVAL_IMAGE": arm.image}
    cmd = ["modal", "run", "-m", "tools.eval.modal_eval", "--revision", arm.revision, "--weights-repo",
           args.weights_repo, "--tasks", args.tasks, "--seeds", args.seeds, "--profile", profile,
           "--pairs", str(args.pairs), "--shard-size", str(args.shard_size), "--label", label]
    print(f"[gate] {arm.name}/{profile}: {arm.commit[:8]} + {arm.revision[:8]} -> {log.relative_to(REPO_ROOT)}",
          flush=True)
    return subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log.open("wb"), stderr=subprocess.STDOUT)


def run_arm(arm: Arm, profile: str, label: str, args: argparse.Namespace, delay_s: float) -> Path | None:
    """One `modal run` for this arm and profile; retried when Modal refuses to create the app (rate limit)."""
    time.sleep(delay_s)  # staggered: several `modal run`s at once hit Modal's app-create rate limit
    log = RUNS / f"{label}.log"
    for attempt in range(1 + RATE_LIMIT_RETRIES):
        code = launch(arm, profile, label, args, log).wait()
        if code == 0:
            return newest_run(label)
        if RATE_LIMITED not in log.read_text(errors="replace") or attempt == RATE_LIMIT_RETRIES:
            break
        print(f"[gate] {arm.name}/{profile}: Modal app-create rate limit, retrying in {RETRY_WAIT_S:.0f} s", flush=True)
        time.sleep(RETRY_WAIT_S)
    print(f"[gate] {arm.name}/{profile} failed (exit {code}); see {log.relative_to(REPO_ROOT)}", flush=True)
    return None


def newest_run(label: str) -> Path | None:
    dirs = sorted(RUNS.glob(f"*-{label}"), key=lambda p: p.stat().st_mtime, reverse=True)
    return next((d for d in dirs if (d / "episodes.json").is_file()), None)


def matrix_column(manifest: dict, payload: dict, arm: Arm, weights_repo: str) -> dict:
    if manifest.get("matrix_identity") != FROZEN_IDENTITY:
        raise ValueError("gate requires the frozen skill matrix")
    if payload.get("evaluation_mode", "camera") != "camera":
        raise ValueError("gate requires the camera-only matrix result")
    if not untraced(payload):
        raise ValueError("gate requires a matrix result with tracing disabled")
    meta, config = payload["meta"], payload["config"]
    repo, sep, revision = meta["weights"].rpartition("@")
    if (_full_sha(meta["commit"]) != arm.commit or not sep or repo != weights_repo
            or len(revision) < 7 or not arm.revision.startswith(revision)):
        raise ValueError(f"matrix result does not match the {arm.name} policy pin")
    tasks = set(manifest["tasks"])
    if (set(config["tasks"]) != tasks or config.get("room") is not None
            or config.get("max_steps") is not None or config.get("act_budget_s") != ACT_BUDGET_S):
        raise ValueError("matrix result must schedule the entire matrix with the standard rollout settings")
    rows = matrix_result_index(manifest, payload, ROLLOUT_SEED, "eval")
    completed, returned, scheduled, _, mean_points = matrix_metrics(tasks, rows)
    return {"completed": completed, "returned": returned, "scheduled": scheduled,
            "mean_points": mean_points, "identity": manifest["matrix_identity"],
            "image": saved_image(payload)}


def report_md(result: dict[str, Any], arms: dict[str, Arm], sources: dict[str, str], spec: str) -> str:
    lines = [f"# Gate {result['verdict']}", "", f"Reason: {result['reason']}.", "", spec, "",
             "| arm | commit | weights | N | completed | mean pts | mean Q | median steps | protective stops | "
             "over safety peaks | max /act s per rep | skill matrix: completed / scheduled; mean pts |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("candidate", "baseline"):
        m, arm = result[name], arms[name]
        q = "–" if m["mean_q"] is None else f"{m['mean_q']:.2f}"
        steps = "–" if m["median_steps"] is None else f"{m['median_steps']:.0f}"
        matrix = result.get("skill_matrix", {}).get(name)
        matrix_text = "not run"
        if matrix:
            matrix_text = f"incomplete ({matrix['returned']}/{matrix['scheduled']} returned)"
            if matrix["returned"] == matrix["scheduled"]:
                points = "–" if matrix["mean_points"] is None else f"{matrix['mean_points']:.2f}"
                matrix_text = f"{matrix['completed']}/{matrix['scheduled']}; {points}"
        lines.append(f"| {name} | {arm.commit[:8]} | {arm.revision[:8]} | {m['n']} | {m['completed']} "
                     f"({m['completion']:.0%}) | {m['mean_points']:.2f} | {q} | {steps} | {m['protective_stops']} | "
                     f"{m['over_safety_peaks']} | {m['max_act_s']:.1f} | {matrix_text} |")
    lo, hi = result["points_diff_ci95"]
    lines += ["", f"Points, candidate − baseline per episode: {result['points_diff']:+.2f} (paired bootstrap 95% CI "
                  f"[{lo:+.2f}, {hi:+.2f}]).",
              "", f"Paired: candidate wins {result['wins']}, loses {result['losses']}, new protective stops "
                  f"{result['new_stops']} (episodes compared {result['episodes']} of {result['expected']}, missing "
                  f"{result['missing']}).",
              "", "Runs: " + "; ".join(f"{k}: {v}" for k, v in sources.items())]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from tools.eval.run_eval import _pack_revision
    from tools.eval.shards import parse_seeds, resolve_tasks
    from tools.hf_pull import resolve_repo_id

    ap = argparse.ArgumentParser(prog="tools.eval.gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline-commit", required=True, help="the last submitted GitHub commit")
    ap.add_argument("--baseline-revision", required=True, help="the last submitted model revision")
    ap.add_argument("--candidate-commit", default="HEAD")
    ap.add_argument("--candidate-revision", required=True)
    ap.add_argument("--weights-repo", default="rc-policy-weights")
    ap.add_argument("--tasks", default="default")
    ap.add_argument("--seeds", default="0-2", help="0-2 for hourly gates; 0-4 only for decisions that matter")
    ap.add_argument("--profiles", default="public,eval")
    images = ("scripted", "v13-learned")
    ap.add_argument("--image", choices=images, default=os.environ.get("RC_EVAL_IMAGE", "scripted"),
                    help="policy image for both arms (default: RC_EVAL_IMAGE or scripted)")
    ap.add_argument("--pairs", type=int, help="policy/engine pairs per GPU (default: 1 for v13-learned, otherwise 4)")
    ap.add_argument("--shard-size", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=GPU_BUDGET,
                    help="GPUs at once for the whole gate, split evenly over the arms that launch")
    ap.add_argument("--no-cache", action="store_true", help="re-run arms even if a matching run exists")
    ap.add_argument("--dry-run", action="store_true", help="print which arms are cached or would launch, then stop")
    ap.add_argument("--matrix-manifest", type=Path, help="fixed skill matrix manifest; no extra jobs launched")
    ap.add_argument("--candidate-matrix", type=Path, help="candidate's saved full matrix episodes.json")
    ap.add_argument("--baseline-matrix", type=Path, help="baseline's saved full matrix episodes.json")
    ap.add_argument("--peaks-as-warning", action="store_true",
                    help="sim-only decision: force/momentum/power peaks warn instead of FAIL "
                         "(never real-arm clearance)")
    args = ap.parse_args(argv)
    if args.image not in images:
        ap.error(f"unknown RC_EVAL_IMAGE: {args.image!r}")
    if args.pairs is None:
        args.pairs = 1 if args.image == "v13-learned" else 4

    arms = {}
    for name, ref, rev in (("candidate", args.candidate_commit, args.candidate_revision),
                           ("baseline", args.baseline_commit, args.baseline_revision)):
        sha = _full_sha(ref)
        if not sha:
            ap.error(f"unknown {name} commit {ref!r} (fetch it first)")
        arms[name] = Arm(name, sha, rev, args.image)
    matrix = {}
    matrix_paths = {"candidate": args.candidate_matrix, "baseline": args.baseline_matrix}
    if args.matrix_manifest or any(matrix_paths.values()):
        if not args.matrix_manifest or not any(matrix_paths.values()):
            ap.error("supply --matrix-manifest and at least one of --candidate-matrix and --baseline-matrix")
        try:
            manifest = json.loads(args.matrix_manifest.read_text())
            for name, path in matrix_paths.items():
                if path:
                    matrix[name] = matrix_column(manifest, json.loads(path.read_text()), arms[name],
                                                 resolve_repo_id(args.weights_repo))
        except (KeyError, OSError, ValueError) as exc:
            ap.error(f"invalid skill matrix input: {exc}")
    tasks, seeds = resolve_tasks(args.tasks), parse_seeds(args.seeds)
    profiles = [p for p in args.profiles.split(",") if p]
    pack = _pack_revision()
    stamp = time.strftime("%H%M%S")
    sources: dict[str, str] = {}
    todo: list[tuple[str, str]] = []
    for name, arm in arms.items():
        for profile in profiles:
            hit = None if args.no_cache else cached_run(arm, tasks, seeds, profile, pack)
            if hit is not None:
                sources[f"{name}/{profile}"] = f"{hit.relative_to(REPO_ROOT)} (cached)"
                print(f"[gate] {name}/{profile}: reusing {hit.relative_to(REPO_ROOT)}", flush=True)
            else:
                todo.append((name, profile))
    RUNS.mkdir(exist_ok=True)
    args.per_arm_gpus = per_arm_gpus(args.gpus, len(todo))
    if todo:
        print(f"[gate] {len(todo)} arm(s) to run, {args.per_arm_gpus} GPUs each (budget {args.gpus}): "
              f"{', '.join(f'{n}/{p}' for n, p in todo)}; ~{len(todo) * len(tasks) * len(seeds)} episodes", flush=True)
    if args.dry_run:
        print("[gate] dry run: nothing launched", flush=True)
        return 0
    with ThreadPoolExecutor(max_workers=max(1, len(todo))) as pool:
        futures = {(name, profile): pool.submit(run_arm, arms[name], profile, f"gate{stamp}-{name}-{profile}", args,
                                                i * LAUNCH_GAP_S) for i, (name, profile) in enumerate(todo)}
        for (name, profile), future in futures.items():
            run = future.result()
            if run is not None:
                sources[f"{name}/{profile}"] = str(run.relative_to(REPO_ROOT))

    rows: dict[str, dict[Key, dict[str, Any]]] = {"candidate": {}, "baseline": {}}
    for source_key, where in sources.items():
        name, profile = source_key.split("/")
        payload = json.loads((REPO_ROOT / where.split(" ")[0] / "episodes.json").read_text())
        rows[name].update(keyed(wanted(payload["episodes"], tasks, seeds), profile))
    result = compare(rows["candidate"], rows["baseline"], expected=len(tasks) * len(seeds) * len(profiles),
                     peaks_as_warning=args.peaks_as_warning)
    result["skill_matrix"] = matrix
    spec = (f"{len(tasks)} tasks ({args.tasks}) × seeds {args.seeds} × profiles {','.join(profiles)} · pack {pack}")
    text = report_md(result, arms, sources, spec)
    out = RUNS / f"{time.strftime('%H%M')}-gate"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(text)
    (out / "gate.json").write_text(json.dumps({**result, "arms": {k: asdict(v) for k, v in arms.items()},
                                               "sources": sources, "spec": spec}, indent=2))
    print(text + f"\nGATE: {result['verdict']} (saved {out.relative_to(REPO_ROOT)}/report.md)", flush=True)
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
