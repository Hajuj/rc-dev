"""Pre-submit gate (B22): score the candidate and the last submission on the same tasks, seeds and profiles on Modal,
and say whether the candidate is better. Submit only on PASS.

    MODAL_PROFILE=<you> python -m tools.eval.gate --baseline-commit <last submitted sha> \
        --baseline-revision <its model sha> --candidate-revision <model sha to submit> \
        [--candidate-commit HEAD] [--tasks default] [--seeds 0-4] [--profiles public,eval] [--max-containers 40]

Each (arm, profile) is one `modal run -m tools.eval.modal_eval` with `RC_EVAL_COMMIT` set, all started at once.
A complete earlier run with the same commit, weights, pack, tasks, seeds and profile (any runs/*/episodes.json without
infra errors) is reused instead, so the last submission's arm is usually free after the first gate.

Verdict: the candidate passes when it is strictly better on (mean points, completion, mean Q on completions, fewer
median steps on completions), compared in that order over the episodes both arms have. More than 5% of episodes
missing from either arm (infra errors) makes the gate INCONCLUSIVE. Writes runs/<HHMM>-gate/report.md + gate.json.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "runs"
MAX_MISSING = 0.05
POINTS_DECIMALS = 2  # the leaderboard rounds to 2 decimals; closer than that is a tie
LAUNCH_GAP_S = 10.0
RATE_LIMITED = "rate limit exceeded"
RATE_LIMIT_RETRIES = 3
RETRY_WAIT_S = 20.0

Key = tuple[str, int, str]  # (task, seed, profile)


@dataclass(frozen=True)
class Arm:
    name: str  # "candidate" or "baseline"
    commit: str  # full sha
    revision: str  # model repo revision (full or prefix)


@dataclass(frozen=True)
class ArmMetrics:
    n: int
    completed: int
    completion: float
    mean_points: float
    mean_q: float | None
    median_steps: float | None

    @property
    def rank(self) -> tuple[float, float, float, float]:
        return (round(self.mean_points, POINTS_DECIMALS), self.completion,
                self.mean_q if self.mean_q is not None else -1.0,
                -self.median_steps if self.median_steps is not None else -float("inf"))


def keyed(rows: list[dict[str, Any]], profile: str) -> dict[Key, dict[str, Any]]:
    return {(row["task"], int(row["seed"]), profile): row for row in rows}


def arm_metrics(rows: list[dict[str, Any]]) -> ArmMetrics:
    done = [r for r in rows if r.get("success")]
    q = [r["quality"] for r in done if r.get("quality") is not None]
    return ArmMetrics(len(rows), len(done), len(done) / len(rows) if rows else 0.0,
                      statistics.fmean(float(r.get("score") or 0.0) for r in rows) if rows else 0.0,
                      statistics.fmean(q) if q else None,
                      statistics.median(r["steps"] for r in done) if done else None)


def compare(candidate: dict[Key, dict[str, Any]], baseline: dict[Key, dict[str, Any]],
            expected: int) -> dict[str, Any]:
    """Paired comparison over the episodes both arms have; verdict PASS / FAIL / INCONCLUSIVE."""
    shared = sorted(set(candidate) & set(baseline))
    cand = arm_metrics([candidate[k] for k in shared])
    base = arm_metrics([baseline[k] for k in shared])
    wins = [k for k in shared if candidate[k].get("success") and not baseline[k].get("success")]
    losses = [k for k in shared if baseline[k].get("success") and not candidate[k].get("success")]
    missing = expected - len(shared)
    if not shared or missing > MAX_MISSING * expected:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS" if cand.rank > base.rank else "FAIL"
    return {"verdict": verdict, "episodes": len(shared), "expected": expected, "missing": missing,
            "candidate": asdict(cand), "baseline": asdict(base),
            "wins": len(wins), "losses": len(losses), "loss_examples": [list(k) for k in losses[:10]]}


def matches(payload: dict[str, Any], arm: Arm, tasks: list[str], seeds: list[int], profile: str, pack: str) -> bool:
    """A saved modal_eval run (episodes.json) that can stand in for this arm and profile."""
    config, meta = payload.get("config", {}), payload.get("meta", {})
    if payload.get("errors") or not str(meta.get("weights", "")).endswith("@" + arm.revision[:7]):
        return False
    if config.get("tasks") != tasks or config.get("seeds") != seeds or config.get("profile") != profile:
        return False
    if config.get("room") or meta.get("pack") != pack or str(meta.get("commit", "")).endswith("+dirty"):
        return False
    return _full_sha(str(meta.get("commit", ""))) == arm.commit


def _full_sha(ref: str) -> str:
    out = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], cwd=REPO_ROOT,
                         capture_output=True, text=True)
    return out.stdout.strip()


def cached_run(arm: Arm, tasks: list[str], seeds: list[int], profile: str, pack: str) -> Path | None:
    for path in sorted(RUNS.glob("*/episodes.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if matches(payload, arm, tasks, seeds, profile, pack):
            return path.parent
    return None


def launch(arm: Arm, profile: str, label: str, args: argparse.Namespace, log: Path) -> subprocess.Popen[bytes]:
    env = {**os.environ, "RC_EVAL_COMMIT": arm.commit, "RC_EVAL_MAX_CONTAINERS": str(args.max_containers)}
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


def report_md(result: dict[str, Any], arms: dict[str, Arm], sources: dict[str, str], spec: str) -> str:
    lines = [f"# Gate {result['verdict']}", "", spec, "",
             "| arm | commit | weights | N | completed | mean pts | mean Q | median steps |",
             "|---|---|---|---|---|---|---|---|"]
    for name in ("candidate", "baseline"):
        m, arm = result[name], arms[name]
        q = "–" if m["mean_q"] is None else f"{m['mean_q']:.2f}"
        steps = "–" if m["median_steps"] is None else f"{m['median_steps']:.0f}"
        lines.append(f"| {name} | {arm.commit[:8]} | {arm.revision[:8]} | {m['n']} | {m['completed']} "
                     f"({m['completion']:.0%}) | {m['mean_points']:.2f} | {q} | {steps} |")
    lines += ["", f"Paired: candidate wins {result['wins']}, loses {result['losses']} "
                  f"(episodes compared {result['episodes']} of {result['expected']}, missing {result['missing']}).",
              "", "Runs: " + "; ".join(f"{k}: {v}" for k, v in sources.items())]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from tools.eval.run_eval import _pack_revision
    from tools.eval.shards import parse_seeds, resolve_tasks

    ap = argparse.ArgumentParser(prog="tools.eval.gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline-commit", required=True, help="the last submitted GitHub commit")
    ap.add_argument("--baseline-revision", required=True, help="the last submitted model revision")
    ap.add_argument("--candidate-commit", default="HEAD")
    ap.add_argument("--candidate-revision", required=True)
    ap.add_argument("--weights-repo", default="rc-policy-weights")
    ap.add_argument("--tasks", default="default")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--profiles", default="public,eval")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=8)
    ap.add_argument("--max-containers", type=int, default=40)
    ap.add_argument("--no-cache", action="store_true", help="re-run arms even if a matching run exists")
    args = ap.parse_args(argv)

    arms = {}
    for name, ref, rev in (("candidate", args.candidate_commit, args.candidate_revision),
                           ("baseline", args.baseline_commit, args.baseline_revision)):
        sha = _full_sha(ref)
        if not sha:
            ap.error(f"unknown {name} commit {ref!r} (fetch it first)")
        arms[name] = Arm(name, sha, rev)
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
        rows[name].update(keyed(payload["episodes"], profile))
    result = compare(rows["candidate"], rows["baseline"], expected=len(tasks) * len(seeds) * len(profiles))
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
