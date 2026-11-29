"""Arena: the team's evaluate -> select -> submit pipeline over registered candidates (B22, extended).

    python -m tools.eval.arena list                      # registered candidates and their state on the current suite
    python -m tools.eval.arena register --name N --branch B --weights-repo R --revision REV --owner O [--merge-main]
    MODAL_PROFILE=<you> python -m tools.eval.arena eval [NAME ...] [--gpus 10] [--image v13-learned]
    python -m tools.eval.arena gate NAME --arm-sweep FILE [--arm-sweep FILE ...] [--image IMAGE]
    python -m tools.eval.arena board                     # rewrite arena/ARCH_LEADERBOARD.md
    python -m tools.eval.arena select [--image IMAGE]  # best gated candidate vs banked (auto after gate PASS)
    python -m tools.eval.arena official NAME --score S --id ID [--image IMAGE]  # record an official result
    python -m tools.eval.arena cycle [--gpus 10]         # eval every new registration, then board

Candidates are `arena/candidates/<name>.yaml` (flat `key: value` lines). Each is scored with `tools.eval.modal_eval`
(the candidate commit's policy/ + rc_sdk/ + manifest.json, its HF weights) on the suite in SUITE; runs reuse
`tools.eval.gate`'s cache by commit, weights, pack, tasks, seeds, profile and image. Results go to
`arena/results/<name>.json` for scripted and `arena/results/v13-learned/<name>.json` for learned runs.
The leaderboard is `arena/ARCH_LEADERBOARD.md`.

Ranking is by mean judged points over the proxy and wider splits (public is reported, not ranked). Promotion needs
the paired bootstrap 95% CI of (candidate - banked) points over shared episodes to be above 0 and the gate to PASS.
Supply the pinned Modal sweep JSONL from tools.eval.modal_arm_sweep to gate (original and table runs can be separate).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tools.eval.arm_sweep import ARM_CHECKS, POLICY_EXCEPTION, TCP_LIMIT_N, arm_checks, force_sample

try:  # tools/run_meta.py (per-workspace GPU cap) may not be on this commit yet
    from tools.run_meta import max_gpus
except ImportError:
    def max_gpus(default: int) -> int:
        return default

REPO_ROOT = Path(__file__).resolve().parents[2]
ARENA = REPO_ROOT / "arena"
CANDIDATES = ARENA / "candidates"
RESULTS = ARENA / "results"
IMAGES = ("scripted", "v13-learned")
MAX_ARENA_GPUS = 10
LEADERBOARD = ARENA / "ARCH_LEADERBOARD.md"
BANKED = ARENA / "banked.json"
NEXT = ARENA / "NEXT_SUBMISSION.json"
RUNS = REPO_ROOT / "runs"

# The fixed suite. Changing anything here bumps `version`; scores are only compared within one version.
SUITE: dict[str, Any] = {
    # v2 (17:50): same tasks/seeds/profiles as v1, ranked shape-balanced. EE #114 scored public 48.5 (proxy 48.4) but
    # hidden 0.00 vs proxy 23.2: tasks_extra is 38% tray tasks, so a plain task mean over-rewards tray skill.
    "version": 2,
    "pack": "a4979fcf",
    "public_tasks": ["bolt_to_tray", "bolt_and_nut_to_fixture"],
    "proxy_tasks": [
        "ex_bolt_and_nut_any_order", "ex_bolt_m16_to_hole", "ex_bolt_m16_to_tray", "ex_bolt_m24_to_hole",
        "ex_bolt_m24_to_tray", "ex_bolt_m30_to_hole", "ex_bolt_m30_to_tray_decoy", "ex_bolt_standing_in_tray",
        "ex_bolt_then_nut_ordered", "ex_bolt_through_washer", "ex_larger_nut_to_pocket", "ex_longer_bolt_to_hole",
        "ex_nut_m24_to_pocket", "ex_nut_m24_to_tray", "ex_nut_m30_to_pocket", "ex_nut_m30_to_tray",
        "ex_nut_m36_to_pocket", "ex_nut_m36_to_tray", "ex_shorter_bolt_to_tray", "ex_smaller_bolt_and_nut",
        "ex_smaller_nut_to_tray", "ex_two_bolts_any_order", "ex_two_bolts_ordered", "ex_two_nuts_any_order",
        "ex_two_nuts_ordered", "ex_washer_and_nut_to_tray", "ex_washer_on_standing_bolt", "ex_washer_over_bore_m30",
        "ex_washer_to_tray"],
    "seeds": [0, 1, 2],
    # EE #114: proxy hidden 7.96 (v2) vs official hidden 0.00. True until a version reproduces that (v3).
    "hidden_proxy_uncalibrated": True,
    # Runs before this (London) used an eval image without torchvision: anything importing it (learned fixture,
    # scene/goal readers) silently ran its fallback. Cached runs older than this are never reused (b1ec584).
    "runs_after": "2026-11-28 21:27",
    "profiles": ["public", "eval"],
}
SPLITS = ("public", "proxy", "wider")
TASK_DIRS = (REPO_ROOT / "tools" / "tasks_extra", REPO_ROOT / "pack" / "engine" / "rc_engine" / "assets" / "tasks")
RANKED_SPLITS = ("proxy", "wider")
MAX_STEPS = 1200
ACT_BUDGET_S = 60.0  # the judge's cumulative /act seconds per repetition (EngineExchange dashboard, BOARD 16:10)
MEMORY_LIMIT_GIB: float | None = None  # combined CPU+GPU cap: not on the dashboard yet (EE #93 ran 64.2 GiB fine)
MEMORY_MARGIN = 0.85
FAILURE_P = 0.05  # policy-failure excess over banked must be this significant to fail the gate
ACT_GATE_S = 54.0  # gate: max /act seconds per rep, 10% under the limit (the judge's CPU may be slower than Modal's)
BOOTSTRAP_ROUNDS = 4000
MIN_GAIN = 1.0  # ranked points: identical completions with slightly better Q/steps give a tight CI but no real gain
CI_LEVEL = 0.95
REQUIRED_FIELDS = ("name", "owner", "branch", "sha", "weights_repo", "revision")
# Rep-ending failures on the policy's side (the judge shows them per hidden task: EE #38/#93 had policy_timeout).
POLICY_FAILURES = ("policy_timeout", "policy_crashed", "policy_error", "act_budget_exceeded")
REQUIRED_SAFETY_CHECKS = ("stops", "tcp_force", "exceptions", *ARM_CHECKS)
SAFE_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SHA = re.compile(r"^[0-9a-f]{7,40}$")

Key = tuple[str, int, str]  # (task, seed, profile)


# ---------------------------------------------------------------- candidates

@dataclass(frozen=True)
class Candidate:
    name: str
    owner: str
    branch: str
    sha: str
    weights_repo: str
    revision: str
    entrypoint: str = "policy.entry:TeamPolicy"
    notes: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def tag(self) -> str:
        return f"{self.name} ({self.sha[:7]} + {self.weights_repo.split('/')[-1]}@{self.revision[:7]})"


def parse_flat_yaml(text: str) -> dict[str, str]:
    """`key: value` lines; `#` comments and blank lines ignored; values may be quoted. Nothing nested."""
    out: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep or not key.strip():
            raise ValueError(f"line {number}: expected 'key: value', got {raw!r}")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def load_candidate(path: Path) -> Candidate:
    data = parse_flat_yaml(path.read_text())
    missing = [k for k in REQUIRED_FIELDS if not data.get(k)]
    if missing:
        raise ValueError(f"{path.name}: missing {', '.join(missing)}")
    if not SAFE_NAME.match(data["name"]) or data["name"] != path.stem:
        raise ValueError(f"{path.name}: name must be lowercase [a-z0-9._-] and equal the file name")
    if not SHA.match(data["sha"]) or not SHA.match(data["revision"]):
        raise ValueError(f"{path.name}: sha and revision must be hex commit ids")
    known = {*REQUIRED_FIELDS, "entrypoint", "notes"}
    return Candidate(**{k: data[k] for k in known if k in data},
                     extra={k: v for k, v in data.items() if k not in known})


def candidates() -> list[Candidate]:
    out = []
    for path in sorted(CANDIDATES.glob("*.yaml")):
        try:
            out.append(load_candidate(path))
        except ValueError as exc:
            print(f"[arena] skipping {path.name}: {exc}", flush=True)
    return out


def by_name(name: str) -> Candidate:
    for cand in candidates():
        if cand.name == name:
            return cand
    raise SystemExit(f"[arena] no candidate named {name!r} in {CANDIDATES.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------- metrics

def all_tasks(suite: dict[str, Any] = SUITE) -> list[str]:
    return [*suite["public_tasks"], *suite["proxy_tasks"]]


def split_of(task: str, profile: str, suite: dict[str, Any] = SUITE) -> str:
    if profile == "eval":
        return "wider"
    return "public" if task in suite["public_tasks"] else "proxy"


def goal_kind(goal: dict[str, Any]) -> str:
    seat, part = str(goal.get("seat", "")), str(goal.get("part", ""))
    if goal.get("on"):
        return "through_washer" if seat.startswith("bore") else "on_bolt"
    if goal.get("pose") == "standing":
        return "standing"
    if seat == "tray":
        return "tray"
    if seat.startswith("bore"):
        return "washer_hole" if part == "washer" else "hole"
    return "pocket" if seat.startswith("hex") else "other"


_SHAPES: dict[str, str] = {}


def task_shape(task: str) -> str:
    """The task's goal shape: its single goal's kind (tray, hole, pocket, washer_hole, standing, on_bolt), or "multi"
    for two or more goals. Every shape weighs the same in the ranking: the hidden tasks' shapes are unknown."""
    if task not in _SHAPES:
        goals: list[dict[str, Any]] = []
        for folder in TASK_DIRS:
            path = folder / f"{task}.json"
            if path.is_file():
                data = json.loads(path.read_text())
                goals = data.get("goals") or (data.get("variants") or [{}])[0].get("goals") or []
                break
        _SHAPES[task] = "multi" if len(goals) > 1 else (goal_kind(goals[0]) if goals else "unknown")
    return _SHAPES[task]


def shape_balanced(rows: list[dict[str, Any]]) -> tuple[float, dict[str, dict[str, Any]]]:
    """Mean over goal shapes of each shape's mean points, and the per-shape table."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(task_shape(r["task"]), []).append(r)
    table = {s: {"n": len(rs), "completed": sum(1 for r in rs if r["success"]),
                 "mean_points": statistics.fmean(r["points"] for r in rs)} for s, rs in sorted(by.items())}
    return (statistics.fmean(v["mean_points"] for v in table.values()) if table else 0.0), table


def estimated_points(row: dict[str, Any]) -> float:
    """The judged per-rep points: 70 + Q * (5 + 10 * log2(1200 / steps)) when completed; else the runner's partial
    credit (< 15). The runner's own `score` wins when present (it is the judged number); this is the cross-check."""
    if row.get("score") is not None:
        return float(row["score"])
    if row.get("success"):
        steps = max(1, int(row.get("steps") or MAX_STEPS))
        return 70.0 + float(row.get("quality") or 0.0) * (5.0 + 10.0 * math.log2(MAX_STEPS / steps))
    return 0.0


def formula_points(row: dict[str, Any]) -> float | None:
    if not row.get("success"):
        return None
    steps = max(1, int(row.get("steps") or MAX_STEPS))
    return 70.0 + float(row.get("quality") or 0.0) * (5.0 + 10.0 * math.log2(MAX_STEPS / steps))


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(pct / 100 * len(ordered)) - 1))]


def compact(row: dict[str, Any], profile: str) -> dict[str, Any]:
    """What the arena keeps per episode (committed): enough to recompute every metric and pair with other arms."""
    act = row.get("act") or {}
    return {"task": row["task"], "seed": int(row["seed"]), "profile": profile, "success": bool(row.get("success")),
            "points": round(estimated_points(row), 3), "steps": int(row.get("steps") or MAX_STEPS),
            "quality": row.get("quality"), "limit": row.get("quality_limit"), "end": row.get("end_reason"),
            "failure": row.get("failure_code"), "clamps": _count(row.get("clamps")),
            "held": _count(row.get("held")), "protective_stop": bool(row.get("protective_stop")),
            "act_s": round(float(row.get("policy_seconds") or act.get("total_s") or 0.0), 3),
            "act_p95_ms": act.get("p95_ms"), "peaks": row.get("safety_peaks") or {}}


def _count(value: Any) -> int:
    """Total of a runner clamp record, however nested ({limit: n} or {limit: {joint: n}})."""
    if isinstance(value, dict):
        return sum(_count(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return len(value)
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else int(bool(value))


def split_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from tools.eval.gate import SAFETY_PEAK_LIMITS

    done = [r for r in rows if r["success"]]
    q = [r["quality"] for r in done if r.get("quality") is not None]
    limits = Counter(r["limit"] for r in rows if r.get("limit"))
    over = sum(1 for r in rows if any(float((r.get("peaks") or {}).get(k) or 0.0) > v
                                      for k, v in SAFETY_PEAK_LIMITS.items()))
    p95s = [r["act_p95_ms"] for r in rows if r.get("act_p95_ms") is not None]
    return {
        "n": len(rows), "completed": len(done), "completion": len(done) / len(rows) if rows else 0.0,
        "mean_points": statistics.fmean(r["points"] for r in rows) if rows else 0.0,
        "mean_q": statistics.fmean(q) if q else None,
        "limits": ", ".join(f"{k} ×{v}" for k, v in limits.most_common(2)) or "–",
        "median_steps": statistics.median(r["steps"] for r in done) if done else None,
        "median_seconds": statistics.median(r["steps"] for r in done) / 20.0 if done else None,  # 20 Hz control
        "protective_stops": sum(1 for r in rows if r.get("end") == "protective_stop" or r.get("protective_stop")),
        "policy_failures": sum(1 for r in rows if r.get("failure") in POLICY_FAILURES),
        "over_safety_peaks": over,
        "clamped_reps": sum(1 for r in rows if r.get("clamps")),
        "act_p95_ms": max(p95s) if p95s else None,  # worst episode's p95: conservative
        "act_s_max_rep": max((r["act_s"] for r in rows), default=0.0),
        "ended_by": ", ".join(f"{k} ×{v}" for k, v in Counter(
            r["end"] for r in rows if r.get("end") not in (None, "done")).most_common(2)) or "–",
    }


def summarize(episodes: list[dict[str, Any]], suite: dict[str, Any] = SUITE) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for row in episodes:
        groups[split_of(row["task"], row["profile"], suite)].append(row)
    out = {s: split_metrics(rows) for s, rows in groups.items()}
    ranked = [r for s in RANKED_SPLITS for r in groups[s]]
    out["ranked"] = split_metrics(ranked)
    out["ranked"]["raw_mean_points"] = out["ranked"]["mean_points"]
    out["ranked"]["mean_points"], out["shapes"] = shape_balanced(ranked)  # the ranking number
    out["all"] = split_metrics(episodes)
    return out


def keyed(episodes: list[dict[str, Any]]) -> dict[Key, dict[str, Any]]:
    return {(r["task"], int(r["seed"]), r["profile"]): r for r in episodes}


def ranked_keys(rows: dict[Key, dict[str, Any]], suite: dict[str, Any] = SUITE) -> set[Key]:
    return {k for k in rows if split_of(k[0], k[2], suite) in RANKED_SPLITS}


def paired_bootstrap(cand: dict[Key, dict[str, Any]], base: dict[Key, dict[str, Any]], *,
                     rounds: int = BOOTSTRAP_ROUNDS, level: float = CI_LEVEL, seed: int = 0) -> dict[str, Any]:
    """Mean (candidate - banked) points over the ranked episodes both have, with a percentile bootstrap CI that
    resamples whole tasks (seeds of one task are correlated: a skill works or it doesn't)."""
    shared = sorted(ranked_keys(cand) & ranked_keys(base))
    if not shared:
        return {"n": 0, "delta": None, "lo": None, "hi": None}
    by_task: dict[str, list[float]] = {}
    for k in shared:
        by_task.setdefault(k[0], []).append(cand[k]["points"] - base[k]["points"])
    tasks = sorted(by_task)
    strata: dict[str, list[float]] = {}  # shape -> per-task mean deltas
    for task in tasks:
        strata.setdefault(task_shape(task), []).append(statistics.fmean(by_task[task]))

    def balanced(groups: dict[str, list[float]]) -> float:
        return statistics.fmean(statistics.fmean(v) for v in groups.values())

    delta = balanced(strata)
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        means.append(balanced({s: rng.choices(v, k=len(v)) for s, v in strata.items()}))
    means.sort()
    tail = (1 - level) / 2
    lo = means[int(tail * rounds)]
    hi = means[min(rounds - 1, int((1 - tail) * rounds))]
    return {"n": len(shared), "tasks": len(tasks), "delta": delta, "lo": lo, "hi": hi}


# ---------------------------------------------------------------- results files

def result_path(cand: Candidate, image: str = "scripted") -> Path:
    root = RESULTS if image == "scripted" else RESULTS / image
    return root / f"{cand.name}.json"


def load_result(cand: Candidate, image: str | None = None) -> dict[str, Any] | None:
    for mode in IMAGES if image is None else (image,):
        path = result_path(cand, mode)
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        if (data.get("sha", "")[:7] == cand.sha[:7] and data.get("revision", "")[:7] == cand.revision[:7]
                and data.get("suite_version") == SUITE["version"] and data.get("image", "scripted") == mode):
            return data
    return None


def save_result(cand: Candidate, data: dict[str, Any]) -> None:
    image = data.get("image", "scripted")
    previous = load_result(cand, image) or {}
    official = {k: previous[k] for k in ("official", "official_id", "official_public") if k in previous}
    path = result_path(cand, image)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**official, **data}, indent=1, sort_keys=True) + "\n")


def load_banked() -> dict[str, Any] | None:
    return json.loads(BANKED.read_text()) if BANKED.is_file() else None


# ---------------------------------------------------------------- git

def git(*args: str, check: bool = True) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=check).stdout.strip()


def full_sha(cand: Candidate) -> str:
    """The candidate's commit, fetched from origin if it is not here yet."""
    sha = git("rev-parse", "--verify", "--quiet", f"{cand.sha}^{{commit}}", check=False)
    if not sha:
        git("fetch", "--quiet", "origin", cand.branch, check=False)
        sha = git("rev-parse", "--verify", "--quiet", f"{cand.sha}^{{commit}}", check=False)
    if not sha:
        raise SystemExit(f"[arena] {cand.name}: commit {cand.sha} not found (push branch {cand.branch} first)")
    return sha


def check_manifest(cand: Candidate, sha: str) -> None:
    """The commit must run the entry point the candidate claims (a PR branch cut before the manifest switch still runs
    the starter example: PR #24 at 16:03)."""
    try:
        entry = json.loads(git("show", f"{sha}:manifest.json")).get("entry_point", "")
    except (subprocess.CalledProcessError, ValueError) as exc:
        raise SystemExit(f"[arena] {cand.name}: no readable manifest.json at {sha[:10]}") from exc
    if cand.entrypoint not in ("", "example") and entry != cand.entrypoint:
        raise SystemExit(f"[arena] {cand.name}: manifest at {sha[:10]} runs {entry!r}, candidate says "
                         f"{cand.entrypoint!r} (register it with --merge-main to score the PR on top of main)")


RUNTIME_PATHS = ("policy/", "rc_sdk/", "manifest.json", "scripts/", "tests/", "tools/")


def merged_on_main(name: str, branch: str) -> str:
    """origin/main + the branch, merged in a throwaway worktree and pushed as arena/<name>: what would ship.
    Conflicts in ledgers/docs (docs/results.md, BOARD.md) take main's side; any runtime conflict stops it."""
    branches = [b for b in branch.split("+") if b]  # "a+b": several PRs merged on main in order
    git("fetch", "--quiet", "origin", "main", *branches)
    main_sha = git("rev-parse", "origin/main")
    heads = [git("rev-parse", f"origin/{b}") for b in branches]
    tmp = RUNS / "wt" / f"arena-merge-{name}"
    if tmp.exists():
        git("worktree", "remove", "--force", str(tmp), check=False)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    git("worktree", "add", "--detach", str(tmp), main_sha)
    try:
        def in_tmp(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
            return subprocess.run(["git", *args], cwd=tmp, capture_output=True, text=True, check=check)
        for b, head in zip(branches, heads):
            msg = f"[Mohamad] arena: {b} merged on main {main_sha[:7]} (scoring tree, not for merging)"
            if in_tmp("merge", "--no-ff", "--no-edit", "-m", msg, head, check=False).returncode != 0:
                conflicts = in_tmp("diff", "--name-only", "--diff-filter=U").stdout.split()
                runtime = [f for f in conflicts if f.startswith(RUNTIME_PATHS)]
                if runtime or not conflicts:
                    raise SystemExit(f"[arena] {b} conflicts in {runtime or 'the merge'}: ask the owner to rebase")
                in_tmp("checkout", "--ours", "--", *conflicts)
                in_tmp("add", "--", *conflicts)
                in_tmp("commit", "--no-edit", "-m", msg)
        merged = in_tmp("rev-parse", "HEAD").stdout.strip()
    finally:
        git("worktree", "remove", "--force", str(tmp), check=False)
    # arena/<name> is a scoring branch the arena owns: re-registering moves it (never main). Other sessions' syncs
    # can hold ref locks for a moment, so retry.
    for _ in range(3):
        out = subprocess.run(["git", "push", "--quiet", "--force", "origin", f"{merged}:refs/heads/arena/{name}"],
                             cwd=REPO_ROOT, capture_output=True, text=True)
        if out.returncode == 0:
            break
        time.sleep(5)
    else:
        raise SystemExit(f"[arena] could not push arena/{name}: {out.stderr.strip()[-300:]}")
    return merged


def on_origin(sha: str) -> list[str]:
    """Remote branches containing the commit: the judge fetches the commit from the public repo."""
    out = git("branch", "-r", "--contains", sha, check=False)
    return [line.strip() for line in out.splitlines() if line.strip() and "->" not in line]


# ---------------------------------------------------------------- eval

def evaluate(cand: Candidate, gpus: int, pairs: int = 4, shard_size: int = 8,
             image: str = "scripted") -> dict[str, Any]:
    """Score the candidate on every suite profile (cached runs reused), save the result for this image."""
    from concurrent.futures import ThreadPoolExecutor

    from tools.eval.gate import LAUNCH_GAP_S, Arm, cached_run, run_arm
    from tools.eval.run_eval import _pack_revision

    pack = _pack_revision()
    if pack != SUITE["pack"]:
        raise SystemExit(f"[arena] local pack is {pack}, suite v{SUITE['version']} needs {SUITE['pack']}")
    sha = full_sha(cand)
    check_manifest(cand, sha)
    arm = Arm(cand.name, sha, cand.revision, image)
    tasks, seeds = all_tasks(), SUITE["seeds"]
    sources: dict[str, Path] = {}
    todo = []
    for profile in SUITE["profiles"]:
        hit = cached_run(arm, tasks, seeds, profile, pack) or same_tree_run(sha, cand, tasks, seeds, profile, pack, image)
        if hit is not None and not fresh_enough(hit, image):
            print(f"[arena] {cand.name}/{profile}: ignoring {hit.name} (before the eval-image fix)", flush=True)
            hit = None
        if hit is not None and _same_weights_repo(hit, cand):
            sources[profile] = hit
            print(f"[arena] {cand.name}/{profile}: reusing {hit.relative_to(REPO_ROOT)}", flush=True)
        else:
            todo.append(profile)
    if todo:
        if image == "v13-learned":
            pairs = 1
        gpus = min(gpus, MAX_ARENA_GPUS, max_gpus(MAX_ARENA_GPUS))
        if gpus < 1:
            raise SystemExit("[arena] --gpus must be at least 1")
        workers = min(gpus, len(todo))
        per_arm = gpus // workers
        args = argparse.Namespace(per_arm_gpus=per_arm, weights_repo=cand.weights_repo, tasks=",".join(tasks),
                                  seeds=",".join(map(str, seeds)), pairs=pairs, shard_size=shard_size)
        stamp = time.strftime("%H%M%S")
        print(f"[arena] {cand.tag}: running {', '.join(todo)} ({len(tasks) * len(seeds)} episodes each, "
              f"{per_arm} GPUs each)", flush=True)
        RUNS.mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {p: pool.submit(run_arm, arm, p, f"arena{stamp}-{cand.name}-{p}", args, i * LAUNCH_GAP_S)
                       for i, p in enumerate(todo)}
            for profile, future in futures.items():
                run = future.result()
                if run is None:
                    raise SystemExit(f"[arena] {cand.name}/{profile}: Modal eval failed (see runs/*.log)")
                sources[profile] = run
    episodes, infra = [], {}
    for profile, run in sources.items():
        payload = json.loads((run / "episodes.json").read_text())
        check_renderer(payload, run)
        wanted = {(t, s) for t in tasks for s in seeds}
        rows = [r for r in payload["episodes"] if (r["task"], int(r["seed"])) in wanted]
        episodes += [compact(r, profile) for r in rows]
        infra[profile] = {"run": str(run.relative_to(REPO_ROOT)), "missing": len(wanted) - len(rows),
                          "errors": len(payload.get("errors") or []), "source": payload.get("meta", {}),
                          "policy_exception_lanes": sum(bool(POLICY_EXCEPTION.search(log))
                                                        for log in (payload.get("policy_logs") or {}).values()),
                          "renderers": payload.get("renderers"), "wall_seconds": payload.get("wall_seconds")}
    expected = len(tasks) * len(seeds) * len(SUITE["profiles"])
    data = {"name": cand.name, "owner": cand.owner, "branch": cand.branch, "sha": sha, "weights_repo":
            cand.weights_repo, "revision": cand.revision, "suite_version": SUITE["version"], "pack": pack, "image": image,
            "evaluated": time.strftime("%a %H:%M"), "expected": expected, "complete": len(episodes) >= 0.95 * expected,
            "runs": infra, "metrics": summarize(episodes), "episodes": episodes}
    save_result(cand, data)
    m = data["metrics"]["ranked"]
    print(f"[arena] {cand.name}: ranked {m['mean_points']:.2f} pts, {m['completed']}/{m['n']} done, "
          f"stops {data['metrics']['all']['protective_stops']}", flush=True)
    return data


def policy_tree(ref: str) -> str:
    """What the judge runs from a commit: the trees of policy/ and rc_sdk/ and the manifest blob."""
    out = git("rev-parse", f"{ref}:policy", f"{ref}:rc_sdk", f"{ref}:manifest.json", check=False)
    return out.replace("\n", ",") if out.count("\n") == 2 else ""


def same_tree_run(sha: str, cand: Candidate, tasks: list[str], seeds: list[int], profile: str,
                  pack: str, image: str = "scripted") -> Path | None:
    """A complete earlier run of a different commit with the identical policy tree (e.g. a BOARD-only commit)."""
    from dataclasses import replace

    from tools.eval.gate import Arm, matches

    want = policy_tree(sha)
    if not want:
        return None
    for path in sorted(RUNS.glob("*/episodes.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        commit = str(payload.get("meta", {}).get("commit", ""))
        if not commit or commit.endswith("+dirty") or policy_tree(commit) != want:
            continue
        other = git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}", check=False)
        if other and matches(payload, replace(Arm(cand.name, other, cand.revision, image)), tasks, seeds, profile, pack):
            return path.parent
    return None


def fresh_enough(run: Path, image: str = "scripted") -> bool:
    """Only scripted runs made with the fixed eval image count (SUITE["runs_after"]). The judged v13 image always had
    torchvision, so v13-learned runs are valid whenever they were made."""
    if image != "scripted":
        return True
    import datetime as dt

    cutoff = dt.datetime.strptime(SUITE["runs_after"], "%Y-%m-%d %H:%M").timestamp()
    return (run / "episodes.json").stat().st_mtime >= cutoff


def _same_weights_repo(run: Path, cand: Candidate) -> bool:
    meta = json.loads((run / "episodes.json").read_text()).get("meta", {})
    return str(meta.get("weights", "")).split("@")[0].lower() == cand.weights_repo.lower()


SOFTWARE_GL = ("llvmpipe", "softpipe", "osmesa", "swrast", "no gl")


def check_renderer(payload: dict[str, Any], run: Path) -> None:
    """Fail loudly if any container fell back to software rendering (CPU GL is ~30x slower and not what we time)."""
    names = [str(r).lower() for r in (payload.get("renderers") or [])]
    source = str(payload.get("source", "")).lower()
    if any(bad in n for n in names for bad in SOFTWARE_GL) or any(bad in source for bad in SOFTWARE_GL):
        raise SystemExit(f"[arena] {run.name}: software GL renderer {names or source}; MUJOCO_GL must be egl on GPU")


# ---------------------------------------------------------------- gate

def gate(cand: Candidate, skip_tests: bool = False, image: str = "scripted",
         arm_sweep_paths: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Pass/fail checks required for submission. Writes the verdict into the selected result."""
    result = load_result(cand, image)
    if result is None:
        raise SystemExit(f"[arena] {cand.name}: evaluate it on suite v{SUITE['version']} with --image {image} first")
    sha = full_sha(cand)
    checks: dict[str, dict[str, Any]] = {}
    tree = worktree(sha)
    checks["pytest"] = {"status": "SKIP", "detail": "--skip-tests"} if skip_tests else run_pytest(tree)
    checks["selftest"] = run_prepare(tree, cand)
    checks["ee_probe"] = run_ee_probe(tree, cand)
    checks.update(safety_checks(result))
    checks.update(arm_sweep_checks(result, arm_sweep_paths))
    checks["judged_image"] = judged_image_check(cand, sha)
    checks["on_origin"] = ({"status": "PASS", "detail": ", ".join(on_origin(sha)[:3])} if on_origin(sha) else
                           {"status": "FAIL", "detail": "commit is on no origin branch: push it"})
    failed = [k for k, v in checks.items() if v["status"] == "FAIL"]
    pending = [k for k, v in checks.items() if v["status"] == "PENDING"]
    verdict = "FAIL" if failed else ("PENDING" if pending else "PASS")
    result["gate"] = {"verdict": verdict, "failed": failed, "pending": pending, "checks": checks,
                      "at": time.strftime("%a %H:%M")}
    save_result(cand, result)
    print(f"[arena] gate {cand.name}: {verdict}" + (f" (failed: {', '.join(failed)})" if failed else ""), flush=True)
    for k, v in checks.items():
        print(f"  {k:14s} {v['status']:8s} {str(v.get('detail', ''))[:160]}", flush=True)
    return result["gate"]


def worktree(sha: str) -> Path:
    path = RUNS / "wt" / f"arena-{sha[:10]}"
    if not (path / ".git").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        git("worktree", "add", "--detach", str(path), sha)
    pack_link = path / "pack"
    if not pack_link.exists():
        pack_link.symlink_to(REPO_ROOT / "pack")  # git-ignored, never committed: tests and selftest read the pack
    return path


UV_TEST = ["uv", "run", "--no-project", "--python", "3.12", "--with", "pytest", "--with", "huggingface_hub>=1.0,<2",
           "--with", "numpy", "--with", "safetensors", "--with", "opencv-python-headless", "--with", "scipy",
           "--with", "mujoco==4.0.1", "--with", "pillow==13.0.0", "--with", "mink", "--with", "daqp",
           "--with", "qpsolvers", "--with", "torch", "--with", "torchvision", "--with", "httpx==0.28.1"]


NOISE = ("Fetching ", "it/s]", "Installed ", "Downloading", "Resolved ")


def _tail(text: str, lines: int = 3, prefer: str = "") -> str:
    """Last meaningful lines (progress bars dropped); a line starting with `prefer` wins when present."""
    keep = [line.strip() for line in text.strip().splitlines()
            if line.strip() and not any(n in line for n in NOISE)]
    chosen = [line for line in keep if prefer and line.startswith(prefer)]
    return " | ".join((chosen or keep)[-lines:])


def run_pytest(tree: Path) -> dict[str, Any]:
    proc = subprocess.run([*UV_TEST, "python", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=tree,
                          capture_output=True, text=True, timeout=1800)
    return {"status": "PASS" if proc.returncode == 0 else "FAIL", "detail": _tail(proc.stdout + proc.stderr, 2)}


def run_prepare(tree: Path, cand: Candidate) -> dict[str, Any]:
    """tools/prepare_submission.py from the candidate's tree: HF public + ungated, pull, selftest ALL PASS.
    The starter selftest's HOME_Q is stale (embodiment.py is right): that mismatch is a warning, not a fail."""
    proc = subprocess.run([*UV_TEST, "python", "tools/prepare_submission.py", cand.weights_repo, "--revision",
                           cand.revision], cwd=tree, capture_output=True, text=True, timeout=1800)
    out = proc.stdout + proc.stderr
    all_pass = any(line.strip() == "ALL PASS" for line in out.splitlines())
    warnings = [line.strip() for line in out.splitlines() if "HOME_Q" in line or line.startswith("WARNING")]
    status = "PASS" if all_pass and "FAIL:" not in out else "FAIL"
    return {"status": status, "detail": _tail(out, 2, prefer="Model revision") or _tail(out, 2),
            "warnings": warnings[:5]}


def run_ee_probe(tree: Path, cand: Candidate) -> dict[str, Any]:
    probe = REPO_ROOT / "tools" / "eval" / "ee_probe.py"
    if not probe.is_file():
        return {"status": "PENDING", "detail": "tools/eval/ee_probe.py not built yet"}
    proc = subprocess.run([*UV_TEST, "python", str(probe), "--tree", str(tree), "--weights-repo", cand.weights_repo,
                           "--revision", cand.revision], cwd=REPO_ROOT, capture_output=True, text=True, timeout=1200)
    status = "PASS" if proc.returncode == 0 else "FAIL"
    return {"status": status, "detail": _tail(proc.stdout + proc.stderr, 1, prefer="EE_PROBE")}


def arm_sweep_checks(result: dict[str, Any], paths: tuple[Path, ...]) -> dict[str, dict[str, Any]]:
    identity = {"commit": result.get("sha"), "weights_repo": result.get("weights_repo"),
                "revision": result.get("revision"), "pack": result.get("pack"), "image": "v13-learned",
                "smoke": False}
    try:
        if not paths:
            raise ValueError("supply full enforced sweep JSONL via --arm-sweep")
        if any(not identity[key] or len(identity[key]) != 40 for key in ("commit", "revision")):
            raise ValueError("arena result must carry full policy and weights SHAs")
        shards = []
        for path in paths:
            with path.open() as stream:
                meta = json.loads(next(stream, "null"))
                if not isinstance(meta, dict) or any(meta.get(k) != v for k, v in identity.items()):
                    raise ValueError(f"{path}: sweep must match policy, weights, pack and learned image (no smoke)")
                rows = [json.loads(line) for line in stream]
                if any(row.get("condition") not in meta["conditions"] for row in rows):
                    raise ValueError(f"{path}: unexpected condition")
                shards.extend(rows)
        return arm_checks(shards)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return {name: {"status": "FAIL", "detail": str(exc)} for name in ARM_CHECKS}


def safety_checks(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Absolute stop, force and exception bars, in addition to the Arena regression checks."""
    m = result["metrics"]["all"]
    banked = load_banked()
    base = (banked or {}).get("metrics", {}).get("all", {})
    rows = result["episodes"]
    stops = sum(bool(r.get("protective_stop") or r.get("end") == "protective_stop") for r in rows)
    tcp = [(r.get("peaks") or {}).get("tcp_force_n") for r in rows]
    missing_tcp = sum(not force_sample(v) for v in tcp)
    excess_tcp = sum(force_sample(v) and v >= TCP_LIMIT_N for v in tcp)
    failures = sum(bool(r.get("failure") or r.get("held") or r.get("end") in POLICY_FAILURES) for r in rows)
    runs = result.get("runs") or {}
    infra_errors = sum(run["errors"] for run in runs.values())
    policy_logs = sum(run.get("policy_exception_lanes", 0) for run in runs.values())
    missing_exception_data = (any("held" not in r for r in rows)
                              or any("policy_exception_lanes" not in run for run in runs.values())
                              or not runs)
    peaks, base_peaks = m["over_safety_peaks"], base.get("over_safety_peaks", 0)
    out = {
        "stops": {"status": "FAIL" if stops else "PASS", "detail": f"{stops} protective stops"},
        "tcp_force": {"status": "FAIL" if excess_tcp or missing_tcp else "PASS",
                      "detail": f"{excess_tcp} reps ≥150 N; {missing_tcp} missing/invalid TCP samples"},
        "exceptions": {"status": "FAIL" if failures or infra_errors or policy_logs or missing_exception_data else "PASS",
                       "detail": f"{failures} failed/held reps, {infra_errors} runner errors, "
                                 f"{policy_logs} lanes with logged exceptions; missing telemetry={missing_exception_data}"},
        "safety_peaks": {"status": "PASS" if peaks <= base_peaks else "FAIL",
                         "detail": f"{peaks} reps over force/momentum/power limits (banked {base_peaks})"},
        "act_budget": {"status": "PASS" if m["act_s_max_rep"] <= ACT_GATE_S else "FAIL",
                       "detail": f"max {m['act_s_max_rep']:.1f} s /act per rep (gate {ACT_GATE_S:.0f} s, judge "
                                 f"{ACT_BUDGET_S:.0f} s); worst-episode p95 {m['act_p95_ms']} ms"},
        "policy_failures": policy_failure_check(m, base),
        "complete": {"status": "PASS" if result.get("complete") and len(keyed(rows)) == len(rows) == result["expected"]
                     else "FAIL",
                     "detail": f"{m['n']} of {result['expected']} episodes"},
    }
    return out


def fisher_greater(a: int, n1: int, b: int, n2: int) -> float:
    """One-sided Fisher exact p-value that the first rate (a/n1) is above the second (b/n2)."""
    total, k = n1 + n2, a + b
    if n1 <= 0 or n2 <= 0:
        return 1.0
    denom = math.comb(total, k)
    return sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / denom


def policy_failure_check(m: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Reps ended by a policy timeout/crash/error/budget. The serving path stalls in ~1% of reps even for the starter
    (3 ms acts; EE #38/#93 too), so only an excess that is significant (one-sided Fisher p < 0.05) fails."""
    a, n1 = m.get("policy_failures", 0), m.get("n", 0)
    b, n2 = base.get("policy_failures", 0), base.get("n", 0)
    p = fisher_greater(a, n1, b, n2) if a > b and n2 else 1.0
    status = "FAIL" if p < FAILURE_P else ("WARN" if a > b else "PASS")
    return {"status": status, "detail": f"{a}/{n1} reps ended by policy timeout/crash/error/budget (banked {b}/{n2}; "
                                         f"excess p={p:.2f}, fails at p<{FAILURE_P})"}


def judged_image_check(cand: Candidate, sha: str, run_if_missing: bool = True) -> dict[str, Any]:
    """tools/eval/judged_image.py for this commit + weights (run on Modal if no result yet): anonymous download,
    offline load in the judged image, load time x6, /act latency, peak CPU+GPU memory."""
    found = _judged_image_result(cand, sha)
    if found is None and run_if_missing:
        proc = subprocess.run(["modal", "run", "-m", "tools.eval.judged_image", "--commit", sha, "--weights-repo",
                               cand.weights_repo, "--revision", cand.revision], cwd=REPO_ROOT, capture_output=True,
                              text=True, timeout=3600)
        found = _judged_image_result(cand, sha)
        if found is None:
            return {"status": "FAIL", "detail": "judged_image.py gave no result: " + _tail(proc.stdout + proc.stderr)}
    if found is None:
        return {"status": "PENDING", "detail": f"modal run -m tools.eval.judged_image --commit {sha[:10]} "
                                               f"--weights-repo {cand.weights_repo} --revision {cand.revision}"}
    path, data = found
    errors = data.get("errors") or []
    ok = bool(data.get("ok")) and not errors and data.get("anonymous_download_ok") and data.get("offline_ok")
    act = data.get("act") or {}
    detail = (f"load max {data.get('load_s_max')} s (x{len(data.get('load_s') or [])}), peak CPU+GPU "
              f"{data.get('peak_total_gib')} GiB, act p95 {act.get('p95_ms')} ms"
              + (f"; errors: {errors[:2]}" if errors else ""))
    out = {"status": "PASS" if ok else "FAIL", "detail": detail, "file": str(path.relative_to(REPO_ROOT)),
           "load_s_max": data.get("load_s_max"), "peak_total_gib": data.get("peak_total_gib")}
    if MEMORY_LIMIT_GIB and float(data.get("peak_total_gib") or 0) > MEMORY_LIMIT_GIB * MEMORY_MARGIN:
        out.update(status="FAIL", detail=detail + f" (over {MEMORY_MARGIN:.0%} of the {MEMORY_LIMIT_GIB} GiB limit)")
    return out


def _judged_image_result(cand: Candidate, sha: str) -> tuple[Path, dict[str, Any]] | None:
    for path in sorted(RUNS.glob("*-judged-image*/result.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        rev = str(data.get("weights_revision") or data.get("revision") or "")
        if (str(data.get("commit", ""))[:7] == sha[:7] and rev[:7] == cand.revision[:7]
                and str(data.get("weights", "")).lower() == cand.weights_repo.lower()):
            return path, data
    return None


# ---------------------------------------------------------------- leaderboard + selection

def _f(value: Any, spec: str = ".2f") -> str:
    return "–" if value is None else format(value, spec)


def board() -> str:
    banked = load_banked()
    base_rows = keyed(banked["episodes"]) if banked and banked.get("suite_version") == SUITE["version"] else {}
    rows = []
    for cand in candidates():
        res = load_result(cand)
        rows.append((cand, res))
    rows.sort(key=lambda cr: -(cr[1]["metrics"]["ranked"]["mean_points"] if cr[1] else -1))
    head = ["| # | candidate | owner | commit | weights | ranked pts (proxy+wider) | Δ vs banked [95% CI] | "
            "public: done · pts | proxy: done · pts · Q | wider: done · pts · Q | limiting | median steps (s) | "
            "stops | over peaks | clamped reps | /act p95 ms · max s/rep | load · peak mem | gate | official | notes |",
            "|" + "---|" * 20]
    lines = []
    for i, (cand, res) in enumerate(rows, 1):
        if res is None:
            lines.append(f"| {i} | {cand.name} | {cand.owner} | {cand.sha[:7]} | {cand.weights_repo.split('/')[-1]}@"
                         f"{cand.revision[:7]} | not evaluated on v{SUITE['version']} |" + " |" * 14 + f" {cand.notes} |")
            continue
        m = res["metrics"]
        ci = paired_bootstrap(keyed(res["episodes"]), base_rows) if base_rows else {"delta": None}
        delta = ("–" if ci["delta"] is None else f"{ci['delta']:+.2f} [{ci['lo']:+.2f}, {ci['hi']:+.2f}]")
        g = res.get("gate") or {}
        ji = (g.get("checks") or {}).get("judged_image", {}).get("detail", "–")
        load_mem = "–" if ji.startswith("run ") else ji.split(", act")[0]
        pub, prx, wid = m["public"], m["proxy"], m["wider"]
        lines.append(
            f"| {i} | **{cand.name}** | {cand.owner} | {res['sha'][:7]} | {cand.weights_repo.split('/')[-1]}@"
            f"{cand.revision[:7]} | **{m['ranked']['mean_points']:.2f}** | {delta} | "
            f"{pub['completed']}/{pub['n']} · {pub['mean_points']:.1f} | "
            f"{prx['completed']}/{prx['n']} · {prx['mean_points']:.1f} · {_f(prx['mean_q'])} | "
            f"{wid['completed']}/{wid['n']} · {wid['mean_points']:.1f} · {_f(wid['mean_q'])} | {m['all']['limits']} | "
            f"{_f(m['all']['median_steps'], '.0f')} ({_f(m['all']['median_seconds'], '.1f')}) | "
            f"{m['all']['protective_stops']} | {m['all']['over_safety_peaks']} | {m['all']['clamped_reps']} | "
            f"{_f(m['all']['act_p95_ms'], '.0f')} · {m['all']['act_s_max_rep']:.1f} | {load_mem} | "
            f"{g.get('verdict', 'not run')}{' (' + ', '.join(g.get('failed') or []) + ')' if g.get('failed') else ''} | "
            f"{res.get('official', '–')} | {cand.notes} |")
    banked_line = ("none yet" if not banked else
                   f"**{banked['name']}** `{banked['sha'][:7]}` + `{banked['weights_repo']}@{banked['revision'][:7]}`, "
                   f"ranked {banked['metrics']['ranked']['mean_points']:.2f} pts on suite v{banked['suite_version']}, "
                   f"official {banked.get('official', '–')}")
    gap = proxy_gap_lines()
    text = "\n".join([
        "# Arena leaderboard (the one team leaderboard)",
        "",
        f"Generated by `python -m tools.eval.arena board` at {time.strftime('%a %H:%M')} London. Register candidates "
        "in `arena/candidates/` (see `arena/README.md`); never edit this file by hand.",
        "",
        f"**Suite v{SUITE['version']}** (pack `{SUITE['pack']}`): {len(SUITE['public_tasks'])} public + "
        f"{len(SUITE['proxy_tasks'])} tasks_extra tasks × seeds {SUITE['seeds']} × profiles "
        f"{' + '.join(SUITE['profiles'])}, judged mode (1,200 steps, {ACT_BUDGET_S:.0f} s /act budget, as judged). Splits: public = "
        "public tasks, public profile; proxy = tasks_extra, public profile; wider = every task, our `eval` profile. "
        "**Ranked by shape-balanced mean judged points over proxy + wider** (each goal shape: tray, hole, pocket, "
        "washer_hole, standing, on_bolt, multi, weighs the same; v1 ranked the plain mean and over-rewarded tray). Points per rep = 70 + Q·(5 + 10·log2(1200/steps)) when "
        "completed, < 15 otherwise. Δ = paired, shape-stratified task bootstrap vs the banked best (promotion needs the CI "
        "above 0 and gate PASS).",
        "",
        f"**Banked best:** {banked_line}",
        "",
        *head, *lines,
        "",
        "## Per goal shape (proxy + wider: completed/n · mean pts)",
        "",
        *shape_lines(),
        "",
        "## Proxy vs official",
        "",
        *gap,
        "",
    ])
    LEADERBOARD.write_text(text)
    return text


def shape_lines() -> list[str]:
    rows = [(c, load_result(c)) for c in candidates()]
    rows = [(c, r) for c, r in rows if r and r["metrics"].get("shapes")]
    shapes = sorted({s for _, r in rows for s in r["metrics"]["shapes"]})
    if not rows:
        return ["–"]
    out = ["| candidate | " + " | ".join(shapes) + " |", "|---|" + "---|" * len(shapes)]
    for cand, res in sorted(rows, key=lambda cr: -cr[1]["metrics"]["ranked"]["mean_points"]):
        cells = []
        for s in shapes:
            v = res["metrics"]["shapes"].get(s)
            cells.append("–" if v is None else f"{v['completed']}/{v['n']} · {v['mean_points']:.1f}")
        out.append(f"| {cand.name} | " + " | ".join(cells) + " |")
    return out


def predicted_official(metrics: dict[str, Any]) -> float:
    """The judged total from the suite: 2 public tasks (weight 1) at the public split's mean, 4 hidden (weight 1.5)
    at the shape-balanced proxy + wider mean."""
    return (2 * metrics["public"]["mean_points"] + 6 * metrics["ranked"]["mean_points"]) / 8


def proxy_gap_lines() -> list[str]:
    rows = ["| candidate | ranked proxy pts | public split pts | predicted official | official total | official public | "
            "gap (official - predicted) | submission id |", "|---|---|---|---|---|---|---|---|"]
    for cand in candidates():
        for image in IMAGES:
            res = load_result(cand, image)
            if not res or res.get("official") is None:
                continue
            o = res["official"]
            proxy = res["metrics"]["ranked"]["mean_points"]
            pred = predicted_official(res["metrics"])
            name = cand.name if image == "scripted" else f"{cand.name} ({image})"
            rows.append(f"| {name} | {proxy:.2f} | {res['metrics']['public']['mean_points']:.2f} | {pred:.2f} | {o} | "
                        f"{res.get('official_public', '–')} | {float(o) - pred:+.2f} | {res.get('official_id', '–')} |")
    return rows if len(rows) > 2 else ["No official results recorded yet (`python -m tools.eval.arena official`)."]


def banked_baseline(banked: dict[str, Any] | None, mode: str) -> dict[str, Any] | None:
    """The banked best measured on `mode`: banked.json itself when it was recorded on that image, else the banked
    candidate's own result for that image (same commit + weights, e.g. re-scored on v13-learned), else None."""
    if not banked or banked.get("suite_version") != SUITE["version"]:
        return None
    if banked.get("image", "scripted") == mode:
        return banked
    for cand in candidates():
        if cand.sha[:7] == banked["sha"][:7] and cand.revision[:7] == banked["revision"][:7]:
            res = load_result(cand, mode)
            if res:
                return res
    return None


def decide(mode: str, banked: dict[str, Any] | None) -> dict[str, Any]:
    """One image's decision: its best gated candidate vs the banked best measured on the same image. Scripted and
    v13-learned rows are different measurements, so a decision never compares across them."""
    base = banked_baseline(banked, mode)
    decision: dict[str, Any] = {"at": time.strftime("%a %H:%M"), "suite_version": SUITE["version"], "image": mode,
                                "banked_image": (banked or {}).get("image", "scripted"),
                                "cross_image": bool(banked) and base is None,
                                "banked": banked and {k: banked[k] for k in ("name", "sha", "weights_repo", "revision")}}
    pool = []
    for cand in candidates():
        res = load_result(cand, mode)
        gate_result = (res or {}).get("gate") or {}
        checks = gate_result.get("checks", {})
        if (res and res.get("complete") and gate_result.get("verdict") == "PASS"
                and all(checks.get(name, {}).get("status") == "PASS" for name in REQUIRED_SAFETY_CHECKS)):
            pool.append((res["metrics"]["ranked"]["mean_points"], cand, res))
    if not pool:
        return {**decision, "action": "keep", "reason": f"no evaluated {mode} candidate with gate PASS"}
    pool.sort(key=lambda entry: -entry[0])
    score, cand, res = pool[0]
    if banked and res["sha"][:7] == banked["sha"][:7] and res["revision"][:7] == banked["revision"][:7]:
        return {**decision, "action": "keep", "reason": f"best gated {mode} candidate {cand.name} is the banked best"}
    base_rows = keyed(base["episodes"]) if base else {}
    ci = paired_bootstrap(keyed(res["episodes"]), base_rows) if base_rows else None
    better = ci is None or (ci["lo"] is not None and ci["lo"] > 0 and ci["delta"] >= MIN_GAIN)
    # Until the suite is calibrated against official hidden scores, hidden-proxy gains alone never promote:
    # the public split (which matched official to 0.2 pts on #114) must not get worse either.
    public_ok = (base is None or not SUITE.get("hidden_proxy_uncalibrated")
                 or res["metrics"]["public"]["mean_points"] >= base["metrics"]["public"]["mean_points"] - 1e-9)
    decision.update(candidate=cand.name, sha=res["sha"], weights_repo=cand.weights_repo, revision=cand.revision,
                    ranked_points=score, banked_points=base["metrics"]["ranked"]["mean_points"] if base else None,
                    ci=ci, on_origin=on_origin(res["sha"]))
    if banked and base is None:
        decision.update(action="blocked", reason=f"{cand.name} ({mode}): the banked best has no {mode} row; score it "
                                                  f"on {mode} first (never compared across images)")
    elif better and not public_ok:
        decision.update(action="keep", reason=f"{cand.name}: hidden-proxy gain but public split "
                        f"{res['metrics']['public']['mean_points']:.1f} < banked "
                        f"{base['metrics']['public']['mean_points']:.1f} (proxy uncalibrated: #114 hidden 0.00)")
    elif not better:
        decision.update(action="keep", reason=f"{cand.name} not better than banked by ≥ {MIN_GAIN:g} pt beyond "
                                               f"seed noise (Δ {ci['delta']:+.2f}, CI [{ci['lo']:+.2f}, {ci['hi']:+.2f}])")
    elif not decision["on_origin"]:
        decision.update(action="blocked", reason=f"{cand.name} commit is on no origin branch")
    else:
        decision.update(action="submit", reason="beats banked beyond seed noise, gate PASS")
    return decision


def select(image: str | None = None) -> dict[str, Any]:
    """Best gated candidate vs the banked best -> arena/NEXT_SUBMISSION.json, decided per image (each against the
    banked best measured on that image). Run after every gate PASS and hourly; Devin submits from it once the commit
    is on origin/main and the rolling 60-min cooldown is over."""
    banked = load_banked()
    decisions = [decide(mode, banked) for mode in ((image,) if image else IMAGES)]
    submits = [d for d in decisions if d["action"] == "submit"]
    if submits:  # the biggest gain over the banked best; with nothing banked, the highest ranked score
        decision = max(submits, key=lambda d: ((d.get("ci") or {}).get("delta") or 0.0, d["ranked_points"]))
    else:
        banked_image = (banked or {}).get("image", "scripted")
        decision = next((d for d in decisions if d["image"] == banked_image), decisions[0])
    decision["other_images"] = {d["image"]: f"{d['action']}: {d['reason']}" for d in decisions if d is not decision}
    NEXT.write_text(json.dumps(decision, indent=1) + "\n")
    print(json.dumps(decision, indent=1), flush=True)
    if decision["action"] == "submit":
        print(f"\nBOARD: @Matteo submit {decision['candidate']} {decision['sha'][:10]} "
              f"{decision['weights_repo']}@{decision['revision'][:10]}, proxy {decision['ranked_points']:.2f} vs banked "
              f"{_f(decision['banked_points'])}, Δ CI [{_f((decision['ci'] or {}).get('lo'))}, "
              f"{_f((decision['ci'] or {}).get('hi'))}], gate PASS", flush=True)
    return decision


def record_official(cand: Candidate, score: float, submission_id: str, public: float | None,
                    image: str | None = None) -> None:
    if image is None:
        handoff = json.loads(NEXT.read_text()) if NEXT.is_file() else {}
        if (handoff.get("action") == "submit" and handoff.get("candidate") == cand.name
                and handoff.get("sha", "")[:7] == cand.sha[:7] and handoff.get("revision", "")[:7] == cand.revision[:7]
                and handoff.get("weights_repo") == cand.weights_repo):
            image = handoff.get("image", "scripted")
    if image is None:
        results = [res for mode in IMAGES if (res := load_result(cand, mode)) is not None]
        if len(results) > 1:
            raise SystemExit(f"[arena] {cand.name} has results for multiple images and no matching submission "
                             "handoff; specify --image")
        res = results[0] if results else None
    else:
        res = load_result(cand, image)
    if res is None:
        raise SystemExit(f"[arena] {cand.name} has no suite v{SUITE['version']} result")
    res.update(official=score, official_id=submission_id, official_public=public)
    save_result(cand, res)
    banked = load_banked()
    if banked is None or score > float(banked.get("official") or -1):
        BANKED.write_text(json.dumps({**{k: res[k] for k in ("name", "sha", "weights_repo", "revision",
                                                              "suite_version", "metrics", "episodes")},
                                      "image": res.get("image", "scripted"),
                                      "official": score, "official_id": submission_id}, indent=1) + "\n")
        print(f"[arena] banked best is now {cand.name} (official {score})", flush=True)


def bank(cand: Candidate, official: float | None, submission_id: str, image: str | None = None) -> None:
    """Set the banked best directly (e.g. a submission scored on a path the arena didn't hand off). With results for
    more than one image, `image` is required: the banked row is the measurement of what was submitted."""
    if image is None:
        results = [res for mode in IMAGES if (res := load_result(cand, mode)) is not None]
        if len(results) > 1:
            raise SystemExit(f"[arena] {cand.name} has results for {len(results)} images; specify --image")
        res = results[0] if results else None
    else:
        res = load_result(cand, image)
    if res is None:
        raise SystemExit(f"[arena] {cand.name} has no suite v{SUITE['version']} result"
                         + (f" for image {image}" if image else ""))
    if official is not None:
        res.update(official=official, official_id=submission_id)
        save_result(cand, res)
    BANKED.write_text(json.dumps({**{k: res[k] for k in ("name", "sha", "weights_repo", "revision", "suite_version",
                                                          "metrics", "episodes")},
                                  "image": res.get("image", "scripted"),
                                  "official": official, "official_id": submission_id}, indent=1) + "\n")


def register(args: argparse.Namespace) -> Path:
    if not SAFE_NAME.match(args.name):
        raise SystemExit("name: lowercase letters, digits, . _ -")
    git("fetch", "--quiet", "origin", args.branch, check=False)
    if args.merge_main:
        sha = merged_on_main(args.name, args.branch)
        args.notes = f"{args.notes} [{args.branch} merged on main]".strip()
        args.branch = f"arena/{args.name}"
    else:
        sha = args.sha or git("rev-parse", f"origin/{args.branch}", check=False) or git("rev-parse", args.branch)
    revision = args.revision
    if not SHA.fullmatch(revision) or len(revision) < 40:
        try:
            from huggingface_hub import HfApi

            revision = HfApi().model_info(args.weights_repo, revision=revision).sha
        except Exception as exc:  # noqa: BLE001 - dev tool: say why and stop
            raise SystemExit(f"could not resolve {args.weights_repo}@{revision}: {exc}") from exc
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    path = CANDIDATES / f"{args.name}.yaml"
    path.write_text("\n".join([f"name: {args.name}", f"owner: {args.owner}", f"branch: {args.branch}", f"sha: {sha}",
                               f"weights_repo: {args.weights_repo}", f"revision: {revision}",
                               f"entrypoint: {args.entrypoint}", f"notes: {args.notes}", ""]))
    print(f"[arena] registered {path.relative_to(REPO_ROOT)}: {sha[:10]} + {args.weights_repo}@{revision[:10]}")
    return path


def status_lines() -> list[str]:
    out = []
    for cand in candidates():
        res = load_result(cand)
        state = "new" if res is None else (f"{res['metrics']['ranked']['mean_points']:.2f} pts, gate "
                                           f"{(res.get('gate') or {}).get('verdict', 'not run')}")
        out.append(f"{cand.name:28s} {cand.owner:8s} {cand.sha[:7]} {cand.weights_repo}@{cand.revision[:7]}  {state}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.eval.arena", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    reg = sub.add_parser("register")
    reg.add_argument("--name", required=True)
    reg.add_argument("--owner", required=True)
    reg.add_argument("--branch", default="main")
    reg.add_argument("--sha", default="")
    reg.add_argument("--weights-repo", default="JobSeekers/rc-policy-weights")
    reg.add_argument("--revision", required=True)
    reg.add_argument("--entrypoint", default="policy.entry:TeamPolicy")
    reg.add_argument("--notes", default="")
    reg.add_argument("--merge-main", action="store_true",
                     help="score the branch merged onto origin/main (pushed as arena/<name>): what would be submitted")
    ev = sub.add_parser("eval")
    ev.add_argument("names", nargs="*")
    ev.add_argument("--gpus", type=int, default=min(MAX_ARENA_GPUS, max_gpus(MAX_ARENA_GPUS)))
    ev.add_argument("--image", choices=IMAGES, default="scripted",
                    help="v13-learned uses the judged v13 policy dependencies and one policy per GPU")
    gt = sub.add_parser("gate")
    gt.add_argument("name")
    gt.add_argument("--skip-tests", action="store_true")
    gt.add_argument("--image", choices=IMAGES, default="scripted")
    gt.add_argument("--arm-sweep", type=Path, action="append", default=[], metavar="FILE",
                    help="full learned-image sweep JSONL for this policy and weights; repeat for split runs")
    sub.add_parser("board")
    sel = sub.add_parser("select")
    sel.add_argument("--image", choices=IMAGES, help="restrict selection to this image (default: all images)")
    of = sub.add_parser("official")
    of.add_argument("name")
    of.add_argument("--score", type=float, required=True)
    of.add_argument("--id", required=True)
    of.add_argument("--public", type=float, default=None)
    of.add_argument("--image", choices=IMAGES)
    bk = sub.add_parser("bank")
    bk.add_argument("name")
    bk.add_argument("--official", type=float, default=None)
    bk.add_argument("--id", default="")
    bk.add_argument("--image", choices=IMAGES, help="required when the candidate has results for several images")
    cy = sub.add_parser("cycle")
    cy.add_argument("--gpus", type=int, default=min(MAX_ARENA_GPUS, max_gpus(MAX_ARENA_GPUS)))
    args = ap.parse_args(argv)

    if args.cmd == "list":
        print("\n".join(status_lines()) or "no candidates registered")
    elif args.cmd == "register":
        register(args)
    elif args.cmd == "eval":
        for cand in [by_name(n) for n in args.names] or [c for c in candidates() if load_result(c, args.image) is None]:
            evaluate(cand, args.gpus, image=args.image)
        board()
    elif args.cmd == "gate":
        cand = by_name(args.name)
        verdict = gate(cand, skip_tests=args.skip_tests, image=args.image,
                       arm_sweep_paths=tuple(args.arm_sweep))["verdict"]
        board()
        handoff = json.loads(NEXT.read_text()) if NEXT.is_file() else {}
        if verdict == "PASS" or (handoff.get("candidate"), handoff.get("image")) == (cand.name, args.image):
            select(image=args.image)
    elif args.cmd == "board":
        print(board())
    elif args.cmd == "select":
        select(image=args.image)
    elif args.cmd == "official":
        record_official(by_name(args.name), args.score, args.id, args.public, image=args.image)
        board()
    elif args.cmd == "bank":
        bank(by_name(args.name), args.official, args.id, image=args.image)
        board()
    elif args.cmd == "cycle":
        fresh = [c for c in candidates() if load_result(c) is None]
        print(f"[arena] cycle: {len(fresh)} new candidate(s): {', '.join(c.name for c in fresh) or 'none'}")
        for cand in fresh:
            try:
                evaluate(cand, args.gpus)
            except SystemExit as exc:
                print(f"[arena] {cand.name}: {exc}", flush=True)
        board()
    return 0


if __name__ == "__main__":
    sys.exit(main())
