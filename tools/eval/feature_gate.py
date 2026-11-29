"""Paired feature-evaluation gate for small controller/policy changes.

Compare one baseline run with one or more candidate runs saved as ``episodes.json`` without treating every episode as
independent. Episodes are paired by ``(task, seed, profile)``; bootstrap intervals resample whole tasks because seeds of
one task are correlated. The tool reports evidence, not a submission decision:

    python -m tools.eval.feature_gate compare \
        --baseline runs/0900-base/episodes.json \
        --candidate shorter-relook=runs/0910-short/episodes.json \
        --candidate combined=runs/0920-combined/episodes.json \
        --out runs/feature-gate

Use ``seed-plan`` before launching screening/final runs. The defaults are the team's current screening/final proposal;
the command scans local ``runs/`` and warns when those seeds have already been used there.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import math

from tools.eval.gate import ACT_BUDGET_S, SAFETY_PEAK_LIMITS
from tools.eval.shards import default_tasks, parse_seeds, planned_cost_usd

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "runs"
BOOTSTRAP_ROUNDS = 2000
SCREENING_SEEDS = tuple(range(200, 210))
FINAL_SEEDS = tuple(range(300, 320))

Key = tuple[str, int, str]
Metric = str


@dataclass(frozen=True)
class Episode:
    key: Key
    success: bool
    points: float
    quality: float | None
    steps: int
    end: str | None
    act_s: float
    peaks: dict[str, float]
    failure: str | None


@dataclass(frozen=True)
class Run:
    name: str
    path: Path
    episodes: dict[Key, Episode]
    pack: str | None
    image: str | None
    room: str | None
    commit: str | None
    weights: str | None
    act_budget_s: float | None
    max_steps: int | None
    scene_trace: bool
    privileged: bool
    contact_tested: bool
    planned: frozenset[Key] | None = None


@dataclass(frozen=True)
class MetricSummary:
    n: int
    tasks: int
    delta: float | None
    lo: float | None
    hi: float | None


def _first(row: dict[str, Any], *names: str, default: Any = None) -> Any:
    return next((row[name] for name in names if row.get(name) is not None), default)


def episode_key(task: str, seed: int, profile: str, room: str | None) -> Key:
    return str(task), int(seed), f"{profile} room:{room}" if room else profile


def normalize(row: dict[str, Any], default_profile: str | None, default_room: str | None = None) -> Episode:
    peaks = row.get("safety_peaks") or row.get("peaks") or {}
    return Episode(
        key=episode_key(row["task"], row["seed"], str(row.get("profile") or default_profile or "unknown"),
                        row.get("room") or default_room),
        success=bool(row.get("success")),
        points=float(_first(row, "score", "points", default=0.0) or 0.0),
        quality=float(row["quality"]) if row.get("quality") is not None else None,
        steps=int(row.get("steps") or 0),
        end=_first(row, "end_reason", "end"),
        act_s=float(_first(row, "policy_seconds", "act_s", default=0.0) or 0.0),
        peaks={str(k): float(v) for k, v in peaks.items() if isinstance(v, (int, float))},
        failure=row.get("failure_code") or row.get("failure"),
    )


FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def full_commit(raw: str | None) -> str | None:
    """Expand a short commit when the object is available locally; keep `+dirty` visible for validation."""
    if not raw:
        return None
    raw = str(raw)
    if FULL_SHA.match(raw) or "+dirty" in raw:
        return raw
    if re.fullmatch(r"[0-9a-f]{7,39}", raw):
        out = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{raw}^{{commit}}"], cwd=REPO_ROOT,
                             capture_output=True, text=True)
        return out.stdout.strip() or raw
    return raw


def planned_keys(config: dict[str, Any]) -> frozenset[Key] | None:
    tasks, seeds, profile = config.get("tasks"), config.get("seeds"), config.get("profile")
    if not isinstance(tasks, list) or not isinstance(seeds, list) or not profile:
        return None
    return frozenset(episode_key(task, seed, profile, config.get("room")) for task in tasks for seed in seeds)


def load_run(path: Path, name: str) -> Run:
    payload = json.loads(path.read_text())
    config = payload.get("config") or {}
    meta = payload.get("meta") or {}
    default_profile = config.get("profile")
    episodes = {}
    for row in payload.get("episodes") or []:
        ep = normalize(row, default_profile, config.get("room"))
        episodes[ep.key] = ep
    weight_shas = payload.get("weights_sha") or []
    revision = str(payload.get("revision") or (sorted(weight_shas)[0] if weight_shas else ""))
    weights = str(meta.get("weights") or payload.get("weights_repo") or "")
    if revision:
        repo = weights.rsplit("@", 1)[0] if "@" in weights else weights
        weights = f"{repo}@{revision}" if repo else revision
    return Run(
        name=name,
        path=path,
        episodes=episodes,
        pack=meta.get("pack") or payload.get("pack"),
        image=meta.get("image") or payload.get("image"),
        room=str(config.get("room") or "default"),
        commit=full_commit(meta.get("commit") or payload.get("sha")),
        weights=weights or None,
        act_budget_s=(float(config["act_budget_s"]) if config.get("act_budget_s") is not None else None),
        max_steps=(int(config["max_steps"]) if config.get("max_steps") is not None else None),
        scene_trace=bool(config.get("scene_trace") or payload.get("scene_trace") or False),
        privileged=bool(config.get("privileged") or payload.get("privileged") or False),
        contact_tested=bool(payload.get("contact") or payload.get("contact_gate") or payload.get("enforced_contact")),
        planned=planned_keys(config),
    )


def parse_labeled(value: str) -> tuple[str, Path]:
    label, sep, raw = value.partition("=")
    if not sep or not label or not raw:
        raise argparse.ArgumentTypeError("use NAME=PATH")
    return label, Path(raw)


def tasks_for(keys: Iterable[Key]) -> list[str]:
    return sorted({key[0] for key in keys})


def clustered_ci(values_by_key: dict[Key, float], *, rounds: int = BOOTSTRAP_ROUNDS,
                 seed: int = 0) -> MetricSummary:
    """Mean paired difference with a bootstrap CI that resamples whole tasks, not individual episodes."""
    keys = sorted(values_by_key)
    if not keys:
        return MetricSummary(0, 0, None, None, None)
    by_task: dict[str, list[float]] = {}
    for key in keys:
        by_task.setdefault(key[0], []).append(values_by_key[key])
    task_names = sorted(by_task)

    def mean_of(tasks: list[str]) -> float:
        # Macro task mean: every represented task has the same weight even when missing/episodic infra loss leaves
        # different numbers of paired seeds. Within one task its paired episodes are averaged first.
        return statistics.fmean(statistics.fmean(by_task[task]) for task in tasks)

    delta = mean_of(task_names)
    rng = random.Random(seed)
    means = sorted(mean_of(rng.choices(task_names, k=len(task_names))) for _ in range(rounds))
    return MetricSummary(len(keys), len(task_names), delta,
                         means[int(0.025 * rounds)], means[min(rounds - 1, int(0.975 * rounds))])


def _diffs(shared: list[Key], cand: dict[Key, Episode], base: dict[Key, Episode], metric: Metric) -> dict[Key, float]:
    out: dict[Key, float] = {}
    for key in shared:
        c, b = cand[key], base[key]
        if metric == "points":
            out[key] = c.points - b.points
        elif metric == "completion":
            out[key] = float(c.success) - float(b.success)
        elif metric == "quality" and c.success and b.success and c.quality is not None and b.quality is not None:
            out[key] = c.quality - b.quality
        elif metric == "steps" and c.success and b.success:
            out[key] = float(c.steps - b.steps)  # negative is better
    return out


def stopped(ep: Episode) -> bool:
    return ep.end == "protective_stop"


def over_peaks(ep: Episode) -> bool:
    return any(ep.peaks.get(name, 0.0) > limit for name, limit in SAFETY_PEAK_LIMITS.items())


def over_budget(ep: Episode, limit: float | None) -> bool:
    budget = min(limit, ACT_BUDGET_S) if limit is not None else ACT_BUDGET_S
    return ep.end == "act_budget_exceeded" or ep.act_s >= budget


def coverage_delta(run: Run) -> tuple[int, int]:
    if run.planned is None:
        return 0, 0
    return len(run.planned - run.episodes.keys()), len(run.episodes.keys() - run.planned)


def compare_runs(candidate: Run, baseline: Run) -> dict[str, Any]:
    shared = sorted(set(candidate.episodes) & set(baseline.episodes))
    only_cand = sorted(set(candidate.episodes) - set(baseline.episodes))
    only_base = sorted(set(baseline.episodes) - set(candidate.episodes))
    points = clustered_ci(_diffs(shared, candidate.episodes, baseline.episodes, "points"))
    completion = clustered_ci(_diffs(shared, candidate.episodes, baseline.episodes, "completion"))
    quality = clustered_ci(_diffs(shared, candidate.episodes, baseline.episodes, "quality"))
    steps = clustered_ci(_diffs(shared, candidate.episodes, baseline.episodes, "steps"))
    gains = [key for key in shared if candidate.episodes[key].success and not baseline.episodes[key].success]
    losses = [key for key in shared if baseline.episodes[key].success and not candidate.episodes[key].success]
    new_stops = [key for key in shared if stopped(candidate.episodes[key]) and not stopped(baseline.episodes[key])]
    new_peaks = [key for key in shared
                 if over_peaks(candidate.episodes[key]) and not over_peaks(baseline.episodes[key])]
    act_overruns = sum(over_budget(ep, candidate.act_budget_s) for ep in candidate.episodes.values())
    policy_failures = sum(bool(ep.failure) for ep in candidate.episodes.values())
    baseline_act_overruns = sum(over_budget(ep, baseline.act_budget_s) for ep in baseline.episodes.values())
    baseline_policy_failures = sum(bool(ep.failure) for ep in baseline.episodes.values())
    missing_candidate, unexpected_candidate = coverage_delta(candidate)
    missing_baseline, unexpected_baseline = coverage_delta(baseline)

    per_task = []
    for task in tasks_for(shared):
        keys = [key for key in shared if key[0] == task]
        c_eps = [candidate.episodes[key] for key in keys]
        b_eps = [baseline.episodes[key] for key in keys]
        both_done = [(candidate.episodes[key], baseline.episodes[key]) for key in keys
                     if candidate.episodes[key].success and baseline.episodes[key].success]
        q_pairs = [(c, b) for c, b in both_done if c.quality is not None and b.quality is not None]
        per_task.append({
            "task": task, "episodes": len(keys),
            "points_delta": statistics.fmean(c.points - b.points for c, b in zip(c_eps, b_eps)),
            "completed": f"{sum(c.success for c in c_eps)}/{sum(b.success for b in b_eps)}",
            "completion_delta": statistics.fmean(float(c.success) - float(b.success) for c, b in zip(c_eps, b_eps)),
            "quality_delta": statistics.fmean(c.quality - b.quality for c, b in q_pairs) if q_pairs else None,
            "steps_delta": statistics.fmean(c.steps - b.steps for c, b in both_done) if both_done else None,
            "gained": sum(1 for key in keys if key in gains),
            "lost": sum(1 for key in keys if key in losses),
        })

    if new_stops or new_peaks:
        evidence = "safety_regression"
    elif (only_cand or only_base or act_overruns or policy_failures or baseline_act_overruns
          or baseline_policy_failures):
        evidence = "incomplete_or_failed"
    elif losses:
        evidence = "mixed_completion_loss"
    elif missing_candidate or missing_baseline or unexpected_candidate or unexpected_baseline:
        evidence = "incomplete_or_failed"
    elif points.delta is not None and points.delta > 0:
        evidence = "positive_unvalidated"
    elif points.delta is not None and points.delta < 0:
        evidence = "negative"
    else:
        evidence = "unproven"

    return {
        "candidate": candidate.name,
        "evidence": evidence,
        "shared_episodes": len(shared),
        "only_candidate": len(only_cand),
        "only_baseline": len(only_base),
        "missing_candidate": missing_candidate,
        "missing_baseline": missing_baseline,
        "unexpected_candidate": unexpected_candidate,
        "unexpected_baseline": unexpected_baseline,
        "points": asdict(points),
        "completion": asdict(completion),
        "quality_jointly_completed": asdict(quality),
        "steps_jointly_completed": asdict(steps),
        "gained_completions": len(gains),
        "lost_completions": len(losses),
        "gain_examples": [list(key) for key in gains[:10]],
        "loss_examples": [list(key) for key in losses[:10]],
        "new_protective_stops": len(new_stops),
        "new_over_safety_peaks": len(new_peaks),
        "act_overruns": act_overruns,
        "policy_failures": policy_failures,
        "baseline_act_overruns": baseline_act_overruns,
        "baseline_policy_failures": baseline_policy_failures,
        "per_task": per_task,
    }


def validate_runs(runs: list[Run]) -> list[str]:
    """Hard compatibility/identity errors. A comparison with missing or inconsistent run identity is refused."""
    errors: list[str] = []
    for field in ("pack", "image", "room"):
        values = {getattr(run, field) or "unknown" for run in runs}
        if "unknown" in values:
            errors.append(f"unknown {field}: " + ", ".join(f"{run.name}={getattr(run, field) or 'unknown'}"
                                                            for run in runs))
        elif len(values) > 1:
            errors.append(f"{field} differs: " + ", ".join(f"{run.name}={getattr(run, field)}" for run in runs))
    for run in runs:
        if not run.commit or "+dirty" in run.commit or not FULL_SHA.match(run.commit):
            errors.append(f"{run.name}: exact clean full commit required, got {run.commit or 'missing'}")
        revision = run.weights.rsplit("@", 1)[-1] if run.weights and "@" in run.weights else ""
        if not run.weights or not FULL_SHA.match(revision):
            errors.append(f"{run.name}: weights repo plus full 40-character revision required, "
                          f"got {run.weights or 'missing'}")
    base = runs[0]
    for run in runs[1:]:
        for field in ("act_budget_s", "max_steps", "scene_trace", "privileged"):
            left, right = getattr(base, field), getattr(run, field)
            if left != right and (field == "max_steps" or (left is not None and right is not None)):
                errors.append(f"run setting {field} differs: {base.name}={left}, {run.name}={right}")
    return errors


def _fmt(value: float | None, digits: int = 2, signed: bool = True) -> str:
    if value is None:
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def markdown_report(baseline: Run, comparisons: list[dict[str, Any]], warnings: list[str]) -> str:
    lines = ["# Feature evaluation gate", "",
             f"Baseline `{baseline.name}`: `{baseline.path}`; commit `{baseline.commit or '?'}`; weights "
             f"`{baseline.weights or '?'}`; pack `{baseline.pack or '?'}`; image `{baseline.image or '?'}`; "
             f"room `{baseline.room or '?'}`.", "",
             "Points/completion deltas here are **macro task means**: each task has equal weight. The pre-submit "
             "`gate.py` instead reports episode-weighted paired means while resampling whole tasks for its CI; do "
             "not compare the two tools' mean deltas as if they were the same estimand.", "",
             "Safety limits checked in episodes: protective stops plus peaks over "
             f"tcp_force {SAFETY_PEAK_LIMITS['tcp_force_n']:.0f} N, momentum "
             f"{SAFETY_PEAK_LIMITS['momentum_kg_m_s']:.0f} kg m/s and power {SAFETY_PEAK_LIMITS['power_w']:.0f} W. "
             + ("Contact probe results are included." if baseline.contact_tested else
                "Contact probe results are not in these episode files: **contact not tested**."), ""]
    if warnings:
        lines += ["**Metadata warnings**"] + [f"- {warning}" for warning in warnings] + [""]
    lines += ["Evidence labels are descriptive, not submission approval. `positive_unvalidated` means a positive "
              "paired mean with no observed completion loss, missing episodes, policy failures, /act overruns or "
              "new safety regression in these runs; it still needs the agreed final-seed, public, contact and "
              "pre-submission checks.", "",
              "| candidate | evidence | paired episodes | points Δ [task bootstrap CI] | completion Δ | "
              "Q Δ (both done) | steps Δ (both done) | gained/lost | new stops/peaks | /act overruns cand/base | "
              "policy failures cand/base | planned missing cand/base | unplanned cand/base |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for comp in comparisons:
        p, c, q, s = (comp["points"], comp["completion"], comp["quality_jointly_completed"],
                      comp["steps_jointly_completed"])
        lines.append(
            f"| {comp['candidate']} | {comp['evidence']} | {comp['shared_episodes']} | {_fmt(p['delta'])} "
            f"[{_fmt(p['lo'])}, {_fmt(p['hi'])}] | {_fmt(c['delta'], 3)} | {_fmt(q['delta'], 3)} | "
            f"{_fmt(s['delta'], 1)} | {comp['gained_completions']}/{comp['lost_completions']} | "
            f"{comp['new_protective_stops']}/{comp['new_over_safety_peaks']} | "
            f"{comp['act_overruns']}/{comp['baseline_act_overruns']} | "
            f"{comp['policy_failures']}/{comp['baseline_policy_failures']} | "
            f"{comp['missing_candidate']}/{comp['missing_baseline']} | "
            f"{comp['unexpected_candidate']}/{comp['unexpected_baseline']} |")
    for comp in comparisons:
        lines += ["", f"## {comp['candidate']} by task", "",
                  "| task | episodes | points Δ | completion Δ | completed cand/base | Q Δ both done | "
                  "steps Δ both done | gained | lost |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for row in comp["per_task"]:
            lines.append(f"| {row['task']} | {row['episodes']} | {_fmt(row['points_delta'])} | "
                         f"{_fmt(row['completion_delta'], 3)} | {row['completed']} | {_fmt(row['quality_delta'], 3)} | "
                         f"{_fmt(row['steps_delta'], 1)} | {row['gained']} | {row['lost']} |")
        if comp["loss_examples"]:
            lines += ["", "Lost completions: " + ", ".join("/".join(map(str, key)) for key in comp["loss_examples"])]
    return "\n".join(lines) + "\n"


def compare_command(args: argparse.Namespace) -> int:
    baseline_path = Path(args.baseline)
    baseline = load_run(baseline_path, args.baseline_name)
    candidates = [load_run(path, label) for label, path in args.candidate]
    runs = [baseline, *candidates]
    errors = validate_runs(runs)
    if errors:
        raise SystemExit("refusing feature comparison:\n- " + "\n- ".join(errors))
    warnings: list[str] = []
    comparisons = [compare_runs(candidate, baseline) for candidate in candidates]
    out_dir = Path(args.out) if args.out else RUNS / f"{time.strftime('%H%M')}-feature-gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"baseline": {"name": baseline.name, "path": str(baseline_path), "commit": baseline.commit,
                            "weights": baseline.weights, "pack": baseline.pack, "image": baseline.image},
               "candidates": [{"name": run.name, "path": str(run.path), "commit": run.commit,
                               "weights": run.weights, "pack": run.pack, "image": run.image, "room": run.room,
                               "act_budget_s": run.act_budget_s, "max_steps": run.max_steps,
                               "scene_trace": run.scene_trace, "privileged": run.privileged,
                               "contact_tested": run.contact_tested} for run in candidates],
               "warnings": warnings, "comparisons": comparisons,
               "statistics": "feature_gate macro task means; gate.py episode-weighted paired means"}
    (out_dir / "feature_gate.json").write_text(json.dumps(payload, indent=1) + "\n")
    report = markdown_report(baseline, comparisons, warnings)
    (out_dir / "report.md").write_text(report)
    print(report)
    print(f"saved {out_dir}/feature_gate.json and report.md")
    return 0


def seed_usage(seed_spec: str | None = None) -> dict[int, list[str]]:
    wanted_seeds = set(parse_seeds(seed_spec)) if seed_spec else None
    usage: dict[int, list[str]] = {}
    for path in sorted(RUNS.glob("*/episodes.json")):
        try:
            payload = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        config = payload.get("config") or {}
        for seed in config.get("seeds") or []:
            seed = int(seed)
            if wanted_seeds is None or seed in wanted_seeds:
                usage.setdefault(seed, []).append(path.parent.name)
    return usage


def exact_seed_spec(seeds: list[int]) -> str:
    """Comma/range text for exactly these seeds, compressing only contiguous runs."""
    if not seeds:
        raise ValueError("need at least one seed")
    parts: list[str] = []
    start = prev = seeds[0]
    for seed in seeds[1:] + [None]:  # type: ignore[list-item]
        if seed == prev + 1:
            prev = seed
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = seed
    return ",".join(parts)


def seed_plan_command(args: argparse.Namespace) -> int:
    screening = parse_seeds(args.screening)
    final = parse_seeds(args.final)
    overlap = sorted(set(screening) & set(final))
    if overlap:
        raise SystemExit(f"screening and final seeds overlap: {overlap}")
    usage = seed_usage(args.check_used)
    lines = [f"screening seeds: {exact_seed_spec(screening)} ({len(screening)})",
             f"final seeds: {exact_seed_spec(final)} ({len(final)})",
             "Use screening for feature selection; use final once per finalist. Do not tune on final seeds."]
    for label, seeds in (("screening", screening), ("final", final)):
        used = {seed: usage.get(seed, []) for seed in seeds if seed in usage}
        if used:
            lines.append(f"WARNING: {label} seeds already appear in local runs: " +
                         ", ".join(f"{seed} ({len(paths)} runs)" for seed, paths in sorted(used.items())))
        else:
            lines.append(f"{label.capitalize()} seeds do not appear in local runs/ metadata.")
    screening_spec = exact_seed_spec(screening)
    final_spec = exact_seed_spec(final)
    screening_cmd = ("  python -m tools.eval.gate --baseline-commit <base sha> --baseline-revision <base weights> "
                     f"--candidate-revision <candidate weights> --seeds {screening_spec} --profiles public,eval")
    final_cmd = ("  python -m tools.eval.gate --baseline-commit <base sha> --baseline-revision <base weights> "
                 f"--candidate-revision <candidate weights> --seeds {final_spec} --profiles public,eval")
    # The gate launches one modal_eval per profile, so the budget is per arm/profile, not for the whole validation.
    final_cost = planned_cost_usd(len(default_tasks()) * len(final))
    final_budget = math.ceil(final_cost * 2) / 2
    if final_cost > 5.0:
        final_cmd += f" --budget-usd {final_budget:.1f}"
        lines.append(f"NOTE: each uncached finalist arm/profile plans about ${final_cost:.2f}; "
                     "register the total cost on BOARD before launching.")
    lines += ["", "Example screening launches (one per exact candidate commit + weights):", screening_cmd,
              "", "Finalist validation:", final_cmd]
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools.eval.feature_gate", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    compare = sub.add_parser("compare", help="compare saved baseline/candidate episodes.json runs")
    compare.add_argument("--baseline", required=True)
    compare.add_argument("--baseline-name", default="baseline")
    compare.add_argument("--candidate", required=True, action="append", type=parse_labeled,
                         help="NAME=PATH; repeat for separate changes and combinations")
    compare.add_argument("--out")
    compare.set_defaults(func=compare_command)

    seeds = sub.add_parser("seed-plan", help="print/check the screening/final seed plan")
    seeds.add_argument("--screening", default=f"{SCREENING_SEEDS[0]}-{SCREENING_SEEDS[-1]}")
    seeds.add_argument("--final", default=f"{FINAL_SEEDS[0]}-{FINAL_SEEDS[-1]}")
    seeds.add_argument("--check-used", help="seed spec to scan in local runs/, instead of the plan seeds")
    seeds.set_defaults(func=seed_plan_command)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
