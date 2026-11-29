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
import statistics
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


@dataclass(frozen=True)
class MetricSummary:
    n: int
    tasks: int
    delta: float | None
    lo: float | None
    hi: float | None


def _first(row: dict[str, Any], *names: str, default: Any = None) -> Any:
    return next((row[name] for name in names if row.get(name) is not None), default)


def normalize(row: dict[str, Any], default_profile: str | None, default_room: str | None = None) -> Episode:
    profile = str(row.get("profile") or default_profile or "unknown")
    room = row.get("room") or default_room
    if room:
        profile = f"{profile} room:{room}"
    peaks = row.get("safety_peaks") or row.get("peaks") or {}
    return Episode(
        key=(str(row["task"]), int(row["seed"]), profile),
        success=bool(row.get("success")),
        points=float(_first(row, "score", "points", default=0.0) or 0.0),
        quality=float(row["quality"]) if row.get("quality") is not None else None,
        steps=int(row.get("steps") or 0),
        end=_first(row, "end_reason", "end"),
        act_s=float(_first(row, "policy_seconds", "act_s", default=0.0) or 0.0),
        peaks={str(k): float(v) for k, v in peaks.items() if isinstance(v, (int, float))},
        failure=row.get("failure_code") or row.get("failure"),
    )


def load_run(path: Path, name: str) -> Run:
    payload = json.loads(path.read_text())
    config = payload.get("config") or {}
    meta = payload.get("meta") or {}
    default_profile = config.get("profile")
    episodes = {}
    for row in payload.get("episodes") or []:
        ep = normalize(row, default_profile, config.get("room"))
        episodes[ep.key] = ep
    weights = meta.get("weights") or payload.get("weights_repo") or ""
    revision = payload.get("revision") or ""
    weight_shas = payload.get("weights_sha") or []
    if weight_shas and weights and "@" in str(weights):
        weights = str(weights).rsplit("@", 1)[0] + "@" + str(sorted(weight_shas)[0])
    elif weight_shas and not revision:
        revision = str(sorted(weight_shas)[0])
    if revision and str(revision) not in str(weights):
        weights = f"{weights}@{revision}" if weights else str(revision)
    return Run(
        name=name,
        path=path,
        episodes=episodes,
        pack=meta.get("pack") or payload.get("pack"),
        image=meta.get("image") or payload.get("image"),
        room=config.get("room"),
        commit=meta.get("commit") or payload.get("sha"),
        weights=str(weights) if weights else None,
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


def over_budget(ep: Episode) -> bool:
    return ep.end == "act_budget_exceeded" or ep.act_s >= ACT_BUDGET_S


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
    act_overruns = [key for key in shared if over_budget(candidate.episodes[key])]
    policy_failures = [key for key in shared if candidate.episodes[key].failure]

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
    elif losses:
        evidence = "mixed_completion_loss"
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
        "act_overruns": len(act_overruns),
        "policy_failures": len(policy_failures),
        "per_task": per_task,
    }


def metadata_warnings(runs: list[Run]) -> list[str]:
    warnings: list[str] = []
    for field in ("pack", "image", "room"):
        values = {(getattr(run, field) or "unknown") for run in runs}
        if len(values) > 1:
            warnings.append(f"{field} differs: " + ", ".join(f"{run.name}={getattr(run, field) or 'unknown'}"
                                                             for run in runs))
    return warnings


def _fmt(value: float | None, digits: int = 2, signed: bool = True) -> str:
    if value is None:
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def markdown_report(baseline: Run, comparisons: list[dict[str, Any]], warnings: list[str]) -> str:
    lines = ["# Feature evaluation gate", "",
             f"Baseline `{baseline.name}`: `{baseline.path}`; commit `{baseline.commit or '?'}`; weights "
             f"`{baseline.weights or '?'}`; pack `{baseline.pack or '?'}`; image `{baseline.image or '?'}`.", ""]
    if warnings:
        lines += ["**Metadata warnings**"] + [f"- {warning}" for warning in warnings] + [""]
    lines += ["Evidence labels are descriptive, not submission approval. `positive_unvalidated` means a positive "
              "paired mean with no observed completion loss or new safety regression in these runs; it still needs "
              "the agreed final-seed, public, contact and pre-submission checks.", "",
              "| candidate | evidence | paired episodes | points Δ [task bootstrap CI] | completion Δ | "
              "Q Δ (both done) | steps Δ (both done) | gained/lost | new stops/peaks | /act overruns |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for comp in comparisons:
        p, c, q, s = (comp["points"], comp["completion"], comp["quality_jointly_completed"],
                      comp["steps_jointly_completed"])
        lines.append(
            f"| {comp['candidate']} | {comp['evidence']} | {comp['shared_episodes']} | {_fmt(p['delta'])} "
            f"[{_fmt(p['lo'])}, {_fmt(p['hi'])}] | {_fmt(c['delta'], 3)} | {_fmt(q['delta'], 3)} | "
            f"{_fmt(s['delta'], 1)} | {comp['gained_completions']}/{comp['lost_completions']} | "
            f"{comp['new_protective_stops']}/{comp['new_over_safety_peaks']} | {comp['act_overruns']} |")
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
    warnings = metadata_warnings([baseline, *candidates])
    comparisons = [compare_runs(candidate, baseline) for candidate in candidates]
    out_dir = Path(args.out) if args.out else RUNS / f"{time.strftime('%H%M')}-feature-gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"baseline": {"name": baseline.name, "path": str(baseline_path), "commit": baseline.commit,
                            "weights": baseline.weights, "pack": baseline.pack, "image": baseline.image},
               "candidates": [{"name": run.name, "path": str(run.path), "commit": run.commit,
                               "weights": run.weights, "pack": run.pack, "image": run.image} for run in candidates],
               "warnings": warnings, "comparisons": comparisons}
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
