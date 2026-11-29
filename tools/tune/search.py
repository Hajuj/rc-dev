"""Shared search driver; local and Modal workers evaluate identical job batches."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from time import perf_counter

from policy.config import DEFAULT_PARAMS, ControllerParams
from tools.eval.packs import TASKS_EXTRA
from tools.tune.cem import BOUNDS, CEM, Metrics, Outcome, Scenario, scenario_split, summarize
from tools.tune.rollout import BATCH_SIZE, PROFILE, Batch, Job, summarize_protective_stops, venue_revision

WorkerMap = Callable[[list[Job]], Iterable[Batch]]


@dataclass(frozen=True)
class SearchSpec:
    tasks: str = "all"
    train_start: int = 0
    train_count: int = 2
    held_out_start: int = 10000
    held_out_count: int = 3
    iterations: int = 2
    population: int = 4
    elite: int = 2
    optimizer_seed: int = 32

    def splits(self) -> tuple[tuple[Scenario, ...], tuple[Scenario, ...]]:
        available = {path.stem for path in TASKS_EXTRA.glob("*.json")}
        tasks = tuple(sorted(available)) if self.tasks == "all" else tuple(self.tasks.split(","))
        if unknown := set(tasks) - available:
            raise ValueError(f"not in tasks_extra: {', '.join(sorted(unknown))}")
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        return scenario_split(tasks, range(self.train_start, self.train_start + self.train_count),
                              range(self.held_out_start, self.held_out_start + self.held_out_count))


def jobs_for(params: ControllerParams, cases: tuple[Scenario, ...]) -> list[Job]:
    jobs = []
    for _, cases_for_task in groupby(cases, key=lambda case: case.task):
        block = tuple(cases_for_task)
        jobs.extend(Job(params, block[i:i + BATCH_SIZE]) for i in range(0, len(block), BATCH_SIZE))
    return jobs


def _score(
    candidates: list[ControllerParams], cases: tuple[Scenario, ...], dispatch: WorkerMap,
) -> tuple[list[Metrics], list[list[dict]], float]:
    jobs = [job for params in candidates for job in jobs_for(params, cases)]
    rows: list[dict] = []
    outcomes = []
    worker_seconds = 0.0
    for job, result in zip(jobs, dispatch(jobs), strict=True):
        for case, row in zip(job.scenarios, result.rows, strict=True):
            if case.seed != row.seed:
                raise ValueError(f"worker returned seed {row.seed}, expected {case.seed}")
            rows.append({"task": case.task, "profile": PROFILE, **asdict(row)})
            outcomes.append(Outcome(row.success, row.quality, row.steps))
        worker_seconds += result.seconds
    size = len(cases)
    return ([summarize(outcomes[i:i + size]) for i in range(0, len(rows), size)],
            [rows[i:i + size] for i in range(0, len(rows), size)], worker_seconds)


def held_out_gate(
    default: Metrics, tuned: Metrics, default_rows: list[dict], tuned_rows: list[dict],
) -> tuple[bool, dict[str, int]]:
    wins = losses = 0
    for a, b in zip(default_rows, tuned_rows, strict=True):
        if (a["task"], a["seed"]) != (b["task"], b["seed"]):
            raise ValueError("held-out episodes must be paired by task and seed")
        wins += int(not a["success"] and b["success"])
        losses += int(a["success"] and not b["success"])
    improvement = tuned.completed - default.completed
    accepted = losses * 100 <= default.episodes and (
        improvement * 100 >= 2 * default.episodes or (
            improvement == 0
            and tuned.mean_q is not None and default.mean_q is not None
            and tuned.mean_q >= default.mean_q
            and tuned.median_steps is not None and default.median_steps is not None
            and tuned.median_steps * 100 <= default.median_steps * 95
        )
    )
    return accepted, {"wins": wins, "losses": losses}


def tune(
    spec: SearchSpec, dispatch: WorkerMap, out: Path, *, backend: str, app_id: str | None = None,
) -> dict:
    revision = venue_revision()
    train, held_out = spec.splits()
    search = CEM(spec.optimizer_seed, spec.population, spec.elite)
    out.mkdir(parents=True)
    start = perf_counter()
    [baseline], [baseline_rows], worker_seconds = _score([DEFAULT_PARAMS], train, dispatch)
    history = []
    best_params, best_train = None, None
    for i in range(spec.iterations):
        samples = search.sample()
        candidates = [search.decode(sample) for sample in samples]
        scores, candidate_rows, seconds = _score(candidates, train, dispatch)
        worker_seconds += seconds
        search.update(samples, scores)
        winner = max(range(len(scores)), key=lambda j: scores[j].rank)
        if best_train is None or scores[winner].rank > best_train.rank:
            best_params, best_train = candidates[winner], scores[winner]
        history.append({"iteration": i + 1, "scores": [
            {"params": asdict(p), **asdict(s), "protective_stops": summarize_protective_stops(rows)}
            for p, s, rows in zip(candidates, scores, candidate_rows, strict=True)
        ]})
        print(f"iteration {i + 1}/{spec.iterations}: {scores[winner]}", flush=True)

    assert best_params is not None and best_train is not None
    [default_val, tuned_val], [default_rows, tuned_rows], seconds = _score(
        [DEFAULT_PARAMS, best_params], held_out, dispatch,
    )
    worker_seconds += seconds
    elapsed = perf_counter() - start
    episode_count = len(train) * (1 + spec.iterations * spec.population) + 2 * len(held_out)
    held_out_improved, paired = held_out_gate(default_val, tuned_val, default_rows, tuned_rows)
    improved = best_train.rank > baseline.rank and held_out_improved
    report = {
        "spec": asdict(spec), "profile": PROFILE, "pack_revision": revision,
        "backend": backend, "modal_app_id": app_id,
        "episodes": episode_count, "elapsed_seconds": elapsed, "worker_seconds": worker_seconds,
        "episodes_per_second": episode_count / elapsed,
        "train_defaults": asdict(baseline), "train_best": asdict(best_train), "train_history": history,
        "held_out_defaults": asdict(default_val), "held_out_tuned": asdict(tuned_val),
        "held_out_paired": paired,
        "protective_stops": {
            "train_defaults": summarize_protective_stops(baseline_rows),
            "held_out_defaults": summarize_protective_stops(default_rows),
            "held_out_tuned": summarize_protective_stops(tuned_rows),
        },
        "held_out_default_episodes": default_rows, "held_out_tuned_episodes": tuned_rows,
        "candidate_params": asdict(best_params), "exported_config": improved,
    }
    if improved:
        overrides = {name: getattr(best_params, name) for name in BOUNDS}
        (out / "config.json").write_text(json.dumps(overrides, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "episodes", "elapsed_seconds", "worker_seconds", "episodes_per_second",
        "train_defaults", "train_best", "held_out_defaults", "held_out_tuned", "held_out_paired",
        "protective_stops", "exported_config",
    )}, indent=2), flush=True)
    return report
