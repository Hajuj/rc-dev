"""Run and account for sequential two-B200 B28 continuation segments."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic

from tools.run_meta import record_run

MODAL = (sys.executable, "-m", "modal")
LORA = "tools.train.flux.modal_lora"
WORKSPACE = "matteo-marelli122"
GPU_HOUR_USD = 8.0
SEGMENT_SECONDS = 5700
END_BUFFER_SECONDS = 600
EVALUATION_RESERVE_USD = 1.50
BENCHMARK_RESERVE_USD = 1.25


def segment_plan(now: datetime, deadline: datetime) -> tuple[int, float]:
    seconds = min(SEGMENT_SECONDS, int((deadline - now).total_seconds()) - END_BUFFER_SECONDS)
    if seconds < 60:
        return 0, 0
    return seconds, 2 * GPU_HOUR_USD * (seconds + 420) / 3600 + EVALUATION_RESERVE_USD


def active_task_budget(apps: list[dict]) -> int:
    return sum(2 * int(app["tasks"]) for app in apps if app["state"] != "stopped")


def terminal_result(log: str) -> dict:
    starts = list(re.finditer(r"^\{\n", log, re.M))
    if not starts:
        raise ValueError("Modal job did not return a result block")
    return json.JSONDecoder().raw_decode(log[starts[-1].start():])[0]


def modal_json(*args: str):
    return json.loads(subprocess.check_output([*MODAL, *args], text=True))


def posted_spend_breakdown(billing_start: str) -> tuple[float, float]:
    end = datetime.now(timezone.utc).date() + timedelta(days=1)
    rows = modal_json("billing", "report", "--start", billing_start, "--end", str(end), "-r", "h", "--json")
    training = audit = 0.
    for row in rows:
        name = row["description"]
        if name.startswith("rc-b28-b23-force-audit"):
            audit += float(row["cost"])
        elif name.startswith("rc-b28"):
            training += float(row["cost"])
    return training, audit


def posted_spend(billing_start: str) -> float:
    return sum(posted_spend_breakdown(billing_start))


def reserve_cost(booked: float, posted: float, cost: float, budget: float) -> float | None:
    total = max(booked, posted) + cost
    return total if total <= budget else None


def require_workspace() -> None:
    try:
        from modal import Workspace
    except ImportError as exc:
        raise RuntimeError("continuation requires the Modal client") from exc

    workspace = Workspace.from_context()
    workspace.hydrate()
    if workspace.name != WORKSPACE:
        raise RuntimeError(f"expected Modal workspace {WORKSPACE}, got {workspace.name!r}; no job launched")


def run_job(name: str, entry: str, gpus: int, reserve: float, logs: Path, *args: str,
            module: str = LORA, env=None, detach: bool = False) -> dict:
    require_workspace()
    active = active_task_budget(modal_json("app", "list", "--json", "--limit", "0"))
    if active + gpus > 30:
        raise RuntimeError(f"capacity check refused {name}: {active} conservatively counted active GPUs, needs {gpus}")
    started = monotonic()
    path = logs / f"{name}.log"
    with path.open("x") as out:
        options = ("--detach",) if detach else ()
        process = subprocess.run([*MODAL, "run", *options, "-m", f"{module}::{entry}", *args],
                                 stdout=out, stderr=subprocess.STDOUT, check=False, env=env)
    log = path.read_text()
    match = re.search(rf"https://modal\.com/apps/{WORKSPACE}/[^/\s]+/ap-\w+", log)
    if match:
        url = match[0]
        wall_s = monotonic() - started
        record_run(name, url, gpus, wall_s, reserve, extra={"log": str(path), "returncode": process.returncode})
        print(f"Registry: {datetime.now().astimezone().isoformat(timespec='seconds')} {url} "
              f"{gpus} GPU(s) {name} reserve=${reserve:.2f} log={path}", flush=True)
    if process.returncode or not match:
        raise RuntimeError(f"{name} failed or ran in the wrong workspace; inspect {path}")
    return terminal_result(log)


def run(args):
    args.logs.mkdir(parents=True, exist_ok=True)
    booked = max(args.spent_floor, posted_spend(args.billing_start))
    step = args.resume
    best = min((args.gate_loss, 0), (args.initial_loss, step))
    while True:
        now = datetime.now(args.until.tzinfo)
        boundary = args.candidate_deadline if now < args.candidate_deadline else args.until
        seconds, reserve = segment_plan(now, min(boundary, args.until))
        if not seconds:
            if now < args.candidate_deadline < args.until:
                seconds, reserve = segment_plan(now, args.until)
            if not seconds:
                break
        posted = posted_spend(args.billing_start)
        next_booking = reserve_cost(booked, posted, reserve, args.budget - BENCHMARK_RESERVE_USD)
        if next_booking is None:
            print(f"Stop at step {step}: posted=${posted:.2f}, already reserved=${booked:.2f}, "
                  f"next segment=${reserve:.2f}, budget=${args.budget:.2f}", flush=True)
            break
        booked = next_booking
        print(f"Starting from {step}: {seconds}s train, reserve ${reserve:.2f}, "
              f"cumulative budget bound ${booked:.2f}, posted ${posted:.2f}", flush=True)
        trained = run_job(f"b28-segment-from-{step}", "launch", 2, reserve - EVALUATION_RESERVE_USD, args.logs,
                          "--manifest", str(args.manifest), "--run-id", args.run_id, "--cache-id", args.cache_id,
                          "--gpus", "2", "--approval", "mohamad-go", "--resume", str(step),
                          "--updates", str(step + 50_000), "--segment-seconds", str(seconds))
        next_step = trained["updates"]
        if next_step <= step or trained["world_size"] != 2:
            raise ValueError("continuation did not advance as a two-GPU run")
        step = next_step
        published = run_job(f"b28-publish-{step}", "publish", 0, 0.10, args.logs, "--run-id", args.run_id,
                            "--step", str(step))
        evaluated = run_job(f"b28-holdout-{step}", "holdout_main", 1, EVALUATION_RESERVE_USD - 0.10,
                            args.logs, "--run-id", args.run_id, "--cache-id", args.holdout_cache,
                            "--steps", str(step))
        score = evaluated["scores"][0]["mean_loss"]
        best = min(best, (score, step))
        tail = trained["metrics"][-25:]
        print(json.dumps({"step": step, "revision": published["revision"], "holdout_mean": score,
                          "train_last_25_mean": sum(r["loss"] for r in tail) / len(tail),
                          "combined_peak_gib": trained["sampled_combined_gib"],
                          "posted_usd": posted_spend(args.billing_start), "budget_bound_usd": booked}), flush=True)
    if best[1]:
        posted = posted_spend(args.billing_start)
        if reserve_cost(booked, posted, BENCHMARK_RESERVE_USD, args.budget) is None:
            print(f"Skip final benchmark: posted=${posted:.2f}, already reserved=${booked:.2f}, "
                  f"benchmark=${BENCHMARK_RESERVE_USD:.2f}, budget=${args.budget:.2f}", flush=True)
            return
        result = run_job(f"b28-best-fp8r-{best[1]}", "checkpoint_main", 1, BENCHMARK_RESERVE_USD, args.logs,
                         "--run-id", args.run_id, "--step", str(best[1]), "--calls", "20", "--compiled-fp8r")
        print(json.dumps({"best_step": best[1], "holdout_mean": best[0], "fp8r": result}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cache-id", required=True)
    parser.add_argument("--holdout-cache", required=True)
    parser.add_argument("--resume", type=int, required=True)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    parser.add_argument("--candidate-deadline", type=datetime.fromisoformat, required=True)
    parser.add_argument("--billing-start", required=True)
    parser.add_argument("--spent-floor", type=float, required=True)
    parser.add_argument("--gate-loss", type=float, required=True)
    parser.add_argument("--initial-loss", type=float, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=500)
    args = parser.parse_args()
    if (args.until.tzinfo is None or args.candidate_deadline.tzinfo is None
            or args.candidate_deadline > args.until or not 0 < args.spent_floor < args.budget <= 500):
        parser.error("provide timezone-aware deadlines and a positive conservative spend floor below the $500 cap")
    run(args)


if __name__ == "__main__":
    main()
