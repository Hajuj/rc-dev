"""Continue B28 in 200-update segments with a shared spend reservation."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from tools.train.flux.continue_lora import (
    EVALUATION_RESERVE_USD,
    GPU_HOUR_USD,
    posted_spend_breakdown,
    reserve_cost,
    run_job,
    terminal_result,
)

EVAL_SECONDS = 30 * 60
ROLLOUT_RESERVE_USD = 3.
AUDIT_RESERVE_USD = 1.50
SEGMENT_SECONDS = 660
UPDATES = 200
TRAIN_RESERVE_USD = 2 * GPU_HOUR_USD * (SEGMENT_SECONDS + 420) / 3600


def train_args(step: int, manifest: Path, run_id: str, cache_id: str) -> tuple[str, ...]:
    target = step + UPDATES
    return ("--manifest", str(manifest), "--run-id", run_id, "--cache-id", cache_id,
            "--gpus", "2", "--approval", "mohamad-go", "--resume", str(step),
            "--updates", str(target), "--segment-seconds", str(SEGMENT_SECONDS))


def run(args) -> None:
    baseline = args.baseline
    booked = args.initial_reserve
    step = terminal_result(args.initial_train_log.read_text())["updates"]
    if step <= 700:
        raise ValueError("the initial continuation did not advance past step 700")
    next_eval = monotonic() + args.first_eval_in
    best = getattr(args, "initial_best", None) or (float("inf"), step)
    run_flags = ("--run-id", args.run_id)
    args.logs.mkdir(parents=True, exist_ok=True)

    def job(name, entry, gpus, reserve, *flags, **kwargs):
        return run_job(name, entry, gpus, reserve, args.logs, *flags, **kwargs)

    def eval_rollout(step: int, boundary: int) -> None:
        paired = job(f"b28-contact-rollout-{step}-at-{boundary}", "main", 1, ROLLOUT_RESERVE_USD,
                     *run_flags, "--step", str(step), "--seeds", "0,1", "--denoising-steps", "2",
                     "--artifact", str(args.logs / f"step-{step}-at-{boundary}-trajectories.json.gz"),
                     module="tools.train.flux.modal_rollout")
        print(json.dumps({"step": step, "variants": paired["variants"]}), flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        active_rollout = None
        while True:
            if active_rollout is not None and active_rollout.done():
                active_rollout.result()
                active_rollout = None
            rollout = active_rollout is None and monotonic() >= next_eval
            training_posted, audit_posted = posted_spend_breakdown(args.billing_start)
            posted = max(0., training_posted - baseline)
            audit_floor = max(args.audit_reserve, audit_posted)
            training_budget = args.budget - audit_floor
            booking = reserve_cost(booked, posted, EVALUATION_RESERVE_USD, training_budget)
            if booking is None:
                print(f"Budget cannot cover publication/eval at {step}: phase posted=${posted + audit_posted:.2f}, "
                      f"reserved=${booked + audit_floor:.2f}, next=${EVALUATION_RESERVE_USD:.2f}", flush=True)
                return
            booked = booking
            cache_id = args.cache_id
            ready = getattr(args, "cache_ready", None)
            if ready is not None and ready.is_file():
                filtered = terminal_result(ready.read_text())
                if filtered["normalization_unchanged"] is not True or not filtered["excluded"]:
                    raise ValueError("force-filtered cache was not validated")
                cache_id = filtered["cache_id"]

            def start_training():
                nonlocal booked
                booking = reserve_cost(booked, posted, TRAIN_RESERVE_USD, training_budget)
                if booking is None or reserve_cost(booking, posted, EVALUATION_RESERVE_USD, training_budget) is None:
                    return None
                booked = booking
                return pool.submit(job, f"b28-contact-train-{step}", "launch", 2, TRAIN_RESERVE_USD,
                                   *train_args(step, args.manifest, args.run_id, cache_id))

            train = start_training() if not rollout else None
            published = job(f"b28-contact-publish-{step}", "publish", 0, 0.10, *run_flags, "--step", str(step))
            heldout = job(f"b28-contact-holdout-{step}", "holdout_main", 1, EVALUATION_RESERVE_USD - 0.10,
                          *run_flags, "--cache-id", args.holdout_cache, "--steps", str(step))
            score = heldout["scores"][0]["mean_loss"]
            best = min(best, (score, step))
            print(json.dumps({"step": step, "revision": published["revision"], "holdout_mean": score,
                              "best_step": best[1], "best_holdout_mean": best[0]}), flush=True)
            if rollout:
                training_posted, audit_posted = posted_spend_breakdown(args.billing_start)
                posted = max(0., training_posted - baseline)
                audit_floor = max(args.audit_reserve, audit_posted)
                training_budget = args.budget - audit_floor
                booking = reserve_cost(booked, posted, ROLLOUT_RESERVE_USD, training_budget)
                if booking is None:
                    print(f"Budget cannot cover paired rollout at {step}", flush=True)
                else:
                    booked = booking
                    next_eval = monotonic() + EVAL_SECONDS
                    active_rollout = pool.submit(eval_rollout, best[1], step)
                train = start_training()
            print(f"Step {step}: phase posted=${posted + audit_posted:.2f}, reserved=${booked + audit_floor:.2f}, "
                  f"train={train is not None}, cache={cache_id}, paired rollout={active_rollout is not None}",
                  flush=True)
            if train is None:
                if active_rollout is not None:
                    active_rollout.result()
                return
            trained = train.result()
            if trained["world_size"] != 2 or trained["updates"] <= step:
                raise ValueError("continuation did not advance as a two-GPU run")
            step = trained["updates"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-train-log", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--cache-id", required=True)
    parser.add_argument("--holdout-cache", required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--billing-start", required=True)
    parser.add_argument("--baseline", type=float, required=True)
    parser.add_argument("--initial-reserve", type=float, required=True)
    parser.add_argument("--budget", type=float, default=60.)
    parser.add_argument("--audit-reserve", type=float, default=AUDIT_RESERVE_USD)
    parser.add_argument("--first-eval-in", type=float, default=EVAL_SECONDS)
    parser.add_argument("--initial-best-step", type=int)
    parser.add_argument("--initial-best-loss", type=float)
    parser.add_argument("--cache-ready", type=Path)
    args = parser.parse_args()
    if not (0 <= args.baseline and 0 <= args.audit_reserve
            and 0 < args.initial_reserve < args.budget - args.audit_reserve <= args.budget <= 60
            and args.first_eval_in >= 0):
        parser.error("invalid phase reserve, budget, baseline or eval schedule")
    if (args.initial_best_step is None) != (args.initial_best_loss is None):
        parser.error("provide both initial best step and loss")
    args.initial_best = ((args.initial_best_loss, args.initial_best_step)
                         if args.initial_best_step is not None else None)
    run(args)


if __name__ == "__main__":
    main()
