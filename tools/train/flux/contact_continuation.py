"""Continue B28 in 200-update segments with a shared spend reservation."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from tools.train.flux.continue_lora import (
    EVALUATION_RESERVE_USD,
    GPU_HOUR_USD,
    WORKSPACE,
    modal_json,
    require_workspace,
    run_job,
    terminal_result,
)

EVAL_SECONDS = 30 * 60
PHASE_CAP_USD = 150.
ROLLOUT_RESERVE_USD = 3.
BILLING_LAG = timedelta(minutes=2)
SEGMENT_SECONDS = 660
UPDATES = 200
TRAIN_RESERVE_USD = 2 * GPU_HOUR_USD * (SEGMENT_SECONDS + 420) / 3600
JOB_RESERVES = {"train": TRAIN_RESERVE_USD, "publish": 0.10,
                "holdout": EVALUATION_RESERVE_USD - 0.10, "rollout": ROLLOUT_RESERVE_USD}
APP_URL = re.compile(rf"https://modal\.com/apps/{WORKSPACE}/[^/\s]+/(ap-\w+)")
DETACHED_RESERVE_PREFIX = "b28-detached-"


def record_detached_reserve(logs: Path, app_id: str, dollars: float) -> None:
    if not re.fullmatch(r"ap-\w+", app_id) or not math.isfinite(dollars) or dollars <= 0:
        raise ValueError("invalid detached app reservation")
    with (logs / f"{DETACHED_RESERVE_PREFIX}{app_id}.json").open("x") as out:
        json.dump({"dollars": dollars}, out)


def read_detached_reserve(path: Path) -> dict:
    record = json.loads(path.read_text())
    return record if isinstance(record, dict) else {"dollars": float(record)}


def save_detached_stop(path: Path, record: dict, stopped_at: datetime) -> None:
    stamp = stopped_at.isoformat()
    if record.get("stopped_at") != stamp:
        with TemporaryDirectory(dir=path.parent) as folder:
            pending = Path(folder) / path.name
            pending.write_text(json.dumps({**record, "stopped_at": stamp}))
            pending.replace(path)


def contact_reservations(logs: Path) -> dict[str, float]:
    return {log.stem: JOB_RESERVES[log.stem.split("-")[2]] for log in logs.glob("b28-contact-*.log")
            if log.stem.split("-")[2] in JOB_RESERVES}


def rollout_fits(posted: float, committed: float, budget: float) -> bool:
    return posted + committed + ROLLOUT_RESERVE_USD <= budget


def phase_exposure(billing_start, baseline, logs, reservations, confirmed_zero=(),
                   phase_start=None, stopped_unlisted=None, launching_app=None):
    require_workspace()
    apps = {a["app_id"]: a for a in modal_json("app", "list", "--limit", "0", "--json")}
    now = datetime.now(timezone.utc)
    end = str(now.date() + timedelta(days=1))
    posted_by_app = {}
    total = 0.
    for row in modal_json("billing", "report", "--start", billing_start, "--end", end, "-r", "h", "--json"):
        if row["description"].startswith("rc-b28"):
            cost = float(row["cost"])
            app_id = row["object_id"]
            posted_by_app[app_id] = posted_by_app.get(app_id, 0.) + cost
            total += cost
    posted = max(0., total - baseline)
    unposted = 0.
    tracked = set()
    if stopped_unlisted is None:
        stopped_unlisted = {}
    detached_reserves = {
        path.stem.removeprefix(DETACHED_RESERVE_PREFIX): (path, read_detached_reserve(path))
        for path in logs.glob(f"{DETACHED_RESERVE_PREFIX}ap-*.json")
    }

    def detached_exposure(app_id, stopped_at):
        path, record = detached_reserves[app_id]
        if stopped_at is not None:
            save_detached_stop(path, record, stopped_at)
            stopped_unlisted[app_id] = stopped_at
        elif app_id not in apps or apps[app_id]["state"] == "stopped":
            stopped_at = stopped_unlisted.get(app_id)
            if stopped_at is None and record.get("stopped_at"):
                stopped_at = datetime.fromisoformat(record["stopped_at"])
        return remaining(app_id, record["dollars"], stopped_at)

    def remaining(app_id, reserve, stopped_at):
        if (stopped_at is not None and now - stopped_at >= BILLING_LAG
                and (app_id in posted_by_app or app_id in confirmed_zero)):
            return 0.
        return max(0., reserve - posted_by_app.get(app_id, 0.))

    for name, reserve in reservations.items():
        path = logs / f"{name}.log"
        log = path.read_text() if path.exists() else ""
        match = APP_URL.search(log)
        app_id = match[1] if match else None
        app = apps.get(app_id)
        tracked.add(app_id)
        stopped_at = None
        if app and app["state"] == "stopped" and app.get("stopped_at"):
            stopped_at = datetime.fromisoformat(app["stopped_at"])
        elif app is None and match and re.search(
                r"App completed\. View run at\s+" + re.escape(match[0]) + r"\s*$", log):
            stopped_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        unposted += (detached_exposure(app_id, stopped_at) if app_id in detached_reserves
                     else remaining(app_id, reserve, stopped_at))
    for app_id in detached_reserves.keys() - tracked - {launching_app}:
        app = apps.get(app_id)
        stopped_at = (datetime.fromisoformat(app["stopped_at"])
                      if app and app["state"] == "stopped" and app.get("stopped_at") else None)
        unposted += detached_exposure(app_id, stopped_at)
        tracked.add(app_id)
    if any(app_id not in tracked and app_id != launching_app
           and app["state"] != "stopped" and app["description"].startswith("rc-b28")
           for app_id, app in apps.items()):
        raise RuntimeError("untracked active B28 app; cannot verify phase spend")
    for app_id, app in apps.items():
        if (app_id in tracked or app_id == launching_app or not app["description"].startswith("rc-b28")
                or phase_start is None or datetime.fromisoformat(app["created_at"]) < phase_start):
            continue
        if app.get("stopped_at"):
            stopped_unlisted[app_id] = datetime.fromisoformat(app["stopped_at"])
        elif stopped_unlisted.get(app_id) is None:
            stopped_unlisted[app_id] = now
    for app_id in stopped_unlisted.keys() - tracked:
        if stopped_unlisted[app_id] is None:
            stopped_unlisted[app_id] = now
        unposted += remaining(app_id, TRAIN_RESERVE_USD, stopped_unlisted[app_id])
    return posted, unposted


def train_args(step: int, manifest: Path, run_id: str, cache_id: str) -> tuple[str, ...]:
    target = step + UPDATES
    return ("--manifest", str(manifest), "--run-id", run_id, "--cache-id", cache_id,
            "--gpus", "2", "--approval", "mohamad-go", "--resume", str(step),
            "--updates", str(target), "--segment-seconds", str(SEGMENT_SECONDS))


def run(args) -> None:
    initial_log = args.initial_train_log.read_text()
    step = terminal_result(initial_log)["updates"]
    if step <= 700:
        raise ValueError("the initial continuation did not advance past step 700")
    next_eval = monotonic() + args.first_eval_in
    best = getattr(args, "initial_best", None) or (float("inf"), step)
    published_already = getattr(args, "resume_published", False)
    waypoint_step = getattr(args, "waypoint_step", None)
    run_flags = ("--run-id", args.run_id)
    args.logs.mkdir(parents=True, exist_ok=True)
    reservations = contact_reservations(args.logs)
    stopped_unlisted = dict.fromkeys(getattr(args, "stopped_unlisted_app", ()))
    if (initial_app := APP_URL.search(initial_log)) is not None:
        stopped_unlisted.setdefault(initial_app[1], None)

    def job(name, entry, gpus, reserve, *flags, **kwargs):
        while True:
            try:
                return run_job(name, entry, gpus, reserve, args.logs, *flags, **kwargs)
            except RuntimeError as exc:
                if not str(exc).startswith(f"capacity check refused {name}:"):
                    raise
                print(f"{exc}; retrying capacity in one minute", flush=True)
                sleep(60)

    def reserve(prefix, suffix):
        name = f"b28-contact-{prefix}-{suffix}"
        reservations[name] = JOB_RESERVES[prefix]
        return name

    def exposure():
        return phase_exposure(args.billing_start, args.baseline, args.logs, reservations,
                              getattr(args, "confirmed_zero_charge", ()), args.phase_start,
                              stopped_unlisted)

    def eval_rollout(name: str, step: int, boundary: int, waypoint: bool) -> None:
        seeds = ",".join(map(str, range(10))) if waypoint else "0,1"
        flags = ("--waypoint-trial",) if waypoint else ()
        rollout_env = ({
            **os.environ,
            "RC_FLUX_ROLLOUT_POLICY_DIR": str(args.waypoint_policy_dir),
            "RC_FLUX_SCENE_WEIGHTS_DIR": str(args.waypoint_weights_dir),
        } if waypoint else None)
        artifact = f"step-{step}-at-{boundary}{'-waypoint' if waypoint else ''}-trajectories.json.gz"
        try:
            paired = job(name, "main", 1, ROLLOUT_RESERVE_USD,
                         *run_flags, "--step", str(step), "--seeds", seeds, "--denoising-steps", "2",
                         "--artifact", str(args.logs / artifact), *flags,
                         module="tools.train.flux.modal_rollout", env=rollout_env)
        except (RuntimeError, ValueError) as exc:
            if not waypoint:
                raise
            print(f"Waypoint trial failed at {step}: {exc}", flush=True)
            return
        print(json.dumps({"step": step, "waypoint_trial": waypoint, "variants": paired["variants"]}), flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        active_rollout = None
        while True:
            if active_rollout is not None and active_rollout.done():
                active_rollout.result()
                active_rollout = None
            rollout = active_rollout is None and monotonic() >= next_eval
            posted, unpaid = exposure()
            checkpoint_reserve = 0. if published_already else EVALUATION_RESERVE_USD
            if posted + unpaid + checkpoint_reserve > args.budget:
                print(f"Budget cannot cover publication/eval at {step}: phase posted=${posted:.2f}, "
                      f"unposted commitments=${unpaid:.2f}, next=${checkpoint_reserve:.2f}", flush=True)
                if unpaid and posted + checkpoint_reserve <= args.budget:
                    sleep(60)
                    continue
                return
            cache_id = args.cache_id
            ready = getattr(args, "cache_ready", None)
            if ready is not None and ready.is_file():
                filtered = terminal_result(ready.read_text())
                if filtered["normalization_unchanged"] is not True or not filtered["excluded"]:
                    raise ValueError("force-filtered cache was not validated")
                cache_id = filtered["cache_id"]

            def start_training(extra):
                nonlocal unpaid
                if posted + unpaid + extra + TRAIN_RESERVE_USD + EVALUATION_RESERVE_USD > args.budget:
                    return None
                name = reserve("train", step)
                unpaid += TRAIN_RESERVE_USD
                return pool.submit(job, name, "launch", 2, TRAIN_RESERVE_USD,
                                   *train_args(step, args.manifest, args.run_id, cache_id), detach=True)

            train = start_training(checkpoint_reserve) if not rollout else None
            if not published_already:
                published = job(reserve("publish", step), "publish", 0, 0.10, *run_flags, "--step", str(step))
                heldout = job(reserve("holdout", step), "holdout_main", 1, JOB_RESERVES["holdout"],
                              *run_flags, "--cache-id", args.holdout_cache, "--steps", str(step))
                score = heldout["scores"][0]["mean_loss"]
                best = min(best, (score, step))
                print(json.dumps({"step": step, "revision": published["revision"], "holdout_mean": score,
                                  "best_step": best[1], "best_holdout_mean": best[0]}), flush=True)
                unpaid += checkpoint_reserve
            published_already = False
            if rollout:
                posted, unpaid = exposure()
                if not rollout_fits(posted, unpaid, args.budget):
                    print(f"Budget cannot cover paired rollout at {step}", flush=True)
                else:
                    unpaid += ROLLOUT_RESERVE_USD
                    next_eval = monotonic() + EVAL_SECONDS
                    eval_step = best[1] if waypoint_step is None else waypoint_step
                    waypoint = waypoint_step is not None
                    suffix = "-waypoint" if waypoint else ""
                    name = reserve("rollout", f"{eval_step}-at-{step}{suffix}")
                    active_rollout = pool.submit(eval_rollout, name, eval_step, step, waypoint)
                    waypoint_step = None
                train = start_training(0.)
            print(f"Step {step}: phase posted=${posted:.2f}, unposted commitments=${unpaid:.2f}, "
                  f"train={train is not None}, cache={cache_id}, paired rollout={active_rollout is not None}",
                  flush=True)
            if train is None:
                if active_rollout is not None:
                    active_rollout.result()
                posted, unpaid = exposure()
                training_reserve = TRAIN_RESERVE_USD + EVALUATION_RESERVE_USD
                pending_rollout = rollout and active_rollout is None
                needed = ROLLOUT_RESERVE_USD if pending_rollout else training_reserve
                if posted + needed <= args.budget:
                    published_already = True
                    if posted + unpaid + needed > args.budget:
                        next_job = "paired rollout" if pending_rollout else "further training"
                        print(f"Waiting for billing before {next_job} at {step}: phase posted=${posted:.2f}, "
                              f"unposted commitments=${unpaid:.2f}, next=${needed:.2f}", flush=True)
                        sleep(60)
                    continue
                print(f"Phase budget cannot cover more training at {step}: posted=${posted:.2f}, "
                      f"next segment and checkpoint=${training_reserve:.2f}", flush=True)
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
    parser.add_argument("--phase-start", type=datetime.fromisoformat, required=True,
                        help="budget phase start as an ISO timestamp with timezone")
    parser.add_argument("--baseline", type=float, required=True)
    parser.add_argument("--budget", type=float, default=60.)
    parser.add_argument("--waypoint-step", type=int)
    parser.add_argument("--waypoint-policy-dir", type=Path)
    parser.add_argument("--waypoint-weights-dir", type=Path)
    parser.add_argument("--resume-published", action="store_true")
    parser.add_argument("--confirmed-zero-charge", action="append", default=[],
                        help="stopped app ID verified to have incurred no charge")
    parser.add_argument("--stopped-unlisted-app", action="append", default=[],
                        help="stopped phase app ID from the registry no longer in Modal's recent app list")
    parser.add_argument("--first-eval-in", type=float, default=EVAL_SECONDS)
    parser.add_argument("--initial-best-step", type=int)
    parser.add_argument("--initial-best-loss", type=float)
    parser.add_argument("--cache-ready", type=Path)
    args = parser.parse_args()
    if args.phase_start.utcoffset() is None:
        parser.error("--phase-start must include a timezone")
    if not (0 <= args.baseline and 0 < args.budget <= PHASE_CAP_USD
            and args.first_eval_in >= 0):
        parser.error("invalid phase budget, baseline or eval schedule")
    if args.waypoint_step is not None and (
            args.waypoint_step <= 0 or args.waypoint_policy_dir is None or args.waypoint_weights_dir is None
            or not args.waypoint_policy_dir.is_dir() or not args.waypoint_weights_dir.is_dir()):
        parser.error("a waypoint trial needs a positive checkpoint step and existing policy and weights directories")
    if (args.initial_best_step is None) != (args.initial_best_loss is None):
        parser.error("provide both initial best step and loss")
    if args.resume_published and args.initial_best_step is None:
        parser.error("--resume-published needs a measured initial best checkpoint")
    args.initial_best = ((args.initial_best_loss, args.initial_best_step)
                         if args.initial_best_step is not None else None)
    run(args)


if __name__ == "__main__":
    main()
