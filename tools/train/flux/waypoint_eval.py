"""Run the paired public-task waypoint trial from an immutable FLUX adapter revision."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import statistics
import subprocess
import tarfile
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from tools.run_meta import REPO_ROOT
from tools.train.flux.contact_continuation import (
    PHASE_CAP_USD, ROLLOUT_RESERVE_USD, contact_reservations, phase_exposure, rollout_fits,
)
from tools.train.flux.continue_lora import WORKSPACE, modal_json, run_job

SCENE_COMMIT = "da204bf1d2d92379412c77c06f4f85809536a8e7"
SCENE_WEIGHTS = "c5bf1347983bb2f64cca7b5d9370902bb5440f25"
ADAPTER_REPO = "JobSeekers/flux-droid-ur12e-lora"
SEEDS = tuple(range(10))


def summarize(variants, tasks, seeds=SEEDS):
    from scipy.stats import t

    expected = {(task, seed) for task in tasks for seed in seeds}
    paired = {}
    if set(variants) != {"hybrid", "scripted"}:
        raise ValueError("expected a waypoint hybrid and scripted-only variant")
    by_task = {}
    for variant, rows in variants.items():
        indexed = {(row["task"], row["seed"]): row for row in rows}
        if set(indexed) != expected or len(rows) != len(expected):
            raise ValueError("rollout did not produce exactly one repetition per task and seed")
        paired[variant] = indexed
        by_task[variant] = {}
        for task in tasks:
            reps = [indexed[task, seed] for seed in seeds]
            by_task[variant][task] = {
                "complete": sum(row["success"] for row in reps),
                "points": sum(row["score"] for row in reps),
                "stops": sum(row["end_reason"] == "protective_stop" for row in reps),
                "reps_ge_150_n": sum(row["force_steps_ge_150_n"] > 0 for row in reps),
                "peak_n": max(row["safety_peaks"].get("tcp_force_n", 0.) for row in reps),
                "learned_actions": sum(row.get("learned_actions_emitted", 0) for row in reps),
            }
    differences = {seed: {task: paired["hybrid"][task, seed]["score"] - paired["scripted"][task, seed]["score"]
                          for task in tasks} for seed in seeds}

    def interval(values):
        mean = statistics.mean(values)
        radius = float(t.ppf(.975, len(values) - 1)) * statistics.stdev(values) / len(values) ** .5
        return mean, [mean - radius, mean + radius]

    mean, ci = interval([statistics.mean(values.values()) for values in differences.values()])
    task_intervals = {task: interval([values[task] for values in differences.values()]) for task in tasks}
    safe = all(not (row["stops"] or row["reps_ge_150_n"]) for row in by_task["hybrid"].values())
    return {"by_task": by_task, "paired_points": differences, "mean_points_delta": mean,
            "ci95": ci, "task_points_delta_and_ci95": task_intervals, "public_sim_gate_pass": safe and ci[0] > 0.}


def stage_scene(destination):
    git = ["git", "-C", str(REPO_ROOT)]
    if subprocess.run([*git, "cat-file", "-e", f"{SCENE_COMMIT}^{{commit}}"],
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*git, "fetch", "origin", "arch/scene-cand"], check=True)
    archive = subprocess.check_output([*git, "archive", SCENE_COMMIT, "policy"])
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as packaged:
        packaged.extractall(destination, filter="data")


def check_rollout_budget(logs, billing_start, phase_start, baseline, budget, *, confirmed_zero=()):
    posted, committed = phase_exposure(str(billing_start), baseline, logs, contact_reservations(logs),
                                       confirmed_zero=confirmed_zero, phase_start=phase_start)
    if not rollout_fits(posted, committed, budget):
        raise RuntimeError(f"phase cap refuses waypoint rollout: posted=${posted:.2f}, "
                           f"commitments=${committed:.2f}, rollout=${ROLLOUT_RESERVE_USD:.2f}, cap=${budget:.2f}")


def main():
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", help="full Hugging Face SHA in JobSeekers/flux-droid-ur12e-lora")
    parser.add_argument("--output", type=Path, help="new output directory for the JSON, trajectories and gate")
    parser.add_argument("--stage-only", action="store_true", help="validate pinned inputs without using Modal")
    parser.add_argument("--logs", type=Path, help="shared B28 continuation log directory")
    parser.add_argument("--billing-start", type=date.fromisoformat)
    parser.add_argument("--phase-start", type=datetime.fromisoformat)
    parser.add_argument("--baseline", type=float, help="posted B28 USD before the phase")
    parser.add_argument("--budget", type=float, default=PHASE_CAP_USD)
    parser.add_argument("--confirmed-zero-charge", action="append", default=[],
                        help="stopped app ID verified to have incurred no charge; can be repeated")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("revision must be a full immutable Hugging Face SHA")
    if not args.stage_only and (args.output is None or args.output.exists() or not args.output.parent.is_dir()):
        parser.error("--output must be a new directory under an existing parent")
    if not args.stage_only and (args.logs is None or not args.logs.is_dir() or args.billing_start is None
                               or args.phase_start is None or args.phase_start.utcoffset() is None
                               or args.baseline is None or not 0 <= args.baseline < float("inf")
                               or not 0 < args.budget <= PHASE_CAP_USD):
        parser.error("paid trials require the shared --logs, --billing-start, timezone-aware --phase-start, "
                     "--baseline and a budget within the phase cap")

    adapter = Path(snapshot_download(ADAPTER_REPO, revision=args.revision,
                                     allow_patterns=["run.json", "adapter_and_head.safetensors"]))
    scene_weights = snapshot_download("JobSeekers/rc-policy-weights", revision=SCENE_WEIGHTS,
                                      allow_patterns=["scene_reader/*", "goal_reader/*", "config.json"])
    metadata = json.loads((adapter / "run.json").read_text())
    step = metadata["step"]
    if type(step) is not int or step <= 0 or not (adapter / "adapter_and_head.safetensors").is_file():
        raise ValueError("the HF revision is not a published FLUX adapter")
    for reader in ("scene_reader", "goal_reader"):
        folder = Path(scene_weights) / reader
        config = json.loads((folder / "config.json").read_text())
        if not (folder / config["weights"]).is_file():
            raise ValueError(f"missing pinned {reader} weights")
    pins = {"adapter_revision": args.revision, "step": step, "scene_commit": SCENE_COMMIT,
            "scene_weights": SCENE_WEIGHTS}
    with TemporaryDirectory(prefix="b28-waypoint-") as directory:
        stage_scene(directory)
        print(json.dumps(pins), flush=True)
        if args.stage_only:
            return
        check_rollout_budget(args.logs, args.billing_start, args.phase_start, args.baseline, args.budget,
                             confirmed_zero=args.confirmed_zero_charge)
        apps = modal_json("app", "list", "--limit", "0", "--json")
        if any(a["description"] == "rc-b28-flux-rollout" and a["state"] != "stopped" for a in apps):
            raise RuntimeError("a B28 rollout is already active")
        output = args.output.resolve()
        output.mkdir()
        env = {**os.environ, "RC_MODAL_WORKSPACE": WORKSPACE, "RC_PERSON": os.environ.get("RC_PERSON", "Devin"),
               "RC_FLUX_ROLLOUT_POLICY_DIR": str(Path(directory) / "policy"), "RC_FLUX_SCENE_WEIGHTS_DIR": scene_weights,
               "RC_FLUX_ADAPTER_DIR": str(adapter),
               "PYTHONPATH": os.pathsep.join(filter(None, [str(REPO_ROOT / "rc_sdk"), os.environ.get("PYTHONPATH")]))}
        run_job(f"b28-contact-rollout-manual-{uuid4().hex}", "main", 1, ROLLOUT_RESERVE_USD, args.logs,
                "--waypoint-trial", "--step", str(step), "--seeds", ",".join(map(str, SEEDS)),
                "--denoising-steps", "2", "--adapter-revision", args.revision,
                "--artifact", str(output / "trajectories.json.gz"), "--results-file", str(output / "results.json"),
                module="tools.train.flux.modal_rollout", env=env)
    from tools.train.flux.modal_rollout import WAYPOINT_TASKS

    result = json.loads((output / "results.json").read_text())
    if result["adapter_revision"] != args.revision:
        raise ValueError("rollout returned an unexpected adapter revision")
    summary = {**pins, **summarize(result["variants"], WAYPOINT_TASKS)}
    (output / "gate.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
