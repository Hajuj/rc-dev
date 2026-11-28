"""B23 diagnostics: roll ActPolicy out in-process and say how far each repetition got (reach, grasp, carry, place).

The runner's score says whether a repetition completed; this adds the engine's ground truth along the way, which
is what tells a policy that never reaches the part from one that drops it over the tray. Not a score: use
tools/eval/act_eval.py (the pack's runner) for the numbers that count.

    MUJOCO_GL=cgl RC_WEIGHTS_DIR=runs/<HHMM>-act/weights PYTHONPATH=pack/engine:rc_sdk:. \
        python -m tools.train.act.rollout --tasks bolt_to_tray,ex_nut_m24_to_pocket --seeds 0-2 --workers 3
"""
from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from tools.eval.packs import build_task_packs
from tools.train.act.report import stage, summary_table

BASE_Z = 0.187              # base_link above the world origin
JPEG_QUALITY = 90
REACH_XY_M = 0.03           # TCP this close (horizontally) to the part counts as having reached it
LIFT_M = 0.02               # part raised this much above where it started counts as grasped
MAX_STEPS = 1200
TRACE_EVERY = 10

_catalog: Any = None
_policy: Any = None


def _init_worker(packs_dir: str, runtime: dict | None = None) -> None:
    global _catalog, _policy
    tasks = importlib.import_module("rc_engine.tasks")  # dev-only: pack/engine on PYTHONPATH
    importlib.import_module("rc_engine.packs").load_packs(packs_dir, tasks_catalog := tasks.builtin_catalog())
    _catalog = tasks_catalog
    from policy.learned.act_policy import ActPolicy

    _policy = ActPolicy()
    _policy.load()
    if runtime:     # try runtime tunables without rewriting config.json
        from dataclasses import asdict

        from policy.learned.act_config import ActRuntime

        _policy.runtime = ActRuntime.from_json({**asdict(_policy.runtime), **runtime})


def rollout(job: tuple[str, int, str, int]) -> dict:
    """One repetition; milestones are for the first goal's part."""
    from policy.safety import validate_action

    task, seed, profile, max_steps = job
    schema = importlib.import_module("rc_engine.schema")
    env = _catalog.make(task)
    started = time.perf_counter()
    flange_peak, check_box = [0.0], env._check_box  # noqa: SLF001

    def watch_speed(data: Any) -> None:
        """The flange speed at every physics substep (what the protective stop checks), then the engine's check."""
        flange_peak[0] = max(flange_peak[0], env._box.speed(data))  # noqa: SLF001
        check_box(data)

    env._check_box = watch_speed  # noqa: SLF001
    try:
        raw = env.reset(seed=seed, options={"profile": profile} if profile != "public" else None)
        goal = env.task.goals[0]
        slot = env._tray_slots().get(goal.part, (0, 1))  # noqa: SLF001 - diagnostics read the engine's truth
        start_pos = env.part_pose(goal.part)[0].copy()
        trace = {"reach_xy": [], "lift": [], "goal_dist": [], "close_cmd": [], "tcp_height": []}
        step, result, stop, act_ms = 0, None, None, []
        episode_id = f"{task}-{profile}-{seed}"
        while step < max_steps and not (result is not None and result.done):
            obs = schema.encode_obs(env.spec, step, raw, JPEG_QUALITY)
            obs["episode_id"] = episode_id
            t0 = time.perf_counter()
            action = _policy.act(obs)
            act_ms.append(round(1000 * (time.perf_counter() - t0), 1))
            for values, gripper in validate_action(action):
                result = env.step(schema.JointDelta(tuple(values), gripper))
                raw, step = result.obs, step + 1
                part = env.part_pose(goal.part)[0]
                tcp = np.asarray(raw.ee_pos) + [0.0, 0.0, BASE_Z]
                trace["reach_xy"].append(float(np.linalg.norm(tcp[:2] - part[:2])))
                trace["lift"].append(float(part[2] - start_pos[2]))
                trace["goal_dist"].append(float(env._goal_distance(goal, *slot)))  # noqa: SLF001
                trace["close_cmd"].append(gripper < 0.5)
                trace["tcp_height"].append(float(tcp[2] - part[2]))
                stop = stop or (result.limits or {}).get("protective_stop")
                if result.done or step >= max_steps:
                    break
        closes = [i for i, c in enumerate(trace["close_cmd"]) if c]
        peaks = (result.limits or {}).get("safety_peaks", {}) if result else {}
        return {
            "task": task, "seed": seed, "profile": profile, "steps": step,
            "success": bool(result and result.success), "points": round(float(result.score), 1) if result else 0.0,
            "doneness": round(float(result.doneness), 3) if result else 0.0,
            "quality": round(float(result.quality or 0.0), 3) if result else 0.0,
            "quality_limit": result.quality_limit if result else None,
            "protective_stop": f"{stop.get('limit')}={stop.get('value'):.3f}" if stop else None,
            "reached": min(trace["reach_xy"], default=9.0) < REACH_XY_M,
            "min_reach_xy_m": round(min(trace["reach_xy"], default=9.0), 3),
            "first_close_step": closes[0] if closes else None,
            "reach_xy_at_first_close_m": round(trace["reach_xy"][closes[0]], 3) if closes else None,
            "grasped": max(trace["lift"], default=0.0) > LIFT_M,
            "max_lift_m": round(max(trace["lift"], default=0.0), 3),
            "goal_dist_start_m": round(trace["goal_dist"][0], 3) if trace["goal_dist"] else None,
            "goal_dist_min_m": round(min(trace["goal_dist"], default=9.0), 3),
            "goal_dist_end_m": round(trace["goal_dist"][-1], 3) if trace["goal_dist"] else None,
            "part_moved_m": round(float(np.linalg.norm(env.part_pose(goal.part)[0] - start_pos)), 3),
            "tcp_force_peak_n": round(float(peaks.get("tcp_force_n", 0.0)), 0),
            "flange_peak_mps": round(flange_peak[0], 3),
            "act_s": round(sum(act_ms) / 1000, 1), "act_ms": act_ms, "load_s": round(_policy.load_s, 2),
            "seconds": round(time.perf_counter() - started, 1),
            # every TRACE_EVERY-th step: (step, TCP-part xy, TCP height above the part, close command, part lift)
            "trace": [(i + 1, round(trace["reach_xy"][i], 3), round(trace["tcp_height"][i], 3),
                       int(trace["close_cmd"][i]), round(trace["lift"][i], 3))
                      for i in range(TRACE_EVERY - 1, len(trace["lift"]), TRACE_EVERY)],
        }
    finally:
        env.close()


def run_rollouts(jobs: list[tuple[str, int, str, int]], workers: int, holdout: bool,
                 runtime: dict | None = None) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=True, with_holdout=holdout)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(packs_dir, runtime)) as pool:
            return list(pool.map(rollout, jobs, chunksize=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--profile", choices=("public", "eval"), default="public")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--holdout", action="store_true", help="also load tools/eval/tasks_holdout")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trace", action="store_true", help="print each repetition's coarse trace")
    ap.add_argument("--runtime", default="", help='ActRuntime overrides as JSON, e.g. {"execute_steps": 4}')
    args = ap.parse_args()
    lo, _, hi = args.seeds.partition("-")
    jobs = [(task, seed, args.profile, args.max_steps)
            for task in args.tasks.split(",") for seed in range(int(lo), int(hi or lo) + 1)]
    rows = run_rollouts(jobs, args.workers, args.holdout, json.loads(args.runtime) if args.runtime else None)
    for row in rows:
        print(f"{row['task']} seed {row['seed']}: {stage(row)} | steps {row['steps']}, pts {row['points']}, "
              f"min TCP-part xy {row['min_reach_xy_m']} m, first close at step {row['first_close_step']} "
              f"({row['reach_xy_at_first_close_m']} m off), max lift {row['max_lift_m']} m, goal dist "
              f"{row['goal_dist_start_m']} -> min {row['goal_dist_min_m']} -> end {row['goal_dist_end_m']} m, "
              f"force peak {row['tcp_force_peak_n']:.0f} N, flange peak {row['flange_peak_mps']:.2f} m/s")
        if args.trace:
            print("   step:xy/height/close/lift  " + "  ".join(
                f"{step}:{xy:.2f}/{height:.2f}/{close}/{lift:.2f}" for step, xy, height, close, lift in row["trace"]))
    stages: dict[str, int] = {}
    for row in rows:
        key = stage(row).split(" (")[0]
        stages[key] = stages.get(key, 0) + 1
    print("stages:", json.dumps(stages))
    print(summary_table(rows))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "rollouts.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
