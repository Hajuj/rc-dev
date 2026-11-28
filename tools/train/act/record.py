"""B23 demonstrations: the privileged expert, in-process with rendering on, one `.npz` per successful episode.

Only repetitions that end `success` with no protective stop are kept. Per step: the proprio the policy sees
(`joint_pos`, `gripper`), the commanded target before the step, the gripper command in force before the step, and
the applied action (the change of the commanded target, the gripper command). Frames (wrist, left, right) are
kept every `frame_every` steps at the size ACT trains on, after the same JPEG round trip the engine server
applies; the three goal views are stored once.

    MUJOCO_GL=cgl PYTHONPATH=pack/engine:. python -m tools.train.act.record --out runs/<HHMM>-act/demos \
        --seeds 1000-1063 --profiles public,eval --workers 6

With `--noise` the arm is pushed off the expert's path while it is recorded (a smooth random joint offset that
fades out near the table, so grasps and releases stay clean). The expert keeps planning along its own path; the
stored `intended` targets are that path, so the label at a perturbed state is "go back to the path and carry
on": the recovery behaviour clean demonstrations never show.

Seeds below 1000 are refused (0-9 are the evaluation seeds) and held-out tasks are never loaded.
"""
from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from policy.common.config import MAX_JOINT_STEP_RAD, TABLE_Z_M
from tools.eval.packs import build_task_packs
from tools.train.act.tasks import EXPERT_TASKS, MIN_TRAIN_SEED

CAMERAS = ("wrist", "left", "right")
_catalog: Any = None
_controller: Any = None


@dataclass(frozen=True)
class RecordConfig:
    width: int = 320
    height: int = 180
    jpeg_quality: int = 90      # the engine server's default for policy frames
    frame_every: int = 2        # frames kept at steps 0, frame_every, 2*frame_every, ...
    max_steps: int = 700        # the expert's successes end well before this; longer runs are failures
    # Perturbation (0 = clean demonstrations): stationary std of the joint offset, rad, at an episode level of 1.
    noise_rad: float = 0.0
    noise_tau_steps: float = 40.0       # correlation time of the offset
    noise_full_height_m: float = 0.27   # TCP height above the table from which the offset is at full strength
    noise_zero_height_m: float = 0.17   # ... and below which it is zero (grasp and release heights)
    noise_min_level: float = 0.3        # per-episode level is uniform in [noise_min_level, 1]


def _init_worker(packs_dir: str, params_path: str | None) -> None:
    global _catalog, _controller
    tasks = importlib.import_module("rc_engine.tasks")  # dev-only: pack/engine on PYTHONPATH
    packs = importlib.import_module("rc_engine.packs")
    from policy.config import load_params
    from policy.controller import Controller
    from policy.kinematics import Kinematics

    _catalog = tasks.builtin_catalog()
    packs.load_packs(packs_dir, _catalog)
    _controller = Controller(Kinematics(), load_params(params_path))


def encode_frame(rgb: np.ndarray, cfg: RecordConfig) -> bytes:
    """Engine frame -> the JPEG the policy would receive -> decoded, resized like the runtime -> stored JPEG."""
    import cv2

    from policy.learned.act_config import resize_bgr

    quality = [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality]
    ok, sent = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), quality)
    received = cv2.imdecode(sent, cv2.IMREAD_COLOR) if ok else None
    if received is None:
        raise ValueError("frame did not survive the JPEG round trip")
    ok, stored = cv2.imencode(".jpg", resize_bgr(received, cfg.width, cfg.height), quality)
    if not ok:
        raise ValueError("frame could not be encoded")
    return stored.tobytes()


def episode_path(out_dir: Path, task: str, profile: str, seed: int) -> Path:
    return out_dir / f"{task}__{profile}__{seed}.npz"


class Perturbation:
    """A smooth random joint offset (Ornstein-Uhlenbeck), scaled down to zero as the TCP nears the table."""

    def __init__(self, cfg: RecordConfig, seed: int, task: str) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng([seed, *task.encode()])
        self.level = self.rng.uniform(cfg.noise_min_level, 1.0) if cfg.noise_rad > 0 else 0.0
        self.z = np.zeros(6)

    def offset(self, intended: np.ndarray) -> np.ndarray:
        """The offset to add to the expert's intended target at this step."""
        cfg = self.cfg
        if self.level == 0.0:
            return np.zeros(6)
        sigma = self.level * cfg.noise_rad
        self.z = self.z * (1 - 1 / cfg.noise_tau_steps) + sigma * np.sqrt(2 / cfg.noise_tau_steps) * self.rng.normal(size=6)
        height = float(_controller.kin.tcp(intended).position[2]) - TABLE_Z_M
        span = cfg.noise_full_height_m - cfg.noise_zero_height_m
        return self.z * float(np.clip((height - cfg.noise_zero_height_m) / span, 0.0, 1.0))


def record_episode(env: Any, task: str, profile: str, seed: int, cfg: RecordConfig) -> tuple[dict, dict | None]:
    """Run one repetition. Returns (summary, arrays); arrays is None unless it ended in success without a stop."""
    from policy.safety import sanitize, validate_action
    from tools.expert.expert import scene_from_engine, task_spec_from_engine

    joint_delta = importlib.import_module("rc_engine.schema").JointDelta
    env.render = True
    obs = env.reset(seed=seed, options={"profile": profile} if profile != "public" else None)
    goal = {cam: encode_frame(frame, cfg) for cam, frame in env.spec.episode_goal.frames().items()}
    _controller.reset()
    spec = task_spec_from_engine(env.task)
    perturb = Perturbation(cfg, seed, task)
    frames: dict[str, list[bytes]] = {cam: [encode_frame(obs.images[cam], cfg)] for cam in CAMERAS}
    frame_steps = [0]
    rows: dict[str, list] = {k: [] for k in ("joint_pos", "gripper", "target", "prev_gripper", "delta",
                                             "intended", "action_gripper")}
    # `intended` is the expert's own path: it plans from there, as if nothing had pushed the arm off it.
    intended = np.array(env.target, dtype=np.float64)
    step, result, stop, tracker_error, command = 0, None, None, 0.0, 1.0
    while step < cfg.max_steps and not (result is not None and result.done):
        actions = _controller.plan(scene_from_engine(env, step), spec, tuple(intended), command,
                                   observed_gripper=float(obs.gripper))
        action = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        for values, gripper in validate_action(sanitize(action, command)):
            before = np.array(env.target, dtype=np.float64)
            intended = intended + np.asarray(values)
            applied = np.clip(intended + perturb.offset(intended) - before, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
            rows["joint_pos"].append(np.asarray(obs.joint_pos, dtype=np.float32))
            rows["gripper"].append(float(obs.gripper))
            rows["target"].append(before.astype(np.float32))
            rows["prev_gripper"].append(command)
            rows["intended"].append(intended.astype(np.float32))
            env.render = (step + 1) % cfg.frame_every == 0
            result = env.step(joint_delta(tuple(float(v) for v in applied), gripper))
            obs, step, command = result.obs, step + 1, float(gripper)
            rows["delta"].append((np.asarray(env.target, dtype=np.float64) - before).astype(np.float32))
            rows["action_gripper"].append(command)
            if perturb.level == 0.0:   # clean: the engine's target must be exactly the expert's path
                tracker_error = max(tracker_error, float(np.max(np.abs(intended - env.target))))
            if obs.images:
                frame_steps.append(step)
                for cam in CAMERAS:
                    frames[cam].append(encode_frame(obs.images[cam], cfg))
            stop = stop or (result.limits or {}).get("protective_stop")
            if result.done or step >= cfg.max_steps:
                break
    success = bool(result is not None and result.success and not stop)
    summary = {"task": task, "profile": profile, "seed": seed, "steps": step, "success": success,
               "points": float(result.score) if result else 0.0,
               "quality": float(result.quality or 0.0) if result else 0.0,
               "protective_stop": str(stop.get("limit")) if stop else None,
               "tracker_error_rad": tracker_error, "noise_level": round(float(perturb.level), 3),
               "instruction": str(env.task.instruction or "")}
    if not success:
        return summary, None
    keep = [i for i, s in enumerate(frame_steps) if s < step]   # the frame after the last action has no action
    arrays: dict[str, np.ndarray] = {name: np.asarray(values, dtype=np.float32) for name, values in rows.items()}
    arrays["frame_steps"] = np.asarray([frame_steps[i] for i in keep], dtype=np.int32)
    for cam in CAMERAS:
        blobs = [frames[cam][i] for i in keep]
        arrays[f"img_{cam}"] = np.frombuffer(b"".join(blobs), dtype=np.uint8)
        arrays[f"off_{cam}"] = np.cumsum([0, *(len(b) for b in blobs)]).astype(np.int64)
        arrays[f"goal_{cam}"] = np.frombuffer(goal[cam], dtype=np.uint8)
    arrays["meta"] = np.frombuffer(json.dumps({**summary, **asdict(cfg)}).encode(), dtype=np.uint8)
    return summary, arrays


def record_shard(job: tuple[str, str, list[int], str, RecordConfig]) -> list[dict]:
    """All seeds of one (task, profile) with one environment; existing episode files are skipped."""
    task, profile, seeds, out_dir, cfg = job
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = _catalog.make(task)
    summaries = []
    try:
        for seed in seeds:
            path = episode_path(out, task, profile, seed)
            started = time.perf_counter()
            try:
                summary, arrays = record_episode(env, task, profile, seed, cfg)
                if arrays is not None:
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, **arrays)
                    tmp.rename(path)
            except Exception as exc:  # noqa: BLE001 - one broken repetition must not stop the shard
                summary = {"task": task, "profile": profile, "seed": seed, "success": False, "steps": 0,
                           "error": f"{type(exc).__name__}: {exc}"}
            summary["seconds"] = round(time.perf_counter() - started, 2)
            summaries.append(summary)
    finally:
        env.close()
    return summaries


def make_jobs(tasks: list[str], profiles: list[str], seeds: list[int], out_dir: str, cfg: RecordConfig,
              shard: int = 8) -> list[tuple[str, str, list[int], str, RecordConfig]]:
    if any(seed < MIN_TRAIN_SEED for seed in seeds):
        raise ValueError(f"training seeds start at {MIN_TRAIN_SEED}; lower seeds are evaluation seeds")
    return [(task, profile, seeds[i:i + shard], out_dir, cfg)
            for task in tasks for profile in profiles for i in range(0, len(seeds), shard)]


def run_jobs(jobs: list, workers: int, params: str | None = None) -> list[dict]:
    """Record every shard with `workers` processes; the pack directory never includes the held-out tasks."""
    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=True, with_holdout=False)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(packs_dir, params)) as pool:
            return [row for rows in pool.map(record_shard, jobs, chunksize=1) for row in rows]


def counts_by_task(summaries: list[dict]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for row in summaries:
        cell = table.setdefault(f"{row['task']} ({row['profile']})", {"attempts": 0, "kept": 0, "stops": 0})
        cell["attempts"] += 1
        cell["kept"] += int(bool(row.get("success")))
        cell["stops"] += int(bool(row.get("protective_stop")))
    return table


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for chunk in text.split(","):
        lo, _, hi = chunk.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default=",".join(EXPERT_TASKS))
    ap.add_argument("--profiles", default="public,eval")
    ap.add_argument("--seeds", default="1000-1007")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--params", default=None, help="ControllerParams JSON")
    ap.add_argument("--noise", type=float, default=0.0, help="perturbation std in rad (0 = clean; 0.01 is strong)")
    args = ap.parse_args()
    started = time.perf_counter()
    jobs = make_jobs(args.tasks.split(","), args.profiles.split(","), parse_seeds(args.seeds), str(args.out),
                     RecordConfig(noise_rad=args.noise))
    summaries = run_jobs(jobs, args.workers, args.params)
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=1))
    for name, cell in sorted(counts_by_task(summaries).items()):
        print(f"{name}: kept {cell['kept']}/{cell['attempts']}, protective stops {cell['stops']}")
    kept = sum(bool(r.get("success")) for r in summaries)
    print(f"kept {kept}/{len(summaries)} episodes in {time.perf_counter() - started:.0f} s; "
          f"max tracker error {max((r.get('tracker_error_rad', 0.0) for r in summaries), default=0.0):.2e} rad")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
