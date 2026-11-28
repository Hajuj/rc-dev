"""Record phase-gated DART rollouts in the B23 ACT demo format."""
from __future__ import annotations

import importlib
import json
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import numpy as np

from policy.common.config import MAX_JOINT_STEP_RAD
from policy.controller import Controller, Phase
from policy.kinematics import Kinematics
from policy.safety import validate_action
from tools.eval.packs import build_task_packs
from tools.expert.expert import scene_from_engine, task_spec_from_engine
from tools.train.act_sean.schedule import Episode

VIEWS = ("wrist", "left", "right")
FRAME_EVERY = 2
WIDTH, HEIGHT = 320, 180
FADE_STEPS = 12
MAX_STEPS = 700


class DartExpert(Controller):
    perturbable = False

    def _advance(self, scene, spec, target, gripper, observed_gripper):
        before = self.state.phase
        super()._advance(scene, spec, target, gripper, observed_gripper)
        self.perturbable = (before, self.state.phase) in {
            (Phase.PREGRASP, Phase.DESCEND), (Phase.OVER_SEAT, Phase.INSERT),
        }


class Noise:
    def __init__(self, episode: Episode):
        rng = np.random.default_rng([episode.seed, *episode.task.encode()])
        self.size = rng.uniform(0.005, 0.010)
        self.direction = rng.normal(size=6)
        self.direction /= np.linalg.norm(self.direction)

    def offset(self, kin: Kinematics, q: np.ndarray, remaining: int, elapsed: int) -> np.ndarray:
        envelope = min(1.0, min(remaining, elapsed) / FADE_STEPS)
        speed = np.linalg.norm(kin.tcp_jacobian(q)[:3] @ self.direction)
        return self.direction * min(0.04, self.size / max(speed, 1e-9)) * envelope


def encode_frame(rgb: np.ndarray) -> bytes:
    import cv2

    quality = [cv2.IMWRITE_JPEG_QUALITY, 90]
    ok, sent = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), quality)
    if not ok:
        raise ValueError("engine frame could not be encoded")
    decoded = cv2.imdecode(sent, cv2.IMREAD_COLOR)
    resized = cv2.resize(decoded, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    ok, stored = cv2.imencode(".jpg", resized, quality)
    if not ok:
        raise ValueError("ACT frame could not be encoded")
    return stored.tobytes()


def record(env: Any, expert: DartExpert, episode: Episode) -> tuple[dict, dict | None]:
    joint_delta = importlib.import_module("rc_engine.schema").JointDelta
    env.render = True
    obs = env.reset(seed=episode.seed, options={"profile": episode.profile} if episode.profile != "public" else None)
    goal = {cam: encode_frame(frame) for cam, frame in env.spec.episode_goal.frames().items()}
    expert.reset()
    spec = task_spec_from_engine(env.task)
    noise = Noise(episode)
    rows = {key: [] for key in ("joint_pos", "gripper", "target", "prev_gripper", "delta",
                               "intended", "action_gripper")}
    frames = {cam: [] for cam in VIEWS}
    frame_steps = []
    intended = np.array(env.target, dtype=float)
    step, result, stop, grip, elapsed, peak_offset = 0, None, None, 1.0, 0, 0.0
    while step < MAX_STEPS and not (result and result.done):
        if not expert._queue:
            elapsed = 0
            intended = np.array(env.target, dtype=float)
        actions = expert.plan(scene_from_engine(env, step), spec, tuple(intended), grip,
                              observed_gripper=float(obs.gripper))
        for index, (delta, next_grip) in enumerate(validate_action({"type": "action_chunk", "actions": actions})):
            before = np.asarray(env.target, dtype=float).copy()
            if step % FRAME_EVERY == 0:
                frame_steps.append(step)
                for cam in VIEWS:
                    frames[cam].append(encode_frame(obs.images[cam]))
            intended += delta
            elapsed += 1
            offset = (noise.offset(expert.kin, intended, len(expert._queue) + len(actions) - index - 1, elapsed)
                      if expert.perturbable else np.zeros(6))
            applied = np.clip(intended + offset - before, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
            rows["joint_pos"].append(obs.joint_pos)
            rows["gripper"].append(obs.gripper)
            rows["target"].append(before)
            rows["prev_gripper"].append(grip)
            rows["intended"].append(intended.copy())
            rows["action_gripper"].append(next_grip)
            env.render = (step + 1) % FRAME_EVERY == 0
            result = env.step(joint_delta(tuple(applied), next_grip))
            obs, step, grip = result.obs, step + 1, next_grip
            rows["delta"].append(np.asarray(env.target) - before)
            if np.any(offset):
                peak_offset = max(peak_offset, float(np.linalg.norm(
                    expert.kin.tcp(env.target).position - expert.kin.tcp(intended).position)))
            stop = (result.limits or {}).get("protective_stop")
            if result.done or stop or step >= MAX_STEPS:
                break
        if stop:
            break
    success = bool(result and result.success and not stop)
    summary = {"task": episode.task, "seed": episode.seed, "profile": episode.profile, "success": success,
               "steps": step, "quality": result.quality if result else None,
               "points": result.score if result else 0.0, "protective_stop": stop,
               "tcp_offset_peak_m": peak_offset, "instruction": str(env.task.instruction or ""),
               "width": WIDTH, "height": HEIGHT, "frame_every": FRAME_EVERY}
    if not success:
        return summary, None
    arrays = {key: np.asarray(values, dtype=np.float32) for key, values in rows.items()}
    arrays["frame_steps"] = np.asarray(frame_steps, dtype=np.int32)
    for cam in VIEWS:
        arrays[f"img_{cam}"] = np.frombuffer(b"".join(frames[cam]), dtype=np.uint8)
        arrays[f"off_{cam}"] = np.cumsum([0, *(len(blob) for blob in frames[cam])], dtype=np.int64)
        arrays[f"goal_{cam}"] = np.frombuffer(goal[cam], dtype=np.uint8)
    arrays["meta"] = np.frombuffer(json.dumps(summary).encode(), dtype=np.uint8)
    return summary, arrays


_catalog: Any = None
_expert: DartExpert | None = None


def _init_worker(pack: Path) -> None:
    global _catalog, _expert
    _catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()
    importlib.import_module("rc_engine.packs").load_packs(pack, _catalog)
    _expert = DartExpert(Kinematics())


def _episode(work: tuple[Episode, Path]) -> dict:
    ep, out = work
    env = _catalog.make(ep.task)
    try:
        assert _expert is not None
        summary, arrays = record(env, _expert, ep)
    finally:
        env.close()
    if arrays is not None:
        name = f"{ep.task}__{ep.profile}__{ep.seed}.npz"
        np.savez(out / name, **arrays)
        summary["file"] = f"episodes/{name}"
    print(json.dumps(summary), flush=True)
    return summary


def capture(episodes: list[Episode], directory: Path, workers: int = 4) -> list[dict]:
    out = directory / "episodes"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        pack = build_task_packs(Path(scratch) / "packs")
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(pack,)) as pool:
            return list(pool.map(_episode, ((ep, out) for ep in episodes)))


def recover(episodes: list[Episode], directory: Path, previous: list[Path]) -> tuple[list[dict], list[Episode]]:
    out = directory / "episodes"
    out.mkdir(parents=True, exist_ok=True)
    recovered, pending = [], []
    for ep in episodes:
        name = f"episodes/{ep.task}__{ep.profile}__{ep.seed}.npz"
        for shard in (directory, *previous):
            source = shard / name
            if not source.is_file():
                continue
            try:
                with ZipFile(source) as archive:
                    if archive.testzip() is not None:
                        continue
                with np.load(source, allow_pickle=False) as data:
                    row = json.loads(data["meta"].tobytes())
            except (BadZipFile, EOFError, ValueError, KeyError):
                continue
            if ((row["task"], row["seed"], row["profile"]) != (ep.task, ep.seed, ep.profile)
                    or not row["success"] or row["protective_stop"]):
                continue
            if shard != directory:
                shutil.copy2(source, directory / name)
            recovered.append({**row, "file": name})
            break
        else:
            pending.append(ep)
    return recovered, pending
