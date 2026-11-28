"""Record publicly available ground truth from an rc_engine HTTP server."""
from __future__ import annotations

import argparse
import base64
import itertools
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError
from urllib.request import urlopen

from policy.common.config import MAX_STEPS
from policy.episode import TargetTracker
from policy.kinematics import Kinematics
from policy.safety import joint_delta, validate_action
from tools.train.perception.eval_fixture import REPO_ROOT, ROOMS, body_pose, parse_seeds, post

CAMERAS = ("wrist", "left", "right")
TARGET_TOLERANCE_RAD = 1e-12
LOOK_STEP_RAD = 0.01
LOOK_STEPS = 8
DEFAULT_STEPS = 16
ActionSource = Callable[[dict[str, Any]], dict[str, Any]]


def load_tasks(directory: Path) -> dict[str, dict]:
    """Index the public tabletop definitions from an engine task pack."""
    if not directory.is_dir():
        raise ValueError(f"missing task pack: {directory}")
    tasks = {}
    for path in sorted(directory.glob("*.json")):
        doc = json.loads(path.read_text())
        for task in doc["tasks"] if "tasks" in doc else [doc]:
            if task.get("visibility") == "public" and task.get("kind") == "tabletop":
                task_id = task["task_id"]
                if task_id in tasks:
                    raise ValueError(f"duplicate task {task_id!r} in {directory}")
                tasks[task_id] = task
    return tasks


def get_render_pose(response: dict) -> dict:
    if not response.get("render_pose"):
        raise ValueError("engine did not return render_pose; use a public tabletop task")
    return response["render_pose"]


def fixture_in_base(bodies: dict, base_z: float) -> list[float]:
    position, _ = body_pose(bodies, "fixture", base_z)
    return [*position.tolist(), *bodies["fixture"][3:]]


def episode_metadata(task: dict, seed: int, reset: dict, frame_every: int,
                     camera_poses: dict | None = None) -> dict:
    pose = get_render_pose(reset)
    snapshot = reset["simulator_state"]
    variant = pose["variant"]
    if pose["task"] != task["task_id"] or snapshot["episode"]["seed"] != seed:
        raise ValueError("reset does not match the requested task and seed")
    variants = task.get("variants")
    if variant != (seed % len(variants) if variants else 0):
        raise ValueError(f"engine variant {variant} does not match the task definition")
    base_z = pose["bodies"]["base_link"][2]
    meta = {
        "task": task["task_id"], "seed": seed, "room": pose["room"],
        "profile": snapshot["episode"]["profile"], "instruction": reset["observation"]["instruction"],
        "variant": variant, "goals": (variants[variant] if variants else task)["goals"],
        "clutter": snapshot["clutter"], "parts": pose["parts"], "base_z": base_z,
        "fixture_pose": fixture_in_base(pose["bodies"], base_z), "frame_every": frame_every,
    }
    actual_cameras = camera_poses if camera_poses is not None else pose.get("camera_poses")
    if actual_cameras:
        meta["camera_poses"] = actual_cameras
    return meta


def step_label(response: dict, target: list[float], action: dict | None) -> dict:
    proprio = response["observation"]["proprio"]
    return {"step": response["step"], "joint_pos": proprio["joint_pos"], "target": target,
            **({"joint_vel": proprio["joint_vel"]} if "joint_vel" in proprio else {}),
            "gripper": proprio["gripper"], "action": action, "bodies": get_render_pose(response)["bodies"]}


def write_views(directory: Path, images: dict, step: int | None = None) -> None:
    for role in CAMERAS:
        path = directory / (f"{role}.jpg" if step is None else f"{role}/{step:05d}.jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(images[role], validate=True))


def _vector(value: Any, size: int) -> bool:
    return (isinstance(value, list) and len(value) == size
            and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def read_episode(directory: Path) -> tuple[dict, list[dict]]:
    """Read labels and validate their shape, alignment, and required JPEG paths."""
    meta = json.loads((directory / "meta.json").read_text())
    required = {"task", "seed", "room", "profile", "instruction", "variant", "goals",
                "parts", "clutter", "base_z", "fixture_pose", "frame_every"}
    if not required <= meta.keys():
        raise ValueError(f"missing metadata: {sorted(required - meta.keys())}")
    every = meta["frame_every"]
    if type(every) is not int or every < 1:
        raise ValueError("frame_every must be a positive integer")
    if (not isinstance(meta["goals"], list) or not isinstance(meta["parts"], dict)
            or not isinstance(meta["clutter"], list)
            or not all(isinstance(name, str) and f"part_{name}" in meta["parts"] for name in meta["clutter"])
            or not _vector([meta["base_z"]], 1) or not _vector(meta["fixture_pose"], 7)):
        raise ValueError("invalid goals, parts, clutter or fixture metadata")
    with (directory / "steps.jsonl").open() as stream:
        steps = [json.loads(line) for line in stream]
    if not steps:
        raise ValueError("episode has no steps")
    for i, row in enumerate(steps):
        if type(row["step"]) is not int or row["step"] != i:
            raise ValueError(f"expected contiguous step {i}, got {row['step']!r}")
        if not _vector(row["joint_pos"], 6) or not _vector(row["target"], 6):
            raise ValueError(f"invalid joint_pos or target at step {i}")
        if not _vector([row["gripper"]], 1) or not 0 <= row["gripper"] <= 1:
            raise ValueError(f"invalid gripper at step {i}")
        if i == 0 and row["action"] is not None:
            raise ValueError("reset action must be null")
        if i > 0:
            _single_delta(row["action"])
        if (not {"base_link", "fixture", *meta["parts"]} <= row["bodies"].keys()
                or not all(_vector(pose, 7) for pose in row["bodies"].values())):
            raise ValueError(f"missing or invalid body poses at step {i}")
    initial_bodies = steps[0]["bodies"]
    if (abs(meta["base_z"] - initial_bodies["base_link"][2]) > 1e-6
            or any(abs(a - b) > 1e-6 for a, b in zip(
                fixture_in_base(initial_bodies, meta["base_z"]), meta["fixture_pose"]))):
        raise ValueError("fixture metadata does not match step 0")
    expected = {f"{step:05d}.jpg" for step in range(0, len(steps), every)}
    for role in CAMERAS:
        if not (directory / "goal" / f"{role}.jpg").is_file():
            raise ValueError(f"missing goal image: {role}")
        if {p.name for p in (directory / "frames" / role).glob("*.jpg") if p.is_file()} != expected:
            raise ValueError(f"frame set for {role} does not match frame_every={every}")
    return meta, steps


def _single_delta(action: dict) -> tuple[tuple[float, ...], float]:
    if not isinstance(action, dict) or action.get("type") != "joint_delta":
        raise ValueError("expected one joint_delta per recorded step")
    return validate_action(action)[0]


def look_action(observation: dict) -> dict:
    direction = 1 if observation["step"] % (2 * LOOK_STEPS) < LOOK_STEPS else -1
    return joint_delta([direction * LOOK_STEP_RAD, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0)


def record_episode(engine: str, out: Path, task: dict, seed: int, profile: str, room: str | None,
                   max_steps: int, frame_every: int, tracker: TargetTracker,
                   action_source: ActionSource = look_action, *, action_uses_response: bool = False,
                   finish_metadata: Callable[[dict, dict, dict], None] | None = None) -> dict:
    """Drive one public episode, publish its folder, and return recording statistics."""
    if not 0 <= max_steps <= MAX_STEPS or frame_every < 1:
        raise ValueError(f"steps must be in [0, {MAX_STEPS}] and frame_every must be positive")
    start = time.perf_counter()
    options = {"profile": profile}
    if room is not None:
        options["room"] = room
    result = post(engine, "/reset", {"task_id": task["task_id"], "seed": seed, "options": options,
                                     "max_steps": max(1, max_steps), "render_pose": True})
    meta = episode_metadata(task, seed, result, frame_every)
    if meta["profile"] != profile or (room is not None and meta["room"] != room):
        raise ValueError("engine did not apply the requested room/profile")
    for field in ("task", "room", "profile"):
        value = meta[field]
        if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None:
            raise ValueError(f"invalid episode {field}: {value!r}")
    name = f"{meta['task']}_s{seed}_{meta['room']}_{profile}"
    out = out.resolve()
    destination = out / name
    if destination.resolve().parent != out:
        raise ValueError("episode destination is outside the output directory")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    tracker.reset()
    max_error = 0.0
    action = None
    episode_id = result["episode_id"]
    with tempfile.TemporaryDirectory(prefix=".recording-", dir=out) as scratch:
        folder = Path(scratch) / name
        write_views(folder / "goal", result["observation"]["goal"])
        clamps: dict[str, int] = {}
        with (folder / "steps.jsonl").open("w") as labels:
            for step in range(max_steps + 1):
                if (result["episode_id"] != episode_id or result["step"] != step
                        or result["observation"]["step"] != step):
                    raise ValueError(f"engine returned an unexpected episode/step at step {step}")
                target = tracker.target.tolist()
                snapshot_target = result["simulator_state"]["target"]
                if not _vector(snapshot_target, 6):
                    raise ValueError(f"invalid simulator_state.target at step {step}")
                error = max(abs(a - b) for a, b in zip(target, snapshot_target))
                if error > TARGET_TOLERANCE_RAD:
                    raise ValueError(f"commanded target disagrees with snapshot at step {step}: {error:.3g} rad")
                max_error = max(max_error, error)
                labels.write(json.dumps(step_label(result, target, action), allow_nan=False) + "\n")
                if step % frame_every == 0:
                    write_views(folder / "frames", result["observation"]["images"], step)
                if result["done"] or step == max_steps:
                    break
                action = action_source(result if action_uses_response else result["observation"])
                values, _ = _single_delta(action)
                result = post(engine, "/step", {"episode_id": episode_id, "step": step, "action": action,
                                                "render_pose": True})
                tracker.apply(values)
                if finish_metadata is not None:
                    for key, value in result.get("info", {}).get("speed_scaled", {}).items():
                        clamps[key] = clamps.get(key, 0) + value
        if finish_metadata is not None:
            finish_metadata(meta, result, {"steps": step, "clamps": clamps, "max_target_error_rad": max_error})
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        files = [path for path in folder.rglob("*") if path.is_file()]
        size = sum(path.stat().st_size for path in files)
        folder.rename(destination)
    return {"episode": name, "steps": step, "seconds": time.perf_counter() - start,
            "files": len(files), "bytes": size, "max_target_error_rad": max_error}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", default="0", help="comma-separated seeds and inclusive ranges")
    parser.add_argument("--rooms", help="all, seed, or a comma-separated list of rooms (eval requires seed)")
    parser.add_argument("--profile", choices=("public", "eval"), default="public")
    parser.add_argument("--tasks", help="comma-separated task IDs (default: all public tasks in the selected packs)")
    parser.add_argument("--task-packs", type=Path, action="append", default=[])
    parser.add_argument("--steps", type=int, help="maximum applied actions; defaults to file length or 16")
    parser.add_argument("--frame-every", type=int, default=1)
    parser.add_argument("--actions", type=Path, help="JSON array of joint_delta actions, replayed each episode")
    args = parser.parse_args(argv)

    try:
        pack = Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack"))
        tasks = load_tasks(pack / "engine/rc_engine/assets/tasks")
        for pack in args.task_packs:
            extra = load_tasks(pack)
            if extra.keys() & tasks.keys():
                raise ValueError(f"duplicate task definitions in {pack}: {sorted(extra.keys() & tasks.keys())}")
            tasks.update(extra)
        selected = list(dict.fromkeys(args.tasks.split(","))) if args.tasks else sorted(tasks)
        if unknown := set(selected) - tasks.keys():
            raise ValueError(f"unknown public tabletop tasks: {sorted(unknown)}")
        seeds = list(dict.fromkeys(parse_seeds(args.seeds)))
        if not seeds or not all(0 <= seed < 2**32 for seed in seeds):
            raise ValueError("seeds must be in [0, 2**32)")
        room_arg = args.rooms or ("all" if args.profile == "public" else "seed")
        rooms = ROOMS if room_arg == "all" else (None,) if room_arg == "seed" else tuple(
            dict.fromkeys(room_arg.split(",")))
        if rooms != (None,) and (args.profile == "eval" or not set(rooms) <= set(ROOMS)):
            raise ValueError("eval requires --rooms seed; public supports all, seed or named rooms")
        action_source = look_action
        steps = DEFAULT_STEPS if args.steps is None else args.steps
        if args.actions is not None:
            actions = json.loads(args.actions.read_text())
            if not isinstance(actions, list) or not actions:
                raise ValueError("--actions requires a nonempty JSON array of joint_delta actions")
            for action in actions:
                _single_delta(action)
            steps = len(actions) if args.steps is None else args.steps
            if steps > len(actions):
                raise ValueError("--steps exceeds the number of actions in --actions")
            action_source = lambda obs: actions[obs["step"]]
        engine = args.engine.rstrip("/")
        with urlopen(engine + "/readyz", timeout=60) as response:
            ready = json.load(response)
        if not ready.get("ready"):
            raise ValueError(f"engine not ready: {ready}")
        if missing := set(selected) - set(ready["tasks"]):
            raise ValueError(f"engine does not serve {sorted(missing)}; mount the same task pack on the server")
        args.out.mkdir(parents=True, exist_ok=True)
        tracker = TargetTracker(Kinematics())
        for task_id, seed, room in itertools.product(selected, seeds, rooms):
            summary = record_episode(engine, args.out, tasks[task_id], seed, args.profile, room,
                                     steps, args.frame_every, tracker, action_source)
            print(json.dumps(summary), flush=True)
    except HTTPError as exc:
        parser.exit(1, f"engine HTTP {exc.code}: {exc.read().decode(errors='replace')}\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
