"""Record rendered B07 trajectories using the B35 episode schema."""
from __future__ import annotations

import itertools
import json
import tarfile
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from policy.controller import Controller
from policy.episode import EpisodeState, TargetTracker
from policy.safety import joint_delta, validate_action
from tools.expert.expert import _matrix_to_quat, scene_from_engine, task_spec_from_engine
from tools.train.perception.eval_fixture import ROOMS, parse_seeds
from tools.train.perception.record_gt import (
    TARGET_TOLERANCE_RAD,
    episode_metadata,
    step_label,
    write_views,
)

JPEG_QUALITY = 90


def sweep(tasks: str, seeds: str, rooms: str, profile: str,
          episodes: int = 0) -> list[tuple[str, int, str | None]]:
    task_ids = tuple(dict.fromkeys(tasks.split(",")))
    seed_ids = tuple(dict.fromkeys(parse_seeds(seeds)))
    if not all(task and task == Path(task).name for task in task_ids):
        raise ValueError("expected comma-separated task IDs")
    if not seed_ids or not all(0 <= seed < 2**32 for seed in seed_ids):
        raise ValueError("expected seeds in [0, 2**32)")
    if profile not in ("public", "eval"):
        raise ValueError("profile must be public or eval")
    room_ids = (None,) if rooms == "seed" else ROOMS if rooms == "all" else tuple(
        dict.fromkeys(rooms.split(",")))
    if room_ids != (None,) and (profile == "eval" or not set(room_ids) <= set(ROOMS)):
        raise ValueError("eval requires --rooms seed; public supports all, seed or named rooms")
    grid = [(task, seed, room) for seed, task, room in itertools.product(seed_ids, task_ids, room_ids)]
    if not 0 <= episodes <= len(grid):
        raise ValueError(f"episode count must be in [0, {len(grid)}]")
    return grid[:episodes] if episodes else grid


def _camera_poses(env: Any) -> dict[str, list[float]]:
    poses = {}
    for role in ("left", "right"):
        camera = env.model.camera(role).id
        rotation = env.data.cam_xmat[camera].reshape(3, 3)
        poses[role] = [*env.data.cam_xpos[camera].tolist(), *_matrix_to_quat(rotation)]
    return poses


def record_episode(env: Any, task: dict, seed: int, room: str | None, profile: str,
                   steps: int, controller: Controller, directory: Path, part_catalog: dict[str, dict]) -> dict:
    schema = import_module("rc_engine.schema")
    options = {"profile": profile, **({"room": room} if room is not None else {})}
    env.render = True
    env.configure_episode("three_view", steps)
    obs = env.reset(seed, options=options)
    directory.mkdir()
    reset = {"render_pose": env.render_pose(), "observation": {"instruction": env.spec.sentence()},
             "simulator_state": env.replay_snapshot()}
    meta = episode_metadata(task, seed, reset, 1, camera_poses=_camera_poses(env))
    meta["simready_parts"] = {body: part_catalog[kit_id] for body, (kit_id, _) in meta["parts"].items()}
    write_views(directory / "goal", env.spec.episode_goal.jpeg(JPEG_QUALITY))
    controller.reset()
    spec = task_spec_from_engine(env.task)
    state, tracker = EpisodeState(controller.kin), TargetTracker(controller.kin)
    result = None
    max_error = 0.0
    remaining = iter(())
    action = None
    clamps: dict[str, int] = {}
    with (directory / "steps.jsonl").open("w") as labels:
        for step in range(steps + 1):
            response = {"step": step, "observation": {"proprio": schema.encode_proprio(obs)},
                        "render_pose": env.render_pose()}
            error = float(np.max(np.abs(tracker.target - env.target)))
            if error > TARGET_TOLERANCE_RAD:
                raise ValueError(f"commanded target disagrees with engine at step {step}: {error:.3g} rad")
            max_error = max(max_error, error)
            row = step_label(response, tracker.target.tolist(), action)
            row["joint_vel"] = response["observation"]["proprio"]["joint_vel"]
            labels.write(json.dumps(row, allow_nan=False) + "\n")
            write_views(directory / "frames", schema.encode_policy_images(obs.images, JPEG_QUALITY), step)
            if step == steps or (result is not None and result.done):
                break
            pair = next(remaining, None)
            if pair is None:
                state.begin_step("expert", step)
                actions = controller.plan(scene_from_engine(env, step), spec,
                                          tuple(state.target), state.gripper, observed_gripper=float(obs.gripper))
                proposal = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
                remaining = iter(validate_action(state.commit("expert", step, proposal)))
                pair = next(remaining)
            values, gripper = pair
            action = joint_delta(values, gripper)
            tracker.apply(values)
            result = env.step(schema.JointDelta(tuple(values), gripper))
            for key, value in (result.limits or {}).get("speed_scaled", {}).items():
                clamps[key] = clamps.get(key, 0) + value
            obs = result.obs
    meta.update(success=bool(result.success), quality=result.quality, score=result.score, done=result.done,
                quality_limit=result.quality_limit, steps=step, clamps=clamps,
                max_target_error_rad=max_error, expert_notes=list(controller.state.notes))
    (directory / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return meta


def archive_episode(source: Path, destination: Path, name: str) -> None:
    temporary = destination.with_suffix(".tmp")
    with tarfile.open(temporary, "w") as archive:
        archive.add(source, arcname=name)
    temporary.rename(destination)
