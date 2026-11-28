"""Record rendered B07 trajectories using the B35 episode schema."""
from __future__ import annotations

import itertools
import math
import tarfile
from collections.abc import Callable
from pathlib import Path

from policy.common.kit import KIT, PartKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
from policy.controller import Controller
from policy.controller.grasp import classify_bolt, quat_to_matrix
from policy.episode import EpisodeState
from policy.safety import joint_delta, validate_action
from tools.expert.expert import PARKED_Z
from tools.train.perception.eval_fixture import ROOMS, parse_seeds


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


def perception_sweep(tasks: list[str], episodes: int, room_at: Callable[[int, str], str],
                     *, profiles: tuple[str, ...] = ("public", "eval"), rooms: tuple[str, ...] = ROOMS,
                     ) -> list[tuple[str, int, str, str]]:
    cells = list(itertools.product(sorted(tasks), profiles, rooms))
    if not cells or episodes < len(cells):
        raise ValueError(f"need at least one episode per task/profile/room ({len(cells)} total)")
    per_cell, extra = divmod(episodes, len(cells))
    seeds: dict[tuple[str, str], list[int]] = {}
    for profile in profiles:
        pools = {room: [] for room in rooms}
        for seed in range(100 * (per_cell + 1)):
            if (room := room_at(seed, profile)) in pools:
                pools[room].append(seed)
            if min(map(len, pools.values())) > per_cell:
                break
        else:
            raise ValueError(f"could not find enough {profile} seeds in all rooms")
        seeds.update({(profile, room): pool for room, pool in pools.items()})
    return [(task, seed, room, profile)
            for i, (task, profile, room) in enumerate(cells)
            for seed in seeds[profile, room][:per_cell + (i < extra)]]


def scene_from_response(response: dict) -> SceneEstimate:
    pose = response["render_pose"]
    bodies = pose["bodies"]
    base_z = bodies["base_link"][2]
    fx, fy, _, *quat = bodies["fixture"]
    rot = quat_to_matrix(quat)
    fixture = FixtureEstimate((fx, fy, -base_z), math.atan2(rot[1, 0], rot[0, 0]))
    parts = []
    for body, (kit_id, _) in pose["parts"].items():
        x, y, z, *quat = bodies[body]
        if z < PARKED_Z:
            continue
        start = ({"start_state": classify_bolt(quat_to_matrix(quat)[:, 0])}
                 if kit_id in KIT and KIT[kit_id].kind == PartKind.BOLT else {})
        parts.append(PartEstimate(body.removeprefix("part_"), kit_id, (x, y, z - base_z), tuple(quat), **start))
    return SceneEstimate(fixture, tuple(parts), privileged=True, step=response["step"])


class ExpertActions:
    """Drive B07 through the HTTP pose feed while B35 records individual applied actions."""

    def __init__(self, controller: Controller, task: dict):
        self.controller = controller
        self.task = task
        self.state = EpisodeState(controller.kin)
        self.remaining = iter(())
        controller.reset()

    def __call__(self, response: dict) -> dict:
        pair = next(self.remaining, None)
        if pair is None:
            observation = response["observation"]
            task = self.task
            if variants := task.get("variants"):
                task = {**task, **variants[response["render_pose"]["variant"]]}
            goals = tuple(Placement(goal["part"], goal.get("seat", ""), on=goal.get("on", ""),
                                    pose=goal.get("pose", "")) for goal in task["goals"])
            spec = TaskSpec(goals, bool(task.get("ordered")), observation["instruction"])
            episode, step = response["episode_id"], response["step"]
            self.state.begin_step(episode, step)
            actions = self.controller.plan(scene_from_response(response), spec, tuple(self.state.target),
                                           self.state.gripper, observed_gripper=observation["proprio"]["gripper"])
            proposal = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
            self.remaining = iter(validate_action(self.state.commit(episode, step, proposal)))
            pair = next(self.remaining)
        return joint_delta(*pair)


def archive_episode(source: Path, destination: Path, name: str) -> None:
    temporary = destination.with_suffix(".tmp")
    with tarfile.open(temporary, "w") as archive:
        archive.add(source, arcname=name)
    temporary.rename(destination)
