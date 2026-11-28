"""B22 helpers without Modal: task lists, seed specs, (task, seed) shards and the judged image's package pins.

Kept apart from tools/eval/modal_eval.py so tests run without the Modal client.
"""
from __future__ import annotations

import re
from itertools import groupby
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_EXTRA = REPO_ROOT / "tools" / "tasks_extra"
# The pack's two public tasks (pack/engine/rc_engine/tasks/__init__.py docstring); hidden tasks are never served.
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")

Job = tuple[str, int]

# What policy/ and the runner import, installed at the judged image's versions (the rest of the lock is not needed).
# torchvision: the learned readers (fixture, scene, goal) need it; without it they silently fall back (ARENA, 21:25).
POLICY_PACKAGES = ("numpy", "scipy", "mujoco", "opencv-contrib-python-headless", "pillow", "torch", "torchvision",
                   "safetensors", "mink", "daqp", "qpsolvers", "httpx", "huggingface-hub")
# Import name -> pip package, where they differ.
IMPORT_PACKAGES = {"cv2": "opencv-contrib-python-headless", "PIL": "pillow", "huggingface_hub": "huggingface-hub"}


def validate_rollout_device(image: str, *, privileged: bool, gpu: bool, pairs: int) -> None:
    if image not in ("scripted", "v13-learned"):
        raise SystemExit(f"unknown RC_EVAL_IMAGE: {image!r}")
    if privileged and gpu:
        raise SystemExit("--privileged requires RC_ENGINE_GPU=none")
    if image == "v13-learned" and not privileged and (pairs != 1 or not gpu):
        raise SystemExit("v13-learned requires one policy per GPU (--pairs 1) and a CUDA GPU")


def default_tasks() -> list[str]:
    """Public tasks first, then every tools/tasks_extra task (file stem = task id)."""
    return [*PUBLIC_TASKS, *sorted(path.stem for path in TASKS_EXTRA.glob("*.json"))]


def resolve_tasks(spec: str) -> list[str]:
    """`default` (public + tasks_extra), `public`, `extra`, or comma-separated task ids; duplicates dropped."""
    names = {"default": default_tasks(), "public": list(PUBLIC_TASKS), "extra": default_tasks()[len(PUBLIC_TASKS):]}
    tasks: list[str] = []
    for item in (part.strip() for part in spec.split(",")):
        for task in names.get(item, [item] if item else []):
            if task not in tasks:
                tasks.append(task)
    if not tasks:
        raise ValueError(f"no tasks in {spec!r}")
    return tasks


def parse_seeds(spec: str) -> list[int]:
    """`0-3`, `0,5,9` or a mix (`0-3,10-11`), in the given order, duplicates dropped."""
    seeds: list[int] = []
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        lo, _, hi = part.partition("-")
        span = range(int(lo), int(hi) + 1) if hi else [int(lo)]
        if hi and int(hi) < int(lo):
            raise ValueError(f"descending seed range {part!r}")
        seeds.extend(s for s in span if s not in seeds)
    if not seeds or min(seeds) < 0:
        raise ValueError(f"need non-negative seeds, got {spec!r}")
    return seeds


def shard_jobs(tasks: list[str], seeds: list[int], shard_size: int) -> list[list[Job]]:
    """Every (task, seed), task-major, cut into shards of at most `shard_size` (one container each)."""
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    jobs = [(task, seed) for task in tasks for seed in seeds]
    return [jobs[i:i + shard_size] for i in range(0, len(jobs), shard_size)]


def lanes(jobs: list[Job], count: int) -> list[list[Job]]:
    """Deal a shard round-robin over `count` engine + policy pairs; empty lanes dropped."""
    return [lane for lane in (jobs[i::count] for i in range(max(1, count))) if lane]


def by_task(jobs: list[Job]) -> list[tuple[str, list[int]]]:
    """Consecutive jobs of one task grouped into (task, seeds): one runner call each."""
    return [(task, [seed for _, seed in group]) for task, group in groupby(jobs, key=lambda job: job[0])]


def judged_pins(lock: Path, packages: tuple[str, ...]) -> list[str]:
    """`name==version` for each package as pinned in the judged image's lock file (pack/runtime/locks)."""
    pins: dict[str, str] = {}
    for line in lock.read_text().splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s\\;]+)", line)
        if match:
            pins[match.group(1).lower()] = match.group(2)
    missing = [name for name in packages if name.lower() not in pins]
    if missing:
        raise ValueError(f"not in {lock.name}: {', '.join(missing)}")
    return [f"{name}=={pins[name.lower()]}" for name in packages]


# Measured on Modal A10/A10G (B22 baseline, 62/62 episodes: $0.514), 4 engine + policy pairs per container.
COST_PER_EPISODE_USD = 0.008
COST_MARGIN = 1.5  # engine start-up hangs and retries cost up to ~1.6x (15:18 gate: $0.013/episode)


def planned_cost_usd(episodes: int) -> float:
    """Planning ceiling for a Modal eval of `episodes` judged episodes (not a billing guarantee)."""
    return round(episodes * COST_PER_EPISODE_USD * COST_MARGIN, 2)
