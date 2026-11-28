"""Convert ACT demonstration episodes to a local LeRobot v3 dataset."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from tools.train.b42.offline_probe import CAMERAS

HEIGHT, WIDTH, FPS, CHUNK = 180, 320, 20, 16
IMAGE_KEYS = tuple(f"observation.images.{camera}" for camera in CAMERAS)
JOINT_NAMES = [f"joint_{i}" for i in range(6)]
ACTION_NAMES = [*JOINT_NAMES, "gripper_0"]
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (7,), "names": [*JOINT_NAMES, "gripper"]},
    "action": {"dtype": "float32", "shape": (7,), "names": ACTION_NAMES},
    **{key: {"dtype": "video", "shape": (HEIGHT, WIDTH, 3), "names": ("height", "width", "channels")}
       for key in IMAGE_KEYS},
}


def split_rows(rows: list[dict], train_per_task: int) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(list)
    for row in rows:
        if row["success"] and not row["protective_stop"] and row["steps"] > CHUNK:
            grouped[row["task"]].append(row)
    rng = random.Random(42)
    for group in grouped.values():
        group.sort(key=lambda row: row["file"])
        rng.shuffle(group)
    held_out = [group[0] for _, group in sorted(grouped.items())]
    held_out_seeds = {row["seed"] for row in held_out}
    training = []
    for task, group in sorted(grouped.items()):
        candidates = [row for row in group if row["seed"] not in held_out_seeds]
        if not candidates or 0 < len(candidates) < train_per_task:
            raise ValueError(f"Too few training episodes for {task}: {len(candidates)}")
        training.extend(candidates[:train_per_task] if train_per_task else candidates)
    if train_per_task == 0:
        held_out = [row for row in rows if row["seed"] in held_out_seeds]
        if len(training) + len(held_out) != len(rows):
            raise ValueError("Full split did not account for every source episode")
    return training, held_out


def episode_frames(path: Path, row: dict):
    with np.load(path, allow_pickle=False) as data:
        steps = row["steps"]
        states = np.column_stack((data["joint_pos"], data["gripper"])).astype(np.float32)
        actions = np.column_stack((data["delta"], data["action_gripper"])).astype(np.float32)
        frame_steps = data["frame_steps"]
        if (states.shape != (steps, 7) or actions.shape != (steps, 7) or not np.isfinite(states).all()
                or not np.isfinite(actions).all() or not len(frame_steps)
                or frame_steps[0] != 0 or np.any(np.diff(frame_steps) != 2)
                or steps - frame_steps[-1] not in (1, 2)):
            raise ValueError(f"Unexpected trajectory alignment in {row['file']}")
        payloads = [(data[f"img_{cam}"], data[f"off_{cam}"]) for cam in CAMERAS]
        views = {}
        for step in range(steps):
            if step % 2 == 0:
                idx = step // 2
                for key, (payload, offsets) in zip(IMAGE_KEYS, payloads, strict=True):
                    with Image.open(BytesIO(payload[offsets[idx]:offsets[idx + 1]].tobytes())) as image:
                        if image.size != (WIDTH, HEIGHT):
                            raise ValueError(f"Unexpected size for {key}: {image.size}")
                        views[key] = np.array(image.convert("RGB"))
            yield {**views, "action": actions[step], "observation.state": states[step], "task": row["instruction"]}


def convert(repo_id: str, root: Path, rows: list[dict], download) -> int:
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    writer = LeRobotDataset.create(
        repo_id=repo_id, fps=FPS, root=root, robot_type="ur12e", features=FEATURES,
        video_backend="pyav", streaming_encoding=True, encoder_threads=2,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=18, g=16),
    )
    frames = 0
    try:
        for index, row in enumerate(rows, start=1):
            for frame in episode_frames(download(row["file"]), row):
                writer.add_frame(frame)
            writer.save_episode()
            frames += row["steps"]
            if index % 8 == 0 or index == len(rows):
                print(f"B42_CONVERT {root.name} {index}/{len(rows)} episodes {frames} steps", flush=True)
    finally:
        writer.finalize()
    (root / "source_episodes.json").write_text(json.dumps(rows, indent=2) + "\n")
    return frames
