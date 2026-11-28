"""Export B35 episodes to the organisers' LeRobot v3 training schema."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from policy.common.config import CONTROL_HZ
from policy.kinematics import ARM_JOINTS
from tools.train.perception.record_gt import CAMERAS, read_episode

IMAGE_SHAPE = (360, 640, 3)
JOINT_FEATURE = {"dtype": "float32", "shape": (7,), "names": [*ARM_JOINTS, "gripper_opening"]}
FEATURES = {
    "observation.state": JOINT_FEATURE,
    "observation.velocity": {"dtype": "float32", "shape": (6,), "names": list(ARM_JOINTS)},
    "action": JOINT_FEATURE,
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    **{f"observation.images.{role}": {"dtype": "video", "shape": IMAGE_SHAPE,
                                    "names": ("height", "width", "channels")} for role in CAMERAS},
}


def frames(directory: Path, meta: dict, rows: list[dict]) -> Iterator[dict[str, Any]]:
    if meta["frame_every"] != 1:
        raise ValueError("LeRobot export requires a frame for every step")
    for index, (observation, following) in enumerate(zip(rows, rows[1:]), start=1):
        sample = {
            "observation.state": np.asarray([*observation["joint_pos"], observation["gripper"]], dtype=np.float32),
            "observation.velocity": np.asarray(observation["joint_vel"], dtype=np.float32),
            "action": np.asarray([*following["target"], following["action"]["gripper"]], dtype=np.float32),
            "next.done": np.asarray([index == len(rows) - 1 and meta["done"]], dtype=np.bool_),
            "task": meta["instruction"],
        }
        for role in CAMERAS:
            with Image.open(directory / "frames" / role / f"{observation['step']:05d}.jpg") as image:
                rgb = np.array(image.convert("RGB"))
            if rgb.shape != IMAGE_SHAPE:
                raise ValueError(f"{role}: expected shape {IMAGE_SHAPE}, got {rgb.shape}")
            sample[f"observation.images.{role}"] = rgb
        yield sample


def make_writer(repo_id: str, root: Path) -> Any:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("LeRobot v3 export needs lerobot==0.4.3") from exc
    return LeRobotDataset.create(repo_id=repo_id, fps=CONTROL_HZ, root=root, robot_type="ur12e_robotiq_2f140",
                                 features=FEATURES, vcodec="h264", video_backend="pyav")


def export_episode(writer: Any, directory: Path, *, include_all: bool = False) -> tuple[dict, bool]:
    meta, rows = read_episode(directory)
    if not include_all and not (meta["end_reason"] == "done" and meta["success"]):
        return meta, False
    if len(rows) < 2:
        raise ValueError("cannot export an episode with no actions")
    for frame in frames(directory, meta, rows):
        writer.add_frame(frame)
    writer.save_episode(parallel_encoding=False)
    return meta, True


def add_episode_success(root: Path, successes: list[bool]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
        table = pq.read_table(path)
        success = pa.array([successes[index] for index in table["episode_index"].to_pylist()], type=pa.bool_())
        pq.write_table(table.append_column("success", success), path)
