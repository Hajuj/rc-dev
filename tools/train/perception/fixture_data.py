"""B16 training samples from B35 episode tars: wrist frame + projected fixture keypoints (+ GT pose for eval)."""
from __future__ import annotations

import io
import json
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy.perception.camera import Camera, quat_wxyz_to_matrix, wrist_camera
from policy.perception.learned_fixture import KEYPOINT_LOCAL_M

VISIBILITY_MARGIN_PX = 2.0


@dataclass
class Sample:
    """One wrist frame with its labels (full-resolution pixels)."""

    name: str
    task: str
    seed: int
    room: str
    profile: str
    step: int
    jpeg: bytes
    camera: Camera
    uv: np.ndarray          # (K, 2)
    visible: np.ndarray     # (K,) bool
    fixture_xy: np.ndarray  # (2,) base frame
    fixture_yaw: float


def _member(tar: tarfile.TarFile, name: str) -> bytes:
    f = tar.extractfile(name)
    if f is None:
        raise KeyError(name)
    return f.read()


def body_in_base(bodies: dict, name: str, base_z: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(bodies[name], float)
    return v[:3] - np.array([0.0, 0.0, base_z]), quat_wxyz_to_matrix(v[3:])


def keypoints_in_base(fixture_pos: np.ndarray, fixture_rot: np.ndarray) -> np.ndarray:
    return KEYPOINT_LOCAL_M @ fixture_rot.T + fixture_pos


def label_frame(camera: Camera, fixture_pos: np.ndarray, fixture_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uv = camera.project(keypoints_in_base(fixture_pos, fixture_rot))
    m = VISIBILITY_MARGIN_PX
    visible = (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= m) & (uv[:, 0] <= camera.width - m)
               & (uv[:, 1] >= m) & (uv[:, 1] <= camera.height - m))
    return np.nan_to_num(uv, nan=-1.0), visible


def read_samples(path: Path) -> list[Sample]:
    """Every wrist frame in one B35 tar, labelled from the same step's body poses."""
    with tarfile.open(path) as tar:
        names = tar.getnames()
        root = names[0].split("/")[0]
        meta = json.loads(_member(tar, f"{root}/meta.json"))
        steps = [json.loads(line) for line in io.BytesIO(_member(tar, f"{root}/steps.jsonl"))]
        frames = sorted(n for n in names if n.startswith(f"{root}/frames/wrist/") and n.endswith(".jpg"))
        out = []
        for frame in frames:
            step = int(Path(frame).stem)
            bodies, base_z = steps[step]["bodies"], meta["base_z"]
            tool_p, tool_r = body_in_base(bodies, "tool0", base_z)
            fix_p, fix_r = body_in_base(bodies, "fixture", base_z)
            camera = wrist_camera(tool_p, tool_r)
            uv, visible = label_frame(camera, fix_p, fix_r)
            out.append(Sample(root, meta["task"], int(meta["seed"]), meta["room"], meta["profile"], step,
                              _member(tar, frame), camera, uv, visible, fix_p[:2].copy(),
                              math.atan2(fix_r[1, 0], fix_r[0, 0])))
    return out
