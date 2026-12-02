"""Use identical six-view inputs and commanded-target anchors for demo training and runtime."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy.learned.act_sean import ACTION, ACTION_DIM, CAMERAS, CHUNK, IMAGE_KEYS, STATE, STATE_DIM, image_input


@dataclass(frozen=True)
class Demo:
    state: np.ndarray
    intended: np.ndarray
    gripper: np.ndarray
    frame_steps: np.ndarray
    images: dict[str, np.ndarray]
    offsets: dict[str, np.ndarray]
    goals: dict[str, np.ndarray]

    def labels(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        following = step + np.arange(CHUNK)
        padded = following >= len(self.state)
        following = np.minimum(following, len(self.state) - 1)
        offsets = self.intended[following] - self.state[step, 7:13]
        return np.concatenate((offsets, self.gripper[following, None]), axis=1), padded


def load_demo(path: Path) -> Demo:
    with np.load(path, allow_pickle=False) as data:
        target = data["target"].astype(np.float32)
        intended = data["intended"] if "intended" in data else target + data["delta"]
        state = np.column_stack((data["joint_pos"], data["gripper"], target, data["prev_gripper"])).astype(np.float32)
        steps = data["frame_steps"]
        gripper = data["action_gripper"].astype(np.float32)
        images = {cam: data[f"img_{cam}"] for cam in CAMERAS}
        offsets = {cam: data[f"off_{cam}"] for cam in CAMERAS}
        goals = {cam: image_input(data[f"goal_{cam}"].tobytes()) for cam in CAMERAS}
    if (not len(steps) or steps[0] != 0 or np.any(np.diff(steps) <= 0) or steps[-1] >= len(state)
            or state.shape[1] != STATE_DIM or intended.shape != target.shape or gripper.shape != (len(state),)
            or not all(np.isfinite(arr).all() for arr in (state, intended, gripper))
            or any(len(offsets[cam]) != len(steps) + 1 or offsets[cam][-1] != len(images[cam]) for cam in CAMERAS)):
        raise ValueError(f"invalid ACT demonstration: {path}")
    return Demo(state, intended.astype(np.float32), gripper, steps, images, offsets, goals)


def read_demos(root: Path, *, dart: bool) -> list[tuple[int, Path]]:
    rows = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    expected = 500 if dart else 2067
    if len(rows) < expected or (not dart and len(rows) != expected):
        raise ValueError(f"{root.name}: expected {'at least ' if dart else ''}{expected} episodes, got {len(rows)}")
    seen = set()
    outputs = []
    for row in rows:
        seed = int(row["seed"])
        identity = (row["task"], seed) if dart else (row["task"], row["profile"], seed)
        expected_name = f"episodes/{row['task']}__{row['profile']}__{seed}.npz"
        if (identity in seen or not row["success"] or row["protective_stop"] or row["file"] != expected_name
                or seed < (5000 if dart else 1000) or not (root / expected_name).is_file()):
            raise ValueError(f"invalid ACT manifest row: {identity}")
        outputs.append((seed, root / expected_name))
        seen.add(identity)
    return outputs


def normalization(demos: list[Demo]) -> dict[str, list[float]]:
    totals = {name: np.zeros((2, dim), dtype=np.float64)
              for name, dim in (("state", STATE_DIM), ("action", ACTION_DIM))}
    counts = dict.fromkeys(totals, 0)
    for demo in demos:
        steps = demo.frame_steps
        after = steps[:, None] + np.arange(CHUNK)
        valid = after < len(demo.state)
        indices = np.minimum(after, len(demo.state) - 1)
        action = np.concatenate((demo.intended[indices] - demo.state[steps, None, 7:13],
                                 demo.gripper[indices, None]), axis=-1)
        for name, items in (("state", demo.state[steps]), ("action", action[valid])):
            totals[name][0] += items.sum(axis=0, dtype=np.float64)
            totals[name][1] += np.square(items, dtype=np.float64).sum(axis=0)
            counts[name] += len(items)
    norms = {}
    for name, (total, squares) in totals.items():
        mean = total / counts[name]
        norms[f"{name}_mean"] = mean.tolist()
        norms[f"{name}_std"] = np.sqrt(np.maximum(squares / counts[name] - mean**2, 1e-4)).tolist()
    return norms


class TrainingFrames:
    def __init__(self, demos: list[Demo], stats: dict):
        self.demos = demos
        self.ends = np.cumsum([len(demo.frame_steps) for demo in demos])
        self.stats = {name: np.asarray(vals, dtype=np.float32) for name, vals in stats.items()}

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        ep = int(np.searchsorted(self.ends, idx, side="right"))
        frame = idx - (self.ends[ep - 1] if ep else 0)
        demo = self.demos[ep]
        step = int(demo.frame_steps[frame])
        images = []
        for cam in CAMERAS:
            start, end = demo.offsets[cam][frame:frame + 2]
            images.append(image_input(demo.images[cam][start:end].tobytes()))
        images.extend(demo.goals[cam] for cam in CAMERAS)
        actions, pad = demo.labels(step)
        return {
            STATE: (demo.state[step] - self.stats["state_mean"]) / self.stats["state_std"],
            ACTION: (actions - self.stats["action_mean"]) / self.stats["action_std"],
            "action_is_pad": pad,
            **dict(zip(IMAGE_KEYS, images, strict=True)),
        }
