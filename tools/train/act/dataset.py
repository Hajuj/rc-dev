"""Recorded demonstrations (tools/train/act/record.py) as training samples for ACT.

A sample is one stored frame time t of one episode: the three live views, the episode's three goal views, the
proprio state, and the next `chunk` actions as offsets of the commanded target from its value at t (plus the
gripper commands). Past the end of an episode the target holds and the gripper keeps its last command.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy.learned.act_config import VIEWS, state_vector

OFFSET_STD_FLOOR_RAD = 0.002    # a joint the expert barely moves must not have its noise amplified
STATE_STD_FLOOR = 0.01
SHIFT_PX = 6                    # augmentation: per-view translation, the same for the live and the goal frame
GAIN_RANGE = 0.10               # augmentation: brightness gain, the same for all six frames of a sample
BIAS_RANGE = 8.0


@dataclass
class EpisodeData:
    name: str
    meta: dict
    states: np.ndarray          # (T, STATE_DIM)
    cumulative: np.ndarray      # (T + 1, 6): commanded target minus its value at step 0
    gripper: np.ndarray         # (T,) gripper command applied at each step
    frame_steps: np.ndarray     # (F,)
    frames: dict[str, tuple[np.ndarray, np.ndarray]]   # view -> (jpeg bytes, offsets)
    goals: dict[str, np.ndarray]

    @property
    def steps(self) -> int:
        return len(self.gripper)


def load_episode(path: Path) -> EpisodeData:
    with np.load(path) as raw:
        steps = len(raw["delta"])
        states = np.asarray([state_vector(raw["joint_pos"][t], raw["gripper"][t], raw["target"][t],
                                          raw["prev_gripper"][t]) for t in range(steps)], dtype=np.float32)
        cumulative = np.concatenate([np.zeros((1, 6)), np.cumsum(raw["delta"].astype(np.float64), axis=0)])
        return EpisodeData(
            name=path.stem, meta=json.loads(bytes(raw["meta"])), states=states,
            cumulative=cumulative.astype(np.float32), gripper=raw["action_gripper"].astype(np.float32),
            frame_steps=raw["frame_steps"].astype(np.int64),
            frames={view: (raw[f"img_{view}"].copy(), raw[f"off_{view}"].copy()) for view in VIEWS},
            goals={view: raw[f"goal_{view}"].copy() for view in VIEWS})


def load_episodes(folder: Path, limit: int | None = None, threads: int = 32) -> list[EpisodeData]:
    paths = sorted(p for p in Path(folder).glob("*.npz") if ".tmp" not in p.name)
    # A stable shuffle, so a limit takes every task and profile rather than the first names.
    paths.sort(key=lambda p: hashlib.sha1(p.name.encode()).hexdigest())
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(load_episode, paths[:limit] if limit else paths))


def split_episodes(episodes: list[EpisodeData], val_fraction: float) -> tuple[list[EpisodeData], list[EpisodeData]]:
    """Deterministic by name: an episode never moves between the sets when more data arrives."""
    def bucket(ep: EpisodeData) -> float:
        return int(hashlib.sha1(("val:" + ep.name).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    val = [ep for ep in episodes if bucket(ep) < val_fraction]
    return [ep for ep in episodes if bucket(ep) >= val_fraction], val


def chunk_targets(ep: EpisodeData, t: int, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """Offsets (chunk, 6) of the commanded target after each of the next `chunk` steps, and their gripper commands."""
    ahead = np.arange(chunk)
    offsets = ep.cumulative[np.minimum(t + 1 + ahead, ep.steps)] - ep.cumulative[t]
    return offsets, ep.gripper[np.minimum(t + ahead, ep.steps - 1)]


def statistics(episodes: list[EpisodeData], chunk: int) -> dict[str, np.ndarray]:
    states = np.concatenate([ep.states[ep.frame_steps] for ep in episodes])
    squares, count = np.zeros((chunk, 6)), 0
    for ep in episodes:
        for t in ep.frame_steps:
            squares += chunk_targets(ep, int(t), chunk)[0].astype(np.float64) ** 2
            count += 1
    return {"state_mean": states.mean(0).astype(np.float32),
            "state_std": np.maximum(states.std(0), STATE_STD_FLOOR).astype(np.float32),
            "offset_std": np.maximum(np.sqrt(squares / max(count, 1)), OFFSET_STD_FLOOR_RAD).astype(np.float32)}


def _decode(blob: np.ndarray) -> np.ndarray:
    import cv2

    image = cv2.imdecode(blob, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("undecodable stored frame")
    return image


class ActDataset:
    """torch-style map dataset (no torch import here: tensors are made by the default collate from numpy)."""

    def __init__(self, episodes: list[EpisodeData], chunk: int, augment: bool, seed: int = 0) -> None:
        self.episodes, self.chunk, self.augment, self.seed = episodes, chunk, augment, seed
        self.index = [(e, f) for e, ep in enumerate(episodes) for f in range(len(ep.frame_steps))]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, np.ndarray]:
        import cv2

        e, f = self.index[item]
        ep = self.episodes[e]
        t = int(ep.frame_steps[f])
        rng = np.random.default_rng() if self.augment else None
        gain = 1.0 + rng.uniform(-GAIN_RANGE, GAIN_RANGE) if rng else 1.0
        bias = rng.uniform(-BIAS_RANGE, BIAS_RANGE) if rng else 0.0
        live, goal = [], []
        for view in VIEWS:
            blob, offsets = ep.frames[view]
            pair = [_decode(blob[offsets[f]:offsets[f + 1]]), _decode(ep.goals[view])]
            if rng is not None:
                dx, dy = rng.integers(-SHIFT_PX, SHIFT_PX + 1, size=2)
                shift = np.float32([[1, 0, dx], [0, 1, dy]])
                size = (pair[0].shape[1], pair[0].shape[0])
                pair = [cv2.warpAffine(img, shift, size, borderMode=cv2.BORDER_REPLICATE) for img in pair]
                pair = [np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8) for img in pair]
            # stored BGR -> RGB, channels first
            live.append(pair[0][:, :, ::-1].transpose(2, 0, 1))
            goal.append(pair[1][:, :, ::-1].transpose(2, 0, 1))
        offsets_ahead, gripper = chunk_targets(ep, t, self.chunk)
        return {"live": np.ascontiguousarray(np.stack(live)), "goal": np.ascontiguousarray(np.stack(goal)),
                "state": ep.states[t], "offsets": offsets_ahead.astype(np.float32), "gripper": gripper}
