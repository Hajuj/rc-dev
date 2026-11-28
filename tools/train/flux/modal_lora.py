"""B28 UR12e LoRA pilot. GPU entrypoint requires Mohamad's explicit approval."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from contextlib import nullcontext
from io import BytesIO
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np

from tools.train.flux.modal_bench import (
    CAMERAS, DATASET, DATASET_REV, GIB, MODEL, MODEL_REV, OFFLINE_STAGE, RGB_SHAPE, WEIGHTS_ROOT, MemoryPeaks,
    _percentiles, decode_jpegs, deny_hub_calls, encode_jpegs, estimate_act_seconds, load_offline_frames, modal,
)

PACK = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
HZ = 20
HORIZON = 32
WIDTH = 7
FP8R_CHANNELS = (0, 1, 2, 3, 4, 5, 7)
RANK = 16
ACCUMULATION = 4
GATE_UPDATES = 400
PILOT_UPDATES = 25
PILOT_TIMEOUT_S = 1400
PILOT_CACHE_WINDOWS = 32
LATENT_CACHE = Path("/data/b28-frame-latents-v1")
DROID = "action_prediction_droid"
UR12E = "action_prediction_ur12e"
B23 = "JobSeekers/rc-act-demos"
B23_COUNT = 2067
MAX_ENCODERS = 16
MAX_SEGMENT_SECONDS = 6000
MAX_DETACHED_SECONDS = 8 * 3600
DETACHED_USD_PER_HOUR = 20.
DETACHED_STARTUP_SECONDS = 420
PUBLISH_EVERY = 200
NORMALIZATION_KEYS = ("state_normalization", "action_normalization")


def approved_sources(manifest: dict[str, Any]) -> list[tuple[str, str, list[int] | dict[str, Any]]]:
    inputs = [] if manifest.get("b23_only") else [(DATASET, DATASET_REV, "real_done")]
    b20_fields = {"b20_pack_revision", "b20_repo", "b20_revision", "b20_done"}
    if not b20_fields.isdisjoint(manifest):
        if manifest.get("b20_pack_revision") != PACK:
            raise ValueError(f"B20 must be regenerated on pack {PACK}")
        b20_repo, b20_rev = manifest["b20_repo"], manifest["b20_revision"]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", b20_repo) or not re.fullmatch(r"[0-9a-f]{40}", b20_rev):
            raise ValueError("B20 requires a Hub dataset and its exact commit SHA")
        if b20_repo == DATASET:
            raise ValueError("B20 and organiser data must be separate sources")
        inputs.insert(0, (b20_repo, b20_rev, "b20_done"))
    sources = []
    for repo, rev, key in inputs:
        episodes = manifest[key]
        if not isinstance(episodes, list) or not episodes or any(type(e) is not int or e < 0 for e in episodes):
            raise ValueError(f"{key} must list manually verified successful training episode IDs")
        if len(set(episodes)) != len(episodes):
            raise ValueError(f"duplicate episode IDs in {key}")
        sources.append((repo, rev, episodes))
    if "b23_revision" in manifest:
        rev, limit = manifest["b23_revision"], manifest.get("b23_episodes")
        split = manifest.get("b23_split", "train")
        if (manifest.get("b23_pack_revision") != PACK or not re.fullmatch(r"[0-9a-f]{40}", rev)
                or type(limit) is not int or not 1 <= limit <= B23_COUNT or split not in {"train", "holdout"}):
            raise ValueError("B23 requires the judged pack, a pinned dataset SHA, split and episode count")
        if split == "holdout" and not manifest.get("b23_only"):
            raise ValueError("B23 holdout must not include organiser training data")
        exclude_seeds = manifest.get("b23_exclude_seeds")
        if "b23_exclude_seeds" in manifest and (split != "holdout" or not isinstance(exclude_seeds, list)
                or any(type(seed) is not int for seed in exclude_seeds)):
            raise ValueError("B23 seed exclusions require a holdout split and a list of integer seeds")
        if any(repo != DATASET for repo, _, _ in sources):
            raise ValueError("mix B23 only with the organiser demonstrations")
        selection = {"split": split, "limit": limit}
        if exclude_seeds:
            selection["exclude_seeds"] = exclude_seeds
        sources.insert(0, (B23, rev, selection))
    elif not sources:
        raise ValueError("B23-only requires a pinned B23 source")
    return sources


def validate_run(manifest: dict[str, Any], run_id: str, updates: int, approval: str, resume: int = 0,
                 warm_run: str = "", warm_step: int = 0, segment_seconds: int = 0, *, detached: bool = False):
    sources = approved_sources(manifest)
    limit = GATE_UPDATES if "b23_revision" in manifest or len(sources) > 1 else PILOT_UPDATES
    start_step = resume or warm_step
    if (approval != "mohamad-go" or not 0 <= start_step < updates or not re.fullmatch(r"[\w-]+", run_id)
            or manifest.get("b23_split") == "holdout"):
        raise ValueError("requires approval, a valid run ID, a resume step below the target, and training data")
    if (warm_run or warm_step) and (resume or not re.fullmatch(r"[\w-]+", warm_run)
            or run_id == warm_run or warm_step < GATE_UPDATES or limit != GATE_UPDATES):
        raise ValueError("warm start requires a different run at or beyond the gate and no exact resume")
    if not 0 <= segment_seconds <= (MAX_DETACHED_SECONDS if detached else MAX_SEGMENT_SECONDS):
        raise ValueError("invalid segment time limit")
    if updates > limit and not (limit == GATE_UPDATES and start_step >= GATE_UPDATES):
        raise ValueError(f"limited to {limit} updates until the training gate is complete")
    return sources


def window_starts(episode_ids: list[int], allowed: list[int]) -> list[int]:
    indices = np.asarray(episode_ids)
    if set(indices.tolist()) != set(allowed):
        raise ValueError("dataset episode rows differ from the approved episode IDs")
    edges = np.r_[0, np.flatnonzero(np.diff(indices)) + 1, len(indices)]
    return [i for start, stop in zip(edges[:-1], edges[1:], strict=True) for i in range(start, stop - HORIZON)]


def read_trajectories(dataset, approved: list[int]) -> tuple[list[int], dict[str, np.ndarray]]:
    rows = dataset.hf_dataset.select_columns(["episode_index", "observation.state", "action"])
    rows = rows.with_format(None)[:]
    ids = [int(index) for index in rows["episode_index"]]
    arrays = {key: np.asarray(rows[key], dtype=np.float32) for key in ("observation.state", "action")}
    for key, values in arrays.items():
        if values.shape != (len(ids), WIDTH) or not np.isfinite(values).all():
            raise ValueError(f"{key} must have seven finite channels per row")
        if np.any((values[:, -1] < 0) | (values[:, -1] > 1)):
            raise ValueError(f"{key} gripper must be an open fraction")
    starts = window_starts(ids, approved)
    if not starts:
        raise ValueError("no approved episodes contain a full training window")
    return starts, arrays


def load_source(repo: str, revision: str, episodes: list[int]):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    timestamps = {f"observation.images.{view}": [i / HZ for i in range(HORIZON + 1)] for view in CAMERAS}
    dataset = LeRobotDataset(repo, revision=revision, episodes=episodes, delta_timestamps=timestamps,
                             video_backend="pyav")
    if dataset.fps != HZ:
        raise ValueError(f"{repo} must contain {HZ} Hz data")
    starts, arrays = read_trajectories(dataset, episodes)
    return dataset, starts, arrays


def select_b23_rows(rows: list[dict[str, Any]], split: str, limit: int,
                    exclude_seeds: list[int] | None = None) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for row in rows:
        if (row["success"] is not True or row["protective_stop"] or
                not re.fullmatch(r"episodes/[\w.-]+\.npz", row["file"])):
            raise ValueError("invalid B23 episode manifest")
        if row["steps"] > HORIZON:
            groups[row["task"], row["profile"]].append(row)
    seeds = sorted({row["seed"] for group in groups.values() for row in group})
    heldout = set(seeds[::10]) if len(seeds) >= 2 else set()
    excluded = set(exclude_seeds or ())
    buckets = []
    for key, group in sorted(groups.items()):
        selected = [row for row in sorted(group, key=lambda row: row["seed"])
                    if row["seed"] not in excluded and (row["seed"] in heldout) == (split == "holdout")]
        buckets.append(iter(selected))
    ordered = (row for batch in zip_longest(*buckets) for row in batch if row is not None)
    return list(islice(ordered, limit))


def b23_trajectories(shard, rows: int) -> dict[str, np.ndarray]:
    def array(name, shape):
        value = shard[name]
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"invalid B23 {name} trajectory")
        return value.astype(np.float32, copy=False)

    joints, target = (array(key, (rows, 6)) for key in ("joint_pos", "target"))
    measured, previous, command = (array(key, (rows,)) for key in ("gripper", "prev_gripper", "action_gripper"))
    if any(np.any((values < 0) | (values > 1)) for values in (measured, previous, command)):
        raise ValueError("B23 gripper must use [0, 1] opening")
    if not np.allclose(previous[1:], command[:-1], atol=1e-6, rtol=0):
        raise ValueError("B23 gripper targets are not aligned to observation steps")
    return {"observation.state": np.column_stack((joints[:-1], measured[:-1])),
            "action": np.column_stack((target[1:], command[:-1]))}


class B23Windows:
    def __init__(self, revision: str, selection: dict[str, Any], partition: tuple[int, int] | None = None):
        from huggingface_hub import hf_hub_download

        def download(filename):
            return Path(hf_hub_download(B23, filename, repo_type="dataset", revision=revision,
                                        token=os.environ["HF_TOKEN"],
                                        cache_dir="/scratch/b28-b23-hub" if partition else "/data/b28-b23-hub"))

        rows = [json.loads(line) for line in download("episodes.jsonl").read_text().splitlines() if line]
        if len(rows) != B23_COUNT or len({row["file"] for row in rows}) != B23_COUNT:
            raise ValueError("missing or duplicate B23 shards")
        self.episodes = select_b23_rows(rows, **selection)
        if len(self.episodes) != selection["limit"]:
            raise ValueError("not enough eligible B23 episodes in split")
        if partition:
            self.episodes = self.episodes[episode_partition(len(self.episodes), *partition)]
        self.by_start = {}
        self.arrays = defaultdict(list)
        offset = 0
        for row in self.episodes:
            path = download(row["file"])
            with np.load(path, allow_pickle=False) as shard:
                arrays = b23_trajectories(shard, row["steps"])
                steps = shard["frame_steps"]
                if not np.array_equal(steps, np.arange(0, row["steps"], 2)):
                    raise ValueError("expected B23 RGB frames recorded every second 20 Hz step")
                for start in range(0, row["steps"] - HORIZON, 2):
                    self.by_start[offset + start] = (path, start, row["instruction"])
            for name, array in arrays.items():
                self.arrays[name].append(array)
            offset += row["steps"] - 1
        self.arrays = {name: np.concatenate(values) for name, values in self.arrays.items()}

    def window(self, start: int, indices: range) -> dict[str, Any]:
        import torch
        from PIL import Image

        path, local_start, instruction = self.by_start[start]
        batch = pack_training_labels(self.arrays, start, instruction)
        with np.load(path, allow_pickle=False) as shard:
            for view in CAMERAS:
                images, offsets = shard[f"img_{view}"], shard[f"off_{view}"]
                if (len(offsets) != len(shard["frame_steps"]) + 1 or offsets[0] != 0
                        or offsets[-1] != len(images) or np.any(np.diff(offsets) <= 0)):
                    raise ValueError(f"invalid B23 JPEG offsets for {view}")
                frames = []
                for index in indices:
                    frame = (local_start + index) // 2
                    with Image.open(BytesIO(images[offsets[frame]:offsets[frame + 1]].tobytes())) as image:
                        if image.size != (320, 180):
                            raise ValueError(f"unexpected B23 JPEG size for {view}: {image.size}")
                        rgb = image.convert("RGB").resize(RGB_SHAPE[:0:-1], Image.Resampling.BILINEAR)
                        frames.append(np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255)
                batch[f"images.{view}"] = torch.from_numpy(np.stack(frames))[None]
        return batch


def pack_training_labels(arrays: dict[str, np.ndarray], start: int, task: str) -> dict[str, Any]:
    import torch

    state = arrays["observation.state"][start].copy()
    actions = arrays["action"][start:start + HORIZON].copy()
    state[-1] = 1 - state[-1]
    actions[:, -1] = 1 - actions[:, -1]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("training windows require a caption")
    return {"state": torch.from_numpy(state)[None], "action": torch.from_numpy(actions)[None], "task": [task]}


def make_window(dataset, arrays: dict[str, np.ndarray], start: int) -> dict[str, Any]:
    import torch

    sample = dataset[start]
    batch = pack_training_labels(arrays, start, sample["task"])
    for view in CAMERAS:
        key = f"observation.images.{view}"
        rgb = torch.as_tensor(sample[key])
        if tuple(rgb.shape) != (HORIZON + 1, *RGB_SHAPE) or torch.as_tensor(sample[f"{key}_is_pad"]).any():
            raise ValueError(f"{key} has the wrong shape or crosses the episode boundary")
        batch[f"images.{view}"] = rgb[None]
    return batch


def normalization(arrays: list[np.ndarray]) -> dict[str, list[float]]:
    values = np.concatenate(arrays)
    bounds = np.quantile(values, [0.01, 0.99], axis=0)
    return dict(zip(("q01", "q99"), bounds.tolist(), strict=True))


def ur12e_config(stats: dict[str, Any]):
    try:
        from flux_action.config import PolicyConfig
    except ImportError as exc:
        raise RuntimeError("the LoRA job requires the pinned FLUX Action config") from exc

    root = WEIGHTS_ROOT / "bf16"
    config = json.loads((root / "droid" / "config.native.json").read_text())
    if config["action_modality"] != DROID or config["action_dim"] != 8 or config["quantization"] is not None:
        raise ValueError("expected the released DROID BF16 checkpoint")
    config.update(action_modality=UR12E, action_dim=WIDTH, chunk_size=HORIZON, n_action_steps=HORIZON,
                  fps=HZ, video_vae_id=str(root / "video_vae.safetensors"), text_encoder_id=str(root / "text_encoder"),
                  compile_model=False, video_loss_weight=0, action_channel_weights=None, **stats)
    cfg = PolicyConfig(**config)
    cfg.validate_training()
    return cfg


def build_policy(stats: dict[str, Any], seed: int, *, cached: bool = False):
    import torch
    from torch import nn
    from safetensors import safe_open
    try:
        from flux_action.models.text_encoder import load_text_encoder
        from flux_action.models.video_vae import VideoVAE, load_video_vae
        from flux_action.models.wiring import fresh_head_state_dict
        from flux_action.policy import FluxActionPolicy
    except ImportError as exc:
        raise RuntimeError("the LoRA job requires the pinned FLUX Action loader") from exc

    package = WEIGHTS_ROOT / "bf16" / "droid"
    cfg = ur12e_config(stats)
    class FrozenVAE(VideoVAE):
        def encode(self, video):
            with torch.autocast("cuda", enabled=False):
                return super().encode(video)

    vae = nn.Identity() if cached else FrozenVAE(load_video_vae(cfg.video_vae_id).module)
    text = nn.Identity() if cached else load_text_encoder(cfg.text_encoder_id)
    policy = FluxActionPolicy(cfg, video_vae=vae, text_encoder=text, _restore=True)
    heads = fresh_head_state_dict(policy.dit.hidden_size, UR12E, WIDTH, seed,
                                  conditioning_channels=cfg.conditioning_channels)
    state = {"dit." + key: value.to(device="cuda", dtype=torch.bfloat16) for key, value in heads.items()}
    with safe_open(str(package / "model.safetensors"), framework="pt", device="cuda") as checkpoint:
        for key in checkpoint.keys():
            target = key.replace(f".{DROID}.", f".{UR12E}.").replace(f".{DROID}_cond.", f".{UR12E}_cond.")
            if target not in state:
                state[target] = checkpoint.get_tensor(key)
    policy.load_state_dict(state, strict=True, assign=True)
    del state
    policy.to("cuda").train()
    policy.requires_grad_(False)
    policy.dit.emb_in[UR12E].requires_grad_(True)
    policy.dit.emb_in[f"{UR12E}_cond"].requires_grad_(True)
    policy.dit.final_layer[UR12E].requires_grad_(True)

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.down = nn.Linear(base.in_features, RANK, bias=False, device="cuda")
            self.up = nn.Linear(RANK, base.out_features, bias=False, device="cuda")
            nn.init.zeros_(self.up.weight)

        def forward(self, inputs):
            return self.base(inputs) + self.up(self.down(inputs.float())).to(inputs.dtype)

    adapters = []
    for block in [*policy.dit.content_mode_blocks[UR12E], *policy.dit.single_blocks]:
        for name in ("q_proj", "v_proj", "attn_out"):
            adapter = LoRALinear(getattr(block, name))
            setattr(block, name, adapter)
            adapters.append(adapter)
    return policy, adapters


def latent_frame_indices(horizon: int, stride: int) -> range:
    if stride <= 0 or horizon < stride or horizon % stride:
        raise ValueError("action horizon must align with the VAE temporal stride")
    return range(0, horizon + 1, stride)


def cache_source_index(shard: int, sources: int) -> int:
    return sources - 1 if shard % ACCUMULATION == ACCUMULATION - 1 else 0


def validate_cache_windows(manifest: dict[str, Any], count: int):
    sources = approved_sources(manifest)
    minimum = ACCUMULATION if len(sources) > 1 else 1
    if count < minimum:
        raise ValueError(f"requires at least {minimum} windows to cache all approved sources")
    return sources


def episode_partition(count: int, rank: int, workers: int) -> slice:
    if not 0 <= rank < workers <= count:
        raise ValueError("need one or more episodes per partition")
    return slice(rank * count // workers, (rank + 1) * count // workers)


def sample_episode_starts(starts, episode_at, seed: int) -> list[int]:
    groups = defaultdict(list)
    for start in starts:
        groups[episode_at(start)].append(start)
    rng = np.random.default_rng(seed)
    return [int(rng.choice(episode)) for episode in groups.values()]


def precompute_windows(manifest: dict[str, Any], dest: Path, count: int, seed: int, *,
                       one_per_episode: bool = False, partition: tuple[int, int] | None = None) -> dict[str, Any]:
    approved = validate_cache_windows(manifest, count)
    import torch
    from safetensors.torch import save_file

    try:
        from flux_action.models.text_encoder import load_text_encoder, text_contexts
        from flux_action.models.video_vae import load_video_vae
        from flux_action.processing import packing
    except ImportError as exc:
        raise RuntimeError("the cache job requires the pinned FLUX Action encoders") from exc

    sources, selected, selected_seeds = [], [], set()
    for repo, revision, episodes in approved:
        if repo == B23:
            dataset = B23Windows(revision, episodes, partition)
            sources.append((dataset, list(dataset.by_start), dataset.arrays))
            selected = [row["file"] for row in dataset.episodes]
            selected_seeds = {row["seed"] for row in dataset.episodes}
        else:
            sources.append(load_source(repo, revision, episodes))
    evaluation = manifest.get("b23_split") == "holdout"
    episode_sample = one_per_episode or evaluation
    fixed_starts = None
    if episode_sample:
        if len(sources) != 1:
            raise ValueError("one-window-per-episode encoding requires a single source")
        dataset, starts, _ = sources[0]
        if isinstance(dataset, B23Windows):
            episode_at = lambda start: dataset.by_start[start][0]
        else:
            episode_ids = dataset.hf_dataset.select_columns(["episode_index"]).with_format(None)["episode_index"]
            episode_at = episode_ids.__getitem__
        fixed_starts = sample_episode_starts(starts, episode_at, seed)
        if count != len(fixed_starts):
            raise ValueError("cache must encode one window per selected episode")
    stats = dict(state_normalization=None, action_normalization=None) if episode_sample else {
        f"{kind}_normalization": normalization([arrays[key] for _, _, arrays in sources])
        for kind, key in (("state", "observation.state"), ("action", "action"))}
    cfg = ur12e_config(stats)
    dest.mkdir(parents=True, exist_ok=False)
    vae = load_video_vae(cfg.video_vae_id, device="cuda")
    text = load_text_encoder(cfg.text_encoder_id, device="cuda")
    rng = np.random.default_rng(seed)
    captions = {}
    started = perf_counter()
    for shard in range(count):
        dataset, starts, arrays = sources[cache_source_index(shard, len(sources))]
        start = fixed_starts[shard] if fixed_starts is not None else int(rng.choice(starts))
        indices = latent_frame_indices(cfg.chunk_size, packing.TEMPORAL_DOWNSAMPLE)
        if isinstance(dataset, B23Windows):
            batch = dataset.window(start, indices)
        else:
            batch = make_window(dataset, arrays, start)
            batch.update({key: batch[key][:, list(indices)] for key in cfg.camera_order})
        caption = batch["task"][0]
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            if caption not in captions:
                captions[caption] = text_contexts(text, [caption], "cpu")[0]
            cameras = torch.stack([batch[key][0] for key in cfg.camera_order])
            latents = []
            for i in range(len(indices)):
                canvas = packing.materialize_video(cameras[:, i:i + 1], None, "cuda",
                                                   layout=cfg.camera_layout, canvas_hw=cfg.canvas_hw)
                latents.append(packing.encode_single_frame(vae, canvas[:, 0], cfg.latent_hw,
                                                           single_frame=True).cpu())
            tensors = {"latent": torch.cat(latents, dim=2), "context": captions[caption],
                       "state": batch["state"], "action": batch["action"]}
            if not all(tensor.isfinite().all().item() for tensor in tensors.values()):
                raise ValueError(f"non-finite conditioning at row {start}")
        save_file({key: tensor.contiguous() for key, tensor in tensors.items()}, str(dest / f"{shard:05}.safetensors"))
        print(json.dumps({"shard": shard, "row": start, "seconds": perf_counter() - started}), flush=True)
    meta = {"manifest": manifest, "seed": seed, "windows": count, "stats": stats, "b23_files": selected,
            "b23_seeds": sorted(selected_seeds),
            "shapes": {name: list(tensor.shape) for name, tensor in tensors.items()},
            "seconds": perf_counter() - started}
    (dest / "cache.json").write_text(json.dumps(meta, indent=2))
    return meta


def cached_window(policy, path: Path):
    from safetensors.torch import load_file

    try:
        from flux_action.policy import PreparedWindows
    except ImportError as exc:
        raise RuntimeError("the LoRA job requires the pinned FLUX Action trainer") from exc

    row = load_file(str(path), device=str(policy.device))
    state = policy._normalize_state(policy._flip(policy._state(row)))
    actions = policy._action_targets(policy._flip(row["action"].float()), policy._action_reference(row))
    prefixes = policy._rtc_prefix_lengths(row, 1)
    return PreparedWindows([0], row["latent"], [row["context"]], state, actions,
                           action_prefix_lengths=None if prefixes is None else prefixes.to(policy.device))


def load_adapter(policy, path: Path) -> None:
    from safetensors.torch import load_file

    weights = load_file(str(path / "adapter_and_head.safetensors"), device=str(policy.device))
    expected = {name for name, param in policy.state_dict(keep_vars=True).items() if param.requires_grad}
    if set(weights) != expected:
        raise ValueError(f"adapter/head checkpoint key mismatch: {sorted(expected ^ set(weights))}")
    policy.load_state_dict(weights, strict=False)


def latest_checkpoint_step(run: Path) -> int:
    steps = [int(match[1]) for path in run.glob("step-*")
             if (match := re.fullmatch(r"step-(\d{4,})", path.name)) and (path / "run.json").is_file()]
    if not steps:
        raise ValueError(f"no complete checkpoints in {run}")
    return max(steps)


def fork_checkpoint(root: Path, source: str, run_id: str, step: int) -> None:
    if (source == run_id or not all(re.fullmatch(r"[\w-]+", name) for name in (source, run_id)) or step < 1):
        raise ValueError("an exact checkpoint fork needs two different run IDs and a positive step")
    name = f"step-{step:04d}"
    checkpoint = root / source / name
    destination = root / run_id
    if destination.exists():
        raise FileExistsError(destination)
    files = ("run.json", "adapter_and_head.safetensors", "optimizer.pt", "rng.pt")
    if not all((checkpoint / file).is_file() for file in files):
        raise ValueError(f"incomplete checkpoint: {checkpoint}")
    if json.loads((checkpoint / "run.json").read_text())["step"] != step:
        raise ValueError("fork checkpoint metadata does not match its step")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / run_id
        (stage / name).mkdir(parents=True)
        for file in files:
            shutil.copyfile(checkpoint / file, stage / name / file)
        stage.rename(destination)


def detached_timing(budget, posted, committed, eval_reserve):
    seconds = min(MAX_DETACHED_SECONDS,
                  int((budget - posted - committed - eval_reserve) * 3600 / DETACHED_USD_PER_HOUR)
                  - DETACHED_STARTUP_SECONDS)
    if seconds < 60:
        raise ValueError("phase headroom cannot cover a detached two-B200 run")
    return seconds, (seconds + DETACHED_STARTUP_SECONDS) * DETACHED_USD_PER_HOUR / 3600


def write_checkpoint(policy, optimizer, run: Path, step: int, spec: dict[str, Any], rng_states: list) -> None:
    import torch
    from safetensors.torch import save_file

    with TemporaryDirectory(dir=run) as staging:
        path = Path(staging)
        save_file({name: param.detach().cpu().contiguous() for name, param in policy.state_dict(keep_vars=True).items()
                   if param.requires_grad}, str(path / "adapter_and_head.safetensors"))
        torch.save(optimizer.state_dict(), path / "optimizer.pt")
        torch.save(rng_states, path / "rng.pt")
        (path / "run.json").write_text(json.dumps({"step": step, "config": policy.config.to_dict(), **spec}, indent=2))
        path.rename(run / f"step-{step:04d}")


def restore_trainer(policy, optimizer, rng, path: Path, spec: dict[str, Any], rank: int) -> int:
    import torch

    saved = json.loads((path / "run.json").read_text())
    if any(saved.get(key) != value for key, value in spec.items()):
        raise ValueError("resume requires the same training manifest, cache, seed, and world size")
    load_adapter(policy, path)
    optimizer.load_state_dict(torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True))
    states = torch.load(path / "rng.pt", map_location="cpu", weights_only=True)
    rng.bit_generator.state = states[rank]["sampler"]
    torch.set_rng_state(states[rank]["cpu"])
    torch.cuda.set_rng_state(states[rank]["cuda"])
    return saved["step"]


def checkpoint_normalization(checkpoint: dict[str, Any]) -> dict[str, Any]:
    return {key: checkpoint["config"][key] for key in NORMALIZATION_KEYS}


def warm_start_metadata(path: Path, stats: dict[str, Any], manifest: dict[str, Any], step: int) -> dict[str, Any]:
    saved = json.loads((path / "run.json").read_text())
    if (saved["step"] != step or checkpoint_normalization(saved) != stats
            or saved["training_sources"].get("b23_revision") != manifest.get("b23_revision")):
        raise ValueError("warm start requires matching checkpoint step, normalization and B23 revision")
    return {"run": path.parent.name, "step": step}


def cache_windows_by_source(root: Path, cache_id: str, info: dict[str, Any], sources: int) -> list[list[Path]]:
    def paths(part_id, count, excluded_shards=()):
        excluded = set(excluded_shards)
        if (len(excluded) != len(excluded_shards)
                or any(type(shard) is not int or not 0 <= shard < count for shard in excluded)):
            raise ValueError("cache partition has invalid excluded shard indices")
        return [root / part_id / f"{shard:05}.safetensors" for shard in range(count) if shard not in excluded]

    if "window_groups" in info:
        groups = [[path for part in group
                   for path in paths(part["cache_id"], part["windows"], part.get("excluded_shards", ()))]
                  for group in info["window_groups"]]
    else:
        groups = [[] for _ in range(sources)]
        for shard, path in enumerate(paths(cache_id, info["windows"])):
            groups[cache_source_index(shard, sources)].append(path)
    if len(groups) != sources or not all(groups) or sum(map(len, groups)) != info["windows"]:
        raise ValueError("latent cache has invalid coverage for the approved sources")
    return groups


def train_cached(manifest, run_id, updates, seed, approval, cache_id, resume, rank, world_size,
                 on_checkpoint, memory=None, warm_run="", warm_step=0, segment_seconds=0, detached=False):
    import torch
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    try:
        from flux_action.training.distributed import apply_activation_checkpointing
    except ImportError as exc:
        raise RuntimeError("training requires the pinned FLUX Action trainer") from exc

    sources = validate_run(manifest, run_id, updates, approval, resume, warm_run, warm_step, segment_seconds,
                           detached=detached)
    source = LATENT_CACHE / cache_id
    info = json.loads((source / "cache.json").read_text())
    if info["manifest"] != manifest or info["seed"] != seed:
        raise ValueError("latent cache does not match the approved manifest and seed")
    rows_by_source = cache_windows_by_source(LATENT_CACHE, cache_id, info, len(sources))
    run = Path("/out") / run_id
    warm_path = run.parent / warm_run / f"step-{warm_step:04d}" if warm_run else None
    warm_metadata = warm_start_metadata(warm_path, info["stats"], manifest, warm_step) if warm_path else None
    if rank == 0:
        if resume:
            if latest_checkpoint_step(run) != resume:
                raise ValueError("resume must point to the latest complete checkpoint")
        else:
            run.mkdir(exist_ok=False)
    if world_size > 1:
        dist.barrier()
    spec = {"training_sources": manifest, "seed": seed, "cache_id": cache_id, "world_size": world_size}
    if resume:
        saved = json.loads((run / f"step-{resume:04d}" / "run.json").read_text())
        warm_metadata = saved.get("warm_start")
    if warm_metadata:
        spec["warm_start"] = warm_metadata
    torch.manual_seed(seed)
    policy, adapters = build_policy(info["stats"], seed, cached=True)
    if warm_path:
        load_adapter(policy, warm_path)
        if rank == 0:
            print(json.dumps({"warm_start": warm_metadata, "world_size": world_size, "windows": info["windows"]}),
                  flush=True)
    adapter_params = [p for module in adapters for p in module.parameters() if p.requires_grad]
    head_params = [p for name, p in policy.named_parameters() if p.requires_grad and
                   name.startswith(("dit.emb_in.", "dit.final_layer."))]
    apply_activation_checkpointing(policy.dit)
    optimizer = torch.optim.AdamW([{"params": adapter_params, "lr": 1e-4}, {"params": head_params, "lr": 5e-4}])
    model = DistributedDataParallel(policy, device_ids=[torch.cuda.current_device()],
                                    find_unused_parameters=True) if world_size > 1 else policy
    rng = np.random.default_rng(seed if rank == 0 else np.random.SeedSequence([seed, rank]))
    torch.manual_seed(seed + rank)
    if resume:
        restore_spec = spec
        if (saved["cache_id"] != cache_id and info.get("parent_cache_id") == saved["cache_id"]
                and checkpoint_normalization(saved) == info["stats"]):
            restore_spec = {**spec, "cache_id": saved["cache_id"]}
        if restore_trainer(policy, optimizer, rng, run / f"step-{resume:04d}", restore_spec, rank) != resume:
            raise ValueError("checkpoint metadata step does not match resume step")
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    records = []
    for step in range((resume or warm_step) + 1, updates + 1):
        update_started = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(ACCUMULATION):
            rows = rows_by_source[cache_source_index(micro, len(sources))]
            prepared = cached_window(policy, rows[rng.integers(len(rows))])
            sync = model.no_sync() if world_size > 1 and micro < ACCUMULATION - 1 else nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = model({}, prepared=prepared)
                losses.append(loss.detach())
                (loss / ACCUMULATION).backward()
        torch.nn.utils.clip_grad_norm_(adapter_params + head_params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss = torch.stack(losses).mean()
        if world_size > 1:
            dist.all_reduce(loss, op=dist.ReduceOp.AVG)
        if not torch.isfinite(loss).item():
            raise ValueError(f"non-finite loss at update {step}")
        update_s = perf_counter() - update_started
        if rank == 0:
            record = {"step": step, "loss": float(loss), "seconds": perf_counter() - started, "update_s": update_s,
                      "samples_per_s": ACCUMULATION * world_size / update_s,
                      "rank0_peak_cuda_gib": torch.cuda.max_memory_allocated() / GIB}
            if memory is not None:
                record["sampled_combined_gib"] = memory.combined_gib
            records.append(record)
            print(json.dumps(record), flush=True)
        expired = False
        if segment_seconds:
            expired = perf_counter() - started >= segment_seconds
            if world_size > 1:
                deadline = torch.tensor(expired, device=loss.device)
                dist.broadcast(deadline, src=0)
                expired = bool(deadline.item())
        if step == PILOT_UPDATES or step % 100 == 0 or step == updates or expired:
            state = {"sampler": rng.bit_generator.state, "cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}
            states = [None] * world_size if rank == 0 else None
            if world_size > 1:
                dist.gather_object(state, states, dst=0)
            else:
                states[0] = state
            if rank == 0:
                write_checkpoint(policy, optimizer, run, step, spec, states)
                on_checkpoint(step)
            if world_size > 1:
                dist.barrier()
        if expired:
            break
    return {"run": run_id, "updates": step, "world_size": world_size, "metrics": records,
            "seconds": perf_counter() - started}


def distributed_train(args: dict[str, Any], gpus: int, on_checkpoint) -> dict[str, Any]:
    with TemporaryDirectory() as temp:
        request = Path(temp) / "request.json"
        response = Path(temp) / "response.json"
        request.write_text(json.dumps(args))
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={gpus}",
                   "--module", "tools.train.flux.modal_lora", str(request), str(response)]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    if line.startswith("B28_CHECKPOINT "):
                        on_checkpoint(int(line.split()[1]))
                if process.wait():
                    raise RuntimeError(f"torchrun failed with exit code {process.returncode}")
            finally:
                if process.poll() is None:
                    process.terminate()
        return json.loads(response.read_text())


def distributed_worker(request: Path, response: Path) -> None:
    import torch
    from torch import distributed as dist

    rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        result = train_cached(**json.loads(request.read_text()), rank=rank, world_size=world_size,
                              on_checkpoint=lambda step: print(f"B28_CHECKPOINT {step}", flush=True))
        if rank == 0:
            response.write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def b23_cache_seeds(info: dict[str, Any]) -> set[int]:
    if "b23_seeds" in info:
        return set(info["b23_seeds"])
    seeds = set()
    for filename in info["b23_files"]:
        match = re.fullmatch(r"episodes/[\w.-]+__[\w.-]+__(-?\d+)\.npz", filename)
        if not match:
            raise ValueError("legacy cache has no B23 seed metadata or canonical export filenames")
        seeds.add(int(match[1]))
    return seeds


def check_holdout_split(training: dict[str, Any], holdout: dict[str, Any]) -> None:
    revision = holdout["manifest"].get("b23_revision")
    if not revision or training["manifest"].get("b23_revision") != revision:
        raise ValueError("holdout must match the pinned B23 training revision")
    if (set(training["b23_files"]) & set(holdout["b23_files"])
            or b23_cache_seeds(training) & b23_cache_seeds(holdout)):
        raise ValueError("B23 training and holdout must not overlap by episode or seed")


def full_cache_jobs(manifest: dict[str, Any], cache_id: str, workers: int):
    sources = approved_sources(manifest)
    if (len(sources) != 2 or sources[0][0] != B23 or sources[0][2]["split"] != "train"
            or not re.fullmatch(r"[\w-]+", cache_id) or not 1 <= workers <= MAX_ENCODERS):
        raise ValueError("full cache needs B23 training data, organiser episodes, a valid cache ID and 1–16 workers")
    total = sources[0][2]["limit"]
    b23 = {**manifest, "b23_only": True}
    jobs = []
    for rank in range(workers):
        section = episode_partition(total, rank, workers)
        jobs.append((b23, f"{cache_id}-b23-{rank:02d}", section.stop - section.start, rank, workers))
    jobs.append(({"real_done": manifest["real_done"]}, f"{cache_id}-organiser",
                 len(manifest["real_done"]), 0, 0))
    return jobs


def full_cache_metadata(manifest, jobs, parts, stats, seed):
    groups = [[], []]
    b23_files = []
    b23_seeds = set()
    for (expected, cache_id, count, _, workers), part in zip(jobs, parts, strict=True):
        if part["manifest"] != expected or part["windows"] != count or part["seed"] != seed:
            raise ValueError(f"cache partition {cache_id} does not match the requested manifest, count and seed")
        if workers and len(part["b23_files"]) != count:
            raise ValueError(f"cache partition {cache_id} has incorrect B23 episode coverage")
        groups[0 if workers else 1].append({"cache_id": cache_id, "windows": count})
        b23_files.extend(part["b23_files"])
        b23_seeds.update(part["b23_seeds"])
    if len(set(b23_files)) != len(b23_files):
        raise ValueError("duplicate B23 episode across cache partitions")
    return {"manifest": manifest, "seed": seed, "stats": stats, "b23_files": b23_files,
            "b23_seeds": sorted(b23_seeds), "window_groups": groups,
            "windows": sum(part["windows"] for part in parts)}


def evaluate_holdout(run: Path, holdout: Path, steps: list[int], seed: int) -> list[dict[str, Any]]:
    import torch

    info = json.loads((holdout / "cache.json").read_text())
    if info["manifest"].get("b23_split") != "holdout":
        raise ValueError("evaluation requires a separate B23 holdout cache")
    policy, stats = None, None
    scores = []
    for step in steps or [latest_checkpoint_step(run)]:
        path = run / f"step-{step:04d}"
        saved = json.loads((path / "run.json").read_text())
        training = json.loads((LATENT_CACHE / saved["cache_id"] / "cache.json").read_text())
        check_holdout_split(training, info)
        checkpoint_stats = checkpoint_normalization(saved)
        if checkpoint_stats != stats:
            policy = None
            policy, _ = build_policy(checkpoint_stats, seed, cached=True)
            policy.eval()
            stats = checkpoint_stats
        load_adapter(policy, path)
        torch.manual_seed(seed)
        losses = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for idx in range(info["windows"]):
                prepared = cached_window(policy, holdout / f"{idx:05}.safetensors")
                loss, _ = policy({}, prepared=prepared)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"non-finite holdout loss at step {step}, window {idx}")
                losses.append(float(loss))
        scores.append({"step": step, "windows": len(losses), "normalization": stats, "mean_loss": float(np.mean(losses)),
                       "median_loss": float(np.median(losses)), "losses": losses})
    return scores


def build_fp8r_checkpoint(path: Path, trained: dict[str, Any]):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    try:
        from flux_action.config import PolicyConfig
        from flux_action.models.text_encoder import load_text_encoder
        from flux_action.models.transformer_inf_fp8r import FP8RInferenceDiT, _quantize_fp8r
        from flux_action.models.video_vae import load_video_vae
        from flux_action.policy import FluxActionPolicy
    except ImportError as exc:
        raise RuntimeError("the checkpoint benchmark requires the pinned FLUX Action FP8r backend") from exc

    root = WEIGHTS_ROOT / "fp8r"
    base = root / "droid"
    native = base / "config.native.json"
    config = json.loads((native if native.is_file() else base / "config.json").read_text())
    if config["action_modality"] != DROID or config["action_dim"] != 8 or config["quantization"] != "fp8r":
        raise ValueError("expected the released native DROID FP8r checkpoint")
    config.update(fps=trained["fps"], video_vae_id=str(root / "video_vae.safetensors"),
                  text_encoder_id=str(root / "text_encoder"), compile_model=False)
    for kind in ("state_normalization", "action_normalization"):
        saved = trained[kind]
        config[kind] = {"q01": [*saved["q01"][:6], -1.0, saved["q01"][-1]],
                        "q99": [*saved["q99"][:6], 1.0, saved["q99"][-1]]}
    cfg = PolicyConfig(**config)
    payload = {key.removeprefix("dit."): tensor
               for key, tensor in load_file(str(base / "model.safetensors"), device="cuda").items()}
    adapter = load_file(str(path / "adapter_and_head.safetensors"), device="cuda")
    with safe_open(str(WEIGHTS_ROOT / "bf16" / "droid" / "model.safetensors"),
                   framework="pt", device="cuda") as bf16:
        for key in tuple(adapter):
            if key.endswith(".down.weight"):
                prefix = key.removesuffix(".down.weight")
                down, up = adapter.pop(key), adapter.pop(prefix + ".up.weight")
                weight = prefix.replace(UR12E, DROID) + ".weight"
                merged = bf16.get_tensor(weight).float().addmm_(up.float(), down.float())
                target = weight.removeprefix("dit.")
                scale_key = target.removesuffix(".weight") + ".weight_scale"
                if scale_key not in payload:
                    raise ValueError(f"missing FP8r scale for {target}")
                payload[target], payload[scale_key] = _quantize_fp8r(merged.bfloat16().contiguous())
                del merged
    for key, tensor in adapter.items():
        name = key.removeprefix("dit.").replace(UR12E, DROID)
        base_tensor = payload[name]
        if name.startswith("emb_in."):
            padded = torch.zeros_like(base_tensor)
            padded[:, FP8R_CHANNELS] = tensor
            tensor = padded
        elif name.endswith(".linear.weight"):
            padded = torch.zeros_like(base_tensor)
            padded[list(FP8R_CHANNELS), :] = tensor
            tensor = padded
        if tensor.shape != base_tensor.shape:
            raise ValueError(f"checkpoint head shape mismatch for {name}")
        payload[name] = tensor.to(base_tensor.dtype).contiguous()
    vae = load_video_vae(cfg.video_vae_id)
    text = load_text_encoder(cfg.text_encoder_id)
    policy = FluxActionPolicy(cfg, video_vae=vae, text_encoder=text, _restore=True)
    policy.dit = FP8RInferenceDiT.from_quantized_state_dict(payload)
    del payload
    policy.to("cuda").eval()
    if not policy.prepare_inference(compile=True):
        raise RuntimeError("could not prepare native FP8r checkpoint")
    return policy


def benchmark_checkpoint(path: Path, calls: int, compiled_fp8r: bool = False) -> dict[str, Any]:
    import torch

    report = json.loads((path / "run.json").read_text())
    stats = {key: report["config"][key] for key in ("state_normalization", "action_normalization")}
    observations, _ = load_offline_frames(OFFLINE_STAGE, 0, 4)
    jpegs = [encode_jpegs(obs) for obs in observations]
    batches = [
        {
            "task": obs["task"],
            "state": np.concatenate((obs["state"][:, :6], obs["state"][:, -1:]), axis=1),
            **decode_jpegs(encoded),
        }
        for obs, encoded in zip(observations, jpegs, strict=True)
    ]

    def predict(batch: dict[str, Any]) -> None:
        processed = {key: torch.from_numpy(val).to("cuda") if isinstance(val, np.ndarray) else val
                     for key, val in batch.items()}
        if compiled_fp8r:
            state = processed["state"]
            padded = state.new_zeros((state.shape[0], 8))
            padded[:, FP8R_CHANNELS] = state
            processed["state"] = padded
        actions = policy.predict_action_chunk(processed)
        if compiled_fp8r:
            actions = actions[..., FP8R_CHANNELS]
        if actions.shape != (1, HORIZON, WIDTH) or not torch.isfinite(actions).all().item():
            raise ValueError("checkpoint did not return a finite 32×7 action plan")

    with MemoryPeaks() as memory, torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        if compiled_fp8r:
            policy = build_fp8r_checkpoint(path, report["config"])
        else:
            policy, _ = build_policy(stats, report["seed"])
            load_adapter(policy, path)
        policy.eval()
        policy.config.single_frame_encode = True
        torch.cuda.synchronize()
        load_s = perf_counter() - started
        started = perf_counter()
        for batch in batches:
            predict(batch)
        warmup_s = perf_counter() - started
        latency, jpeg = [], []
        for index in range(calls):
            started = perf_counter()
            predict(batches[index % len(batches)])
            latency.append((perf_counter() - started) * 1000)
            started = perf_counter()
            decode_jpegs(jpegs[index % len(jpegs)])
            jpeg.append((perf_counter() - started) * 1000)
    plans = _percentiles(latency)
    return {"gpu": torch.cuda.get_device_name(), "load_s": load_s, "warmup_s": warmup_s, "actions": [32, 7],
            "compiled_fp8r_16_ms" if compiled_fp8r else "eager_16_ms": plans,
            "act_estimate_s": estimate_act_seconds({16: plans}, _percentiles(jpeg)),
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / GIB,
            "sampled_combined_gib": memory.combined_gib, "memory_sampling_error": str(memory.error) if memory.error else None}


def publish_adapter(path: Path, repo: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    from tools.hf_push import push

    run = json.loads((path / "run.json").read_text())
    config = {**run["config"], "video_vae_id": "/weights/bf16/video_vae.safetensors",
              "text_encoder_id": "/weights/bf16/text_encoder"}
    with TemporaryDirectory() as staging:
        folder = Path(staging)
        shutil.copyfile(path / "adapter_and_head.safetensors", folder / "adapter_and_head.safetensors")
        (folder / "config.json").write_text(json.dumps(config, indent=2))
        (folder / "run.json").write_text(json.dumps({**run, "config": config}, indent=2))
        license_file = WEIGHTS_ROOT / "LICENSE.md"
        if not license_file.is_file():
            license_file = Path(hf_hub_download(MODEL, "LICENSE.md", revision=MODEL_REV))
        shutil.copyfile(license_file, folder / "LICENSE.md")
        (folder / "NOTICE").write_text(
            "This FLUX Model is licensed by Black Forest Labs Inc. under the FLUX Kommunity License. "
            "Copyright Black Forest Labs Inc. IN NO EVENT SHALL BLACK FOREST LABS INC. BE LIABLE FOR ANY "
            "CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, "
            "ARISING FROM, OUT OF OR IN CONNECTION WITH USE OF THIS MODEL.\n\n"
            "JobSeekers modified the FLUX Model with a UR12e LoRA and action head. "
            "This checkpoint is not an official Black Forest Labs product.\n"
        )
        (folder / "ORIGIN.txt").write_text(f"{MODEL}\nRevision: {MODEL_REV}\nLicense: see LICENSE.md and NOTICE\n")
        (folder / "README.md").write_text(
            "# FLUX DROID UR12e LoRA checkpoint\n\n"
            "Rank-16 LoRA weights and a six-joint plus gripper head only. "
            "This is not a standalone judged /weights snapshot. Stage the frozen DROID BF16 "
            "and FP8r weights and their encoders from the upstream revision in ORIGIN.txt. "
            "Use tools/train/flux/modal_lora.py in Hajuj/rc-dev to merge the adapter for FP8r.\n"
        )
        result = push("model", folder, repo, message=f"B28 LoRA {path.parent.name} step {run['step']}", board=False)
        return {"url": result.url, "revision": result.sha, "files": result.files, "bytes": result.total_bytes}


if modal is not None:
    from tools.run_meta import app_tags, max_gpus
    from tools.train.flux.modal_bench import cache, flux_image

    app = modal.App("rc-b28-flux-lora", tags=app_tags("rc-b28-flux-lora"))
    checkpoints = modal.Volume.from_name("rc-b28-flux-lora-checkpoints", create_if_missing=True)
    latent_data = modal.Volume.from_name("rc-data")
    job_image = flux_image.add_local_python_source("tools")

    @app.function(image=job_image.add_local_python_source("policy"),
                  env={"HF_HUB_OFFLINE": "0", "HF_HOME": "/tmp/b28-hf"},
                  volumes={"/out": checkpoints.with_mount_options(read_only=True)},
                  secrets=[modal.Secret.from_name("huggingface")], cpu=2, memory=8192, timeout=600)
    def publish_checkpoint(run_id: str, step: int, repo: str):
        return publish_adapter(Path("/out") / run_id / f"step-{step:04d}", repo)

    @app.local_entrypoint()
    def publish(run_id: str, step: int = PILOT_UPDATES, repo: str = "flux-droid-ur12e-lora"):
        if not re.fullmatch(r"[\w-]+", run_id) or step < 1:
            raise ValueError("a valid run ID and checkpoint step are required")
        print(json.dumps(publish_checkpoint.remote(run_id, step, repo), indent=2))

    @app.function(image=job_image, volumes={"/cache": cache}, cpu=2, memory=8192, timeout=300)
    def check_window(episode: int) -> dict[str, Any]:
        dataset, starts, arrays = load_source(DATASET, DATASET_REV, [episode])
        batch = make_window(dataset, arrays, starts[0])
        return {key: list(value.shape) if hasattr(value, "shape") else value for key, value in batch.items()}

    @app.local_entrypoint()
    def data_smoke(episode: int = 0):
        print(json.dumps(check_window.remote(episode), indent=2))

    @app.function(image=job_image, volumes={"/cache": cache, "/data": latent_data}, gpu="B200",
                  secrets=[modal.Secret.from_name("huggingface")],
                  cpu=8, memory=65536, timeout=1800, single_use_containers=True)
    def encode_windows(manifest: dict[str, Any], cache_id: str, windows: int, seed: int):
        with MemoryPeaks() as memory:
            result = precompute_windows(manifest, LATENT_CACHE / cache_id, windows, seed)
            latent_data.commit()
        return {**result, "sampled_combined_gib": memory.combined_gib,
                "sampled_gpu_gib": memory.gpu_gib, "memory_sampling_error": str(memory.error) if memory.error else None}

    @app.local_entrypoint()
    def encode(manifest: str, cache_id: str, windows: int = PILOT_CACHE_WINDOWS, seed: int = 42):
        data = json.loads(Path(manifest).read_text())
        validate_cache_windows(data, windows)
        if not re.fullmatch(r"[\w-]+", cache_id):
            raise ValueError("requires a valid cache ID")
        print(json.dumps(encode_windows.remote(data, cache_id, windows, seed), indent=2))

    @app.function(image=job_image, volumes={"/cache": cache, "/data": latent_data},
                  gpu=["B200", "H200", "H100"], max_containers=max_gpus(MAX_ENCODERS),
                  secrets=[modal.Secret.from_name("huggingface")], cpu=8, memory=65536, timeout=1200,
                  single_use_containers=True)
    def encode_partition(manifest: dict[str, Any], cache_id: str, windows: int, rank: int, workers: int, seed: int):
        with MemoryPeaks() as memory:
            info = precompute_windows(manifest, LATENT_CACHE / cache_id, windows, seed + rank,
                                      one_per_episode=True, partition=(rank, workers) if workers else None)
            info["seed"] = seed
            (LATENT_CACHE / cache_id / "cache.json").write_text(json.dumps(info, indent=2))
            latent_data.commit()
        return {"cache_id": cache_id, "windows": info["windows"], "seconds": info["seconds"],
                "sampled_combined_gib": memory.combined_gib, "sampled_gpu_gib": memory.gpu_gib}

    @app.function(image=job_image, volumes={"/out": checkpoints.with_mount_options(read_only=True),
                                             "/data": latent_data}, cpu=2, timeout=180)
    def finalize_full_cache(manifest: dict[str, Any], cache_id: str, workers: int, seed: int,
                            warm_run: str, warm_step: int, holdout_cache: str):
        jobs = full_cache_jobs(manifest, cache_id, workers)
        parts = [json.loads((LATENT_CACHE / job[1] / "cache.json").read_text()) for job in jobs]
        checkpoint = json.loads((Path("/out") / warm_run / f"step-{warm_step:04d}" / "run.json").read_text())
        stats = checkpoint_normalization(checkpoint)
        info = full_cache_metadata(manifest, jobs, parts, stats, seed)
        holdout = json.loads((LATENT_CACHE / holdout_cache / "cache.json").read_text())
        check_holdout_split(info, holdout)
        dest = LATENT_CACHE / cache_id
        dest.mkdir(exist_ok=False)
        (dest / "cache.json").write_text(json.dumps(info, indent=2))
        latent_data.commit()
        return {"cache_id": cache_id, "windows": info["windows"], "b23_episodes": len(info["b23_files"])}

    @app.local_entrypoint()
    def encode_full(manifest: str, cache_id: str, warm_run: str, warm_step: int, holdout_cache: str,
                    workers: int = 12, seed: int = 42):
        data = json.loads(Path(manifest).read_text())
        jobs = full_cache_jobs(data, cache_id, workers)
        if (not all(re.fullmatch(r"[\w-]+", item) for item in (warm_run, holdout_cache))
                or warm_step < 1 or workers + 1 > min(MAX_ENCODERS, max_gpus(MAX_ENCODERS))):
            raise ValueError("invalid source checkpoint, holdout cache or allocation")
        failures = []
        for result in encode_partition.starmap(((*job, seed) for job in jobs), return_exceptions=True):
            if isinstance(result, Exception):
                failures.append(str(result))
                continue
            print(json.dumps(result), flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} cache parts failed: {failures}")
        print(json.dumps(finalize_full_cache.remote(data, cache_id, workers, seed, warm_run, warm_step, holdout_cache)))

    @app.function(image=job_image, volumes={"/cache": cache, "/out": checkpoints,
                                             "/data": latent_data.with_mount_options(read_only=True)}, gpu="B200",
                  secrets=[modal.Secret.from_name("huggingface")],
                  cpu=8, memory=65536, timeout=7200, single_use_containers=True)
    def train(manifest: dict[str, Any], run_id: str, updates: int, seed: int,
              approval: str, cache_id: str, gpus: int, resume: int, warm_run: str, warm_step: int,
              segment_seconds: int) -> dict[str, Any]:
        with MemoryPeaks(children=gpus > 1) as memory:
            args = {"manifest": manifest, "run_id": run_id, "updates": updates, "seed": seed,
                    "approval": approval, "cache_id": cache_id, "resume": resume,
                    "warm_run": warm_run, "warm_step": warm_step, "segment_seconds": segment_seconds}
            if gpus > 1:
                result = distributed_train(args, gpus, lambda _: checkpoints.commit())
            else:
                result = train_cached(**args, rank=0, world_size=1,
                                      on_checkpoint=lambda _: checkpoints.commit(), memory=memory)
        return {**result, "sampled_combined_gib": memory.combined_gib,
                "sampled_gpu_gib": memory.gpu_gib, "memory_sampling_error": str(memory.error) if memory.error else None}

    @app.local_entrypoint()
    def launch(manifest: str, run_id: str, cache_id: str, approval: str = "", updates: int = 25, seed: int = 42,
               gpus: int = 1, resume: int = 0, warm_run: str = "", warm_step: int = 0, segment_seconds: int = 0):
        data = json.loads(Path(manifest).read_text())
        validate_run(data, run_id, updates, approval, resume, warm_run, warm_step, segment_seconds)
        if not re.fullmatch(r"[\w-]+", cache_id) or gpus not in (1, 2):
            raise ValueError("requires a valid cache ID and 1–2 GPUs")
        timeout = segment_seconds + 420 if segment_seconds else (PILOT_TIMEOUT_S if updates <= PILOT_UPDATES else 7200)
        worker = train.with_options(gpu=f"B200:{gpus}", memory=65536 if gpus == 1 else 98304, timeout=timeout)
        print(json.dumps(worker.remote(data, run_id, updates, seed, approval, cache_id, gpus, resume,
                                       warm_run, warm_step, segment_seconds), indent=2))

    @app.function(image=job_image.add_local_python_source("policy"), env={"HF_HOME": "/tmp/b28-hf"},
                  volumes={"/cache": cache.with_mount_options(read_only=True), "/out": checkpoints,
                           "/data": latent_data.with_mount_options(read_only=True)},
                  secrets=[modal.Secret.from_name("huggingface")], gpu="B200:2", cpu=8,
                  memory=98304, timeout=7200, single_use_containers=True)
    def train_detached(manifest: dict[str, Any], source: str, run_id: str, cache_id: str, resume: int,
                       updates: int, segment_seconds: int, approval: str) -> dict[str, Any]:
        fork_checkpoint(Path("/out"), source, run_id, resume)
        checkpoints.commit()
        published = resume

        def publish_saved(step):
            nonlocal published
            try:
                result = publish_adapter(Path("/out") / run_id / f"step-{step:04d}", "flux-droid-ur12e-lora")
            except Exception as exc:
                print(f"B28 publish step {step} failed ({type(exc).__name__}); checkpoint remains in the volume",
                      flush=True)
                return
            published = step
            print(json.dumps({"published_step": step, **result}), flush=True)

        def saved(step):
            checkpoints.commit()
            if step - published >= PUBLISH_EVERY:
                publish_saved(step)

        result = distributed_train({"manifest": manifest, "run_id": run_id, "updates": updates, "seed": 42,
                                    "approval": approval, "cache_id": cache_id, "resume": resume,
                                    "segment_seconds": segment_seconds, "detached": True}, 2, saved)
        if result["updates"] > published:
            publish_saved(result["updates"])
        return {key: result[key] for key in ("run", "updates", "world_size", "seconds")} | {"published": published}

    @app.local_entrypoint()
    def launch_detached(manifest: str, source: str, run_id: str, cache_id: str, resume: int, logs: str,
                        billing_start: str, phase_start: str, baseline: float, budget: float,
                        approval: str = ""):
        from datetime import datetime

        from tools.train.flux.contact_continuation import (
            JOB_RESERVES, PHASE_CAP_USD, ROLLOUT_RESERVE_USD, phase_exposure, record_detached_reserve,
        )
        from tools.train.flux.continue_lora import active_task_budget, modal_json

        if (not 0 < budget <= PHASE_CAP_USD or baseline < 0 or resume < GATE_UPDATES or source == run_id
                or not all(re.fullmatch(r"[\w-]+", name) for name in (source, run_id, cache_id))):
            raise ValueError("invalid detached phase budget, run IDs, cache or resume")
        started = datetime.fromisoformat(phase_start)
        if started.utcoffset() is None:
            raise ValueError("phase start must include a timezone")
        folder = Path(logs)
        reserves = {path.stem: JOB_RESERVES[path.stem.split("-")[2]]
                    for path in folder.glob("b28-contact-*.log") if path.stem.split("-")[2] in JOB_RESERVES}
        posted, committed = phase_exposure(billing_start, baseline, folder, reserves, phase_start=started,
                                            launching_app=app.app_id)
        if active_task_budget(modal_json("app", "list", "--json", "--limit", "0")) + 2 > 30:
            raise ValueError("workspace capacity cannot cover two more GPUs")
        seconds, reserve = detached_timing(budget, posted, committed, ROLLOUT_RESERVE_USD)
        data = json.loads(Path(manifest).read_text())
        updates = resume + max(PUBLISH_EVERY, seconds * 10)
        validate_run(data, run_id, updates, approval, resume, segment_seconds=seconds, detached=True)
        record_detached_reserve(folder, app.app_id, reserve)
        print(json.dumps({"phase_posted": posted, "existing_commitments": committed, "train_reserve": reserve,
                          "eval_reserve": ROLLOUT_RESERVE_USD, "phase_budget": budget, "train_seconds": seconds,
                          "source": source, "resume": resume, "run": run_id}), flush=True)
        worker = train_detached.with_options(timeout=seconds + DETACHED_STARTUP_SECONDS)
        print(json.dumps(worker.remote(data, source, run_id, cache_id, resume, updates, seconds, approval)))

    @app.function(image=job_image, volumes={"/cache": cache.with_mount_options(read_only=True),
                                             "/out": checkpoints.with_mount_options(read_only=True),
                                             "/data": latent_data.with_mount_options(read_only=True)},
                  gpu="B200", cpu=8, memory=65536, timeout=600, single_use_containers=True)
    def check_holdout(run_id: str, cache_id: str, steps: list[int], seed: int):
        with MemoryPeaks() as memory:
            scores = evaluate_holdout(Path("/out") / run_id, LATENT_CACHE / cache_id, steps, seed)
        return {"scores": scores, "sampled_combined_gib": memory.combined_gib,
                "memory_sampling_error": str(memory.error) if memory.error else None}

    @app.local_entrypoint()
    def holdout_main(run_id: str, cache_id: str, steps: str = "", seed: int = 42):
        indices = [int(step) for step in steps.split(",")] if steps.strip() else []
        if (any(not re.fullmatch(r"[\w-]+", value) for value in (run_id, cache_id))
                or not all(step >= 1 for step in indices)):
            raise ValueError("invalid run, holdout cache, or checkpoint step")
        print(json.dumps(check_holdout.remote(run_id, cache_id, indices, seed), indent=2))

    @app.function(image=job_image,
                  env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HOME": "/scratch/hf"},
                  volumes={"/cache": cache.with_mount_options(read_only=True),
                           "/out": checkpoints.with_mount_options(read_only=True)},
                  gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=480, block_network=True,
                  single_use_containers=True)
    def check_checkpoint(run_id: str, calls: int, compiled_fp8r: bool = False, step: int = PILOT_UPDATES):
        attempts = deny_hub_calls()
        result = benchmark_checkpoint(Path("/out") / run_id / f"step-{step:04d}", calls, compiled_fp8r)
        if attempts:
            raise RuntimeError(f"offline Hub calls attempted: {attempts}")
        return {**result, "hub_calls": len(attempts), "network_blocked": True}

    @app.local_entrypoint()
    def checkpoint_main(run_id: str, calls: int = 12, compiled_fp8r: bool = False, step: int = PILOT_UPDATES):
        if not re.fullmatch(r"[\w-]+", run_id) or calls < 1 or step < 1:
            raise ValueError("a valid run ID, positive call count, and valid checkpoint step are required")
        print(json.dumps(check_checkpoint.remote(run_id, calls, compiled_fp8r, step), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    distributed_worker(args.request, args.response)
