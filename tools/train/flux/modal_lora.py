"""B28 UR12e LoRA pilot. GPU entrypoint requires Mohamad's explicit approval."""

from __future__ import annotations

import json
import re
import shutil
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
MAX_UPDATES = 400
PILOT_UPDATES = 25
PILOT_TIMEOUT_S = 1400
PILOT_CACHE_WINDOWS = 32
LATENT_CACHE = Path("/data/b28-frame-latents-v1")
DROID = "action_prediction_droid"
UR12E = "action_prediction_ur12e"


def approved_sources(manifest: dict[str, Any]) -> list[tuple[str, str, list[int]]]:
    inputs = [(DATASET, DATASET_REV, "real_done")]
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
    return sources


def validate_run(manifest: dict[str, Any], run_id: str, updates: int, approval: str) -> list[tuple[str, str, list[int]]]:
    sources = approved_sources(manifest)
    limit = PILOT_UPDATES if len(sources) == 1 else MAX_UPDATES
    if approval != "mohamad-go" or not 1 <= updates <= limit or not re.fullmatch(r"[\w-]+", run_id):
        raise ValueError(f"requires approval, a valid run ID, and 1–{limit} updates")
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


def make_window(dataset, arrays: dict[str, np.ndarray], start: int) -> dict[str, Any]:
    import torch

    sample = dataset[start]
    state = arrays["observation.state"][start].copy()
    actions = arrays["action"][start:start + HORIZON].copy()
    state[-1] = 1 - state[-1]
    actions[:, -1] = 1 - actions[:, -1]
    task = sample["task"]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("training windows require a caption")
    batch = {"state": torch.from_numpy(state)[None], "action": torch.from_numpy(actions)[None], "task": [task]}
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


def precompute_windows(manifest: dict[str, Any], dest: Path, count: int, seed: int) -> dict[str, Any]:
    import torch
    from safetensors.torch import save_file

    try:
        from flux_action.models.text_encoder import load_text_encoder, text_contexts
        from flux_action.models.video_vae import load_video_vae
        from flux_action.processing import packing
    except ImportError as exc:
        raise RuntimeError("the cache job requires the pinned FLUX Action encoders") from exc

    sources = [load_source(*source) for source in approved_sources(manifest)]
    if len(sources) > 1 and count < ACCUMULATION:
        raise ValueError("mixed-source caches require at least one full accumulation group")
    stats = {f"{kind}_normalization": normalization([arrays[key] for _, _, arrays in sources])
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
        start = int(rng.choice(starts))
        batch = make_window(dataset, arrays, start)
        caption = batch["task"][0]
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            if caption not in captions:
                captions[caption] = text_contexts(text, [caption], "cpu")[0]
            cameras = torch.stack([batch[key][0] for key in cfg.camera_order])
            latents = []
            for i in latent_frame_indices(cfg.chunk_size, packing.TEMPORAL_DOWNSAMPLE):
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
    meta = {"manifest": manifest, "seed": seed, "windows": count, "stats": stats,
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


def write_checkpoint(policy, optimizer, run: Path, step: int, seed: int, manifest: dict[str, Any]) -> None:
    import torch
    from safetensors.torch import save_file

    path = run / f"step-{step:04d}"
    path.mkdir()
    save_file({name: param.detach().cpu().contiguous() for name, param in policy.state_dict(keep_vars=True).items()
               if param.requires_grad}, str(path / "adapter_and_head.safetensors"))
    torch.save(optimizer.state_dict(), path / "optimizer.pt")
    (path / "run.json").write_text(json.dumps({"step": step, "seed": seed, "config": policy.config.to_dict(),
                                             "training_sources": manifest}, indent=2))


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
    from safetensors.torch import load_file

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
            weights = load_file(str(path / "adapter_and_head.safetensors"), device="cuda")
            expected = {name for name, param in policy.named_parameters() if param.requires_grad}
            if set(weights) != expected:
                raise ValueError(f"adapter/head checkpoint key mismatch: {sorted(expected ^ set(weights))}")
            policy.load_state_dict(weights, strict=False)
            del weights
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
        shutil.copyfile(hf_hub_download(MODEL, "LICENSE.md", revision=MODEL_REV), folder / "LICENSE.md")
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
    from tools.train.flux.modal_bench import cache, flux_image

    app = modal.App("rc-b28-flux-lora")
    checkpoints = modal.Volume.from_name("rc-b28-flux-lora-checkpoints", create_if_missing=True)
    latent_data = modal.Volume.from_name("rc-data")
    job_image = flux_image.add_local_python_source("tools")

    @app.function(image=job_image.add_local_python_source("policy"), env={"HF_HUB_OFFLINE": "0"},
                  volumes={"/out": checkpoints.with_mount_options(read_only=True)},
                  secrets=[modal.Secret.from_name("huggingface")], cpu=2, memory=8192, timeout=600)
    def publish_checkpoint(run_id: str, step: int, repo: str):
        return publish_adapter(Path("/out") / run_id / f"step-{step:04d}", repo)

    @app.local_entrypoint()
    def publish(run_id: str, step: int = PILOT_UPDATES, repo: str = "flux-droid-ur12e-lora"):
        if not re.fullmatch(r"[\w-]+", run_id) or not 1 <= step <= MAX_UPDATES:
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
        approved_sources(data)
        if windows < 1 or not re.fullmatch(r"[\w-]+", cache_id):
            raise ValueError("requires positive window count and a valid cache ID")
        print(json.dumps(encode_windows.remote(data, cache_id, windows, seed), indent=2))

    @app.function(image=job_image, volumes={"/cache": cache, "/out": checkpoints,
                                             "/data": latent_data.with_mount_options(read_only=True)}, gpu="B200",
                  secrets=[modal.Secret.from_name("huggingface")],
                  cpu=8, memory=65536, timeout=7200, single_use_containers=True)
    def train(manifest: dict[str, Any], run_id: str, updates: int, seed: int,
              approval: str, cache_id: str) -> dict[str, Any]:
        with MemoryPeaks() as memory:
            result = train_cached(manifest, run_id, updates, seed, approval, cache_id, memory)
        return {**result, "sampled_combined_gib": memory.combined_gib,
                "sampled_gpu_gib": memory.gpu_gib, "memory_sampling_error": str(memory.error) if memory.error else None}

    def train_cached(manifest, run_id, updates, seed, approval, cache_id, memory):
        import torch
        try:
            from flux_action.training.distributed import apply_activation_checkpointing
        except ImportError as exc:
            raise RuntimeError("the LoRA job requires the pinned FLUX Action trainer") from exc

        sources = validate_run(manifest, run_id, updates, approval)
        source = LATENT_CACHE / cache_id
        info = json.loads((source / "cache.json").read_text())
        if info["manifest"] != manifest or info["seed"] != seed or info["windows"] < 1:
            raise ValueError("latent cache does not match the approved manifest and seed")
        rows_by_source = [[shard for shard in range(info["windows"])
                           if cache_source_index(shard, len(sources)) == idx] for idx in range(len(sources))]
        if not all(rows_by_source):
            raise ValueError("latent cache has no windows for an approved source")
        run = Path("/out") / run_id
        run.mkdir(exist_ok=False)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        policy, adapters = build_policy(info["stats"], seed, cached=True)
        adapter_params = [p for module in adapters for p in module.parameters() if p.requires_grad]
        head_params = [p for name, p in policy.named_parameters() if p.requires_grad and
                       name.startswith(("dit.emb_in.", "dit.final_layer."))]
        apply_activation_checkpointing(policy.dit)
        optimizer = torch.optim.AdamW([{"params": adapter_params, "lr": 1e-4},
                                      {"params": head_params, "lr": 5e-4}])
        started = perf_counter()
        for step in range(1, updates + 1):
            update_started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for micro in range(ACCUMULATION):
                shard = rng.choice(rows_by_source[cache_source_index(micro, len(sources))])
                prepared = cached_window(policy, source / f"{shard:05}.safetensors")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = policy({}, prepared=prepared)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"non-finite loss at update {step}")
                losses.append(loss.detach())
                (loss / ACCUMULATION).backward()
            torch.nn.utils.clip_grad_norm_(adapter_params + head_params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_value = float(torch.stack(losses).mean())
            update_s = perf_counter() - update_started
            if step == 25 or step % 100 == 0 or step == updates:
                write_checkpoint(policy, optimizer, run, step, seed, manifest)
                checkpoints.commit()
            print(json.dumps({"step": step, "loss": loss_value, "seconds": perf_counter() - started,
                              "update_s": update_s, "samples_per_s": ACCUMULATION / update_s,
                              "peak_cuda_gib": torch.cuda.max_memory_allocated() / GIB,
                              "sampled_combined_gib": memory.combined_gib}), flush=True)
        return {"run": run_id, "updates": updates, "seconds": perf_counter() - started}

    @app.local_entrypoint()
    def launch(manifest: str, run_id: str, cache_id: str, approval: str = "", updates: int = 25, seed: int = 42):
        data = json.loads(Path(manifest).read_text())
        sources = validate_run(data, run_id, updates, approval)
        worker = train.with_options(timeout=PILOT_TIMEOUT_S) if len(sources) == 1 else train
        if not re.fullmatch(r"[\w-]+", cache_id):
            raise ValueError("a valid cache ID is required")
        print(json.dumps(worker.remote(data, run_id, updates, seed, approval, cache_id), indent=2))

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
        if not re.fullmatch(r"[\w-]+", run_id) or calls < 1 or not 1 <= step <= MAX_UPDATES:
            raise ValueError("a valid run ID, positive call count, and valid checkpoint step are required")
        print(json.dumps(check_checkpoint.remote(run_id, calls, compiled_fp8r, step), indent=2))
