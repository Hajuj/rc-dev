"""B28 UR12e LoRA pilot. GPU entrypoint requires Mohamad's explicit approval."""

from __future__ import annotations

import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from tools.train.flux.modal_bench import (
    CAMERAS, DATASET, DATASET_REV, GIB, OFFLINE_STAGE, RGB_SHAPE, WEIGHTS_ROOT, MemoryPeaks,
    _percentiles, decode_jpegs, deny_hub_calls, encode_jpegs, estimate_act_seconds, load_offline_frames, modal,
)

PACK = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
HZ = 20
HORIZON = 32
WIDTH = 7
RANK = 16
ACCUMULATION = 4
MAX_UPDATES = 400
PILOT_UPDATES = 25
PILOT_TIMEOUT_S = 1400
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


def build_policy(stats: dict[str, Any], seed: int, *, train_vae_compile: bool = False):
    import torch
    from torch import nn
    from safetensors import safe_open
    try:
        from flux_action.config import PolicyConfig
        from flux_action.models.text_encoder import load_text_encoder
        from flux_action.models.video_vae import VideoVAE, load_video_vae
        from flux_action.models.wiring import fresh_head_state_dict
        from flux_action.policy import FluxActionPolicy
    except ImportError as exc:
        raise RuntimeError("the LoRA job requires the pinned FLUX Action loader") from exc

    root = WEIGHTS_ROOT / "bf16"
    package = root / "droid"
    config = json.loads((package / "config.native.json").read_text())
    if config["action_modality"] != DROID or config["action_dim"] != 8 or config["quantization"] is not None:
        raise ValueError("expected the released DROID BF16 checkpoint")
    config.update(action_modality=UR12E, action_dim=WIDTH, chunk_size=HORIZON, n_action_steps=HORIZON,
                  fps=HZ, video_vae_id=str(root / "video_vae.safetensors"), text_encoder_id=str(root / "text_encoder"),
                  compile_model=False, video_loss_weight=0, action_channel_weights=None, **stats)
    cfg = PolicyConfig(**config)
    cfg.validate_training()
    class FrozenVAE(VideoVAE):
        def encode(self, video):
            if train_vae_compile:
                torch.compiler.cudagraph_mark_step_begin()
            with torch.autocast("cuda", enabled=False):
                return super().encode(video)

    vae = FrozenVAE(load_video_vae(cfg.video_vae_id).module)
    if train_vae_compile:
        vae.module.compile_encoder()
    text = load_text_encoder(cfg.text_encoder_id)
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


def benchmark_checkpoint(path: Path, calls: int) -> dict[str, Any]:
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
        actions = policy.predict_action_chunk(processed)
        if actions.shape != (1, HORIZON, WIDTH) or not torch.isfinite(actions).all().item():
            raise ValueError("checkpoint did not return a finite 32×7 action plan")

    with MemoryPeaks() as memory, torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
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
            "eager_16_ms": plans, "act_estimate_s": estimate_act_seconds({16: plans}, _percentiles(jpeg)),
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / GIB,
            "sampled_combined_gib": memory.combined_gib, "memory_sampling_error": str(memory.error) if memory.error else None}


if modal is not None:
    from tools.train.flux.modal_bench import cache, flux_image

    app = modal.App("rc-b28-flux-lora")
    checkpoints = modal.Volume.from_name("rc-b28-flux-lora-checkpoints", create_if_missing=True)
    job_image = flux_image.add_local_python_source("tools")

    @app.function(image=job_image, volumes={"/cache": cache}, cpu=2, memory=8192, timeout=300)
    def check_window(episode: int) -> dict[str, Any]:
        dataset, starts, arrays = load_source(DATASET, DATASET_REV, [episode])
        batch = make_window(dataset, arrays, starts[0])
        return {key: list(value.shape) if hasattr(value, "shape") else value for key, value in batch.items()}

    @app.local_entrypoint()
    def data_smoke(episode: int = 0):
        print(json.dumps(check_window.remote(episode), indent=2))

    @app.function(image=job_image, volumes={"/cache": cache, "/out": checkpoints}, gpu="B200",
                  secrets=[modal.Secret.from_name("huggingface")],
                  cpu=8, memory=65536, timeout=7200, single_use_containers=True)
    def train(manifest: dict[str, Any], run_id: str, updates: int, seed: int,
              approval: str) -> dict[str, Any]:
        import torch
        try:
            from flux_action.training.distributed import apply_activation_checkpointing
        except ImportError as exc:
            raise RuntimeError("the LoRA job requires the pinned FLUX Action trainer") from exc

        approved = validate_run(manifest, run_id, updates, approval)
        run = Path("/out") / run_id
        run.mkdir(exist_ok=False)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        sources = [load_source(*source) for source in approved]
        stats = {
            "state_normalization": normalization([arrays["observation.state"] for _, _, arrays in sources]),
            "action_normalization": normalization([arrays["action"] for _, _, arrays in sources]),
        }
        policy, adapters = build_policy(stats, seed, train_vae_compile=True)
        adapter_params = [p for module in adapters for p in module.parameters() if p.requires_grad]
        head_params = [p for name, p in policy.named_parameters() if p.requires_grad and
                       name.startswith(("dit.emb_in.", "dit.final_layer."))]
        apply_activation_checkpointing(policy.dit)
        optimizer = torch.optim.AdamW([{"params": adapter_params, "lr": 1e-4},
                                      {"params": head_params, "lr": 5e-4}])
        started = perf_counter()
        for step in range(1, updates + 1):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for micro in range(ACCUMULATION):
                dataset, starts, arrays = sources[0 if micro < 3 else -1]
                batch = make_window(dataset, arrays, int(rng.choice(starts)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"non-finite loss at update {step}")
                losses.append(loss.detach())
                (loss / ACCUMULATION).backward()
            torch.nn.utils.clip_grad_norm_(adapter_params + head_params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 25 or step % 100 == 0 or step == updates:
                write_checkpoint(policy, optimizer, run, step, seed, manifest)
                checkpoints.commit()
            print(json.dumps({"step": step, "loss": float(torch.stack(losses).mean()), "seconds": perf_counter() - started,
                              "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3}), flush=True)
        return {"run": run_id, "updates": updates, "seconds": perf_counter() - started}

    @app.local_entrypoint()
    def launch(manifest: str, run_id: str, approval: str = "", updates: int = 25, seed: int = 42):
        data = json.loads(Path(manifest).read_text())
        sources = validate_run(data, run_id, updates, approval)
        worker = train.with_options(timeout=PILOT_TIMEOUT_S) if len(sources) == 1 else train
        print(json.dumps(worker.remote(data, run_id, updates, seed, approval), indent=2))

    @app.function(image=job_image,
                  env={"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HOME": "/scratch/hf"},
                  volumes={"/cache": cache.with_mount_options(read_only=True),
                           "/out": checkpoints.with_mount_options(read_only=True)},
                  gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=300, block_network=True,
                  single_use_containers=True)
    def check_checkpoint(run_id: str, calls: int):
        attempts = deny_hub_calls()
        result = benchmark_checkpoint(Path("/out") / run_id / "step-0025", calls)
        if attempts:
            raise RuntimeError(f"offline Hub calls attempted: {attempts}")
        return {**result, "hub_calls": len(attempts), "network_blocked": True}

    @app.local_entrypoint()
    def checkpoint_main(run_id: str, calls: int = 12):
        if not re.fullmatch(r"[\w-]+", run_id) or calls < 1:
            raise ValueError("a valid run ID and positive call count are required")
        print(json.dumps(check_checkpoint.remote(run_id, calls), indent=2))
