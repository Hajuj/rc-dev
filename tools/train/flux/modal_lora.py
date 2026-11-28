"""B28 UR12e LoRA pilot. GPU entrypoint requires Mohamad's explicit approval."""

from __future__ import annotations

import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from tools.train.flux.modal_bench import CAMERAS, DATASET, DATASET_REV, RGB_SHAPE, WEIGHTS_ROOT, modal

PACK = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
HZ = 20
HORIZON = 32
WIDTH = 7
RANK = 16
ACCUMULATION = 4
MAX_UPDATES = 400
DROID = "action_prediction_droid"
UR12E = "action_prediction_ur12e"


def approved_sources(manifest: dict[str, Any]) -> list[tuple[str, str, list[int]]]:
    if manifest.get("b20_pack_revision") != PACK:
        raise ValueError(f"B20 must be regenerated on pack {PACK}")
    b20_repo, b20_rev = manifest["b20_repo"], manifest["b20_revision"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", b20_repo) or not re.fullmatch(r"[0-9a-f]{40}", b20_rev):
        raise ValueError("B20 requires a Hub dataset and its exact commit SHA")
    if b20_repo == DATASET:
        raise ValueError("B20 and organiser data must be separate sources")
    sources = []
    for repo, rev, key in ((b20_repo, b20_rev, "b20_done"), (DATASET, DATASET_REV, "real_done")):
        episodes = manifest[key]
        if not isinstance(episodes, list) or not episodes or any(type(e) is not int or e < 0 for e in episodes):
            raise ValueError(f"{key} must list manually verified successful training episode IDs")
        if len(set(episodes)) != len(episodes):
            raise ValueError(f"duplicate episode IDs in {key}")
        sources.append((repo, rev, episodes))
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


def build_policy(stats: dict[str, Any], seed: int):
    import torch
    from torch import nn
    from flux_action.config import PolicyConfig
    from flux_action.models.text_encoder import load_text_encoder
    from flux_action.models.video_vae import load_video_vae
    from flux_action.models.wiring import fresh_head_state_dict
    from flux_action.policy import FluxActionPolicy
    from safetensors import safe_open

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
    vae = load_video_vae(cfg.video_vae_id)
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
    save_file({name: param.detach().cpu().contiguous() for name, param in policy.named_parameters()
               if param.requires_grad}, str(path / "adapter_and_head.safetensors"))
    torch.save(optimizer.state_dict(), path / "optimizer.pt")
    (path / "run.json").write_text(json.dumps({"step": step, "seed": seed, "config": policy.config.to_dict(),
                                             "training_sources": manifest}, indent=2))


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
        from flux_action.training.distributed import apply_activation_checkpointing

        if approval != "mohamad-go" or not 1 <= updates <= MAX_UPDATES or not re.fullmatch(r"[\w-]+", run_id):
            raise ValueError("requires Mohamad's approval, a valid run ID, and 1–400 updates")
        run = Path("/out") / run_id
        run.mkdir(exist_ok=False)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        sources = [load_source(*source) for source in approved_sources(manifest)]
        stats = {
            "state_normalization": normalization([arrays["observation.state"] for _, _, arrays in sources]),
            "action_normalization": normalization([arrays["action"] for _, _, arrays in sources]),
        }
        policy, adapters = build_policy(stats, seed)
        adapter_params = [p for module in adapters for p in module.parameters() if p.requires_grad]
        head_params = [p for name, p in policy.named_parameters() if p.requires_grad and
                       name.startswith(("dit.emb_in.", "dit.final_layer."))]
        apply_activation_checkpointing(policy.dit)
        optimizer = torch.optim.AdamW([{"params": adapter_params, "lr": 1e-4},
                                      {"params": head_params, "lr": 5e-4}])
        started = perf_counter()
        for step in range(1, updates + 1):
            optimizer.zero_grad(set_to_none=True)
            for micro in range(ACCUMULATION):
                dataset, starts, arrays = sources[0 if micro < 3 else 1]
                batch = make_window(dataset, arrays, int(rng.choice(starts)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = policy(batch)
                if not torch.isfinite(loss).item():
                    raise ValueError(f"non-finite loss at update {step}")
                (loss / ACCUMULATION).backward()
            torch.nn.utils.clip_grad_norm_(adapter_params + head_params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 25 or step % 100 == 0 or step == updates:
                write_checkpoint(policy, optimizer, run, step, seed, manifest)
                checkpoints.commit()
                print(json.dumps({"step": step, "loss": float(loss.detach()), "seconds": perf_counter() - started,
                                  "peak_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3}), flush=True)
        return {"run": run_id, "updates": updates, "seconds": perf_counter() - started}

    @app.local_entrypoint()
    def launch(manifest: str, run_id: str, approval: str = "", updates: int = 25, seed: int = 42):
        if approval != "mohamad-go" or not 1 <= updates <= MAX_UPDATES or not re.fullmatch(r"[\w-]+", run_id):
            raise ValueError("requires Mohamad's approval, a valid run ID, and 1–400 updates")
        data = json.loads(Path(manifest).read_text())
        approved_sources(data)
        print(json.dumps(train.remote(data, run_id, updates, seed, approval), indent=2))
