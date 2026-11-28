"""Fit the stock LeRobot ACT model inside the offline v13 policy image."""
from __future__ import annotations

import importlib.metadata
import json
import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from policy.learned.act_sean import (
    ACTION, ACTION_DIM, CHUNK, IMAGE_HW, IMAGE_KEYS, STATE, STATE_DIM, SeanACTPolicy, normalize_images,
)
from policy.safety import validate_action
from tools.train.act_sean.dataset import TrainingFrames, load_demo, normalization, read_demos

BATCH = 32
HOLDOUT_MODULUS = 11
CHECKPOINT_INTERVAL = 2000


def verify_action(agent: SeanACTPolicy, observation: dict) -> int:
    action = agent.act(observation)
    if agent.fallback_count:
        raise RuntimeError("ACT inference fell back to a hold during offline verification")
    actions = validate_action(action)
    if not actions:
        raise RuntimeError("ACT did not produce a valid chunk")
    return len(actions)


def build_model(device: str):
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    inputs = {STATE: PolicyFeature(FeatureType.STATE, (STATE_DIM,))}
    inputs.update({key: PolicyFeature(FeatureType.VISUAL, (3, *IMAGE_HW)) for key in IMAGE_KEYS})
    return ACTPolicy(ACTConfig(
        device=device, chunk_size=CHUNK, n_action_steps=CHUNK, input_features=inputs,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))},
        pretrained_backbone_weights=None, dim_model=256, dim_feedforward=1024,
        n_encoder_layers=4, n_decoder_layers=2, n_vae_encoder_layers=2,
        optimizer_lr=2e-4, optimizer_lr_backbone=1e-4,
        normalization_mapping={key: NormalizationMode.IDENTITY for key in ("VISUAL", "STATE", "ACTION")},
    )).to(device)


def _device_batch(batch: dict, device: str) -> dict:
    out = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    for view, key in enumerate(IMAGE_KEYS):
        out[key] = normalize_images(out[key], view)
    return out


def checkpoint_due(step: int, end_step: int, expired: bool) -> bool:
    return step % CHECKPOINT_INTERVAL == 0 or step == end_step or expired


def load_warm_start(model, folder: Path, stats: dict, device: str) -> None:
    from safetensors.torch import load_model

    if json.loads((folder / "normalization.json").read_text()) != stats:
        raise ValueError("warm-start normalization does not match the training split")
    load_model(model, str(folder / "model.safetensors"), strict=True, device=device)


def fit(
    baseline: Path, dart: Path, out: Path, steps: int, seconds: int, provenance: dict, commit: Callable,
    *, resume: tuple[Path, int] | None = None,
) -> dict:
    import cv2
    import torch
    from torch.utils.data import DataLoader, Subset

    started = time.monotonic()
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = [*read_demos(baseline, dart=False), *read_demos(dart, dart=True)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        loaded = list(pool.map(load_demo, (path for _, path in rows)))
    train_demos = [demo for (seed, _), demo in zip(rows, loaded) if seed % HOLDOUT_MODULUS]
    held_demos = [demo for (seed, _), demo in zip(rows, loaded) if not seed % HOLDOUT_MODULUS]
    stats = normalization(train_demos)
    training = TrainingFrames(train_demos, stats)
    held = TrainingFrames(held_demos, stats)
    held_idx = np.random.default_rng(43).choice(len(held), min(1024, len(held)), replace=False)
    batch_bytes = BATCH * len(IMAGE_KEYS) * 3 * math.prod(IMAGE_HW)
    shared_batches = shutil.disk_usage("/dev/shm").free // batch_bytes
    train_workers = min(12, max(0, shared_batches - 4))
    held_workers = min(4, max(0, shared_batches - train_workers - 2))

    def loader_options(workers: int) -> dict:
        return ({"num_workers": workers, "persistent_workers": True, "prefetch_factor": 1}
                if workers else {"num_workers": 0})

    train_loader = DataLoader(training, batch_size=BATCH, shuffle=True, pin_memory=True,
                              drop_last=True, **loader_options(train_workers))
    held_loader = DataLoader(Subset(held, held_idx), batch_size=BATCH, pin_memory=True,
                             **loader_options(held_workers))
    device = "cuda"
    model = build_model(device)
    step = 0
    if resume is not None:
        folder, step = resume
        load_warm_start(model, folder, stats, device)
    end_step = step + steps
    optimizer = torch.optim.AdamW(model.get_optim_params(), lr=model.config.optimizer_lr,
                                  weight_decay=model.config.optimizer_weight_decay, fused=True)
    folder = out / "best"
    out.mkdir(parents=True, exist_ok=True)
    best = math.inf
    result = {}
    print(f"[act_sean] lerobot={importlib.metadata.version('lerobot')} train={len(train_demos)} "
          f"holdout={len(held_demos)} frames={len(training)} start_step={step} gpu={torch.cuda.get_device_name()}",
          flush=True)
    while step < end_step:
        for batch in train_loader:
            step += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)
            inputs = _device_batch(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, _ = model(inputs)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            expired = time.monotonic() - started >= seconds
            if step == 1 or step % 100 == 0:
                print(f"[act_sean] step={step} loss={float(loss):.4f} elapsed_s={time.monotonic() - started:.1f}",
                      flush=True)
            evaluate = (checkpoint_due(step, end_step, expired) if resume is not None
                        else step == 250 or step % 1000 == 0 or step == end_step or expired)
            if evaluate:
                scores = []
                model.eval()
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    for val in held_loader:
                        metric, _ = model(_device_batch(val, device))
                        scores.append(float(metric))
                score = float(np.mean(scores))
                print(f"[act_sean] step={step} holdout_normalized_l1={score:.4f}", flush=True)
                if math.isfinite(score) and (resume is not None or score < best):
                    best = score
                    snapshot = folder if resume is None else out / f"step-{step}"
                    model.save_pretrained(snapshot)
                    (snapshot / "normalization.json").write_text(json.dumps(stats) + "\n")
                    result = {**provenance, "step": step, "holdout_normalized_l1": score,
                              "train_episodes": len(train_demos), "holdout_episodes": len(held_demos)}
                    metadata = out / "best.json" if resume is None else snapshot / "metadata.json"
                    metadata.write_text(json.dumps(result) + "\n")
                    commit()
            if step >= end_step or expired:
                break
        if time.monotonic() - started >= seconds:
            break
    if not result:
        raise RuntimeError("no finite checkpoint was produced")
    return result
