"""Run a bounded single-GPU Cosmos3-Edge PEFT pilot on local LeRobot v3 data."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader, Subset

from tools.train.b42.cosmos3_data import ACTION_NAMES, CHUNK, FPS, HEIGHT, IMAGE_KEYS, WIDTH


def _eligible(dataset) -> list[int]:
    return [
        index
        for episode in dataset.meta.episodes
        for index in range(episode["dataset_from_index"], episode["dataset_to_index"] - CHUNK)
    ]


def _loader(repo: str, root: Path, training: bool) -> DataLoader:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    delta = {key: [i / FPS for i in range(CHUNK + 1)] for key in IMAGE_KEYS}
    delta["action"] = [i / FPS for i in range(CHUNK)]
    dataset = LeRobotDataset(repo, root=root, delta_timestamps=delta, video_backend="pyav")
    indices = _eligible(dataset)
    if not training:
        # One fixed window per held-out episode, away from the episode boundaries.
        indices = [e["dataset_from_index"] + (e["length"] - CHUNK) // 2 for e in dataset.meta.episodes]
    return DataLoader(Subset(dataset, indices), batch_size=1, shuffle=training, num_workers=0,
                      generator=torch.Generator().manual_seed(42))


def _policy(weights: Path, checkpoint: Path | None = None):
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3EdgePolicy
    from lerobot.policies.cosmos3.processor_cosmos3 import make_cosmos3_pre_post_processors

    config = PreTrainedConfig.from_pretrained(weights, local_files_only=True)
    config.pretrained_path = weights
    config.device = "cuda"
    config.dtype = torch.bfloat16
    config.gradient_checkpointing = True
    config.fps = float(FPS)
    config.view_size = (HEIGHT, WIDTH)
    config.chunk_size = config.n_action_steps = CHUNK
    config.action_feature_names = ACTION_NAMES
    config.tokenizer_name = str(weights / "tokenizer")
    config.input_features = {
        "observation.state": PolicyFeature(FeatureType.STATE, (7,)),
        **{key: PolicyFeature(FeatureType.VISUAL, (3, HEIGHT, WIDTH)) for key in IMAGE_KEYS},
    }
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (7,))}
    policy = Cosmos3EdgePolicy.from_pretrained(weights, config=config, local_files_only=True, strict=True)
    pre, _ = make_cosmos3_pre_post_processors(config)
    if checkpoint is None:
        adapter = policy.wrap_with_peft(peft_cli_overrides={"r": 16, "lora_alpha": 32})
    else:
        from peft import PeftModel

        adapter = PeftModel.from_pretrained(policy, checkpoint, is_trainable=True, local_files_only=True)
    return policy, adapter, pre


def _record(log, event: str, **values) -> None:
    line = json.dumps({"event": event, **values})
    print("B42_TRAIN " + line, flush=True)
    log.write(line + "\n")
    log.flush()


@torch.no_grad()
def _evaluate(model, pre, loader) -> dict:
    model.eval()
    results = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(42)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for batch in loader:
                loss, components = model(pre(batch))
                results.append({"loss": loss.item(), **components})
    return {key: sum(row[key] for row in results) / len(results) for key in results[0]}


def _save(adapter, policy, output: Path, step: int) -> Path:
    path = output / f"step-{step:04d}"
    adapter.save_pretrained(path, safe_serialization=True)
    policy.config.save_pretrained(path)
    return path


def train(repo: str, dataset: Path, weights: Path, output: Path, steps: int, commit) -> Path:
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    train_loader = _loader(repo, dataset / "train", training=True)
    validation = _loader(repo, dataset / "validation", training=False)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    policy, adapter, pre = _policy(weights)
    config = policy.config
    params = policy.get_optim_params()
    optimizer = torch.optim.AdamW(params, lr=config.optimizer_lr, betas=config.optimizer_betas,
                                  eps=config.optimizer_eps, weight_decay=config.optimizer_weight_decay)
    grad_params = [p for group in params for p in group["params"]]
    if not grad_params or not any("lora_" in name and p.requires_grad for name, p in adapter.named_parameters()):
        raise RuntimeError("Cosmos3 has no trainable LoRA parameters")
    with (output / "loss.jsonl").open("x") as log:
        _record(log, "start", gpu=torch.cuda.get_device_name(), steps=steps, windows=len(train_loader.dataset),
                trainable=sum(p.numel() for p in grad_params), model_load_s=round(time.monotonic() - started, 2))
        _record(log, "validation", step=0, **_evaluate(adapter, pre, validation))
        adapter.train()
        for step, batch in enumerate(itertools.islice(itertools.chain.from_iterable(
                iter(train_loader) for _ in itertools.count()), steps), start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, components = adapter(pre(batch))
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss at step {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(grad_params, config.optimizer_grad_clip_norm, error_if_nonfinite=True)
            optimizer.step()
            _record(log, "update", step=step, loss=loss.item(), grad_norm=norm.item(), **components,
                    elapsed_s=round(time.monotonic() - started, 2))
            if step in (25, 100, 200, 300, steps):
                checkpoint = _save(adapter, policy, output, step)
                if step == steps:
                    _record(log, "validation", step=step, **_evaluate(adapter, pre, validation))
                _record(log, "checkpoint", step=step, path=str(checkpoint),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3)
                commit()
    return checkpoint
