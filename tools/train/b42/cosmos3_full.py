"""Single-node DDP over all converted B42 episodes."""
from __future__ import annotations

import json
import math
import random
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler, Subset

from tools.train.b42.cosmos3_data import CHUNK, FPS, IMAGE_KEYS
from tools.train.b42.cosmos3_train import _evaluate, _loader, _policy, _record, _save

FIRST_CHECKPOINT = 600
CHECKPOINT_SECONDS = 30 * 60


def clip_starts(first: int, last: int) -> list[int]:
    final = last - CHUNK - 1
    if final < first:
        raise ValueError("Episode is too short for a training clip")
    starts = list(range(first, final + 1, CHUNK))
    if starts[-1] != final:
        starts.append(final)
    return starts


def _training_loader(repo: str, root: Path, rank: int, world: int) -> tuple[DataLoader, DistributedSampler]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    paths = sorted(root.glob("train-*"))
    if len(paths) != 8 or not all((p / "source_episodes.json").is_file() for p in paths):
        raise ValueError("Full run requires all eight completed training shards")
    delta = {key: [i / FPS for i in range(CHUNK + 1)] for key in IMAGE_KEYS}
    delta["action"] = [i / FPS for i in range(CHUNK)]
    shards = []
    for path in paths:
        dataset = LeRobotDataset(repo, root=path, delta_timestamps=delta, video_backend="pyav")
        indices = [i for e in dataset.meta.episodes for i in clip_starts(e["dataset_from_index"], e["dataset_to_index"])]
        shards.append(Subset(dataset, indices))
    data = ConcatDataset(shards)
    sampler = DistributedSampler(data, num_replicas=world, rank=rank, shuffle=True, seed=42)
    return DataLoader(data, batch_size=1, sampler=sampler, num_workers=0), sampler


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def _fit(rank: int, world: int, repo: str, folder: Path, base: Path, epochs: int, budget_s: int,
         data_root: Path | None, checkpoint: Path | None, start_step: int) -> None:
    started = time.monotonic()
    device = torch.device("cuda", rank)
    torch.set_num_threads(2)
    torch.manual_seed(42 + rank + start_step)
    random.seed(42 + rank + start_step)
    data = (data_root or folder) / "dataset"
    output = folder / "checkpoints"
    if rank == 0:
        output.mkdir(exist_ok=False)
    train, sampler = _training_loader(repo, data, rank, world)
    policy, adapter, pre = _policy(base, checkpoint)
    model = DistributedDataParallel(adapter, device_ids=[rank], broadcast_buffers=False, find_unused_parameters=True)
    config = policy.config
    params = policy.get_optim_params()
    optimizer = torch.optim.AdamW(params, lr=config.optimizer_lr, betas=config.optimizer_betas,
                                  eps=config.optimizer_eps, weight_decay=config.optimizer_weight_decay)
    grad_params = [p for group in params for p in group["params"]]
    if not grad_params or not any("lora_" in name and p.requires_grad for name, p in adapter.named_parameters()):
        raise RuntimeError("Cosmos3 has no trainable LoRA parameters")
    target = start_step + len(train) * epochs
    if rank == 0:
        validation = _loader(repo, data / "validation", training=False)
        log = (output / "loss.jsonl").open("x")
        _record(log, "start", gpu=torch.cuda.get_device_name(), gpus=world, steps=target, start_step=start_step,
                windows=len(train.dataset), trainable=sum(p.numel() for p in grad_params),
                model_load_s=round(time.monotonic() - started, 2))
        baseline = _evaluate(adapter, pre, validation)
        _record(log, "validation", step=start_step, **baseline)
        best = baseline["action_loss"]
        saved_at = started
    dist.barrier()
    step = start_step
    try:
        for epoch in range(epochs):
            sampler.set_epoch(epoch + start_step)
            model.train()
            for batch in train:
                step += 1
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss, components = model(pre(batch))
                finite = torch.isfinite(loss.detach()).to(torch.int32)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not finite.item():
                    raise RuntimeError(f"Non-finite loss at update {step}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(grad_params, config.optimizer_grad_clip_norm,
                                                      error_if_nonfinite=True)
                optimizer.step()
                metrics = torch.tensor([loss.detach().item(), components["video_loss"], components["action_loss"]],
                                       device=device)
                dist.all_reduce(metrics)
                if rank == 0:
                    total, video, action = (metrics / world).tolist()
                    _record(log, "update", step=step, epoch=epoch + 1, loss=total, video_loss=video, action_loss=action,
                            grad_norm=norm.item(), elapsed_s=round(time.monotonic() - started, 2))
                first = step == start_step + FIRST_CHECKPOINT
                if step != target and not first and step % 25:
                    continue
                signal = torch.zeros(2, dtype=torch.int32, device=device)
                if rank == 0:
                    now = time.monotonic()
                    stop = step == target or now - started >= budget_s
                    save = stop or first or now - saved_at >= CHECKPOINT_SECONDS
                    signal[:] = torch.tensor([save, stop], device=device)
                dist.broadcast(signal, src=0)
                save, stop = signal.tolist()
                if save:
                    if rank == 0:
                        result = _evaluate(adapter, pre, validation)
                        _record(log, "validation", step=step, **result)
                        checkpoint = _save(adapter, policy, output, step)
                        good = math.isfinite(result["loss"]) and result["action_loss"] < best
                        _record(log, "checkpoint", step=step, path=str(checkpoint), good=good,
                                peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3)
                        if good:
                            best = result["action_loss"]
                            _write_json(output / "latest-good.json", {
                                "checkpoint": checkpoint.name, "step": step, "validation": result,
                            })
                        _write_json(output / "latest.json", {"checkpoint": checkpoint.name, "step": step})
                        saved_at = time.monotonic()
                    dist.barrier()
                    model.train()
                if stop:
                    return
    finally:
        if rank == 0:
            log.close()


def train_rank(rank: int, world: int, uri: str, repo: str, folder: Path, base: Path,
               epochs: int, budget_s: int, data_root: Path | None = None, checkpoint: Path | None = None,
               start_step: int = 0) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=uri, rank=rank, world_size=world, timeout=timedelta(minutes=10))
    try:
        _fit(rank, world, repo, folder, base, epochs, budget_s, data_root, checkpoint, start_step)
    finally:
        dist.destroy_process_group()
