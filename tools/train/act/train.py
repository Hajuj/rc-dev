"""Train ACT (policy/learned/act_model.py) on recorded expert demonstrations (B23).

    python -m tools.train.act.train --demos runs/<HHMM>-act/demos --out runs/<HHMM>-act/weights --steps 2000

Writes a loadable snapshot `<out>/act/{model.safetensors, config.json}` at every checkpoint (the latest), a
copy under `<out>/ckpt/step-<n>/act/`, and `<out>/history.json`. Loss: L1 on the normalised target offsets
plus binary cross-entropy on the gripper command. The backbone starts from torchvision's ImageNet ResNet-18.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from policy.learned.act_config import CONFIG_FILE, SUBDIR, WEIGHTS_FILE, ActConfig
from tools.train.act.dataset import ActDataset, load_episodes, split_episodes, statistics

BYTE_SCALE = 1.0 / 255.0


@dataclass
class TrainConfig:
    steps: int = 60000
    batch: int = 64
    lr: float = 1e-4
    backbone_lr_scale: float = 0.1
    weight_decay: float = 1e-4
    warmup_steps: int = 1000
    final_lr_scale: float = 0.1
    gripper_weight: float = 0.2
    chunk: int = 32
    limit: int | None = None            # episodes
    val_fraction: float = 0.04
    val_batches: int = 30
    log_every: int = 200
    checkpoint_every: int = 5000
    workers: int = 8
    device: str = "cpu"
    seed: int = 0
    resume: bool = True                 # continue from <out>/state.pt when it exists
    imagenet: bool = True               # start the backbone from torchvision's ImageNet weights (a download)
    init: str | None = None             # warm start: a snapshot folder (act/) of the same network shape


def save_snapshot(net: Any, folder: Path, training: dict) -> None:
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(folder / WEIGHTS_FILE))
    (folder / CONFIG_FILE).write_text(json.dumps(
        {"model": net.cfg.to_json(), "weights": WEIGHTS_FILE, "runtime": {}, "training": training}, indent=1))


def _batch_to(batch: dict, device: Any) -> dict:
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    out["live"] = out["live"].float() * BYTE_SCALE
    out["goal"] = out["goal"].float() * BYTE_SCALE
    return out


def _losses(net: Any, batch: dict) -> tuple[Any, Any, Any, Any]:
    import torch.nn.functional as F

    offsets, logits = net(batch["live"], batch["goal"], batch["state"])
    offset_loss = F.l1_loss(offsets.float(), batch["offsets"] / net.offset_std)
    gripper_loss = F.binary_cross_entropy_with_logits(logits.float(), batch["gripper"])
    return offset_loss, gripper_loss, (offsets.float() * net.offset_std - batch["offsets"]).abs(), logits


def evaluate(net: Any, loader: Any, device: Any, batches: int, autocast: Any) -> dict[str, float]:
    import torch

    net.eval()
    sums, count = np.zeros(4), 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= batches:
                break
            batch = _batch_to(batch, device)
            with autocast():
                offset_loss, gripper_loss, error, logits = _losses(net, batch)
            agree = ((logits > 0) == (batch["gripper"] > 0.5)).float().mean()
            sums += [offset_loss.item(), gripper_loss.item(), error[:, :8].mean().item(), agree.item()]
            count += 1
    net.train()
    sums /= max(count, 1)
    return {"val_offset_l1": round(float(sums[0]), 4), "val_gripper_bce": round(float(sums[1]), 4),
            "val_err_first8_rad": round(float(sums[2]), 5), "val_gripper_acc": round(float(sums[3]), 4)}


def train(demos: Path | list[Path], out: Path, cfg: TrainConfig,
          on_checkpoint: Callable[[], None] | None = None) -> dict:
    import torch
    from torch.utils.data import DataLoader

    from policy.learned.act_model import ActNet

    started = time.perf_counter()
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    episodes = load_episodes(demos, cfg.limit)
    train_eps, val_eps = split_episodes(episodes, cfg.val_fraction)
    print(f"[act] {len(episodes)} episodes ({len(train_eps)} train, {len(val_eps)} val) loaded in "
          f"{time.perf_counter() - started:.0f} s", flush=True)
    model_cfg = ActConfig(chunk=cfg.chunk, image_width=episodes[0].meta["width"],
                          image_height=episodes[0].meta["height"])
    net = ActNet(model_cfg, imagenet=cfg.imagenet and not cfg.init)
    if cfg.init:
        from safetensors.torch import load_file

        # A warm start keeps the snapshot's normalisation: its weights were trained against it.
        net.load_state_dict(load_file(str(Path(cfg.init) / WEIGHTS_FILE)))
        print(f"[act] warm start from {cfg.init}", flush=True)
    else:
        for name, value in statistics(train_eps, cfg.chunk).items():
            getattr(net, name).copy_(torch.from_numpy(value))
    net.to(device).train()

    loader_args = dict(batch_size=cfg.batch, num_workers=cfg.workers, drop_last=True,
                       persistent_workers=cfg.workers > 0, pin_memory=device.type == "cuda")
    train_set = ActDataset(train_eps, cfg.chunk, augment=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(ActDataset(val_eps, cfg.chunk, augment=False), shuffle=False,
                            **{**loader_args, "drop_last": False}) if val_eps else None

    backbone = [p for n, p in net.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    optimiser = torch.optim.AdamW([{"params": rest, "lr": cfg.lr},
                                   {"params": backbone, "lr": cfg.lr * cfg.backbone_lr_scale}],
                                  weight_decay=cfg.weight_decay)

    def lr_scale(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return cfg.final_lr_scale + (1 - cfg.final_lr_scale) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_scale)

    def autocast() -> Any:
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")

    out.mkdir(parents=True, exist_ok=True)
    state_path, history, step = out / "state.pt", [], 0
    if cfg.resume and state_path.is_file():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        net.load_state_dict(saved["net"])
        optimiser.load_state_dict(saved["optimiser"])
        scheduler.load_state_dict(saved["scheduler"])
        step, history = saved["step"], saved["history"]
        print(f"[act] resumed at step {step}", flush=True)
    counts: dict[str, int] = {}
    for ep in train_eps:
        counts[ep.meta["task"]] = counts.get(ep.meta["task"], 0) + 1
    summary = {"episodes_train": len(train_eps), "episodes_val": len(val_eps), "samples_train": len(train_set),
               "episodes_by_task": dict(sorted(counts.items())), "config": asdict(cfg)}

    def checkpoint(metrics: dict) -> None:
        training = {**summary, "step": step, **metrics}
        save_snapshot(net, out / SUBDIR, training)
        save_snapshot(net, out / "ckpt" / f"step-{step}" / SUBDIR, training)
        torch.save({"net": net.state_dict(), "optimiser": optimiser.state_dict(), "scheduler": scheduler.state_dict(),
                    "step": step, "history": history}, state_path)
        (out / "history.json").write_text(json.dumps({"summary": summary, "history": history}, indent=1))
        if on_checkpoint is not None:
            on_checkpoint()

    running, window, tick = np.zeros(2), 0, time.perf_counter()
    while step < cfg.steps:
        for batch in train_loader:
            batch = _batch_to(batch, device)
            with autocast():
                offset_loss, gripper_loss, _, _ = _losses(net, batch)
                loss = offset_loss + cfg.gripper_weight * gripper_loss
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            step += 1
            running += [offset_loss.item(), gripper_loss.item()]
            window += 1
            due = step % cfg.checkpoint_every == 0 or step == cfg.steps
            if step % cfg.log_every == 0 or due:
                row = {"step": step, "offset_l1": round(float(running[0] / window), 4),
                       "gripper_bce": round(float(running[1] / window), 4),
                       "steps_per_s": round(window / (time.perf_counter() - tick), 2),
                       "minutes": round((time.perf_counter() - started) / 60, 1)}
                if due and val_loader is not None:
                    row.update(evaluate(net, val_loader, device, cfg.val_batches, autocast))
                history.append(row)
                print(f"[act] {row}", flush=True)
                running, window, tick = np.zeros(2), 0, time.perf_counter()
                if due:
                    checkpoint({k: v for k, v in row.items() if k.startswith("val_")})
            if step >= cfg.steps:
                break
    return {**summary, "step": step, "minutes": round((time.perf_counter() - started) / 60, 1), "history": history}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demos", type=Path, required=True, nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-imagenet", action="store_true", help="random backbone (offline smoke runs)")
    ap.add_argument("--init", default=None, help="warm start from this snapshot folder (…/act)")
    args = ap.parse_args()
    result = train(args.demos, args.out, TrainConfig(
        steps=args.steps, batch=args.batch, lr=args.lr, chunk=args.chunk, limit=args.limit or None,
        workers=args.workers, checkpoint_every=args.checkpoint_every, device=args.device,
        imagenet=not args.no_imagenet, init=args.init))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
