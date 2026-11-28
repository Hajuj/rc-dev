"""Train and score the goal-image reader (`policy/learned/goal_net.py`) on goal-scene shards (goal + live pairs).

    python -m tools.train.goal_reader.train --data runs/<dir>/goal-data --out runs/<dir>/goal-reader-v1 --epochs 12

`--data` holds shards from `tools/datagen/goal_scenes.py`: `train-*` (random legal tasks) for training, optional
`val-*` (random tasks kept out of training) to pick the checkpoint, and `test-*` (fixed task files: tasks_extra +
public, and the held-out pack), which are reported and never used for selection. Without `val-*` the last epoch is kept. The score that matters is the
**exact goal state**: every seat, the tray contents, standing bolts and washer-on-bolt all right in one sample.
Writes `<out>/goal_reader.safetensors` + `config.json` (the /weights layout) and `metrics.json`.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from policy.learned.goal_net import IMAGE_SIZE, VIEWS, build_net, normalise
from policy.learned.goal_state import HEAD_SIZES, encode, state_from_goals

WEIGHTS_NAME = "goal_reader.safetensors"


class GoalShards(Dataset):
    """Samples from shard folders; images decoded on demand from each shard's frames.bin."""

    def __init__(self, shards: list[Path], limit: int | None = None) -> None:
        self.items: list[tuple[Path, dict]] = []
        for shard in shards:
            with (shard / "labels.jsonl").open() as handle:
                for line in handle:
                    if line.strip():
                        self.items.append((shard / "frames.bin", json.loads(line)))
        if limit:
            random.Random(0).shuffle(self.items)
            self.items = self.items[:limit]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        import cv2

        path, label = self.items[index]
        frames = []
        with path.open("rb") as handle:
            for view in VIEWS:
                pair = []
                for kind in ("goal", "live"):
                    offset, length = label["views"][f"{kind}_{view}"]
                    handle.seek(offset)
                    bgr = cv2.imdecode(np.frombuffer(handle.read(length), np.uint8), cv2.IMREAD_COLOR)
                    if bgr.shape[:2] != IMAGE_SIZE:
                        bgr = cv2.resize(bgr, (IMAGE_SIZE[1], IMAGE_SIZE[0]), interpolation=cv2.INTER_AREA)
                    pair.append(bgr[:, :, ::-1])
                frames.append(np.concatenate(pair, axis=2))
        targets = {k: torch.tensor(v, dtype=torch.long) for k, v in encode(state_from_goals(label["goals"])).items()}
        return torch.from_numpy(np.ascontiguousarray(np.stack(frames))), targets


def augment(images: torch.Tensor) -> torch.Tensor:
    """Photometric + small geometric jitter on normalised (B, V, 6, H, W) goal+live pairs, per view.
    Sim renders have no exposure change, noise or blur, and goal and live are aligned to the pixel; a real goal
    photo and a real first frame are not, so the pair also gets independent exposure, noise and a 0-2 px offset."""
    b, v = images.shape[:2]
    shape = (b, v, 1, 1, 1)
    device = images.device
    gain = torch.empty(shape, device=device).uniform_(0.7, 1.35)
    bias = torch.empty(shape, device=device).uniform_(-0.35, 0.35)
    tint = torch.empty((b, v, 3, 1, 1), device=device).uniform_(0.92, 1.08).repeat(1, 1, 2, 1, 1)
    pair_gain = torch.empty((b, v, 2, 1, 1), device=device).uniform_(0.93, 1.07).repeat_interleave(3, dim=2)
    out = images * gain * tint * pair_gain + bias
    out = out + torch.randn_like(out) * torch.empty(shape, device=device).uniform_(0.0, 0.08)
    if random.random() < 0.5:  # the live frame slightly off the goal frame
        offset = torch.randint(-2, 3, (2,))
        out[:, :, 3:] = torch.roll(out[:, :, 3:], shifts=(int(offset[0]), int(offset[1])), dims=(-2, -1))
    flat = out.flatten(0, 1)
    shift = torch.randint(-10, 11, (2,))
    flat = torch.roll(flat, shifts=(int(shift[0]), int(shift[1])), dims=(-2, -1))
    if random.random() < 0.3:  # mild defocus
        flat = torch.nn.functional.avg_pool2d(flat, 3, stride=1, padding=1)
    return flat.view_as(out)


def loss_and_hits(outputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
    loss = outputs["seats"].new_zeros(())
    hits: dict[str, torch.Tensor] = {}
    for name, logits in outputs.items():
        target = targets[name]
        if HEAD_SIZES[name][1] == 1:
            loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(logits.squeeze(-1), target.float())
            hits[name] = ((logits.squeeze(-1) > 0).long() == target).all(dim=1)
        else:
            loss = loss + torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten())
            hits[name] = (logits.argmax(-1) == target).all(dim=1)
    hits["exact"] = torch.stack(list(hits.values())).all(dim=0)
    return loss, hits


@torch.no_grad()
def evaluate(net: Any, loader: DataLoader, device: torch.device) -> dict[str, float]:
    net.eval()
    totals: dict[str, float] = {}
    count = 0
    for images, targets in loader:
        images = normalise(images.to(device, non_blocking=True))
        targets = {k: v.to(device) for k, v in targets.items()}
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            outputs = net(images)
        _, hits = loss_and_hits({k: v.float() for k, v in outputs.items()}, targets)
        for name, value in hits.items():
            totals[name] = totals.get(name, 0.0) + float(value.sum())
        count += images.shape[0]
    return {name: round(value / max(count, 1), 4) for name, value in totals.items()} | {"n": count}


def train(data: Path, out: Path, epochs: int, batch: int, lr: float, workers: int, limit: int | None,
          device_name: str | None) -> dict:
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    train_set = GoalShards(sorted(p for p in data.glob("train-*") if p.is_dir()), limit)
    # `val-*`: shards of random tasks kept out of training; they pick the checkpoint. `test-*` (fixed task files:
    # proxy and held-out packs) are only reported, so a held-out score never chooses what gets saved.
    tests = {p.name: GoalShards([p]) for p in sorted([*data.glob("val-*"), *data.glob("test-*")]) if p.is_dir()}
    print(f"[goal_reader] device {device}; train {len(train_set)}; tests { {k: len(v) for k, v in tests.items()} }", flush=True)
    loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=workers, drop_last=len(train_set) >= batch,
                        persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    test_loaders = {k: DataLoader(v, batch_size=batch, num_workers=min(workers, 4)) for k, v in tests.items()}
    net = build_net().to(device).to(memory_format=torch.channels_last)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    history, best = [], -1.0
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        net.train()
        started, seen, running, exact = time.perf_counter(), 0, 0.0, 0.0
        for images, targets in loader:
            images = augment(normalise(images.to(device, non_blocking=True)))
            targets = {k: v.to(device) for k, v in targets.items()}
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                outputs = net(images)
            loss, hits = loss_and_hits({k: v.float() for k, v in outputs.items()}, targets)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            seen += images.shape[0]
            running += float(loss.detach()) * images.shape[0]
            exact += float(hits["exact"].sum())
        scores = {name: evaluate(net, test_loader, device) for name, test_loader in test_loaders.items()}
        row = {"epoch": epoch, "train_loss": round(running / seen, 4), "train_exact": round(exact / seen, 4),
               "seconds": round(time.perf_counter() - started), **{k: v for k, v in scores.items()}}
        history.append(row)
        print(f"[goal_reader] {json.dumps(row)}", flush=True)
        validation = [s["exact"] for name, s in scores.items() if name.startswith("val-")]
        score = min(validation) if validation else float(epoch)  # no validation shards: keep the last epoch
        if score >= best:
            best = score
            save(net, out, {"epoch": epoch, "scores": scores, "selected_by": "val-* shards" if validation else "last epoch"})
        (out / "metrics.json").write_text(json.dumps({"history": history, "best_min_exact": best}, indent=1))
    return {"history": history, "best_min_exact": best}


def save(net: Any, out: Path, extra: dict) -> None:
    from safetensors.torch import save_file

    from policy.learned import goal_state

    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(out / WEIGHTS_NAME))
    config = {"model": "goal_reader", "architecture": "resnet18-3view-goal+live", "weights": WEIGHTS_NAME,
              "views": list(VIEWS), "image_size": list(IMAGE_SIZE), "seats": list(goal_state.SEATS),
              "kit_ids": list(goal_state.KIT_IDS), "occupants": list(goal_state.OCCUPANTS), **extra}
    (out / "config.json").write_text(json.dumps(config, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="train on a subset (smoke runs)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    train(args.data, args.out, args.epochs, args.batch, args.lr, args.workers, args.limit, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
