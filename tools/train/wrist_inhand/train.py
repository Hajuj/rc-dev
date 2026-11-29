"""Train/evaluate the wrist in-hand bolt pose CNN.

Input is the parquet dataset written by tools.datagen.wrist_inhand_modal.package_dataset.  The network sees a fixed
square crop around the fingers (the wrist camera is rigidly mounted to the TCP) and regresses
`(tip x/y/z, axis x/y/z)` in the TCP frame.  Position labels are trained in millimetres; JSON metadata remains in
metres.
"""
from __future__ import annotations

import io
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_CROP = (160, 20, 320)  # x, y, side in the 640x360 wrist image: centred on the fingers


def read_rows(parquet_dir: str | Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for path in sorted(Path(parquet_dir).glob("*.parquet")):
        table = pq.read_table(path)
        rows.extend(table.to_pylist())
    if not rows:
        raise ValueError(f"no parquet rows in {parquet_dir}")
    return rows


def split_rows(rows: list[dict[str, Any]], val_seed_start: int = 40) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [row for row in rows if int(row["seed"]) < val_seed_start]
    val = [row for row in rows if int(row["seed"]) >= val_seed_start]
    if not train or not val:
        raise ValueError(f"seed holdout is empty: train={len(train)}, val={len(val)}")
    return train, val


class WristDataset:
    def __init__(self, rows: list[dict[str, Any]], crop: tuple[int, int, int] = DEFAULT_CROP, train: bool = False) -> None:
        self.rows = rows
        self.crop = crop
        self.train = train

    def __len__(self) -> int:
        return len(self.rows)

    def image(self, row: dict[str, Any]) -> np.ndarray:
        from PIL import Image, ImageEnhance

        image = Image.open(io.BytesIO(row["image"])).convert("RGB")
        x, y, side = self.crop
        image = image.crop((x, y, x + side, y + side)).resize((224, 224))
        if self.train:
            image = ImageEnhance.Brightness(image).enhance(float(np.random.uniform(0.85, 1.15)))
            image = ImageEnhance.Contrast(image).enhance(float(np.random.uniform(0.85, 1.15)))
        arr = np.asarray(image, dtype=np.float32) / 255.0
        return (arr - IMAGENET_MEAN) / IMAGENET_STD

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image = self.image(row).transpose(2, 0, 1)
        target = np.array(row["gt_tip_tcp"], dtype=np.float32) * 1000.0
        axis = np.array(row["gt_axis_tcp"], dtype=np.float32)
        return {"image": image, "target": np.concatenate([target, axis]).astype(np.float32), "row": row}


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "image": torch.from_numpy(np.stack([item["image"] for item in batch])),
        "target": torch.from_numpy(np.stack([item["target"] for item in batch])),
        "row": [item["row"] for item in batch],
    }


def make_model() -> Any:
    import torch.nn as nn
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 6)
    return model


def evaluate(model: Any, rows: list[dict[str, Any]], device: str, crop: tuple[int, int, int] = DEFAULT_CROP,
             batch_size: int = 128) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(WristDataset(rows, crop), batch_size=batch_size, shuffle=False, num_workers=4,
                        collate_fn=collate)
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            out = model(batch["image"].to(device, non_blocking=True)).float().cpu().numpy()
            predictions.append(out)
            targets.append(batch["target"].numpy())
    pred = np.concatenate(predictions)
    target = np.concatenate(targets)
    return metrics(rows, pred, target)


def metrics(rows: list[dict[str, Any]], pred: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    err = pred[:, :3] - target[:, :3]
    abs_err = np.abs(err)
    norm = np.linalg.norm(err, axis=1)
    pred_axis = pred[:, 3:] / np.maximum(np.linalg.norm(pred[:, 3:], axis=1, keepdims=True), 1e-8)
    axis_cos = np.sum(pred_axis * target[:, 3:], axis=1).clip(-1.0, 1.0)
    axis_deg = np.degrees(np.arccos(axis_cos))

    def one(indices: np.ndarray) -> dict[str, Any]:
        return {
            "n": int(len(indices)),
            "mae_x_mm": float(np.mean(abs_err[indices, 0])),
            "mae_y_mm": float(np.mean(abs_err[indices, 1])),
            "mae_z_mm": float(np.mean(abs_err[indices, 2])),
            "mae_3d_mm": float(np.mean(norm[indices])),
            "p95_x_mm": float(np.percentile(abs_err[indices, 0], 95)),
            "p95_y_mm": float(np.percentile(abs_err[indices, 1], 95)),
            "p95_z_mm": float(np.percentile(abs_err[indices, 2], 95)),
            "p95_3d_mm": float(np.percentile(norm[indices], 95)),
            "axis_mae_deg": float(np.mean(axis_deg[indices])),
            "axis_p95_deg": float(np.percentile(axis_deg[indices], 95)),
        }

    all_indices = np.arange(len(rows))
    groups: dict[str, Any] = {}
    by_key: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_key[(row["grasp_type"], row["part_id"])].append(i)
    for (grasp, part), indices in sorted(by_key.items()):
        groups[f"{grasp}/{part}"] = one(np.asarray(indices, dtype=int))
    for grasp in sorted({row["grasp_type"] for row in rows}):
        indices = np.asarray([i for i, row in enumerate(rows) if row["grasp_type"] == grasp], dtype=int)
        groups[grasp] = one(indices)
    return {"overall": one(all_indices), "groups": groups}


def train(parquet_dir: str | Path, out_dir: str | Path, *, epochs: int = 30, batch_size: int = 64,
          val_seed_start: int = 40, crop: tuple[int, int, int] = DEFAULT_CROP, lr: float = 3e-4) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    rows = read_rows(parquet_dir)
    train_rows, val_rows = split_rows(rows, val_seed_start)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model().to(device)
    # Adam's nearly constant step size would need hundreds of epochs to grow the final bias from zero to the
    # bolt tip's ~130 mm TCP z offset. Start at the training target mean and learn the residual instead.
    mean_target = np.mean([np.concatenate([np.array(row["gt_tip_tcp"], dtype=np.float32) * 1000.0,
                                           np.array(row["gt_axis_tcp"], dtype=np.float32)])
                           for row in train_rows], axis=0)
    with torch.no_grad():
        model.fc.bias.copy_(torch.tensor(mean_target, dtype=torch.float32, device=device))
    train_loader = DataLoader(WristDataset(train_rows, crop, train=True), batch_size=batch_size, shuffle=True,
                              num_workers=6, pin_memory=True, collate_fn=collate, drop_last=len(train_rows) >= batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * len(train_loader))
    warmup = max(1, int(0.03 * total_steps))

    def lr_scale(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = math.inf
    best_metrics: dict[str, Any] | None = None
    started = time.perf_counter()
    step = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            for group in opt.param_groups:
                group["lr"] = lr * lr_scale(step)
            image = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            pred = model(image)
            pos_loss = torch.nn.functional.smooth_l1_loss(pred[:, :3], target[:, :3], beta=2.0)
            axis_loss = torch.nn.functional.smooth_l1_loss(pred[:, 3:], target[:, 3:], beta=0.05)
            loss = pos_loss + 0.2 * axis_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
            step += 1
        current = evaluate(model, val_rows, device, crop)
        score = current["overall"]["mae_3d_mm"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_mae_3d_mm": score})
        print(json.dumps(history[-1]), flush=True)
        if score < best:
            best = score
            best_metrics = current
            torch.save({"state_dict": model.state_dict(), "crop": crop, "epoch": epoch}, out / "checkpoint.pt")
    if best_metrics is None:
        raise RuntimeError("training produced no checkpoint")
    result = {
        "rows": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "val_seed_start": val_seed_start,
        "crop": crop,
        "epochs": epochs,
        "batch_size": batch_size,
        "device": device,
        "seconds": round(time.perf_counter() - started, 1),
        "best_val_mae_3d_mm": best,
        "metrics": best_metrics,
        "history": history,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
