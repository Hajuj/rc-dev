"""Train the scene-reader network (`policy/learned/scene_net.py`) on scene shards (`tools/datagen/scene_labels.py`).

    python -m tools.train.scene_reader.train --data runs/<dir>/scene-data --out runs/<dir>/scene-v1 --epochs 12

`--data` holds `train-*` shards (random legal tasks) and `test-*` shards (fixed task files, never trained on).
Every sample has up to three wrist views (HOME, a high look, a low look); each view is one training item.
Writes `<out>/scene_reader.safetensors` + `config.json` (the /weights layout) and `metrics.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from policy.common.config import TABLE_Z_M
from policy.learned.goal_state import KIT_IDS
from policy.learned.scene_geometry import (
    FIXTURE_KEYPOINTS, MIN_TILT_RAD, STANDING_STATES, rectified_direction, symmetry_order)
from policy.learned.scene_net import (
    HEADS, IMAGE_SIZE, STATES, STRIDE, SYMMETRY_ORDERS, build_net, camera_vector, normalise)

WEIGHTS_NAME = "scene_reader.safetensors"
VIEW_FRAMES = {"home": "live_wrist", "look_high": "look_high", "look_low": "look_low"}
MAX_PARTS = 12
MIN_VISIBLE_PX = 25            # fewer visible pixels than this: neither a positive nor a negative (ignored)
SIGMA_CELLS = 1.2
IGNORE_RADIUS_CELLS = 5.0
POSITIVE, IGNORE = 1, 2
LOSS_WEIGHTS = {"parts": 1.0, "keypoints": 1.0, "offset": 1.0, "state": 0.5, "direction": 1.0, "tilt": 2.0}
DIRECTION_FRAME = "rectified"
MATCH_CELLS = 2.0              # a detection within this many cells of a labelled centre counts as found
SCORE_THRESHOLD = 0.3


def _standing_bolt(part: dict) -> tuple[float, float | None]:
    """(tilt from vertical in rad, base-frame heading of the head direction's horizontal part or None when
    upright) for a bolt on its head, from its labelled pose."""
    w, x, y, z = part["quat"]
    axis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])   # body +x in the base frame
    tilt = math.atan2(float(np.hypot(axis[0], axis[1])), -float(axis[2]))
    return tilt, (math.atan2(float(axis[1]), float(axis[0])) if tilt >= MIN_TILT_RAD else None)


def view_targets(scene: dict, view: dict) -> dict[str, np.ndarray]:
    """Fixed-size label arrays for one view. Part rows: u, v, kit index, state index, symmetry slot (-1 = none),
    direction angle (the part's heading in the rectified image frame, `scene_geometry.rectified_direction`), flag,
    tilt (rad), has-tilt. Keypoint rows: u, v, flag. Flags: 0 absent, POSITIVE, IGNORE."""
    cam = view["camera"]
    rotation = np.asarray(cam["rot"], np.float64).reshape(3, 3)
    parts = np.zeros((MAX_PARTS, 9), np.float32)
    parts[:, 4] = -1
    for row, (part, seen) in enumerate(list(zip(scene["parts"], view["parts"]))[:MAX_PARTS]):
        if not seen["in_frame"] or seen["visible_px"] <= 0 or part["kit"] not in KIT_IDS:
            continue
        positive = seen["visible_px"] >= MIN_VISIBLE_PX and seen["hidden_by"] != "robot"
        yaw, tilt, has_tilt = part["yaw"], 0.0, 0.0
        if part["kit"].startswith("bolt_") and part["state"] in STANDING_STATES:
            (tilt, yaw), has_tilt = _standing_bolt(part), 1.0
        order = symmetry_order(part["kit"], part["state"])
        slot = SYMMETRY_ORDERS.index(order) if order in SYMMETRY_ORDERS and yaw is not None else -1
        direction = rectified_direction(yaw, rotation) if yaw is not None else 0.0
        parts[row] = (*seen["px"], KIT_IDS.index(part["kit"]), STATES.index(part["state"]), slot,
                      direction, POSITIVE if positive else IGNORE, tilt, has_tilt)
    keypoints = np.zeros((len(FIXTURE_KEYPOINTS), 3), np.float32)
    for row, (u, v, inside, hidden) in enumerate(view["keypoints"]):
        if inside:
            keypoints[row] = (u, v, IGNORE if hidden else POSITIVE)
    vector = np.asarray(camera_vector(cam["pos"][2], rotation, cam["focal_px"], TABLE_Z_M), np.float32)
    return {"parts": parts, "keypoints": keypoints, "camera": vector}


class SceneShards(Dataset):
    """One item per (sample, wrist view); images decoded on demand from each shard's frames.bin."""

    def __init__(self, shards: list[Path], limit: int | None = None) -> None:
        self.items: list[tuple[Path, dict, dict]] = []
        for shard in shards:
            labels = shard / "labels.jsonl"
            if not labels.exists():
                continue
            with labels.open() as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    label = json.loads(line)
                    scene = label["scene"]
                    for view, frame in VIEW_FRAMES.items():
                        if view in scene["views"] and frame in label["views"]:
                            self.items.append((shard / "frames.bin", tuple(label["views"][frame]),
                                               view_targets(scene, scene["views"][view])))
        if limit:
            random.Random(0).shuffle(self.items)
            self.items = self.items[:limit]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        import cv2

        path, (offset, length), targets = self.items[index]
        with path.open("rb") as handle:
            handle.seek(offset)
            bgr = cv2.imdecode(np.frombuffer(handle.read(length), np.uint8), cv2.IMREAD_COLOR)
        image = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1]))
        return image, {k: torch.from_numpy(v) for k, v in targets.items()}


def augment(images: torch.Tensor) -> torch.Tensor:
    """Photometric jitter on normalised (B, 3, H, W) frames: exposure, colour cast, noise, mild defocus.
    No geometric change: the labels are metric through the camera pose."""
    b = images.shape[0]
    device = images.device
    gain = torch.empty((b, 1, 1, 1), device=device).uniform_(0.7, 1.35)
    bias = torch.empty((b, 1, 1, 1), device=device).uniform_(-0.35, 0.35)
    tint = torch.empty((b, 3, 1, 1), device=device).uniform_(0.9, 1.1)
    out = images * gain * tint + bias
    out = out + torch.randn_like(out) * torch.empty((b, 1, 1, 1), device=device).uniform_(0.0, 0.08)
    if random.random() < 0.3:
        out = torch.nn.functional.avg_pool2d(out, 3, stride=1, padding=1)
    return out


def _splat(points: torch.Tensor, flags: torch.Tensor, channels: torch.Tensor, n_channels: int, size: tuple[int, int]
           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian peaks for positives and an ignore mask. points: (B, N, 2) in cells; flags, channels: (B, N).
    Returns heat (B, C, h, w) with exact 1.0 at each positive's cell, and weight (B, 1, h, w) (0 where ignored)."""
    b, n = flags.shape
    h, w = size
    ys = torch.arange(h, device=points.device).view(1, 1, h, 1)
    xs = torch.arange(w, device=points.device).view(1, 1, 1, w)
    cx, cy = points[..., 0].floor().view(b, n, 1, 1), points[..., 1].floor().view(b, n, 1, 1)
    d2 = (xs - cx) ** 2 + (ys - cy) ** 2
    gauss = torch.exp(-d2 / (2 * SIGMA_CELLS ** 2)) * (flags == POSITIVE).view(b, n, 1, 1)
    heat = torch.zeros((b, n_channels, h, w), device=points.device)
    index = channels.long().clamp(0, n_channels - 1).view(b, n, 1, 1).expand(-1, -1, h, w)
    heat.scatter_reduce_(1, index, gauss, reduce="amax")
    ignored = ((d2 <= IGNORE_RADIUS_CELLS ** 2) & (flags == IGNORE).view(b, n, 1, 1)).any(dim=1, keepdim=True)
    return heat, (~ignored).float()


def _focal(logits: torch.Tensor, heat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss, normalised by the number of positives."""
    prob = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    positive = (heat >= 0.999).float()
    loss_pos = -torch.log(prob) * (1 - prob) ** 2 * positive
    loss_neg = -torch.log(1 - prob) * prob ** 2 * (1 - heat) ** 4 * (1 - positive) * weight
    return (loss_pos.sum() + loss_neg.sum()) / positive.sum().clamp(min=1.0)


def _gather(maps: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """maps: (B, C, h, w), cells: (B, N, 2) integer (x, y) -> (B, N, C)."""
    b, c, h, w = maps.shape
    index = (cells[..., 1].clamp(0, h - 1) * w + cells[..., 0].clamp(0, w - 1)).long()
    return maps.flatten(2).gather(2, index.unsqueeze(1).expand(-1, c, -1)).transpose(1, 2)


def losses(outputs: dict[str, torch.Tensor], targets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    size = outputs["parts"].shape[-2:]
    parts, keypoints = targets["parts"], targets["keypoints"]
    part_cells, kp_cells = parts[..., :2] / STRIDE, keypoints[..., :2] / STRIDE
    part_heat, part_weight = _splat(part_cells, parts[..., 6], parts[..., 2], HEADS["parts"], size)
    kp_channels = torch.arange(keypoints.shape[1], device=keypoints.device).expand(keypoints.shape[0], -1)
    kp_heat, kp_weight = _splat(kp_cells, keypoints[..., 2], kp_channels, HEADS["keypoints"], size)
    out = {"parts": _focal(outputs["parts"], part_heat, part_weight),
           "keypoints": _focal(outputs["keypoints"], kp_heat, kp_weight)}
    part_pos, kp_pos = parts[..., 6] == POSITIVE, keypoints[..., 2] == POSITIVE
    cells = torch.cat([part_cells, kp_cells], dim=1)
    positive = torch.cat([part_pos, kp_pos], dim=1)
    offset = torch.sigmoid(_gather(outputs["offset"], cells.floor()))
    out["offset"] = (torch.abs(offset - (cells - cells.floor())).sum(-1) * positive).sum() / positive.sum().clamp(min=1)
    state_logits = _gather(outputs["state"], part_cells.floor())
    state_loss = torch.nn.functional.cross_entropy(state_logits.flatten(0, 1), parts[..., 3].long().flatten(),
                                                   reduction="none").view_as(part_pos)
    out["state"] = (state_loss * part_pos).sum() / part_pos.sum().clamp(min=1)
    direction = _gather(outputs["direction"], part_cells.floor()).view(*part_pos.shape, len(SYMMETRY_ORDERS), 2)
    slot = parts[..., 4].long()
    has_dir = part_pos & (slot >= 0)
    chosen = direction.gather(2, slot.clamp(min=0).view(*slot.shape, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
    order = torch.tensor(SYMMETRY_ORDERS, device=slot.device, dtype=parts.dtype)[slot.clamp(min=0)]
    angle = parts[..., 5] * order
    target = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
    out["direction"] = (((chosen - target) ** 2).sum(-1) * has_dir).sum() / has_dir.sum().clamp(min=1)
    has_tilt = part_pos & (parts[..., 8] > 0)
    tilt = _gather(outputs["tilt"], part_cells.floor()).squeeze(-1)
    out["tilt"] = (torch.abs(tilt - parts[..., 7]) * has_tilt).sum() / has_tilt.sum().clamp(min=1)
    out["total"] = sum(LOSS_WEIGHTS[name] * value for name, value in out.items())
    return out


@torch.no_grad()
def evaluate(net: Any, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Cheap proxy scores in pixels (the metric evaluation is tools/eval/scene_reader_eval.py): recall and
    precision of part centres (right kit id within MATCH_CELLS), their pixel error, state accuracy, direction
    error, and the keypoint recall and pixel error."""
    net.eval()
    tally = {k: 0.0 for k in ("parts", "found", "detections", "right", "px", "state", "dir_n", "dir_err",
                              "kp", "kp_found", "kp_px", "tilt_n", "tilt_err")}
    for images, targets in loader:
        images = normalise(images.to(device, non_blocking=True))
        targets = {k: v.to(device) for k, v in targets.items()}
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            outputs = {k: v.float() for k, v in net(images, targets["camera"]).items()}
        heat = torch.sigmoid(outputs["parts"])
        best, kit = heat.max(dim=1)
        peak = (torch.nn.functional.max_pool2d(best.unsqueeze(1), 5, stride=1, padding=2).squeeze(1) == best) & \
               (best > SCORE_THRESHOLD)
        offset = torch.sigmoid(outputs["offset"])
        for b in range(images.shape[0]):
            ys, xs = torch.nonzero(peak[b], as_tuple=True)
            det_xy = torch.stack([xs + offset[b, 0, ys, xs], ys + offset[b, 1, ys, xs]], dim=1)
            det_kit = kit[b, ys, xs]
            rows = targets["parts"][b]
            rows = rows[rows[:, 6] == POSITIVE]
            tally["parts"] += len(rows)
            tally["detections"] += len(det_xy)
            used = torch.zeros(len(det_xy), dtype=torch.bool, device=device)
            for row in rows:
                if not len(det_xy):
                    break
                dist = torch.linalg.norm(det_xy - row[:2] / STRIDE, dim=1)
                dist[used | (det_kit != row[2].long())] = 1e9
                j = int(dist.argmin())
                if dist[j] > MATCH_CELLS:
                    continue
                used[j] = True
                tally["found"] += 1
                tally["px"] += float(dist[j]) * STRIDE
                cy, cx = int(ys[j]), int(xs[j])
                tally["state"] += float(outputs["state"][b, :, cy, cx].argmax() == row[3].long())
                if row[8] > 0:
                    tally["tilt_n"] += 1
                    tally["tilt_err"] += abs(math.degrees(float(outputs["tilt"][b, 0, cy, cx]) - float(row[7])))
                slot = int(row[4])
                if slot >= 0:
                    c, s = outputs["direction"][b, 2 * slot:2 * slot + 2, cy, cx]
                    order = SYMMETRY_ORDERS[slot]
                    period = 2 * math.pi / order
                    error = (float(torch.atan2(s, c)) / order - float(row[5]) + 0.5 * period) % period - 0.5 * period
                    tally["dir_n"] += 1
                    tally["dir_err"] += abs(math.degrees(error))
            tally["right"] += float(used.sum())
            kp_heat = torch.sigmoid(outputs["keypoints"][b])
            for k, row in enumerate(targets["keypoints"][b]):
                if row[2] != POSITIVE:
                    continue
                tally["kp"] += 1
                flat = int(kp_heat[k].argmax())
                cy, cx = divmod(flat, kp_heat.shape[-1])
                if kp_heat[k, cy, cx] < SCORE_THRESHOLD:
                    continue
                xy = torch.stack([cx + offset[b, 0, cy, cx], cy + offset[b, 1, cy, cx]])
                error = float(torch.linalg.norm(xy - row[:2] / STRIDE)) * STRIDE
                if error <= MATCH_CELLS * STRIDE:
                    tally["kp_found"] += 1
                    tally["kp_px"] += error
    found, kp_found = max(tally["found"], 1.0), max(tally["kp_found"], 1.0)
    return {"recall": round(tally["found"] / max(tally["parts"], 1), 4),
            "precision": round(tally["right"] / max(tally["detections"], 1), 4),
            "px": round(tally["px"] / found, 3), "state": round(tally["state"] / found, 4),
            "dir_deg": round(tally["dir_err"] / max(tally["dir_n"], 1), 2),
            "tilt_deg": round(tally["tilt_err"] / max(tally["tilt_n"], 1), 2),
            "kp_recall": round(tally["kp_found"] / max(tally["kp"], 1), 4), "kp_px": round(tally["kp_px"] / kp_found, 3),
            "n": len(loader.dataset)}


def train(data: Path, out: Path, epochs: int, batch: int, lr: float, workers: int, limit: int | None,
          device_name: str | None, on_checkpoint: Any = None, init: Path | None = None) -> dict:
    """`init`: a `scene_reader.safetensors` to start from (heads it lacks start fresh)."""
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else
                                          "mps" if torch.backends.mps.is_available() else "cpu"))
    train_set = SceneShards(sorted(p for p in data.glob("train-*") if p.is_dir()), limit)
    tests = {p.name: SceneShards([p]) for p in sorted(data.glob("test-*")) if p.is_dir()}
    print(f"[scene_reader] device {device}; train {len(train_set)} views; "
          f"tests { {k: len(v) for k, v in tests.items()} }", flush=True)
    loader = DataLoader(train_set, batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                        persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    test_loaders = {k: DataLoader(v, batch_size=batch, num_workers=min(workers, 4)) for k, v in tests.items() if len(v)}
    net = build_net()
    if init is not None:
        from safetensors.torch import load_file

        print(f"[scene_reader] init from {init}: {net.load_state_dict(load_file(str(init)), strict=False)}", flush=True)
    net = net.to(device).to(memory_format=torch.channels_last)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    history, best = [], -1.0
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        net.train()
        started, seen = time.perf_counter(), 0
        running: dict[str, float] = {}
        for images, targets in loader:
            images = augment(normalise(images.to(device, non_blocking=True))).contiguous(memory_format=torch.channels_last)
            targets = {k: v.to(device) for k, v in targets.items()}
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                outputs = net(images, targets["camera"])
            terms = losses({k: v.float() for k, v in outputs.items()}, targets)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(terms["total"]).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            seen += 1
            for name, value in terms.items():
                running[name] = running.get(name, 0.0) + float(value.detach())
        scores = {name: evaluate(net, test_loader, device) for name, test_loader in test_loaders.items()}
        row = {"epoch": epoch, "seconds": round(time.perf_counter() - started),
               "loss": {k: round(v / max(seen, 1), 4) for k, v in running.items()}, **scores}
        history.append(row)
        print(f"[scene_reader] {json.dumps(row)}", flush=True)
        score = min((s["recall"] + s["precision"] + s["kp_recall"] for s in scores.values()), default=float(epoch))
        if score >= best:
            best = score
            save(net, out, {"epoch": epoch, "scores": scores})
        save(net, out / "last", {"epoch": epoch, "scores": scores})
        (out / "metrics.json").write_text(json.dumps({"history": history, "best": best}, indent=1))
        if on_checkpoint is not None:
            on_checkpoint()
    return {"history": history, "best": best}


def save(net: Any, out: Path, extra: dict) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(out / WEIGHTS_NAME))
    config = {"model": "scene_reader", "architecture": "resnet18-fpn-centernet-stride4", "weights": WEIGHTS_NAME,
              "image_size": list(IMAGE_SIZE), "stride": STRIDE, "kit_ids": list(KIT_IDS), "states": list(STATES),
              "keypoints": list(FIXTURE_KEYPOINTS), "symmetry_orders": list(SYMMETRY_ORDERS),
              "direction_frame": DIRECTION_FRAME, **extra}
    (out / "config.json").write_text(json.dumps(config, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="train on a subset (smoke runs)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--init", type=Path, default=None, help="scene_reader.safetensors to start from")
    args = ap.parse_args()
    train(args.data, args.out, args.epochs, args.batch, args.lr, args.workers, args.limit, args.device,
          init=args.init)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
