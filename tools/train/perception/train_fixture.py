"""B16: train the learned fixture keypoint net (`policy/perception/learned_fixture.py`) on B35 step-0 tars.

Runs inside Modal (`fixture_modal.py::train`); also runs locally on CPU for a smoke check:
    python -m tools.train.perception.train_fixture --gt-root runs/b16-gt --out runs/b16-train --epochs 1
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from policy.common.kit import SIMREADY_ATTRIBUTION
from policy.perception.learned_fixture import (IMAGENET_MEAN, IMAGENET_STD, KEYPOINT_NAMES, FixtureKeypointNet,
                                               solve_fixture_pose_from_keypoints, spatial_soft_argmax)
from tools.train.perception.fixture_data import Sample, read_samples

VAL_SEEDS = set(range(1075, 1080)) | set(range(2350, 2360)) | set(range(3055, 3060))
HEATMAP_SIGMA_PX = 1.0
JS_WEIGHT = 1.0
VIS_WEIGHT = 0.2
TORCHVISION_LICENSE = """BSD 3-Clause License

Copyright (c) Soumith Chintala 2016,
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""


@dataclass
class TrainConfig:
    gt_root: Path
    out_dir: Path
    epochs: int = 40
    with_real_cell: bool = False
    input_w: int = 320
    input_h: int = 180
    batch: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    fpn_channels: int = 64
    pretrained: bool = True
    cache_dir: Path | None = None
    workers: int = 16
    commit: Callable[[], None] | None = None
    max_train: int = 0
    seed: int = 0
    notes: dict = field(default_factory=dict)


def _decode(args: tuple[str, int, int]) -> list[tuple]:
    path, w, h = args
    out = []
    try:
        samples = read_samples(Path(path))
    except Exception:  # noqa: BLE001 - skip any truncated tar from an interrupted capture
        return out
    for s in samples:
        bgr = cv2.imdecode(np.frombuffer(s.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (w, h), interpolation=cv2.INTER_AREA)
        uv = s.uv / np.array([s.camera.width, s.camera.height])
        s.jpeg = b""
        out.append((rgb, uv.astype(np.float32), s.visible.astype(np.float32), s))
    return out


def load_split(paths: list[Path], cfg: TrainConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Sample]]:
    t0 = time.perf_counter()
    rows: list[tuple] = []
    with ThreadPoolExecutor(cfg.workers) as pool:
        for i, chunk in enumerate(pool.map(_decode, [(str(p), cfg.input_w, cfg.input_h) for p in paths]), 1):
            rows.extend(chunk)
            if i % 4000 == 0 or i == len(paths):
                print(json.dumps({"decoded_tars": i, "total_tars": len(paths), "frames": len(rows),
                                  "s": round(time.perf_counter() - t0, 1)}), flush=True)
    if not rows:
        raise ValueError("no samples")
    return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]),
            [r[3] for r in rows])


def gaussian_targets(uv: torch.Tensor, hh: int, hw: int, sigma: float) -> torch.Tensor:
    """Normalised Gaussian heatmaps [B, K, hh, hw] centred on uv (normalised coords)."""
    xs = (torch.arange(hw, device=uv.device) + 0.5) / hw
    ys = (torch.arange(hh, device=uv.device) + 0.5) / hh
    dx = (xs[None, None, None, :] - uv[..., 0, None, None]) * hw
    dy = (ys[None, None, :, None] - uv[..., 1, None, None]) * hh
    g = torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma ** 2))
    return g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)


def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    m = 0.5 * (p + q)
    kl = lambda a, b: (a * (torch.log(a.clamp_min(1e-12)) - torch.log(b.clamp_min(1e-12)))).sum(dim=(-2, -1))
    return 0.5 * (kl(p, m) + kl(q, m))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Photometric + shadow/occlusion augmentation on a float [B, 3, H, W] batch in [0, 1] (geometry untouched)."""
    b, _, h, w = x.shape
    dev = x.device
    gain = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.6, 1.4)
    chan = torch.empty(b, 3, 1, 1, device=dev).uniform_(0.88, 1.12)
    bias = torch.empty(b, 1, 1, 1, device=dev).uniform_(-0.08, 0.08)
    x = x * gain * chan + bias
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.7, 1.3) + mean
    grey = x.mean(dim=1, keepdim=True)
    x = (x - grey) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.6, 1.3) + grey
    x = x.clamp(0, 1) ** torch.empty(b, 1, 1, 1, device=dev).uniform_(0.7, 1.4)
    # Soft shadow bands: random half-planes darkened, like the arm's shadow across the fixture.
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=dev), torch.linspace(-1, 1, w, device=dev), indexing="ij")
    theta = torch.rand(b, device=dev) * 2 * math.pi
    offset = torch.empty(b, device=dev).uniform_(-0.8, 0.8)
    width = torch.empty(b, device=dev).uniform_(0.1, 0.6)
    d = xx[None] * torch.cos(theta)[:, None, None] + yy[None] * torch.sin(theta)[:, None, None] - offset[:, None, None]
    band = torch.sigmoid((width[:, None, None] - d.abs()) * 20.0)
    strength = torch.empty(b, device=dev).uniform_(0.0, 0.6) * (torch.rand(b, device=dev) < 0.6)
    x = x * (1 - strength[:, None, None, None] * band[:, None])
    # Small random grey occluders (clutter/fingers) on a third of the batch.
    for i in torch.nonzero(torch.rand(b, device=dev) < 0.33).flatten().tolist():
        ow, oh = int(w * np.random.uniform(0.03, 0.12)), int(h * np.random.uniform(0.03, 0.12))
        ox, oy = np.random.randint(0, w - ow), np.random.randint(0, h - oh)
        x[i, :, oy:oy + oh, ox:ox + ow] = float(np.random.uniform(0.1, 0.8))
    if torch.rand(()) < 0.3:
        x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    x = x + torch.randn_like(x) * torch.empty(b, 1, 1, 1, device=dev).uniform_(0.0, 0.03)
    return x.clamp(0, 1)


def _normalise(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def loss_fn(model: FixtureKeypointNet, x: torch.Tensor, uv: torch.Tensor, vis: torch.Tensor) -> tuple[torch.Tensor, dict]:
    # Replace ~10% of batch items with non-fixture negatives (solid/noise) so vis_head rejects blank/corrupt frames.
    b = x.shape[0]
    neg = torch.rand(b, device=x.device) < 0.1
    if neg.any():
        x = x.clone()
        vis = vis.clone()
        n = int(neg.sum())
        noise = torch.randn(n, *x.shape[1:], device=x.device) * torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.0, 1.5)
        offset = torch.empty(n, 3, 1, 1, device=x.device).uniform_(-2.0, 2.0)
        x[neg] = noise + offset
        vis[neg] = 0.0
    heat, vis_logits = model(x)
    hh, hw = heat.shape[-2:]
    coords, _, probs = spatial_soft_argmax(heat.float())
    scale = torch.tensor([x.shape[-1], x.shape[-2]], device=x.device, dtype=torch.float32)
    err = ((coords - uv) * scale).abs().sum(-1)                       # input pixels
    w = vis.clamp_min(0.0)
    coord_loss = (err * w).sum() / w.sum().clamp_min(1.0)
    js = (js_divergence(probs, gaussian_targets(uv, hh, hw, HEATMAP_SIGMA_PX)) * w).sum() / w.sum().clamp_min(1.0)
    vis_loss = F.binary_cross_entropy_with_logits(vis_logits.float(), vis)
    total = coord_loss + JS_WEIGHT * js + VIS_WEIGHT * vis_loss
    return total, {"coord_px": float(coord_loss), "js": float(js), "vis": float(vis_loss)}


@torch.no_grad()
def validate(model: FixtureKeypointNet, images: np.ndarray, samples: list[Sample], device: torch.device) -> dict:
    model.eval()
    rows = []
    for i in range(0, len(images), 64):
        x = _normalise(torch.from_numpy(images[i:i + 64]).to(device).permute(0, 3, 1, 2).float() / 255.0)
        heat, vis_logits = model(x)
        coords, spread, _ = spatial_soft_argmax(heat.float())
        vis = torch.sigmoid(vis_logits.float()).cpu().numpy()
        coords, spread = coords.cpu().numpy(), spread.cpu().numpy()
        for j in range(len(coords)):
            s = samples[i + j]
            uv = coords[j].astype(np.float64) * np.array([s.camera.width, s.camera.height])
            est = solve_fixture_pose_from_keypoints(uv, vis[j].astype(np.float64), spread[j].astype(np.float64),
                                                    s.camera)
            rows.append(score_row(est, s))
    model.train()
    return summarise(rows)


def score_row(est, s: Sample) -> dict:
    row = {"found": est is not None, "room": s.room, "profile": s.profile}
    if est is not None:
        row["xy_mm"] = 1000.0 * float(np.hypot(est.position[0] - s.fixture_xy[0], est.position[1] - s.fixture_xy[1]))
        row["yaw_deg"] = abs((math.degrees(est.yaw - s.fixture_yaw) + 180.0) % 360.0 - 180.0)
        row["conf"] = float(est.confidence)
    return row


def summarise(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["found"]]
    if not ok:
        return {
            "n": len(rows), "found": 0, "found_rate": 0.0,
            "xy_mm_median": float("inf"), "xy_mm_p95": float("inf"), "xy_mm_max": float("inf"),
            "yaw_deg_median": float("inf"), "yaw_deg_p95": float("inf"), "yaw_deg_max": float("inf"),
            "confidently_wrong": 0,
        }
    xy = np.array([r["xy_mm"] for r in ok])
    yaw = np.array([r["yaw_deg"] for r in ok])
    return {
        "n": len(rows), "found": len(ok), "found_rate": len(ok) / max(len(rows), 1),
        "xy_mm_median": float(np.median(xy)), "xy_mm_p95": float(np.percentile(xy, 95)), "xy_mm_max": float(xy.max()),
        "yaw_deg_median": float(np.median(yaw)), "yaw_deg_p95": float(np.percentile(yaw, 95)),
        "yaw_deg_max": float(yaw.max()),
        "confidently_wrong": sum(1 for r in ok if r["xy_mm"] > 5.0 and r["conf"] > 0.5),
    }


def export(model: FixtureKeypointNet, cfg: TrainConfig, metrics: dict, epoch: int) -> Path:
    root = cfg.out_dir / "export"
    sub = root / "perception" / "fixture"
    sub.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(sub / "model.safetensors"))
    (sub / "config.json").write_text(json.dumps({
        "architecture": "FixtureKeypointNet (ResNet-18 + FPN, DSNT)", "input_w": cfg.input_w, "input_h": cfg.input_h,
        "fpn_channels": cfg.fpn_channels, "num_keypoints": len(KEYPOINT_NAMES), "keypoints": list(KEYPOINT_NAMES),
        "epoch": epoch, "val": metrics, "with_real_cell": cfg.with_real_cell, "pretrained_backbone_weights": None,
    }, indent=1))
    if cfg.pretrained:
        (sub / "ORIGIN.txt").write_text(
            "Backbone initialised from torchvision ResNet18_Weights.IMAGENET1K_V1 "
            "(https://download.pytorch.org/models/resnet18-f37072fd.pth), torchvision 0.22.1, BSD-3-Clause; "
            "then fine-tuned end to end on SimReady Hardware renders (B16).\n")
        (sub / "LICENSE").write_text(TORCHVISION_LICENSE)
    (root / "README.md").write_text(model_card(cfg, metrics, epoch))
    return root


def model_card(cfg: TrainConfig, metrics: dict, epoch: int) -> str:
    return f"""---
license: cc-by-4.0
tags: [robotics, keypoint-detection, reality-check]
---
# perception-fixture-v1 (B16 learned fixture pose)

ResNet-18 + FPN keypoint net (DSNT soft-argmax) that finds 10 fixture-top keypoints (3 bore centres, 3 hex-pocket
centres, 4 block corners) in the step-0 wrist image; `policy/perception/learned_fixture.py` back-projects them on the
115 mm top plane and fits a 2-D rigid pose. Input {cfg.input_w}x{cfg.input_h}, epoch {epoch}.
Load: `LearnedFixtureEstimator("/weights")` (files under `perception/fixture/`).

Validation (held-out train seeds): `{json.dumps(metrics)}`

Training data: rendered by the rc_engine (contestant pack a4979fcf) with B35 `record_gt` over 31 public +
tasks_extra tasks x 4 rooms, public and wider eval profiles; `real_cell` {'included' if cfg.with_real_cell else 'held out'}.

## Attribution
The parts in the training renders are {SIMREADY_ATTRIBUTION}
The backbone was initialised from torchvision's ImageNet ResNet-18 weights (BSD-3-Clause, see
`perception/fixture/LICENSE` and `ORIGIN.txt`).
"""


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    paths = sorted((cfg.gt_root / "train").glob("*.tar"))
    images, uv, vis, samples = load_split(paths, cfg)
    keep_train = np.array([(s.seed not in VAL_SEEDS) and (cfg.with_real_cell or s.room != "real_cell")
                           for s in samples])
    keep_val = np.array([(s.seed in VAL_SEEDS) and (cfg.with_real_cell or s.room != "real_cell")
                         for s in samples])
    if cfg.max_train:
        keep_train &= np.cumsum(keep_train) <= cfg.max_train
    tr_img, tr_uv, tr_vis = images[keep_train], uv[keep_train], vis[keep_train]
    va_img, va_samples = images[keep_val], [s for s, k in zip(samples, keep_val) if k]
    print(json.dumps({"train_frames": int(keep_train.sum()), "val_frames": int(keep_val.sum()),
                      "load_s": round(time.perf_counter() - started, 1)}), flush=True)

    from torchvision.models import ResNet18_Weights
    model = FixtureKeypointNet(fpn_channels=cfg.fpn_channels,
                               pretrained_weights=ResNet18_Weights.IMAGENET1K_V1 if cfg.pretrained else None)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, len(tr_img) // cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch,
                                                pct_start=0.1)
    # Keep images on CPU uint8 (21k x 480x270x3 ~ 8 GB) and stream batches to GPU to avoid OOM on large sets.
    t_img = torch.from_numpy(tr_img)
    t_uv, t_vis = torch.from_numpy(tr_uv), torch.from_numpy(tr_vis)
    ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    ema_model = FixtureKeypointNet(fpn_channels=cfg.fpn_channels, pretrained_weights=None).to(device)
    best, best_key, history = None, (math.inf,), []
    for epoch in range(1, cfg.epochs + 1):
        perm = torch.randperm(len(t_img))
        logs = []
        for k in range(steps_per_epoch):
            idx = perm[k * cfg.batch:(k + 1) * cfg.batch]
            xb = t_img[idx].to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            uvb = t_uv[idx].to(device, non_blocking=True)
            visb = t_vis[idx].to(device, non_blocking=True)
            x = augment(xb)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, parts = loss_fn(model, _normalise(x), uvb, visb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            decay = 0.995 if epoch >= 3 else 0.9
            with torch.no_grad():
                for name, p in model.state_dict().items():
                    if p.is_floating_point():
                        ema_state[name].mul_(decay).add_(p.detach().float(), alpha=1.0 - decay)
                    else:
                        ema_state[name].copy_(p)
            logs.append(parts)
        ema_model.load_state_dict(ema_state)
        metrics_live = validate(model, va_img, va_samples, device)
        metrics_ema = validate(ema_model, va_img, va_samples, device)
        key_live = (metrics_live["confidently_wrong"], 0 if metrics_live["found_rate"] >= 0.99 else 1,
                    metrics_live["xy_mm_p95"] + 2.0 * metrics_live["yaw_deg_p95"])
        key_ema = (metrics_ema["confidently_wrong"], 0 if metrics_ema["found_rate"] >= 0.99 else 1,
                   metrics_ema["xy_mm_p95"] + 2.0 * metrics_ema["yaw_deg_p95"])
        use_ema = key_ema < key_live
        metrics, key, chosen = (metrics_ema, key_ema, ema_model) if use_ema else (metrics_live, key_live, model)
        train_log = {k: float(np.mean([p[k] for p in logs])) for k in logs[0]}
        history.append({"epoch": epoch, "ema": use_ema, **train_log, **metrics})
        print(json.dumps(history[-1]), flush=True)
        if key < best_key:
            best_key, best = key, epoch
            export(chosen, cfg, metrics, epoch)
            if cfg.commit:
                cfg.commit()
    (cfg.out_dir / "history.json").write_text(json.dumps(history, indent=1))
    return {"best_epoch": best, "best": history[best - 1] if best else None,
            "train_s": round(time.perf_counter() - started, 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gt-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--input-w", type=int, default=320)
    ap.add_argument("--input-h", type=int, default=180)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args(argv)
    cfg = TrainConfig(gt_root=args.gt_root, out_dir=args.out, epochs=args.epochs, input_w=args.input_w,
                      input_h=args.input_h, batch=args.batch, max_train=args.max_train,
                      pretrained=not args.no_pretrained, workers=4)
    print(json.dumps(train(cfg), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
