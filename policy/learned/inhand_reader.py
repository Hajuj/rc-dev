"""Wrist-camera in-hand bolt pose reader.

Loads the ResNet-18 regressor from `<RC_WEIGHTS_DIR>/inhand_reader/` and predicts the held bolt tip position
(millimetres) and axis in the TCP frame from the fixed finger-centred crop used in training. CPU is deliberate:
one read per bolt placement should add milliseconds, not a CUDA context to the judged memory footprint.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np

SUBDIR = "inhand_reader"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class InHandReader:
    def __init__(self, net: Any, crop: tuple[int, int, int]) -> None:
        self.net = net
        self.crop = crop

    @classmethod
    def load(cls, weights_dir: str | Path) -> "InHandReader | None":
        try:
            import torch
            import torch.nn as nn
            from safetensors.torch import load_file
            from torchvision.models import resnet18

            folder = Path(weights_dir) / SUBDIR
            config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            crop = tuple(int(v) for v in config.get("crop_xy_side", (160, 20, 320)))
            if len(crop) != 3:
                raise ValueError(f"bad crop_xy_side {crop!r}")
            net = resnet18(weights=None)
            net.fc = nn.Linear(net.fc.in_features, 6)
            net.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
            return cls(net.eval(), crop)  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001 - missing/broken optional weights must not stop the policy
            print(f"[inhand_reader] not loaded: {exc!r}", flush=True)
            return None

    def predict(self, image_rgb: Any) -> tuple[np.ndarray, np.ndarray] | None:
        """Return `(tip_tcp_m, axis_tcp)` from a (360, 640, 3) RGB wrist frame, or None on failure."""
        try:
            import torch
            from PIL import Image

            frame = np.asarray(image_rgb)
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"expected RGB frame, got {frame.shape}")
            x, y, side = self.crop
            image = Image.fromarray(frame).crop((x, y, x + side, y + side)).resize((224, 224))
            arr = np.asarray(image, dtype=np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            batch = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
            with torch.inference_mode():
                out = self.net(batch).float().cpu().numpy()[0]
            tip = np.asarray(out[:3], dtype=np.float64) / 1000.0
            axis = np.asarray(out[3:], dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            if not np.all(np.isfinite(out)) or norm < 1e-6:
                raise ValueError("non-finite prediction")
            return tip, axis / norm
        except Exception as exc:  # noqa: BLE001
            print(f"[inhand_reader] inference failed: {exc!r}", flush=True)
            return None
