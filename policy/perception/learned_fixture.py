"""Learned fixture pose estimator (B16): ResNet-18 + FPN keypoint heatmap CNN with 2-D rigid fit.

Predicts 10 fixture-top keypoints (the 6 seat centres from `kit.py` plus the 4 top-block corners from
`fixture_v3.json`) in the calibrated wrist image via differentiable spatial soft-argmax (DSNT),
back-projects them onto the known 115 mm top plane, and solves a weighted 2-D rigid fit with
outlier trimming.

Loads offline from `<RC_WEIGHTS_DIR>/perception/fixture/` (or directly from a snapshot root).
Never edits or modifies `policy/perception/fixture.py`.
"""
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from torchvision.models import resnet18
    _NN_MODULE = nn.Module
except ImportError:  # pragma: no cover - CPU-only CI environments without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    load_file = None  # type: ignore[assignment]
    resnet18 = None  # type: ignore[assignment]
    _NN_MODULE = object

from policy.common.config import TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, SEATS
from policy.common.types import FixtureEstimate

from . import config as pcfg
from .camera import Camera

# 10 fixture-local keypoints on the z = FIXTURE_TOP_Z (115 mm) top face, in metres.
# 6 seats from kit.py + 4 raised-block corners from fixture_v3.json (x in [-26, 125], y in [-115, 115]).
KEYPOINT_NAMES: tuple[str, ...] = (
    "bore_m16",
    "bore_m24",
    "bore_m30",
    "hex_m24",
    "hex_m30",
    "hex_m36",
    "corner_fl",
    "corner_fr",
    "corner_bl",
    "corner_br",
)

_BLOCK_CORNERS_MM: dict[str, tuple[float, float]] = {
    "corner_fl": (-26.0, -115.0),
    "corner_fr": (-26.0, 115.0),
    "corner_bl": (125.0, -115.0),
    "corner_br": (125.0, 115.0),
}

KEYPOINT_LOCAL_M: np.ndarray = np.array(
    [
        (SEATS[name].xy[0] / 1000.0, SEATS[name].xy[1] / 1000.0, FIXTURE_TOP_Z / 1000.0)
        if name in SEATS
        else (_BLOCK_CORNERS_MM[name][0] / 1000.0, _BLOCK_CORNERS_MM[name][1] / 1000.0, FIXTURE_TOP_Z / 1000.0)
        for name in KEYPOINT_NAMES
    ],
    dtype=np.float64,
)

DEFAULT_INPUT_W: int = 320
DEFAULT_INPUT_H: int = 180
DEFAULT_WEIGHTS_SUBDIR: str = "perception/fixture"
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Geometric rejection thresholds: guarantee we are never confidently wrong (> 5 mm with conf > 0.5).
MIN_VISIBLE_KEYPOINTS: int = 4
VISIBILITY_THRESHOLD: float = 0.5
RMS_REJECT_M: float = 0.005
OUTLIER_TRIM_M: float = 0.004
MAX_SPREAD_PX: float = 8.0


class FixtureKeypointNet(_NN_MODULE):  # type: ignore[misc]
    """ResNet-18 encoder + lightweight FPN decoder -> stride-2 heatmaps + per-keypoint visibility."""

    def __init__(self, num_keypoints: int = len(KEYPOINT_NAMES), fpn_channels: int = 64,
                 pretrained_weights: Any = None) -> None:
        if torch is None or nn is None or resnet18 is None:
            raise ImportError("FixtureKeypointNet requires torch and torchvision")
        super().__init__()
        self.num_keypoints = num_keypoints
        self.fpn_channels = fpn_channels
        backbone = resnet18(weights=pretrained_weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # stride 2
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # stride 4, 64 ch
        self.layer2 = backbone.layer2  # stride 8, 128 ch
        self.layer3 = backbone.layer3  # stride 16, 256 ch
        self.layer4 = backbone.layer4  # stride 32, 512 ch

        c = fpn_channels
        self.lat4 = nn.Conv2d(512, c, 1)
        self.lat3 = nn.Conv2d(256, c, 1)
        self.lat2 = nn.Conv2d(128, c, 1)
        self.lat1 = nn.Conv2d(64, c, 1)

        self.smooth1 = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.heatmap_head = nn.Conv2d(c, num_keypoints, 1)
        self.vis_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, num_keypoints),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (heatmap_logits [B, K, H/4, W/4], visibility_logits [B, K])."""
        c0 = self.stem(x)
        c1 = self.layer1(self.maxpool(c0))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.smooth1(self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False))

        heatmaps = self.heatmap_head(p1)
        vis_logits = self.vis_head(c4)
        return heatmaps, vis_logits


def spatial_soft_argmax(heatmaps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DSNT soft-argmax over [B, K, H, W] logits.

    Returns:
      coords_norm: [B, K, 2] in [0, 1] x [0, 1] (u, v) where pixel centres map to (i + 0.5) / W
      spread_px:   [B, K] spatial std dev in heatmap pixels
      probs:       [B, K, H, W] normalized spatial probabilities
    """
    b, k, h, w = heatmaps.shape
    probs = F.softmax(heatmaps.reshape(b, k, h * w), dim=-1).reshape(b, k, h, w)
    xs = (torch.arange(w, device=heatmaps.device, dtype=heatmaps.dtype) + 0.5) / w
    ys = (torch.arange(h, device=heatmaps.device, dtype=heatmaps.dtype) + 0.5) / h
    px = probs.sum(dim=-2)  # [B, K, W]
    py = probs.sum(dim=-1)  # [B, K, H]
    ex = (px * xs).sum(dim=-1)
    ey = (py * ys).sum(dim=-1)
    var_x = (px * (xs - ex.unsqueeze(-1)).pow(2)).sum(dim=-1) * (w * w)
    var_y = (py * (ys - ey.unsqueeze(-1)).pow(2)).sum(dim=-1) * (h * h)
    spread = torch.sqrt(torch.clamp(var_x + var_y, min=1e-9))
    return torch.stack([ex, ey], dim=-1), spread, probs


def fit_rigid_2d_weighted(
    local_xy: np.ndarray,
    observed_xy: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Weighted 2-D Kabsch rigid fit mapping local_xy -> observed_xy.

    Returns (translation (2,), yaw rad, per_point_errors_m (N,)).
    """
    n = len(local_xy)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 1e-9)
    w_sum = float(w.sum())
    lc = (local_xy * w[:, None]).sum(axis=0) / w_sum
    oc = (observed_xy * w[:, None]).sum(axis=0) / w_sum
    dl = local_xy - lc
    do = observed_xy - oc
    h = (dl * w[:, None]).T @ do
    yaw = math.atan2(float(h[0, 1] - h[1, 0]), float(h[0, 0] + h[1, 1]))
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    translation = oc - rot @ lc
    pred = local_xy @ rot.T + translation
    errs = np.linalg.norm(observed_xy - pred, axis=1)
    return translation, yaw, errs


def solve_fixture_pose_from_keypoints(
    uv_px: np.ndarray,
    vis_probs: np.ndarray,
    spread_px: np.ndarray,
    camera: Camera,
    plane_z: float = TABLE_Z_M + pcfg.FIXTURE_TOP_ABOVE_TABLE_M,
) -> FixtureEstimate | None:
    """Back-project predicted 2-D keypoints onto the fixture top plane and solve a robust 2-D rigid fit."""
    if uv_px.shape != (len(KEYPOINT_NAMES), 2):
        return None
    in_bounds = (
        (uv_px[:, 0] >= 1.0)
        & (uv_px[:, 0] <= camera.width - 1.0)
        & (uv_px[:, 1] >= 1.0)
        & (uv_px[:, 1] <= camera.height - 1.0)
    )
    pts3d = camera.backproject_to_plane(uv_px, plane_z)
    finite = np.all(np.isfinite(pts3d), axis=1)
    keep = in_bounds & finite & (vis_probs >= VISIBILITY_THRESHOLD)
    if int(keep.sum()) < MIN_VISIBLE_KEYPOINTS:
        return None

    idx = np.flatnonzero(keep)
    local_xy = KEYPOINT_LOCAL_M[idx, :2]
    obs_xy = pts3d[idx, :2]
    weights = vis_probs[idx] / np.maximum(spread_px[idx], 0.5)

    tx_ty, yaw, errs = fit_rigid_2d_weighted(local_xy, obs_xy, weights)

    # Iterative worst-outlier trim (up to 3 drops) so 1-2 occluded/spurious keypoints never corrupt the fit.
    for _ in range(3):
        if len(idx) <= MIN_VISIBLE_KEYPOINTS or float(errs.max()) <= OUTLIER_TRIM_M:
            break
        worst = int(np.argmax(errs))
        keep_step = np.ones(len(idx), dtype=bool)
        keep_step[worst] = False
        idx = idx[keep_step]
        local_xy = KEYPOINT_LOCAL_M[idx, :2]
        obs_xy = pts3d[idx, :2]
        weights = vis_probs[idx] / np.maximum(spread_px[idx], 0.5)
        tx_ty, yaw, errs = fit_rigid_2d_weighted(local_xy, obs_xy, weights)

    rms = float(np.sqrt(np.mean(errs ** 2)))
    fit_conf = max(0.0, 1.0 - rms / RMS_REJECT_M)
    if fit_conf <= 0.0:
        return None

    vis_conf = float(np.mean(vis_probs[idx]))
    spread_conf = max(0.0, min(1.0, 1.0 - float(np.mean(spread_px[idx])) / MAX_SPREAD_PX))
    # Penalize if too few keypoints survived.
    count_conf = min(1.0, len(idx) / 6.0)
    confidence = float(fit_conf * vis_conf * spread_conf * count_conf)
    if confidence <= 0.0:
        return None
    return FixtureEstimate(
        position=(float(tx_ty[0]), float(tx_ty[1]), TABLE_Z_M),
        yaw=float(yaw),
        confidence=confidence,
    )


def resolve_weights_dir(weights_dir: str | Path | None = None) -> Path:
    """Resolve the fixture weights folder under RC_WEIGHTS_DIR (/weights/perception/fixture/)."""
    root = Path(weights_dir) if weights_dir is not None else Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
    nested = root / DEFAULT_WEIGHTS_SUBDIR
    if (nested / "model.safetensors").is_file():
        return nested
    if (root / "model.safetensors").is_file():
        return root
    return nested


class LearnedFixtureEstimator:
    """Offline runtime wrapper for B16 learned fixture pose estimation."""

    def __init__(self, weights_dir: str | Path | None = None, device: str | None = None) -> None:
        self.weights_dir: Path | None = None
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model: FixtureKeypointNet | None = None
        self.input_w: int = DEFAULT_INPUT_W
        self.input_h: int = DEFAULT_INPUT_H
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        if weights_dir is not None:
            self.load(weights_dir)

    def load(self, weights_dir: str | Path | None = None) -> None:
        """Load safetensors + config offline from disk and warm up once."""
        folder = resolve_weights_dir(weights_dir)
        weights_path = folder / "model.safetensors"
        config_path = folder / "config.json"
        if not weights_path.is_file():
            raise FileNotFoundError(f"missing learned fixture weights: {weights_path}")
        cfg = json.loads(config_path.read_text()) if config_path.is_file() else {}
        self.input_w = int(cfg.get("input_w", DEFAULT_INPUT_W))
        self.input_h = int(cfg.get("input_h", DEFAULT_INPUT_H))
        fpn_channels = int(cfg.get("fpn_channels", 64))
        num_kp = int(cfg.get("num_keypoints", len(KEYPOINT_NAMES)))

        model = FixtureKeypointNet(num_keypoints=num_kp, fpn_channels=fpn_channels, pretrained_weights=None)
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True)
        model.to(self.device).eval()
        self.model = model
        self.weights_dir = folder
        # Warm up so the first /act call does not pay allocation/cuDNN overhead.
        with torch.inference_mode():
            dummy = torch.zeros(1, 3, self.input_h, self.input_w, device=self.device)
            self.model(dummy)

    def _preprocess(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] != self.input_w or rgb.shape[0] != self.input_h:
            rgb = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_AREA)
        arr = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        tensor = torch.from_numpy(arr).to(device=self.device, dtype=torch.float32).unsqueeze(0) / 255.0
        return (tensor - self._mean) / self._std

    def predict_keypoints(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict (uv_px [K, 2] in bgr pixel coords, vis_probs [K], spread_px [K])."""
        if self.model is None:
            raise RuntimeError("LearnedFixtureEstimator.load() must be called before inference")
        h_orig, w_orig = bgr.shape[:2]
        x = self._preprocess(bgr)
        with torch.inference_mode():
            heatmaps, vis_logits = self.model(x)
            coords_norm, spread, _ = spatial_soft_argmax(heatmaps)
            vis = torch.sigmoid(vis_logits)
        uv = coords_norm[0].detach().cpu().numpy().astype(np.float64)
        uv[:, 0] *= float(w_orig)
        uv[:, 1] *= float(h_orig)
        return (
            uv,
            vis[0].detach().cpu().numpy().astype(np.float64),
            spread[0].detach().cpu().numpy().astype(np.float64),
        )

    def estimate(self, bgr: np.ndarray, camera: Camera) -> FixtureEstimate | None:
        """Estimate fixture pose from a calibrated wrist image, or None when uncertain."""
        if bgr is None or bgr.ndim != 3 or bgr.shape[0] < 16 or bgr.shape[1] < 16:
            return None
        uv, vis, spread = self.predict_keypoints(bgr)
        return solve_fixture_pose_from_keypoints(uv, vis, spread, camera)

    def estimate_from_obs(self, obs: Mapping[str, Any], camera: Camera) -> FixtureEstimate | None:
        """Estimate fixture pose from an /act observation dict (base64 JPEG under images['wrist'])."""
        images = obs.get("images")
        if not isinstance(images, Mapping):
            return None
        raw = images.get("wrist")
        if not isinstance(raw, str) or not raw:
            return None
        try:
            buf = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            return None
        if bgr is None:
            return None
        return self.estimate(bgr, camera)


_DEFAULT_ESTIMATOR: LearnedFixtureEstimator | None = None


def estimate_fixture_learned(
    bgr: np.ndarray,
    camera: Camera,
    weights_dir: str | Path | None = None,
) -> FixtureEstimate | None:
    """Module-level convenience wrapper mirroring `fixture.estimate_fixture(bgr, camera)`."""
    global _DEFAULT_ESTIMATOR
    target = resolve_weights_dir(weights_dir)
    if _DEFAULT_ESTIMATOR is None or _DEFAULT_ESTIMATOR.weights_dir != target:
        est = LearnedFixtureEstimator()
        est.load(target)
        _DEFAULT_ESTIMATOR = est
    return _DEFAULT_ESTIMATOR.estimate(bgr, camera)
