"""Tests for policy/perception/learned_fixture.py (B16 learned fixture pose)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from policy.perception.camera import Camera
from policy.perception.learned_fixture import (
    KEYPOINT_LOCAL_M,
    KEYPOINT_NAMES,
    FixtureKeypointNet,
    LearnedFixtureEstimator,
    estimate_fixture_learned,
    fit_rigid_2d_weighted,
    resolve_weights_dir,
    solve_fixture_pose_from_keypoints,
    spatial_soft_argmax,
)


def _synth_camera() -> Camera:
    """Synthetic downward-looking wrist camera above the fixture at ~0.55 m (MuJoCo convention: -z view)."""
    # Camera columns in base frame: x_cam = +y_base, y_cam = +x_base, z_cam = +z_base (looks along -z_base).
    # Note: det([x, y, z]) must be +1: x = (0, 1, 0), y = (-1, 0, 0), z = (0, 0, 1) -> det = +1.
    R = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return Camera(focal_px=900.0, width=1280, height=720, rotation=R,
                  position=np.array([0.35, 0.0, 0.55], dtype=np.float64))


def _project_fixture_keypoints(cam: Camera, fx: float, fy: float, yaw: float) -> np.ndarray:
    from policy.common.config import TABLE_Z_M
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_base = KEYPOINT_LOCAL_M @ R.T + np.array([fx, fy, TABLE_Z_M])
    return np.asarray(cam.project(pts_base), dtype=np.float64)


def test_fit_rigid_2d_weighted_exact():
    rng = np.random.default_rng(0)
    src = KEYPOINT_LOCAL_M[:, :2]
    yaw_gt = 0.73
    t_gt = np.array([0.41, -0.12])
    c, s = math.cos(yaw_gt), math.sin(yaw_gt)
    dst = src @ np.array([[c, s], [-s, c]]) + t_gt
    w = rng.uniform(0.5, 1.0, size=len(src))
    t, yaw, errs = fit_rigid_2d_weighted(src, dst, w)
    assert np.allclose(t, t_gt, atol=1e-9)
    assert abs(((yaw - yaw_gt + math.pi) % (2 * math.pi)) - math.pi) < 1e-9
    assert float(np.max(errs)) < 1e-9


def test_solve_fixture_pose_exact_and_outlier_trim():
    cam = _synth_camera()
    fx, fy, yaw_gt = 0.38, -0.05, -0.42
    uv = _project_fixture_keypoints(cam, fx, fy, yaw_gt)
    vis = np.ones(len(KEYPOINT_NAMES), dtype=np.float64)
    spread = np.full(len(KEYPOINT_NAMES), 0.5, dtype=np.float64)

    est = solve_fixture_pose_from_keypoints(uv, vis, spread, cam)
    assert est is not None
    assert np.hypot(est.position[0] - fx, est.position[1] - fy) < 1e-4
    assert abs(((est.yaw - yaw_gt + math.pi) % (2 * math.pi)) - math.pi) < 1e-4
    assert est.confidence > 0.8

    # Corrupt two keypoints heavily: robust trimming should still recover < 0.5 mm.
    uv_bad = uv.copy()
    uv_bad[0] += np.array([180.0, -140.0])
    uv_bad[7] += np.array([-200.0, 90.0])
    est2 = solve_fixture_pose_from_keypoints(uv_bad, vis, spread, cam)
    assert est2 is not None
    assert np.hypot(est2.position[0] - fx, est2.position[1] - fy) < 5e-4
    assert abs(((est2.yaw - yaw_gt + math.pi) % (2 * math.pi)) - math.pi) < 1e-3


def test_solve_fixture_pose_rejects_low_visibility_or_huge_residual():
    cam = _synth_camera()
    uv = _project_fixture_keypoints(cam, 0.38, -0.05, 0.1)
    spread = np.full(len(KEYPOINT_NAMES), 0.5)

    # Fewer than MIN_INLIERS visible -> None
    vis_few = np.zeros(len(KEYPOINT_NAMES))
    vis_few[:3] = 0.9
    assert solve_fixture_pose_from_keypoints(uv, vis_few, spread, cam) is None

    # Huge spread (unfocused heatmaps) -> None
    vis_all = np.ones(len(KEYPOINT_NAMES))
    assert solve_fixture_pose_from_keypoints(uv, vis_all, np.full(len(KEYPOINT_NAMES), 50.0), cam) is None

    # Completely scrambled keypoints (inconsistent rigid geometry) -> None
    rng = np.random.default_rng(7)
    uv_rand = rng.uniform(100, 600, size=uv.shape)
    assert solve_fixture_pose_from_keypoints(uv_rand, vis_all, spread, cam) is None


def test_spatial_soft_argmax_peaked():
    torch = pytest.importorskip("torch")
    h, w = 45, 80
    logits = torch.full((1, 2, h, w), -20.0)
    logits[0, 0, 10, 20] = 20.0
    logits[0, 1, 30, 60] = 20.0
    coords, spread, probs = spatial_soft_argmax(logits)
    assert abs(float(coords[0, 0, 0]) - (20.5 / w)) < 1e-4
    assert abs(float(coords[0, 0, 1]) - (10.5 / h)) < 1e-4
    assert abs(float(coords[0, 1, 0]) - (60.5 / w)) < 1e-4
    assert abs(float(coords[0, 1, 1]) - (30.5 / h)) < 1e-4
    assert float(spread.max()) < 1e-3
    assert torch.allclose(probs.sum(dim=(-2, -1)), torch.ones(1, 2), atol=1e-5)


def test_weights_load_and_missing_corrupt_inputs(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from safetensors.torch import save_file

    # Export a tiny random-weight model in the exact /weights/perception/fixture/ layout.
    sub = tmp_path / "perception" / "fixture"
    sub.mkdir(parents=True)
    net = FixtureKeypointNet(fpn_channels=64, pretrained_weights=None)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()},
              str(sub / "model.safetensors"))
    (sub / "config.json").write_text(json.dumps({
        "input_w": 320,
        "input_h": 180,
        "fpn_channels": 64,
        "num_keypoints": len(KEYPOINT_NAMES),
        "keypoints": list(KEYPOINT_NAMES),
    }))

    assert resolve_weights_dir(tmp_path) == sub
    assert resolve_weights_dir(sub) == sub

    est = LearnedFixtureEstimator(device="cpu")
    est.load(tmp_path)
    cam = _synth_camera()

    # Empty / malformed images never raise and return None.
    assert est.estimate(np.empty((0, 0, 3), dtype=np.uint8), cam) is None
    assert est.estimate(np.zeros((10, 10), dtype=np.uint8), cam) is None
    # Convenience wrapper also never raises on a tiny blank frame.
    res = estimate_fixture_learned(np.zeros((10, 10, 3), dtype=np.uint8), cam, weights_dir=tmp_path)
    assert res is None or res.confidence >= 0.0

    # Missing weights directory raises FileNotFoundError on load().
    with pytest.raises(FileNotFoundError):
        LearnedFixtureEstimator(device="cpu").load(tmp_path / "does_not_exist")
