"""Unit and synthetic multi-view tests for step-0 grey-part detection (B13a)."""
from __future__ import annotations

import time

import cv2
import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.types import FixtureEstimate, PartEstimate, StartState
from policy.perception import config
from policy.perception.camera import Camera, rotation_from_xyaxes
from policy.perception.parts import (
    _fixture_world_verts,
    detect_parts,
    grey_mask,
    gripper_mask,
    side_camera,
)


def _synthetic_wrist_camera() -> Camera:
    """Top-down camera mimicking the step-0 wrist pose looking at the workspace."""
    pos = np.array([0.55, -0.25, 0.25], dtype=float)
    # MuJoCo camera: +X right (+Y base), +Y up (-X base), -Z forward (-Z base).
    R = rotation_from_xyaxes((0.0, 1.0, 0.0, -1.0, 0.0, 0.0))
    return Camera.from_fovy(54.9, R, pos, 640, 360)


def _wood_canvas(h: int = 360, w: int = 640) -> np.ndarray:
    """Warm medium-brown wood table background (high saturation, low-mid value)."""
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[:, :] = (42, 74, 118)  # BGR warm wood
    return img


def _draw_projected_part(
    img: np.ndarray,
    cam: Camera,
    xyz: np.ndarray,
    radius_m: float = 0.014,
    length_m: float | None = None,
    bgr: tuple[int, int, int] = (195, 195, 195),
) -> None:
    """Render a synthetic bright grey-PLA part projected into `img`."""
    uv = cam.project(xyz[None, :])[0]
    if not np.all(np.isfinite(uv)):
        return
    dist = float(np.linalg.norm(xyz - cam.position))
    r_px = max(3, int(round(radius_m * cam.focal_px / max(dist, 0.1))))
    cx, cy = int(round(uv[0])), int(round(uv[1]))
    if length_m is None:
        cv2.circle(img, (cx, cy), r_px, bgr, thickness=cv2.FILLED)
    else:
        half_l_px = max(r_px, int(round(0.5 * length_m * cam.focal_px / max(dist, 0.1))))
        cv2.rectangle(img, (cx - half_l_px, cy - r_px), (cx + half_l_px, cy + r_px), bgr, thickness=cv2.FILLED)


def _draw_projected_fixture(
    img: np.ndarray,
    cam: Camera,
    fix_xy: tuple[float, float],
    fix_yaw: float,
) -> None:
    """Render the cyan fixture's 3D convex silhouette into `img`."""
    wverts = _fixture_world_verts(fix_xy, fix_yaw)
    uv = cam.project(wverts)
    if not np.all(np.isfinite(uv)):
        return
    hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.int32)
    cv2.fillConvexPoly(img, hull, (210, 195, 25))  # bright cyan in BGR (H~92, S~225, V~210)


def test_empty_wood_image_returns_no_parts() -> None:
    cam = _synthetic_wrist_camera()
    img = _wood_canvas()
    dets = detect_parts(img, cam)
    assert dets == []


def test_wrist_only_detects_compact_and_elongated_parts_with_invariants() -> None:
    cam = _synthetic_wrist_camera()
    img = _wood_canvas()
    p_nut = np.array([0.52, -0.22, TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M])
    p_bolt = np.array([0.62, -0.30, TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M])
    _draw_projected_part(img, cam, p_nut, radius_m=0.015)
    _draw_projected_part(img, cam, p_bolt, radius_m=0.010, length_m=0.060)

    dets = detect_parts(img, cam)
    assert len(dets) == 2
    track_ids = [d.track_id for d in dets]
    assert len(set(track_ids)) == 2

    for d in dets:
        assert isinstance(d, PartEstimate)
        assert d.part_id == ""
        assert d.start_state == StartState.UNKNOWN
        assert np.all(np.isfinite(d.position))
        assert d.confidence > 0.0

    det_xy = [np.array(d.position[:2]) for d in dets]
    for gt in (p_nut[:2], p_bolt[:2]):
        best_mm = min(float(np.linalg.norm(d - gt)) * 1000.0 for d in det_xy)
        assert best_mm < 6.0


def test_gripper_mask_rejects_bottom_connected_dark_regions() -> None:
    cam = _synthetic_wrist_camera()
    img = _wood_canvas()
    # Dark robot gripper finger touching the bottom edge + grey pad attached to it.
    cv2.rectangle(img, (260, 270), (360, 360), (20, 20, 20), thickness=cv2.FILLED)
    cv2.rectangle(img, (275, 255), (345, 275), (145, 145, 145), thickness=cv2.FILLED)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gmask = gripper_mask(hsv[..., 2], hsv[..., 1])
    assert gmask[310, 310] == 255
    assert detect_parts(img, cam) == []


def test_cyan_fixture_mask_suppresses_fixture_interior() -> None:
    cam = _synthetic_wrist_camera()
    img = _wood_canvas()
    fix_xy, fix_yaw = (0.58, -0.05), 0.0
    _draw_projected_fixture(img, cam, fix_xy, fix_yaw)
    # Draw a bright grey highlight inside the fixture footprint.
    uv = cam.project(np.array([[fix_xy[0], fix_xy[1], TABLE_Z_M + 0.05]]))[0]
    cv2.circle(img, (int(uv[0]), int(uv[1])), 10, (200, 200, 200), thickness=cv2.FILLED)

    mask = grey_mask(img)
    assert int(mask[int(uv[1]), int(uv[0])]) == 0
    assert detect_parts(img, cam) == []


def test_multiview_fusion_recovers_side_only_part_and_deduplicates_shared_part() -> None:
    wcam = _synthetic_wrist_camera()
    rcam = side_camera("right")
    lcam = side_camera("left")
    fix_xy, fix_yaw = (0.60, 0.08), 0.0
    fixture = FixtureEstimate(position=(fix_xy[0], fix_xy[1], TABLE_Z_M), yaw=fix_yaw, confidence=1.0)

    # Shared part visible in wrist + right; side-only part far to +X/-Y outside wrist FOV.
    p_shared = np.array([0.55, -0.25, TABLE_Z_M + 0.030])
    p_side_only = np.array([0.82, -0.35, TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M])

    wrist_img = _wood_canvas()
    right_img = _wood_canvas()
    left_img = _wood_canvas()
    for img, cam in ((wrist_img, wcam), (right_img, rcam), (left_img, lcam)):
        _draw_projected_fixture(img, cam, fix_xy, fix_yaw)
        _draw_projected_part(img, cam, p_shared, radius_m=0.016)
        _draw_projected_part(img, cam, p_side_only, radius_m=0.016)

    # Confirm p_side_only is outside wrist FOV.
    uv_w = wcam.project(p_side_only[None, :])[0]
    assert not (0 <= uv_w[0] < wcam.width and 0 <= uv_w[1] < wcam.height)

    dets = detect_parts(
        wrist_img,
        wcam,
        left_bgr=left_img,
        right_bgr=right_img,
        left_camera=lcam,
        right_camera=rcam,
        fixture=fixture,
    )
    assert len(dets) == 2
    wrist_only = detect_parts(wrist_img, wcam)
    assert [part.track_id for part in wrist_only] == [dets[0].track_id]

    det_pos = [np.array(d.position) for d in dets]
    err_shared_mm = min(float(np.linalg.norm(p[:2] - p_shared[:2])) * 1000.0 for p in det_pos)
    err_side_mm = min(float(np.linalg.norm(p[:2] - p_side_only[:2])) * 1000.0 for p in det_pos)
    assert err_shared_mm < 5.0
    assert err_side_mm < 20.0

    # Shared compact part height should be refined close to 30 mm above table via triangulation.
    shared_est = min(det_pos, key=lambda p: float(np.linalg.norm(p[:2] - p_shared[:2])))
    assert abs((shared_est[2] - TABLE_Z_M) - 0.030) < 0.012


def test_side_camera_jitter_calibrated_against_fixture() -> None:
    wcam = _synthetic_wrist_camera()
    rcam_nom = side_camera("right")
    # Perturb actual right camera by +2 cm and +1.5 deg yaw.
    ang = np.deg2rad(1.5)
    rz = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    rcam_true = Camera(
        focal_px=rcam_nom.focal_px,
        width=rcam_nom.width,
        height=rcam_nom.height,
        rotation=rz @ rcam_nom.rotation,
        position=rcam_nom.position + np.array([0.02, -0.015, 0.01]),
    )

    fix_xy, fix_yaw = (0.60, 0.08), 0.12
    fixture = FixtureEstimate(position=(fix_xy[0], fix_xy[1], TABLE_Z_M), yaw=fix_yaw, confidence=1.0)
    p_side = np.array([0.82, -0.42, TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M])

    wrist_img = _wood_canvas()
    right_img = _wood_canvas()
    _draw_projected_fixture(wrist_img, wcam, fix_xy, fix_yaw)
    _draw_projected_fixture(right_img, rcam_true, fix_xy, fix_yaw)
    _draw_projected_part(right_img, rcam_true, p_side, radius_m=0.016)

    dets = detect_parts(wrist_img, wcam, right_bgr=right_img, right_camera=rcam_nom, fixture=fixture)
    assert len(dets) == 1
    err_mm = float(np.linalg.norm(np.array(dets[0].position[:2]) - p_side[:2])) * 1000.0
    assert err_mm < 15.0


def test_step0_latency_regression() -> None:
    wcam = _synthetic_wrist_camera()
    rcam = side_camera("right")
    lcam = side_camera("left")
    fix_xy, fix_yaw = (0.60, 0.08), 0.0
    wrist_img, right_img, left_img = _wood_canvas(), _wood_canvas(), _wood_canvas()
    for img, cam in ((wrist_img, wcam), (right_img, rcam), (left_img, lcam)):
        _draw_projected_fixture(img, cam, fix_xy, fix_yaw)
        _draw_projected_part(img, cam, np.array([0.55, -0.25, TABLE_Z_M + 0.012]), radius_m=0.015)

    # Warmup once, then measure.
    detect_parts(wrist_img, wcam, left_bgr=left_img, right_bgr=right_img)
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        detect_parts(wrist_img, wcam, left_bgr=left_img, right_bgr=right_img)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(times_ms)) < 100.0


def test_gripper_mask_does_not_flood_dark_or_grey_table() -> None:
    """Dark or desaturated tabletops must not let gripper_mask flood across the wrist frame."""
    cam = _synthetic_wrist_camera()
    # Dark desaturated tabletop (V=60, S=15) — previously flooded 81-96% of the frame.
    img = np.full((cam.height, cam.width, 3), (60, 56, 54), dtype=np.uint8)
    # Truly dark gripper linkage at the bottom edge.
    img[270:, 200:440] = (18, 18, 18)
    # Grey PLA nut in the upper-middle table.
    p = np.array([0.55, -0.25, TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M])
    _draw_projected_part(img, cam, p, radius_m=0.018)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gmask = gripper_mask(hsv[..., 2], hsv[..., 1])
    assert float(gmask.mean()) / 255.0 < 0.45

    dets = detect_parts(img, cam, step=0)
    assert len(dets) == 1
    assert float(np.linalg.norm(np.array(dets[0].position[:2]) - p[:2])) * 1000.0 < 10.0


def test_adaptive_brightness_recovers_dim_part() -> None:
    """Dim scenes (table median V well below nominal) scale V/contrast thresholds proportionally."""
    cam = _synthetic_wrist_camera()
    # Dim brown wood table (V=58) with a dim grey PLA part (V=115, below fixed PART_PEAK_VAL_MIN=136).
    img = np.full((cam.height, cam.width, 3), (32, 44, 58), dtype=np.uint8)
    p = np.array([0.55, -0.25, TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M])
    uv = cam.project(p[None, :])[0]
    cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), 14, (112, 114, 115), -1)

    dets = detect_parts(img, cam, step=0)
    assert len(dets) == 1
    assert float(np.linalg.norm(np.array(dets[0].position[:2]) - p[:2])) * 1000.0 < 10.0

