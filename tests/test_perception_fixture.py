"""Fixture pose from a synthetic top-down render with a known pose (no chamfer shading, so no bias)."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from policy.common.config import TABLE_Z_M
from policy.common.kit import SEATS, SeatKind
from policy.perception import config
from policy.perception.camera import Camera, rotation_from_xyaxes
from policy.perception.fixture import (
    _BLOCK_CORNERS,
    _TRAY_CORNERS,
    bright_top_face,
    estimate_fixture,
    estimate_fixture_multiview,
    fit_rigid_2d,
    nominal_side_cameras,
)

BLOCK_X = (-0.026, 0.125)   # fixture_v3.json block, fixture-local metres
BLOCK_Y = (-0.115, 0.115)
CYAN_BGR = (241, 202, 69)   # rgba (0.27, 0.79, 0.95)
SHADED_CYAN_BGR = (120, 90, 30)
TABLE_BGR = (40, 42, 45)


def render_top_face(camera: Camera, xy: tuple[float, float], yaw: float) -> np.ndarray:
    """Lit block top with dark bores, seen by `camera`, on a dark table."""
    top_z = TABLE_Z_M + config.FIXTURE_TOP_ABOVE_TABLE_M
    v, u = np.mgrid[0:camera.height, 0:camera.width]
    pixels = np.column_stack([u.ravel() + 0.5, v.ravel() + 0.5])
    world = camera.backproject_to_plane(pixels, top_z)[:, :2] - np.asarray(xy)
    c, s = math.cos(yaw), math.sin(yaw)
    local = world @ np.array([[c, -s], [s, c]])          # base -> fixture-local
    on_block = ((local[:, 0] > BLOCK_X[0]) & (local[:, 0] < BLOCK_X[1])
                & (local[:, 1] > BLOCK_Y[0]) & (local[:, 1] < BLOCK_Y[1]))
    in_bore = np.zeros(len(local), bool)
    for seat in SEATS.values():
        if seat.kind is SeatKind.HOLE:
            centre = np.array(seat.xy) / 1000.0
            in_bore |= np.linalg.norm(local - centre, axis=1) < seat.size / 2000.0
    image = np.empty((len(local), 3), np.uint8)
    image[:] = TABLE_BGR
    image[on_block] = CYAN_BGR
    image[on_block & in_bore] = SHADED_CYAN_BGR
    return image.reshape(camera.height, camera.width, 3)


@pytest.fixture
def no_chamfer_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "BORE_RIM_BIAS_TOWARDS_CAMERA_M", {})


@pytest.mark.parametrize("xy,yaw_deg", [((0.594, 0.009), -90.0), ((0.62, -0.03), -76.0), ((0.56, 0.04), -110.0)])
def test_recovers_known_pose(no_chamfer_bias: None, xy: tuple[float, float], yaw_deg: float) -> None:
    camera = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([0.6, 0.0, 0.35]))
    est = estimate_fixture(render_top_face(camera, xy, math.radians(yaw_deg)), camera)
    assert est is not None
    assert math.hypot(est.position[0] - xy[0], est.position[1] - xy[1]) < 0.0007
    assert abs((math.degrees(est.yaw) - yaw_deg + 180.0) % 360.0 - 180.0) < 0.2
    assert est.position[2] == TABLE_Z_M


def test_no_fixture_returns_none() -> None:
    camera = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([0.6, 0.0, 0.35]))
    assert estimate_fixture(np.full((360, 640, 3), TABLE_BGR, np.uint8), camera) is None


def test_fit_rigid_2d_exact() -> None:
    local = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.2]])
    yaw = 0.3
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    observed = local @ rot.T + np.array([0.5, -0.1])
    translation, fitted_yaw, rms = fit_rigid_2d(local, observed)
    assert np.allclose(translation, [0.5, -0.1]) and math.isclose(fitted_yaw, yaw) and rms < 1e-12


def render_fixture_3d(
    camera: Camera,
    xy: tuple[float, float],
    yaw: float,
    *,
    shadow_half: bool = False,
) -> np.ndarray:
    """Synthetic 3-D block + tray silhouette with dark bore openings and optional arm shadow."""
    img = np.full((camera.height, camera.width, 3), TABLE_BGR, np.uint8)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    trans = np.array([xy[0], xy[1], TABLE_Z_M])

    for corners, color in ((_TRAY_CORNERS, (210, 175, 58)), (_BLOCK_CORNERS, CYAN_BGR)):
        world = corners.astype(np.float64) @ rot.T + trans
        uv = camera.project(world)
        assert np.all(np.isfinite(uv))
        hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(img, np.round(hull).astype(np.int32), color)

    top_z = TABLE_Z_M + config.FIXTURE_TOP_ABOVE_TABLE_M
    for seat in SEATS.values():
        if seat.kind is not SeatKind.HOLE:
            continue
        ang = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        r = seat.size / 2000.0
        cx, cy = seat.xy[0] / 1000.0, seat.xy[1] / 1000.0
        ring = np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang), np.full_like(ang, top_z - TABLE_Z_M)])
        uv = camera.project(ring @ rot.T + trans)
        if np.all(np.isfinite(uv)):
            cv2.fillConvexPoly(img, np.round(uv).astype(np.int32), SHADED_CYAN_BGR)

    if shadow_half:
        # Simulate an arm shadow halving V across the left half of the frame while keeping cyan hue/sat.
        img[:, : camera.width // 2] = (img[:, : camera.width // 2].astype(np.float32) * 0.45).astype(np.uint8)
    return img


@pytest.mark.parametrize("xy,yaw_deg", [((0.59, 0.01), -90.0), ((0.55, -0.04), -105.0), ((0.61, 0.03), 75.0)])
def test_shadowed_3d_fixture_pose(xy: tuple[float, float], yaw_deg: float) -> None:
    camera = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([0.6, 0.0, 0.40]))
    img = render_fixture_3d(camera, xy, math.radians(yaw_deg), shadow_half=True)
    est = estimate_fixture(img, camera)
    assert est is not None
    assert math.hypot(est.position[0] - xy[0], est.position[1] - xy[1]) < 0.002
    assert abs((math.degrees(est.yaw) - yaw_deg + 180.0) % 360.0 - 180.0) < 0.5
    assert est.confidence > 0.5
    assert np.count_nonzero(bright_top_face(img)) > 0


def test_side_view_fallback_when_wrist_blank() -> None:
    wrist_cam = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([0.6, 0.0, 0.40]))
    side_cams = nominal_side_cameras()
    xy, yaw_deg = (0.594, 0.009), -90.0
    blank_wrist = np.full((360, 640, 3), TABLE_BGR, np.uint8)
    side_views = {name: render_fixture_3d(cam, xy, math.radians(yaw_deg)) for name, cam in side_cams.items()}

    est = estimate_fixture(blank_wrist, wrist_cam, side_views=side_views, side_cameras=side_cams)
    assert est is not None
    assert math.hypot(est.position[0] - xy[0], est.position[1] - xy[1]) < 0.003
    assert abs((math.degrees(est.yaw) - yaw_deg + 180.0) % 360.0 - 180.0) < 0.5
    assert est.confidence <= config.FIXTURE_SIDE_MAX_CONFIDENCE < 0.5


def test_bogus_cyan_blob_not_confidently_wrong() -> None:
    camera = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([0.6, 0.0, 0.40]))
    img = np.full((360, 640, 3), TABLE_BGR, np.uint8)
    cv2.rectangle(img, (250, 130), (390, 220), CYAN_BGR, -1)
    est = estimate_fixture(img, camera)
    assert est is None or est.confidence <= 0.5


def test_multiview_fusion_recovers_pose() -> None:
    fx_xy = (0.61, -0.02)
    fx_yaw = math.radians(-82.0)
    cam1 = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([0.56, -0.04, 0.44]))
    cam2 = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([0.66, 0.03, 0.42]))
    img1 = render_fixture_3d(cam1, fx_xy, fx_yaw, shadow_half=True)
    img2 = render_fixture_3d(cam2, fx_xy, fx_yaw, shadow_half=False)

    est_mv = estimate_fixture_multiview([(img1, cam1), (img2, cam2)])
    assert est_mv is not None
    assert math.hypot(est_mv.position[0] - fx_xy[0], est_mv.position[1] - fx_xy[1]) < 0.002
    assert abs(((est_mv.yaw - fx_yaw + math.pi) % (2.0 * math.pi)) - math.pi) < math.radians(0.5)
    assert est_mv.confidence > 0.7

    est_extra = estimate_fixture(img1, cam1, extra_views=[(img2, cam2)])
    assert est_extra is not None
    assert math.hypot(est_extra.position[0] - fx_xy[0], est_extra.position[1] - fx_xy[1]) < 0.002


def test_off_table_pose_rejected() -> None:
    # A fixture placed physically off the table (x = -0.3 m) must be rejected by tabletop bounds.
    cam = Camera.from_fovy(61.1, rotation_from_xyaxes((0.0, -1.0, 0.0, 1.0, 0.0, 0.0)), np.array([-0.30, 0.0, 0.42]))
    img = render_fixture_3d(cam, (-0.30, 0.0), 0.0, shadow_half=False)
    assert estimate_fixture(img, cam) is None
