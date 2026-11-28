"""Fixture pose from a synthetic top-down render with a known pose (no chamfer shading, so no bias)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from policy.common.config import TABLE_Z_M
from policy.common.kit import SEATS, SeatKind
from policy.perception import config
from policy.perception.camera import Camera, rotation_from_xyaxes
from policy.perception.fixture import estimate_fixture, fit_rigid_2d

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
