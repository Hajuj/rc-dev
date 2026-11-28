"""Camera model: projection conventions and round trips."""
from __future__ import annotations

import numpy as np
import pytest

from policy.perception.camera import Camera, rotation_from_xyaxes, wrist_camera

DOWN_XYAXES = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0)  # x = -y_base, y = +x_base, so the camera looks along -z_base


def down_camera(height: float = 0.5) -> Camera:
    return Camera.from_fovy(61.1, rotation_from_xyaxes(DOWN_XYAXES), np.array([0.4, 0.0, height]))


def test_rotation_from_xyaxes_is_proper() -> None:
    r = rotation_from_xyaxes(DOWN_XYAXES)
    assert np.allclose(r.T @ r, np.eye(3))
    assert np.isclose(np.linalg.det(r), 1.0)
    assert np.allclose(r[:, 2], [0.0, 0.0, 1.0])


def test_point_below_projects_to_image_centre() -> None:
    cam = down_camera()
    uv = cam.project(np.array([[0.4, 0.0, -0.1]]))[0]
    assert np.allclose(uv, [320.0, 180.0])


def test_project_backproject_round_trip() -> None:
    cam = down_camera()
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(0.25, 0.55, 50), rng.uniform(-0.15, 0.15, 50), np.full(50, -0.072)])
    back = cam.backproject_to_plane(cam.project(points), -0.072)
    assert np.max(np.abs(back - points)) < 1e-9


def test_points_behind_camera_are_nan() -> None:
    assert np.all(np.isnan(down_camera().project(np.array([[0.4, 0.0, 1.0]]))))


def test_wrist_camera_matches_kinematics_model() -> None:
    """Our tool0 + mount transform equals the camera in Sean's FK model (policy/kinematics_model.xml)."""
    kinematics = pytest.importorskip("policy.kinematics")
    from policy.common.config import HOME_Q
    kin = kinematics.Kinematics()
    for q in (HOME_Q, [0.3, -1.4, 1.9, -1.8, -1.2, 2.4]):
        tool0, ref = kin.tool0(q), kin.wrist_camera(q)
        ours = wrist_camera(tool0.position, tool0.rotation)
        assert np.allclose(ours.position, ref.position, atol=1e-6)
        assert np.allclose(ours.rotation, ref.rotation, atol=1e-6)
