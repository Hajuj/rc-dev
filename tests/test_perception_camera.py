"""Camera model: projection conventions and round trips."""
from __future__ import annotations

import numpy as np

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


def test_wrist_camera_looks_along_tilted_approach() -> None:
    # tool0 at the origin with identity rotation: the camera looks along (0, -0.383, 0.924) in tool0.
    cam = wrist_camera(np.zeros(3), np.eye(3))
    assert np.allclose(-cam.rotation[:, 2], [0.0, -0.38268, 0.92388], atol=1e-4)
    assert np.allclose(cam.position, [0.0140, 0.1103, 0.0649])
