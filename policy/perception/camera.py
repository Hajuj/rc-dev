"""Pinhole camera with MuJoCo conventions: camera looks along its -z, x right, y up; no distortion.

Pixel coordinates: u right, v down, origin at the top-left pixel's corner, principal point at the
image centre (MuJoCo renders with a centred principal point).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import config


def rotation_from_xyaxes(xyaxes: tuple[float, ...] | np.ndarray) -> np.ndarray:
    """3x3 rotation whose columns are the camera x, y, z axes (MuJoCo `xyaxes`, z = x × y)."""
    x = np.asarray(xyaxes[:3], dtype=float)
    y = np.asarray(xyaxes[3:6], dtype=float)
    x = x / np.linalg.norm(x)
    y = y - x * float(x @ y)
    y = y / np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def quat_wxyz_to_matrix(q: tuple[float, float, float, float] | np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=float) / np.linalg.norm(q))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


@dataclass(frozen=True)
class Camera:
    """Intrinsics (fx = fy, centred principal point) and the camera pose in the base frame."""

    focal_px: float
    width: int
    height: int
    rotation: np.ndarray       # 3x3, columns = camera axes in the base frame
    position: np.ndarray       # camera centre in the base frame

    @staticmethod
    def from_fovy(fovy_deg: float, rotation: np.ndarray, position: np.ndarray,
                  width: int = config.IMAGE_WIDTH, height: int = config.IMAGE_HEIGHT) -> "Camera":
        focal = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
        return Camera(focal, width, height, np.asarray(rotation, float), np.asarray(position, float))

    def project(self, points: np.ndarray) -> np.ndarray:
        """Base-frame points (N, 3) -> pixels (N, 2). Points behind the camera give NaN."""
        pts = np.atleast_2d(np.asarray(points, float))
        cam = (pts - self.position) @ self.rotation          # coordinates in the camera frame
        depth = -cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.width / 2.0 + self.focal_px * cam[:, 0] / depth
            v = self.height / 2.0 - self.focal_px * cam[:, 1] / depth
        out = np.column_stack([u, v])
        out[depth <= 0] = np.nan
        return out

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Pixels (N, 2) -> unit ray directions (N, 3) in the base frame."""
        px = np.atleast_2d(np.asarray(pixels, float))
        cam = np.column_stack([
            (px[:, 0] - self.width / 2.0) / self.focal_px,
            -(px[:, 1] - self.height / 2.0) / self.focal_px,
            -np.ones(len(px)),
        ])
        world = cam @ self.rotation.T
        return world / np.linalg.norm(world, axis=1, keepdims=True)

    def backproject_to_plane(self, pixels: np.ndarray, plane_z: float) -> np.ndarray:
        """Pixels (N, 2) -> base-frame points (N, 3) on the horizontal plane z = plane_z (NaN if parallel/behind)."""
        dirs = self.rays(pixels)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (plane_z - self.position[2]) / dirs[:, 2]
        pts = self.position + dirs * t[:, None]
        pts[~(t > 0)] = np.nan
        return pts


def rotation_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrist_camera(tool0_position: np.ndarray, tool0_rotation: np.ndarray) -> Camera:
    """The wrist camera given the `tool0` pose in the base frame (e.g. `Kinematics().tool0(q)`)."""
    r_mount = np.asarray(tool0_rotation, float) @ rotation_z(config.TOOL_MOUNT_YAW_RAD)
    position = np.asarray(tool0_position, float) + r_mount @ np.asarray(config.WRIST_POS_IN_MOUNT)
    rotation = r_mount @ rotation_from_xyaxes(config.WRIST_XYAXES_IN_MOUNT)
    return Camera.from_fovy(config.WRIST_FOVY_DEG, rotation, position)


def camera_from_mujoco(position: np.ndarray, xmat: np.ndarray, fovy_deg: float = config.WRIST_FOVY_DEG) -> Camera:
    """A camera from MuJoCo's `cam_xpos` / `cam_xmat` (e.g. `Kinematics().wrist_camera(q)`)."""
    return Camera.from_fovy(fovy_deg, np.asarray(xmat, float).reshape(3, 3), np.asarray(position, float))
