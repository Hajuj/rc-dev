"""Fixture pose (xy + yaw on the table) from one wrist image taken at a known arm pose.

Method:
1. Segment the lit cyan top face (cyan hue, then the brighter Otsu class); bore walls are shaded cyan,
   so each bore shows up as a solid hole in that mask (hex-pocket outlines are thin rings, dropped).
2. Through a bore opening the camera sees the lit far inner wall, which joins the top-face mask; only the
   rim's near side (towards the camera) is a true edge. So each bore centre is a fixed-radius circle fit
   to the near-side rim points back-projected onto the top-face plane (radius from `kit.py`).
3. Identify the bores (the largest hole is the biggest bore; the other two by the layout: the bores are
   on one line with the smallest in the middle) and fit a 2-D rigid transform to the kit layout.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import SEATS, FixtureSeat, SeatKind
from policy.common.types import FixtureEstimate

from . import config
from .camera import Camera

# Bores ordered by diameter, smallest first.
_BORES: list[FixtureSeat] = sorted((s for s in SEATS.values() if s.kind is SeatKind.HOLE), key=lambda s: s.size)
# OpenCV indexes pixel centres from 0; the camera model puts the top-left pixel's corner at 0.
_PIXEL_CENTRE = 0.5


@dataclass(frozen=True)
class HoleObservation:
    """A bore opening seen in the image (camera-model pixel coordinates)."""

    centroid_px: tuple[float, float]
    area_px: float
    boundary_px: np.ndarray      # (N, 2) rim edge points, half a pixel outside the hole's border pixels


def cyan_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of fixture-coloured pixels."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([config.CYAN_HUE_MIN, config.CYAN_SAT_MIN, config.CYAN_VAL_MIN], np.uint8)
    hi = np.array([config.CYAN_HUE_MAX, 255, 255], np.uint8)
    mask = cv2.inRange(hsv, lo, hi)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == biggest, 255, 0).astype(np.uint8)


def bright_top_face(bgr: np.ndarray) -> np.ndarray:
    """The lit top face: the brighter part (Otsu on V) of the largest cyan component."""
    region = _largest_component(cyan_mask(bgr)) > 0
    if not region.any():
        return np.zeros(bgr.shape[:2], np.uint8)
    value = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    threshold, _ = cv2.threshold(value[region].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _largest_component(((value > threshold) & region).astype(np.uint8) * 255)


def find_bore_holes(top_face: np.ndarray) -> list[HoleObservation]:
    """Solid holes enclosed by the top face, largest first."""
    contours, _ = cv2.findContours(top_face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(top_face)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    holes = cv2.bitwise_and(filled, cv2.bitwise_not(top_face))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(holes, connectivity=8)
    found: list[HoleObservation] = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < config.BORE_MIN_AREA_PX:
            continue
        hole = np.where(labels == i, 255, 0).astype(np.uint8)
        border, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        border_px = max(border, key=len).reshape(-1, 2).astype(float)
        if area / max(cv2.contourArea(cv2.convexHull(border_px.astype(np.float32))), 1.0) < config.BORE_MIN_SOLIDITY:
            continue
        centroid = np.asarray(centroids[i], float)
        outward = border_px - centroid
        outward /= np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1e-9)
        edge = border_px + _PIXEL_CENTRE * outward + _PIXEL_CENTRE
        found.append(HoleObservation(tuple(centroid + _PIXEL_CENTRE), area, edge))
    found.sort(key=lambda h: h.area_px, reverse=True)
    return found


def fit_circle_fixed_radius(points: np.ndarray, radius: float, start: np.ndarray) -> np.ndarray:
    """Centre of the circle of the given radius closest (least squares) to the 2-D points."""
    centre = np.asarray(start, float).copy()
    for _ in range(config.RIM_FIT_ITERATIONS):
        offset = points - centre
        dist = np.maximum(np.linalg.norm(offset, axis=1), 1e-9)
        residual = dist - radius
        jacobian = -offset / dist[:, None]
        step, *_ = np.linalg.lstsq(jacobian, -residual, rcond=None)
        centre += step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return centre


def bore_centre_on_plane(hole: HoleObservation, camera: Camera, plane_z: float, bore: FixtureSeat) -> np.ndarray | None:
    """Bore centre (base-frame xy) from the near-side rim, or None if the hole does not back-project."""
    radius = bore.size / 2000.0
    bias = config.BORE_RIM_BIAS_TOWARDS_CAMERA_M.get(bore.seat_id, 0.0)
    rim = camera.backproject_to_plane(hole.boundary_px, plane_z)[:, :2]
    centre0 = camera.backproject_to_plane(np.array([hole.centroid_px]), plane_z)[0, :2]
    if not (np.all(np.isfinite(rim)) and np.all(np.isfinite(centre0))):
        return None
    towards_camera = camera.position[:2] - centre0
    towards_camera /= max(float(np.linalg.norm(towards_camera)), 1e-9)
    near = rim[(rim - centre0) @ towards_camera > 0.0]
    if len(near) < config.RIM_MIN_POINTS:
        near = rim
    centre = fit_circle_fixed_radius(near, radius, centre0 - towards_camera * radius * 0.5)
    return centre - towards_camera * bias


def fit_rigid_2d(local_xy: np.ndarray, observed_xy: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares rotation + translation mapping local points onto observed ones.

    Returns (translation (2,), yaw rad, RMS residual m)."""
    lc, oc = local_xy.mean(axis=0), observed_xy.mean(axis=0)
    h = (local_xy - lc).T @ (observed_xy - oc)
    yaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    translation = oc - rot @ lc
    residual = observed_xy - (local_xy @ rot.T + translation)
    return translation, yaw, float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def _best_bore_fit(holes: list[HoleObservation], camera: Camera, plane_z: float) -> tuple[np.ndarray, float, float] | None:
    """Best (translation, yaw, rms) over hole triples: the largest hole of a triple is the biggest bore,
    the middle one along the line is the smallest bore."""
    small, medium, large = _BORES
    local = np.array([[s.xy[0], s.xy[1]] for s in (large, small, medium)]) / 1000.0
    candidates = holes[: config.BORE_MAX_CANDIDATES]
    centres = [{s.seat_id: bore_centre_on_plane(h, camera, plane_z, s) for s in _BORES}
               for h in candidates]
    best = None
    for i, big in enumerate(candidates):
        for j in range(len(candidates)):
            for k in range(len(candidates)):
                if len({i, j, k}) < 3 or big.area_px < max(candidates[j].area_px, candidates[k].area_px):
                    continue
                points = [centres[i][large.seat_id], centres[j][small.seat_id], centres[k][medium.seat_id]]
                if any(p is None for p in points):
                    continue
                fit = fit_rigid_2d(local, np.array(points))
                if best is None or fit[2] < best[2]:
                    best = fit
    return best


def estimate_fixture(bgr: np.ndarray, camera: Camera) -> FixtureEstimate | None:
    """Fixture pose from a calibrated view that sees the top face, or None when the bores are not all found."""
    holes = find_bore_holes(bright_top_face(bgr))
    if len(holes) < len(_BORES):
        return None
    fit = _best_bore_fit(holes, camera, TABLE_Z_M + config.FIXTURE_TOP_ABOVE_TABLE_M)
    if fit is None:
        return None
    translation, yaw, rms = fit
    confidence = max(0.0, 1.0 - rms / config.FIT_RMS_REJECT_M)
    if confidence <= 0.0:
        return None
    return FixtureEstimate(position=(float(translation[0]), float(translation[1]), TABLE_Z_M),
                           yaw=yaw, confidence=confidence)
