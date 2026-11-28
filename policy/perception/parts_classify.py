"""Recover a kit part's metric pose from a top-down wrist close look."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from policy.common.config import TABLE_Z_M
from policy.common.kit import KIT, KitPart, PartKind
from policy.common.types import PartEstimate, StartState

from .camera import Camera
from .config import REFINE_PART_METAL_CONFIDENCE, REFINE_PART_METAL_MASKS, REFINE_PART_SHORTLIST

_MAX_PRIOR_ERROR_MM = 35
_MIN_BLOB_AREA_PX = 140
_MAX_BRIGHT_SATURATION = 57
_MIN_BRIGHT_VALUE = 137
_SHADOW_THRESHOLDS = ((21, 75), (18, 55), (24, 62))
_MAX_COOL_SATURATION = 24
_MIN_COOL_VALUE = 55
_MAX_RED_MINUS_BLUE = 3
_MIN_IOU = 0.63
_STRONG_IOU = 0.94
_TIP_BALANCE_PENALTY = 0.025
_YAW_STEP_DEG = 10
_SUPPORT_COUNT = 24
_FIT_SHORTLIST = 5
_LEAN_TILT_GRID_DEG = (17, 24, 31, 38, 45, 52, 59, 66, 73)
_LEAN_TILT_BOUNDS_DEG = (12, 78)
_RING_SAMPLES = 24
_NUT_BORE_FRACTION = 0.88
_HEX_SUPPORT_RANGE = (0.010, 0.020)
_ROUND_HEX_PENALTY = 0.10
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class _Shape:
    part: KitPart
    state: StartState
    solids: tuple[np.ndarray, ...]
    bore: tuple[np.ndarray, ...]
    tilts: tuple[float, ...]
    yaw_period: int


_Projection = tuple[_Shape, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
_Foreground = tuple[np.ndarray, np.ndarray]


def _rings(radius: float, levels: tuple[float, ...], samples: int, axis: int,
           phase: float = 0.0) -> tuple[np.ndarray, ...]:
    angle = np.arange(samples) * (2 * np.pi / samples) + phase
    ring = radius * np.column_stack((np.cos(angle), np.sin(angle)))
    return tuple(np.roll(np.column_stack((np.full(samples, z), ring)), axis, axis=1) for z in levels)


def _shapes() -> tuple[_Shape, ...]:
    shapes = []
    for part in KIT.values():
        if part.kind == PartKind.BOLT:
            end = (part.length + part.height) / 2
            bearing = end - part.height
            head = np.concatenate(_rings(part.across_flats / np.sqrt(3), (bearing, end), 6, 0))
            shaft_r = part.shank_diameter / 2
            shaft = np.concatenate(_rings(shaft_r, (-end, bearing), _RING_SAMPLES, 0))
            for state, tilt, period in (
                (StartState.LYING, (90,), 360),
                (StartState.ON_HEAD, (0,), 60),
                (StartState.LEANING, _LEAN_TILT_GRID_DEG, 360),
                (StartState.HEAD_UP, (180,), 60),
            ):
                shapes.append(_Shape(part, state, (head, shaft), (), tilt, period))
        else:
            nut = part.kind == PartKind.NUT
            radius = part.across_flats / np.sqrt(3) if nut else part.outer_diameter / 2
            levels = (-part.height / 2, part.height / 2)
            phase = np.pi / 6 if nut else 0.0
            outer = np.concatenate(_rings(radius, levels, 6 if nut else _RING_SAMPLES, 2, phase))
            # Internal threads narrow the opening below the nominal metric diameter.
            diameter = part.metric * _NUT_BORE_FRACTION if nut else part.inner_diameter
            hole = _rings(diameter / 2, levels, _RING_SAMPLES, 2)
            shapes.append(_Shape(part, StartState.FLAT, (outer,), hole, (0,), 60 if nut else 1))
            if nut:
                shapes.append(_Shape(part, StartState.ON_EDGE, (outer,), hole, (90,), 180))
    return tuple(shapes)


def _angles(shape: _Shape, yaw: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    yaw, tilt = np.broadcast_arrays(yaw, tilt)
    if shape.part.kind == PartKind.BOLT:
        return Rotation.from_euler("ZY", np.column_stack((yaw.ravel(), (90 - tilt).ravel())),
                                   degrees=True).as_matrix()
    if shape.state == StartState.ON_EDGE:
        # Turn a hex flat downward before rolling onto its side.
        euler = np.column_stack((yaw.ravel(), tilt.ravel(), np.full(yaw.size, 30.0)))
        return Rotation.from_euler("ZXZ", euler, degrees=True).as_matrix()
    return Rotation.from_euler("ZX", np.column_stack((yaw.ravel(), tilt.ravel())), degrees=True).as_matrix()


def _world_points(vertices: np.ndarray, rotation: np.ndarray, delta: np.ndarray,
                  origin_mm: np.ndarray) -> np.ndarray:
    offsets = vertices @ rotation.swapaxes(-1, -2)
    return offsets + np.column_stack((
        np.broadcast_to(origin_mm[:2] + delta, (len(rotation), 2)),
        TABLE_Z_M * 1000 - offsets[..., 2].min(axis=1),
    ))[:, None, :]


def _project(points_mm: np.ndarray, camera: Camera) -> np.ndarray:
    pixels = camera.project(points_mm.reshape(-1, 3) * 0.001).reshape(*points_mm.shape[:-1], 2)
    return pixels


def _support(points: np.ndarray) -> np.ndarray:
    return (points @ _DIRECTIONS.T).max(axis=-2)


def _grid(shape: _Shape) -> tuple[np.ndarray, np.ndarray]:
    yaws, tilts = np.meshgrid(np.arange(0, shape.yaw_period, _YAW_STEP_DEG), shape.tilts)
    return np.column_stack((yaws.ravel(), tilts.ravel())), _angles(shape, yaws, tilts)


_DIRECTIONS = _rings(1, (0,), _SUPPORT_COUNT, 0)[0][:, 1:]
_SUPPORT_TRANSLATION = np.linalg.pinv(_DIRECTIONS.T)
_SHAPES = _shapes()
_BANK = tuple((shape, *_grid(shape), np.concatenate(shape.solids)) for shape in _SHAPES)


def _foreground(mask: np.ndarray, pixel: np.ndarray) -> _Foreground | None:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    candidates = np.arange(1, count)
    areas = stats[candidates, cv2.CC_STAT_AREA]
    candidates = candidates[(areas >= _MIN_BLOB_AREA_PX) & (areas < mask.size / 3)]
    if not len(candidates):
        return None
    distance = np.linalg.norm(centres[candidates] + 0.5 - pixel, axis=1)
    chosen = candidates[np.argmin(distance)]
    target = (labels == chosen).astype(np.uint8)
    contours, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    return target, contour[:, 0, :].astype(float) + 0.5


def _project_bank(camera: Camera, origin_mm: np.ndarray, part_id: str = "") -> Iterator[_Projection]:
    for shape, angles, rotation, vertices in _BANK:
        if part_id and shape.part.part_id != part_id:
            continue
        points = _world_points(vertices, rotation, np.zeros(2), origin_mm)
        uv = _project(points, camera)
        if not np.isfinite(uv).all():
            continue
        yield shape, angles, vertices, _support(uv), np.mean(uv, axis=1), np.mean(points[..., 2], axis=1)


def _screen(camera: Camera, observed: np.ndarray, projections: Iterable[_Projection]) -> list[tuple]:
    shortlisted = []
    for shape, angles, vertices, support, centre, height_mm in projections:
        residual = observed - support
        shifts_px = residual @ _SUPPORT_TRANSLATION
        error = np.mean((residual - shifts_px @ _DIRECTIONS.T) ** 2, axis=1)
        rays = camera.rays(centre)
        shifted = camera.rays(centre + shifts_px)
        offsets = (shifted[:, :2] / shifted[:, 2, None] - rays[:, :2] / rays[:, 2, None]) * (
            (height_mm * 0.001 - camera.position[2]) * 1000)[:, None]
        error += np.maximum(0, np.linalg.norm(offsets, axis=1) - _MAX_PRIOR_ERROR_MM) ** 2
        best = int(np.argmin(error))
        shortlisted.append((float(error[best]), shape, vertices, angles[best], offsets[best]))
    return sorted(shortlisted, key=lambda row: row[0])[:_FIT_SHORTLIST]


def _refine(shape: _Shape, vertices: np.ndarray, angles: np.ndarray, offset: np.ndarray,
            camera: Camera, origin_mm: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lean = shape.state == StartState.LEANING

    def predict(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tilt = params[3] if lean else angles[1]
        rotation = _angles(shape, np.asarray(params[2]), np.asarray(tilt))
        return _world_points(vertices, rotation, params[:2], origin_mm)[0], rotation[0]

    def residual(params: np.ndarray) -> np.ndarray:
        points, _ = predict(params)
        return _support(camera.project(points * 0.001)) - observed

    xy_bounds = np.array([_MAX_PRIOR_ERROR_MM, _MAX_PRIOR_ERROR_MM])
    lower = np.r_[-xy_bounds, -np.inf]
    upper = np.r_[xy_bounds, np.inf]
    initial = np.r_[np.clip(offset, -xy_bounds, xy_bounds), angles[0]]
    if lean:
        lower, upper = np.r_[lower, _LEAN_TILT_BOUNDS_DEG[0]], np.r_[upper, _LEAN_TILT_BOUNDS_DEG[1]]
        initial = np.r_[initial, angles[1]]
    best = least_squares(residual, initial, bounds=(lower, upper), max_nfev=18, diff_step=0.001)
    points, rotation = predict(best.x)
    position_mm = points[0] - rotation @ vertices[0]
    return position_mm * 0.001, rotation


def _silhouette(shape: _Shape, camera: Camera, pos: np.ndarray, rot: np.ndarray,
                target: np.ndarray, filled_target: np.ndarray) -> float:
    # Subpixel rasterization avoids size-dependent rounding when comparing small washers and nuts.
    subpixel = 4
    scale = 1 << subpixel

    def polygon(vertices: np.ndarray) -> np.ndarray:
        uv = camera.project(vertices @ rot.T * 0.001 + pos)
        return cv2.convexHull(np.rint((uv - 0.5) * scale).astype(np.int32))

    mask = np.zeros_like(target)
    for solid in shape.solids:
        cv2.fillConvexPoly(mask, polygon(solid), 1, shift=subpixel)
    outer_iou = cv2.countNonZero(mask & filled_target) / cv2.countNonZero(mask | filled_target)
    if shape.bore:
        overlap, hole = cv2.intersectConvexConvex(*(polygon(r).astype(np.float32) for r in shape.bore))
        if overlap > 0 and hole is not None:
            cv2.fillConvexPoly(mask, np.rint(hole).astype(np.int32), 0, shift=subpixel)
    rim_iou = cv2.countNonZero(mask & target) / cv2.countNonZero(mask | target)
    # The outline is more stable than the inside of a bore or a self-shadowed thread.
    return 0.6 * outer_iou + 0.4 * rim_iou


def _fit(foreground: _Foreground, camera: Camera,
         prior: np.ndarray, best: PartEstimate) -> PartEstimate:
    target, contour = foreground
    filled = target.copy()
    cv2.fillPoly(filled, [np.rint(contour - 0.5).astype(np.int32)], 1)
    observed = _support(contour)
    origin_mm = prior * 1000
    # Sixfold support survives chamfers and shadows that change the apparent corner count.
    spectrum = np.abs(np.fft.rfft(observed))
    hex_strength = np.interp(spectrum[6] / spectrum[0], _HEX_SUPPORT_RANGE, (0.0, 1.0))
    extent = np.linalg.norm(np.ptp(contour, axis=0))
    for error, shape, vertices, angles, offset in _screen(camera, observed, _project_bank(camera, origin_mm)):
        pos, rot = _refine(shape, vertices, angles, offset, camera, origin_mm, observed)
        score = _silhouette(shape, camera, pos, rot, target, filled)
        score -= 0.5 * np.sqrt(error) / extent
        score -= 0.003 * max(0.0, np.linalg.norm(pos[:2] * 1000 - origin_mm) - 15)
        if shape.part.kind == PartKind.WASHER:
            score -= _ROUND_HEX_PENALTY * hex_strength
        if shape.state == StartState.HEAD_UP:
            # A top view can hide the shaft completely; prefer the more stable support when tied.
            score -= _TIP_BALANCE_PENALTY
        if score >= _MIN_IOU and score > best.confidence:
            quat = Rotation.from_matrix(rot).as_quat(scalar_first=True)
            best = PartEstimate("", shape.part.part_id, tuple(pos.tolist()), tuple(quat.tolist()),
                                shape.state, score)
    return best


def _rank_known(foregrounds: Iterable[_Foreground], camera: Camera, origin_mm: np.ndarray,
                projections: tuple[_Projection, ...]) -> list[tuple]:
    candidates = []
    for target, contour in foregrounds:
        filled = target.copy()
        cv2.fillPoly(filled, [np.rint(contour - 0.5).astype(np.int32)], 1)
        observed = _support(contour)
        extent = np.linalg.norm(np.ptp(contour, axis=0))
        for error, shape, vertices, angles, offset in _screen(camera, observed, projections):
            rotation = _angles(shape, np.asarray(angles[0]), np.asarray(angles[1]))
            points = _world_points(vertices, rotation, offset, origin_mm)[0]
            pos = (points[0] - rotation[0] @ vertices[0]) * 0.001
            penalty = 0.5 * np.sqrt(error) / extent
            if shape.state == StartState.HEAD_UP:
                penalty += _TIP_BALANCE_PENALTY
            score = _silhouette(shape, camera, pos, rotation[0], target, filled) - penalty
            candidates.append((score, shape, vertices, angles, offset, observed, target, filled, penalty))
    return candidates


def _fit_known(candidates: list[tuple], camera: Camera, origin_mm: np.ndarray,
               best: PartEstimate, part_id: str) -> PartEstimate:
    for _, shape, vertices, angles, offset, observed, target, filled, penalty in sorted(
            candidates, key=lambda row: row[0], reverse=True)[:REFINE_PART_SHORTLIST]:
        pos, rot = _refine(shape, vertices, angles, offset, camera, origin_mm, observed)
        score = _silhouette(shape, camera, pos, rot, target, filled) - penalty
        if score >= _MIN_IOU and score > best.confidence:
            quat = Rotation.from_matrix(rot).as_quat(scalar_first=True)
            best = PartEstimate("", part_id, tuple(pos.tolist()), tuple(quat.tolist()), shape.state, score)
    return best


def _foregrounds(masks: Iterable[np.ndarray], pixel: np.ndarray) -> Iterator[_Foreground]:
    previous = None
    for mask in masks:
        foreground = _foreground(mask.astype(np.uint8), pixel)
        if foreground is not None and (previous is None or not np.array_equal(previous, foreground[0])):
            previous = foreground[0]
            yield foreground


def classify_part(bgr: np.ndarray, camera: Camera, xy: tuple[float, float] | np.ndarray,
                  *, part_id: str = "") -> PartEstimate:
    """Classify the part near base-frame `xy` and return its body origin and WXYZ rotation.

    The image is BGR and the wrist should look down from roughly 20 cm above the table. The
    returned track ID is empty: the caller owns association with the original detection.
    A poor silhouette match returns an unresolved estimate at the supplied prior. Rotation
    around a round part or between equivalent hex flats is only observable up to symmetry.
    If a kit ID is supplied, only geometries for that part are considered.
    """
    prior = np.asarray(xy, dtype=float)
    fallback = PartEstimate("", "", (float(prior[0]), float(prior[1]), TABLE_Z_M),
                            _IDENTITY_QUAT, confidence=0.0)
    if (
        bgr is None or bgr.shape != (camera.height, camera.width, 3) or bgr.dtype != np.uint8
        or not np.isfinite(prior).all()
    ):
        return fallback
    pixel = camera.project(np.r_[prior, TABLE_Z_M])[0]
    if not np.all(np.isfinite(pixel)):
        return fallback
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, value = hsv[..., 1], hsv[..., 2]
    bright = (sat <= _MAX_BRIGHT_SATURATION) & (value >= _MIN_BRIGHT_VALUE)
    red_minus_blue = bgr[..., 2].astype(np.int16) - bgr[..., 0]
    cool_shadow = ((sat <= _MAX_COOL_SATURATION) & (value >= _MIN_COOL_VALUE)
                   & (red_minus_blue <= _MAX_RED_MINUS_BLUE))
    best = fallback
    masks = (bright, bright | cool_shadow,
             *(bright | ((sat <= s) & (value >= v)) for s, v in _SHADOW_THRESHOLDS))
    if part_id:
        origin_mm = prior * 1000
        projections = tuple(_project_bank(camera, origin_mm, part_id))
        candidates = _rank_known(_foregrounds(masks, pixel), camera, origin_mm, projections)
        # The known silhouette rejects other regions admitted by wider masks for a shaded shank.
        if max((row[0] for row in candidates), default=0.0) < REFINE_PART_METAL_CONFIDENCE:
            metal = (bright | ((sat <= s) & (value >= v)) for s, v in REFINE_PART_METAL_MASKS)
            candidates.extend(_rank_known(_foregrounds(metal, pixel), camera, origin_mm, projections))
        return _fit_known(candidates, camera, origin_mm, best, part_id)
    for foreground in _foregrounds(masks, pixel):
        best = _fit(foreground, camera, prior, best)
        if best.confidence >= _STRONG_IOU:
            break
    return best
