"""Metric wrist-camera refinement for the last look before an insert or a grasp."""
from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from policy.common.kit import FIXTURE_TOP_Z, SEATS, FixtureSeat, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, Vec3

from . import config
from .camera import Camera, rotation_z
from .parts_classify import classify_part


@dataclass(frozen=True)
class SeatRefinement:
    """Top opening in base-frame metres, hex yaw in radians modulo 60°, and confidence in [0, 1]."""

    position: Vec3
    yaw: float | None
    confidence: float


def _valid_image(bgr: np.ndarray, camera: Camera) -> bool:
    return bgr is not None and bgr.shape == (camera.height, camera.width, 3) and bgr.dtype == np.uint8


def _rim(seat: FixtureSeat) -> tuple[np.ndarray, np.ndarray, float]:
    bore = seat.kind == SeatKind.HOLE
    sides = config.REFINE_BORE_FACETS if bore else 6
    chamfer = config.REFINE_BORE_CHAMFER_M if bore else config.REFINE_HEX_CHAMFER_M
    apothem = seat.size * 0.0005 + chamfer
    angles = (np.arange(sides) + 0.5) * (2 * np.pi / sides)
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    tangent = np.column_stack((-normals[:, 1], normals[:, 0]))
    # Sample within each flat; at a corner the direction of the chamfer's edge changes abruptly.
    fractions = np.linspace(-0.8, 0.8, 3 if bore else 12)
    offsets = fractions[:, None, None] * tangent * apothem * np.tan(np.pi / sides)
    return ((offsets + normals * apothem).reshape(-1, 2), np.tile(normals, (len(fractions), 1)), chamfer)


def _rectify(bgr: np.ndarray, camera: Camera, position: np.ndarray, radius: float) -> tuple[np.ndarray, float] | None:
    """View the top plane in metric coordinates so translation of the template stays linear."""
    resolution = config.REFINE_SEAT_WARP_M_PER_PX
    border = int(np.ceil(radius / resolution))
    plane = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float) * (border * resolution)
    xyz = np.column_stack((plane + position[:2], np.full(len(plane), position[2])))
    uv = camera.project(xyz) - 0.5
    if not np.isfinite(uv).all():
        return None
    size = 2 * border + 1
    transform = cv2.getPerspectiveTransform(uv.astype(np.float32), (plane / resolution + border).astype(np.float32))
    # Cyan's strongest channel is typically more sensitive to chamfer shading than grayscale.
    value = np.max(bgr, axis=2)
    warped = cv2.warpPerspective(value, transform, (size, size), borderValue=0)
    return cv2.GaussianBlur(warped, (3, 3), 0.65).astype(np.float32), float(border)


def _rim_scores(image: np.ndarray, border: float, translations: np.ndarray, rim: np.ndarray,
                normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    resolution = config.REFINE_SEAT_WARP_M_PER_PX
    pixels = (translations[:, None, :] + rim[None, :, :]) / resolution + border
    probe = normals * (config.REFINE_SEAT_EDGE_PROBE_M / resolution)
    inside = cv2.remap(image, (pixels - probe).astype(np.float32), None, cv2.INTER_LINEAR)
    outside = cv2.remap(image, (pixels + probe).astype(np.float32), None, cv2.INTER_LINEAR)
    contrast = np.abs(outside - inside)
    # The metal fingers, seam edges and severe shadows can contribute a few very strong outliers.
    scores = np.minimum(contrast, config.REFINE_SEAT_EDGE_CONTRAST_CAP).mean(axis=1)
    support = (contrast >= config.REFINE_SEAT_EDGE_MIN_CONTRAST).mean(axis=1)
    return scores, support


def _grid(radius: float, step: float) -> np.ndarray:
    count = int(round(radius / step))
    axis = np.arange(-count, count + 1) * step
    x, y = np.meshgrid(axis, axis)
    return np.column_stack((x.ravel(), y.ravel()))


_COARSE = _grid(config.REFINE_SEAT_SEARCH_M, config.REFINE_SEAT_COARSE_STEP_M)
_FINE = _grid(config.REFINE_SEAT_COARSE_STEP_M, config.REFINE_SEAT_FINE_STEP_M)
_RIMS = {seat_id: _rim(seat) for seat_id, seat in SEATS.items()}


def _seek(image: np.ndarray, border: float, translations: np.ndarray, yaws: np.ndarray,
          planes: tuple, normals: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    best = -np.inf
    centre, yaw, support = translations[0], yaws[0], 0.0
    grid = np.empty((len(yaws), len(translations)), dtype=np.float32)
    for i, candidate in enumerate(yaws):
        rot = rotation_z(candidate)[:2, :2]
        directions = normals @ rot.T
        scores, supports = 0.0, 0.0
        for rim, parallax, shift, weight in planes:
            score, support_mask = _rim_scores(image, border, translations * parallax + shift, rim @ rot.T, directions)
            scores += weight * score
            supports += weight * support_mask
        grid[i] = scores
        index = int(np.argmax(scores))
        if scores[index] > best:
            centre, yaw, support = translations[index], candidate, supports[index]
            best = scores[index]
    return centre, float(yaw), float(support), float(best - np.median(grid))


def refine_seat(bgr: np.ndarray, camera: Camera, seat_id: str,
                fixture_prior: FixtureEstimate) -> SeatRefinement | None:
    """Fit the seat opening and its hex orientation, returning None for an unreliable fit.

    The caller aims the calibrated wrist down at the prior seat position and supplies current FK.
    The fit aligns the top rim and the more strongly shaded pocket floor in their own planes.
    Confidence is the coarse peak's contrast above the grid median, divided by the contrast cap.
    """
    seat = SEATS.get(seat_id)
    if (seat is None or not _valid_image(bgr, camera)
            or not np.isfinite((*fixture_prior.position, fixture_prior.yaw)).all()):
        return None
    prior = np.asarray(fixture_prior.position, dtype=float).copy()
    prior[:2] += rotation_z(fixture_prior.yaw)[:2, :2] @ (np.asarray(seat.xy) * 0.001)
    prior[2] += FIXTURE_TOP_Z * 0.001
    rim, normals, chamfer = _RIMS[seat_id]
    radius = float(np.linalg.norm(rim, axis=1).max()) + 2 * config.REFINE_SEAT_SEARCH_M
    rectified = _rectify(bgr, camera, prior, radius)
    if rectified is None:
        return None
    image, border = rectified
    height = camera.position[2] - prior[2]
    if height <= 0:
        return None
    parallax = height / (height + seat.depth * 0.001)
    floor_rim = rim * (1 - chamfer / (seat.size * 0.0005 + chamfer))
    floor_weight, rim_weight = config.REFINE_SEAT_PLANE_WEIGHTS
    planes = ((floor_rim * parallax, parallax, (1 - parallax) * (camera.position[:2] - prior[:2]), floor_weight),
              (rim, 1.0, np.zeros(2), rim_weight))
    hex_pocket = seat.kind == SeatKind.HEX_POCKET
    coarse_range = config.REFINE_SEAT_YAW_SEARCH_DEG
    coarse_yaws = np.linspace(-coarse_range, coarse_range, config.REFINE_SEAT_COARSE_YAW_SAMPLES)
    yaws = fixture_prior.yaw + np.deg2rad(coarse_yaws if hex_pocket else np.zeros(1))
    coarse, yaw, _, sharpness = _seek(image, border, _COARSE, yaws, planes, normals)
    edge = config.REFINE_SEAT_SEARCH_M - config.REFINE_SEAT_COARSE_STEP_M
    if np.max(np.abs(coarse)) >= edge or sharpness < config.REFINE_SEAT_MIN_PEAK_SHARPNESS:
        return None
    fine_range = config.REFINE_SEAT_FINE_YAW_SEARCH_DEG
    fine_offsets = np.linspace(-fine_range, fine_range, config.REFINE_SEAT_FINE_YAW_SAMPLES)
    fine_yaws = yaw + np.deg2rad(fine_offsets if hex_pocket else np.zeros(1))
    fine, yaw, support, _ = _seek(image, border, coarse + _FINE, fine_yaws, planes, normals)
    if support < config.REFINE_SEAT_EDGE_MIN_SUPPORT:
        return None
    return SeatRefinement(
        (float(prior[0] + fine[0]), float(prior[1] + fine[1]), float(prior[2])),
        yaw if hex_pocket else None,
        float(np.clip(sharpness / config.REFINE_SEAT_EDGE_CONTRAST_CAP, 0.0, 1.0)),
    )


def refine_part(bgr: np.ndarray, camera: Camera, part_prior: PartEstimate) -> PartEstimate | None:
    """Fit the prior kit geometry near its coarse XY and preserve its track association.

    Position is the part body origin in base-frame metres. Low-confidence fits return None.
    """
    if part_prior.kit is None or not _valid_image(bgr, camera) or not np.isfinite(part_prior.position).all():
        return None
    estimate = classify_part(bgr, camera, part_prior.position[:2], part_id=part_prior.part_id)
    if not estimate.part_id:
        return None
    return replace(estimate, track_id=part_prior.track_id, in_seat=part_prior.in_seat)
