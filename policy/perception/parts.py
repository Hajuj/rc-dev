"""Step-0 part detection: every grey part on the table, as a coarse base-frame position (B13a).

Parts are grey PLA (one shade per episode): low saturation and brighter than the wood table, the
dark gripper fingers and the shadows. Blobs are back-projected onto a plane at a typical part height,
then merged when closer than a part's size. Kind/size/start state need a close look (B13b), so
`part_id` stays "" and `start_state` UNKNOWN here.
"""
from __future__ import annotations

import cv2
import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.types import PartEstimate, StartState

from . import config
from .camera import Camera


def grey_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of unsaturated pixels clearly brighter than their local background.

    Local contrast (V minus a wide median of V) rejects wood-grain highlights, which are only slightly
    brighter than the table around them; grey PLA parts stand well above it under any room light."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    value = hsv[..., 2]
    background = cv2.medianBlur(value, config.PART_BACKGROUND_KERNEL_PX)
    contrast = value.astype(np.int16) - background.astype(np.int16)
    mask = ((hsv[..., 1] <= config.PART_SAT_MAX) & (value >= config.PART_VAL_MIN)
            & (contrast >= config.PART_CONTRAST_MIN)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.bitwise_and(mask, cv2.bitwise_not(gripper_mask(value)))


def gripper_mask(value: np.ndarray) -> np.ndarray:
    """The gripper in the wrist view: dark regions touching the bottom image edge, widened to cover
    the lighter finger pads and edge highlights (the camera is rigid on the gripper)."""
    dark = (value <= config.GRIPPER_VAL_MAX).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    bottom = set(np.unique(labels[-1, :]).tolist()) - {0}
    keep = np.isin(labels, [i for i in bottom if stats[i, cv2.CC_STAT_AREA] >= config.GRIPPER_MIN_AREA_PX])
    size = 2 * config.GRIPPER_MARGIN_PX + 1
    return cv2.dilate(keep.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))


def _blob_centres(mask: np.ndarray) -> list[tuple[np.ndarray, float]]:
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(np.asarray(centroids[i], float) + 0.5, float(stats[i, cv2.CC_STAT_AREA]))
            for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= config.PART_MIN_AREA_PX]


def _merge(points: np.ndarray, weights: np.ndarray, radius: float) -> list[np.ndarray]:
    """Greedy merge of nearby points (largest blob first), area-weighted."""
    order = np.argsort(-weights)
    used = np.zeros(len(points), bool)
    merged: list[np.ndarray] = []
    for i in order:
        if used[i]:
            continue
        near = (~used) & (np.linalg.norm(points - points[i], axis=1) < radius)
        used |= near
        merged.append(np.average(points[near], axis=0, weights=weights[near]))
    return merged


def detect_parts(bgr: np.ndarray, camera: Camera, step: int = 0) -> list[PartEstimate]:
    """Coarse positions of the grey parts seen by a calibrated camera (z = assumed part centre height)."""
    blobs = _blob_centres(grey_mask(bgr))
    if not blobs:
        return []
    plane_z = TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M
    pixels = np.array([c for c, _ in blobs])
    areas = np.array([a for _, a in blobs])
    points = camera.backproject_to_plane(pixels, plane_z)[:, :2]
    keep = np.all(np.isfinite(points), axis=1)
    centres = _merge(points[keep], areas[keep], config.PART_MERGE_RADIUS_M)
    return [PartEstimate(track_id=f"p{i}", part_id="", position=(float(c[0]), float(c[1]), plane_z),
                         orientation=(1.0, 0.0, 0.0, 0.0), start_state=StartState.UNKNOWN,
                         confidence=config.PART_STEP0_CONFIDENCE)
            for i, c in enumerate(centres)]
