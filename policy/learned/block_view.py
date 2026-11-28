"""A washer lying on the fixture block's top face, found in a wrist frame by colour.

The scene reader knows parts on the table. After a washer is set over a bore (or dropped on the way) it lies on
the block, and the controller's check and retry need to know where. The block is cyan and its top face is at a
known height, the washer is grey: inside the top face's outline in the image, the largest grey blob of about the
washer's size is the washer, and its centre cast onto the top face's plane is its position.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, KIT, SEATS, SeatKind
from policy.common.types import FixtureEstimate
from policy.controller.grasp import fixture_point
from policy.perception.config import PART_SAT_MAX, PART_VAL_MIN

MM = 1e-3
BLOCK_X_MM, BLOCK_Y_MM = (-26.0, 125.0), (-115.0, 115.0)
RADIUS_TOLERANCE = 0.3          # accepted relative difference between the blob's radius and the washer's
POCKET_FIT_SLACK_MM = 1.0       # a washer up to this much wider than a pocket's across-flats still drops in
POCKET_CENTRE_TOL_MM = 6.0      # ... when its centre is this close to the pocket's
MIN_FILL = 0.35                 # grey share of the enclosing circle (a ring fills about two thirds)


def block_top_outline(camera: Any, fixture: FixtureEstimate) -> np.ndarray:
    """(4, 2) pixels of the block top face's corners."""
    corners = [fixture_point(fixture, x, y, FIXTURE_TOP_Z) for x, y in (
        (BLOCK_X_MM[0], BLOCK_Y_MM[0]), (BLOCK_X_MM[1], BLOCK_Y_MM[0]), (BLOCK_X_MM[1], BLOCK_Y_MM[1]),
        (BLOCK_X_MM[0], BLOCK_Y_MM[1]))]
    return camera.project(np.array(corners))


def washer_on_block(image_rgb: Any, camera: Any, fixture: FixtureEstimate,
                    kit_id: str = "washer_m33") -> tuple[float, float, float] | None:
    """Base-frame centre (x, y, z) of a washer lying on the block's top face, or None when none is seen."""
    import cv2

    kit = KIT.get(kit_id)
    image = np.asarray(image_rgb)
    if kit is None or image.ndim != 3:
        return None
    outline = block_top_outline(camera, fixture)
    if not np.isfinite(outline).all():
        return None
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(outline).astype(np.int32), 255)
    hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2HSV)
    grey = ((hsv[:, :, 1] <= PART_SAT_MAX) & (hsv[:, :, 2] >= PART_VAL_MIN) & (mask > 0)).astype(np.uint8)
    grey = cv2.morphologyEx(grey, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(grey, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    top_z = TABLE_Z_M + (FIXTURE_TOP_Z + 0.5 * kit.height) * MM
    best = None
    for contour in contours:
        (u, v), radius = cv2.minEnclosingCircle(contour)
        centre = camera.backproject_to_plane(np.array([[u, v]]), top_z)[0]
        edge = camera.backproject_to_plane(np.array([[u + radius, v]]), top_z)[0]
        if not (np.isfinite(centre).all() and np.isfinite(edge).all()) or radius < 2:
            continue
        radius_m = float(np.linalg.norm(edge - centre))
        expected = 0.5 * kit.outer_diameter * MM
        fill = cv2.contourArea(contour) / (math.pi * radius * radius)
        if abs(radius_m - expected) > RADIUS_TOLERANCE * expected or fill < MIN_FILL:
            continue
        error = abs(radius_m - expected)
        if best is None or error < best[0]:
            best = (error, centre)
    if best is None:
        return None
    x, y = float(best[1][0]), float(best[1][1])
    return x, y, TABLE_Z_M + _rest_height_mm(fixture, x, y, kit) * MM


def _rest_height_mm(fixture: FixtureEstimate, x: float, y: float, kit: Any) -> float:
    """Height of the washer's centre above the table: on the top face, or on the floor of a hex pocket wide
    enough to take it when it lies inside one (a washer dropped on the way to its bore can fall into a pocket)."""
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    dx, dy = (x - fixture.position[0]) / MM, (y - fixture.position[1]) / MM
    local = (c * dx + s * dy, -s * dx + c * dy)
    for seat in SEATS.values():
        slack = 0.5 * (seat.size - kit.outer_diameter)
        if seat.kind == SeatKind.HEX_POCKET and slack > -POCKET_FIT_SLACK_MM and \
                math.dist(local, seat.xy) < max(slack, 0.0) + POCKET_CENTRE_TOL_MM:
            return seat.floor_z + 0.5 * kit.height
    return FIXTURE_TOP_Z + 0.5 * kit.height
