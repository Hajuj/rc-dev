"""A washer on the fixture block found by colour (policy/learned/block_view.py), on synthetic top-down frames."""
from __future__ import annotations

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("mujoco")

from policy.common.config import TABLE_Z_M  # noqa: E402
from policy.common.kit import FIXTURE_TOP_Z, KIT, SEATS  # noqa: E402
from policy.common.types import FixtureEstimate  # noqa: E402
from policy.controller.grasp import fixture_point  # noqa: E402
from policy.learned.block_view import block_top_outline, washer_on_block  # noqa: E402
from policy.perception.camera import Camera  # noqa: E402

FIXTURE = FixtureEstimate((0.60, -0.01, TABLE_Z_M), -1.38)
CYAN, GREY, WOOD = (69, 201, 242), (153, 156, 158), (70, 50, 40)      # RGB
MM = 1e-3


def _camera() -> Camera:
    """Straight down, 0.35 m above the block's top face, over its middle."""
    centre = fixture_point(FIXTURE, 50.0, 0.0, FIXTURE_TOP_Z)
    return Camera(305.0, 640, 360, np.eye(3), np.array([centre[0], centre[1], centre[2] + 0.35]))


def _frame(camera: Camera, washer_local_mm: tuple[float, float] | None, z_mm: float = FIXTURE_TOP_Z + 2.5) -> np.ndarray:
    image = np.full((360, 640, 3), WOOD, np.uint8)
    cv2.fillConvexPoly(image, np.round(block_top_outline(camera, FIXTURE)).astype(np.int32), CYAN)
    if washer_local_mm is not None:
        kit = KIT["washer_m33"]
        centre = fixture_point(FIXTURE, *washer_local_mm, z_mm)
        rim = centre + np.array([0.5 * kit.outer_diameter * MM, 0.0, 0.0])
        (u, v), (ur, vr) = camera.project(np.stack([centre, rim]))
        radius = math.hypot(ur - u, vr - v)
        cv2.circle(image, (round(u), round(v)), round(radius), GREY, -1, cv2.LINE_AA)
        cv2.circle(image, (round(u), round(v)), round(radius * kit.inner_diameter / kit.outer_diameter), CYAN, -1,
                   cv2.LINE_AA)
    return image


def test_empty_block_has_no_washer():
    camera = _camera()
    assert washer_on_block(_frame(camera, None), camera, FIXTURE) is None


@pytest.mark.parametrize("seat", ["bore_m16", "bore_m24", "bore_m30"])
def test_washer_over_a_bore_is_found_on_the_top_face(seat):
    camera = _camera()
    local = (SEATS[seat].xy[0] + 3.0, SEATS[seat].xy[1] - 4.0)             # a few millimetres off the bore
    found = washer_on_block(_frame(camera, local), camera, FIXTURE)
    truth = fixture_point(FIXTURE, *local, FIXTURE_TOP_Z + 2.5)
    assert found is not None and math.dist(found[:2], truth[:2]) < 0.0015
    assert math.isclose(found[2], truth[2], abs_tol=1e-9)


def test_washer_in_a_wide_pocket_rests_on_the_pocket_floor():
    camera = _camera()
    pocket = SEATS["hex_m36"]
    found = washer_on_block(_frame(camera, pocket.xy, pocket.floor_z + 2.5), camera, FIXTURE)
    assert found is not None and math.isclose(found[2], TABLE_Z_M + (pocket.floor_z + 2.5) * MM, abs_tol=1e-9)


def test_small_grey_specks_and_bad_frames_are_ignored():
    camera = _camera()
    image = _frame(camera, None)
    u, v = camera.project(fixture_point(FIXTURE, 60.0, 40.0, FIXTURE_TOP_Z)[None])[0]
    cv2.circle(image, (round(u), round(v)), 6, GREY, -1)                    # far smaller than a washer
    assert washer_on_block(image, camera, FIXTURE) is None
    assert washer_on_block(np.zeros((4, 4)), camera, FIXTURE) is None
    assert washer_on_block(image, camera, FIXTURE, "no_such_part") is None
