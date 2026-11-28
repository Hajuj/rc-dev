import cv2
import numpy as np
import pytest

from policy.common.config import TABLE_Z_M
from policy.common.kit import KIT
from policy.common.types import StartState
from policy.perception.camera import Camera, quat_wxyz_to_matrix
from policy.perception.parts_classify import classify_part


@pytest.fixture
def camera() -> Camera:
    return Camera.from_fovy(61.1, np.eye(3), np.array([0.10, -0.24, TABLE_Z_M + 0.20]))


def _blank() -> np.ndarray:
    return np.full((360, 640, 3), (52, 81, 102), dtype=np.uint8)


def _fill(image: np.ndarray, camera: Camera, vertices: np.ndarray, color: tuple[int, int, int]) -> None:
    pixels = np.rint(camera.project(vertices) - 0.5).astype(np.int32)
    cv2.fillConvexPoly(image, cv2.convexHull(pixels), color)


@pytest.mark.parametrize("part_id", ["washer_m12", "washer_m33"])
def test_classifies_offset_washer_by_metric_diameter(camera: Camera, part_id: str) -> None:
    image = _blank()
    color = (190, 188, 187)
    part = KIT[part_id]
    xy = np.array([0.093, -0.234])
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    z = TABLE_Z_M + part.height / 1000
    for diameter, fill in [(part.outer_diameter, color), (part.inner_diameter, (52, 81, 102))]:
        ring = xy + (diameter / 2000) * circle
        _fill(image, camera, np.column_stack((ring, np.full(len(ring), z))), fill)
    estimate = classify_part(image, camera, camera.position[:2])
    assert estimate.part_id == part_id
    assert estimate.start_state == StartState.FLAT
    np.testing.assert_allclose(estimate.position, [*xy, TABLE_Z_M + part.height / 2000], atol=0.002)


def _draw_lying_bolt(image: np.ndarray, camera: Camera, origin: np.ndarray, angle: float,
                    shaft_colour: tuple[int, int, int] = (186, 182, 183)) -> np.ndarray:
    direction = np.array([np.cos(angle), np.sin(angle), 0])
    across = np.array([-np.sin(angle), np.cos(angle), 0])
    up = np.array([0, 0, 1])
    for left, right, width, count, color in (
        (-0.0425, 0.0275, 0.012, 72, shaft_colour),
        (0.0275, 0.0425, 0.036 / np.sqrt(3), 6, (223, 218, 220)),
    ):
        turn = np.linspace(0, 2 * np.pi, count, endpoint=False)
        ring = width * (np.cos(turn)[:, None] * across + np.sin(turn)[:, None] * up)
        _fill(image, camera, origin + np.vstack((ring + left * direction, ring + right * direction)), color)
    return direction


def test_finds_bolt_body_origin_and_head_direction(camera: Camera) -> None:
    image = _blank()
    origin = np.array([0.107, -0.247, TABLE_Z_M + 0.018])
    direction = _draw_lying_bolt(image, camera, origin, 0.63)
    estimate = classify_part(image, camera, camera.position[:2])
    assert estimate.part_id == "bolt_m24x70"
    assert estimate.start_state == StartState.LYING
    assert np.linalg.norm(np.array(estimate.position) - origin) < 0.002
    assert quat_wxyz_to_matrix(estimate.orientation)[:, 0] @ direction > 0.99


def test_known_bolt_pose_recovers_a_shaded_shank(camera: Camera) -> None:
    origin = np.array([0.107, -0.247, TABLE_Z_M + 0.018])
    image = _blank()
    _draw_lying_bolt(image, camera, origin, 0.63, shaft_colour=(93, 105, 98))

    estimate = classify_part(image, camera, camera.position[:2], part_id="bolt_m24x70")

    assert estimate.part_id == "bolt_m24x70"
    assert estimate.start_state == StartState.LYING
    assert np.linalg.norm(np.array(estimate.position[:2]) - origin[:2]) < 0.002


@pytest.mark.parametrize("with_nearby_bolt", [False, True])
def test_distinguishes_small_hex_nut_from_round_washer(camera: Camera, with_nearby_bolt: bool) -> None:
    image = _blank()
    xy = np.array([0.096, -0.245])
    nut = KIT["nut_m16"]
    angles = np.arange(6) * (np.pi / 3) + 0.31
    outline = xy + nut.across_flats / (1000 * np.sqrt(3)) * np.column_stack((
        np.cos(angles), np.sin(angles)))
    top = TABLE_Z_M + nut.height / 1000
    vertices = np.vstack((
        np.column_stack((outline, np.full(6, TABLE_Z_M))),
        np.column_stack((outline, np.full(6, top))),
    ))
    _fill(image, camera, vertices, (200, 198, 197))
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    hole = xy + 0.007 * np.column_stack((np.cos(angles), np.sin(angles)))
    _fill(image, camera, np.column_stack((hole, np.full(len(hole), top))), (52, 81, 102))
    prior = camera.position[:2]
    if with_nearby_bolt:
        _draw_lying_bolt(image, camera, np.array([0.124, -0.245, TABLE_Z_M + 0.018]), np.pi / 2)
        prior = xy + np.array([0.013, 0])
    estimate = classify_part(image, camera, prior)
    assert estimate.part_id == nut.part_id
    assert estimate.start_state == StartState.FLAT
    np.testing.assert_allclose(estimate.position, [*xy, TABLE_Z_M + nut.height / 2000], atol=0.002)


def test_classifies_hex_nut_with_chamfered_shadowed_outline(camera: Camera) -> None:
    image = _blank()
    xy = np.array([0.096, -0.245])
    angles = np.arange(6) * (np.pi / 3) + 0.066
    corners = 0.0128 * np.column_stack((np.cos(angles), np.sin(angles)))
    following = np.roll(corners, -1, axis=0)
    outline = np.stack((0.97 * corners + 0.03 * following, 0.03 * corners + 0.97 * following), axis=1)
    outline = outline.reshape(-1, 2)
    z = TABLE_Z_M + 0.0114
    _fill(image, camera, np.column_stack((xy + outline, np.full(12, z))), (79, 79, 79))
    _fill(image, camera, np.column_stack((xy + 0.95 * outline, np.full(12, z))), (200, 198, 197))
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    hole = xy + 0.0076 * np.column_stack((np.cos(angles), np.sin(angles)))
    _fill(image, camera, np.column_stack((hole, np.full(len(hole), z))), (52, 81, 102))

    estimate = classify_part(image, camera, camera.position[:2])
    assert estimate.part_id == "nut_m16"
    assert estimate.start_state == StartState.FLAT


def test_blank_view_is_unresolved(camera: Camera) -> None:
    xy = tuple(camera.position[:2])
    estimate = classify_part(_blank(), camera, xy)
    assert estimate.part_id == ""
    assert estimate.start_state == StartState.UNKNOWN
    assert estimate.position[:2] == xy
    assert estimate.confidence == 0
