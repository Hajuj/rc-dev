from __future__ import annotations

from dataclasses import asdict

import cv2
import numpy as np
import pytest

from policy.common.config import TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, KIT, SEATS, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, StartState
from policy.perception import config
from policy.perception.camera import Camera, rotation_z
from policy.perception.refine import refine_part, refine_seat
from tools.train.perception.eval_refine import evaluate_row


def _fill(image, camera, xy, z, offsets, colour):
    points = camera.project(np.column_stack((xy + offsets, np.full(len(offsets), z))))
    cv2.fillConvexPoly(image, np.rint((points - 0.5) * 16).astype(np.int32), colour, shift=4)


def _seat_view(seat_id):
    seat = SEATS[seat_id]
    yaw = np.deg2rad(-33)
    origin = np.array([0.58, -0.07])
    turn = rotation_z(yaw)[:2, :2]
    centre = origin + turn @ (np.array(seat.xy) * 0.001)
    top = TABLE_Z_M + FIXTURE_TOP_Z * 0.001
    position = np.r_[centre + [0.016, -0.008], top + 0.22]
    camera = Camera.from_fovy(61.1, rotation_z(0.63), position)

    image = np.empty((camera.height, camera.width, 3), dtype=np.uint8)
    image[:] = (245, 215, 80)
    is_bore = seat.kind == SeatKind.HOLE
    sides = 24 if is_bore else 6
    theta = np.arange(sides) * (2 * np.pi / sides)
    vertices = np.column_stack((np.cos(theta), np.sin(theta))) @ turn.T / np.cos(np.pi / sides)
    apothem = seat.size * 0.0005
    chamfer = 0.008 if is_bore else 0.004
    _fill(image, camera, centre, top, vertices * (apothem + chamfer), (217, 186, 70))
    _fill(image, camera, centre, top - chamfer, vertices * apothem, (115, 97, 38))
    _fill(image, camera, centre, top - seat.depth * 0.001, vertices * apothem, (190, 160, 60))
    return image, camera, centre, top, origin, yaw


@pytest.mark.parametrize("seat_id", SEATS)
def test_seat_refinement_recovers_centre_with_perturbed_fixture_prior(seat_id):
    image, camera, centre, top, origin, yaw = _seat_view(seat_id)
    prior = FixtureEstimate((origin[0] + 0.005, origin[1] - 0.005, TABLE_Z_M), yaw + np.deg2rad(3))

    refined = refine_seat(image, camera, seat_id, prior)

    assert refined is not None
    assert refined.position[2] == pytest.approx(top)
    assert np.linalg.norm(refined.position[:2] - centre) < 0.001
    assert 0.0 < refined.confidence <= 1.0
    if SEATS[seat_id].kind == SeatKind.HEX_POCKET:
        assert refined.yaw == pytest.approx(yaw, abs=np.deg2rad(2))
    else:
        assert refined.yaw is None


def test_seat_refinement_rejects_coarse_peak_near_grid_boundary():
    seat_id = "hex_m36"
    image, camera, _, _, origin, yaw = _seat_view(seat_id)
    edge = config.REFINE_SEAT_SEARCH_M - config.REFINE_SEAT_COARSE_STEP_M
    outside = FixtureEstimate((origin[0] - edge, origin[1], TABLE_Z_M), yaw)
    inside = FixtureEstimate((origin[0] - edge + 0.002, origin[1], TABLE_Z_M), yaw)

    assert refine_seat(image, camera, seat_id, inside) is not None
    assert refine_seat(image, camera, seat_id, outside) is None


def test_seat_refinement_rejects_unprominent_peak(monkeypatch):
    seat_id = "bore_m24"
    _, camera, _, _, origin, yaw = _seat_view(seat_id)
    prior = FixtureEstimate((*origin, TABLE_Z_M), yaw)
    # Texture alone can satisfy the edge support check without a distinct rim.
    noise = np.random.default_rng(17).normal(200, 8, (camera.height, camera.width))
    image = np.repeat(noise.astype(np.uint8)[..., None], 3, axis=2)

    assert refine_seat(image, camera, seat_id, prior) is None
    monkeypatch.setattr(config, "REFINE_SEAT_MIN_PEAK_SHARPNESS", 0.0)
    assert refine_seat(image, camera, seat_id, prior) is not None


def test_seat_refinement_rejects_view_without_a_rim():
    prior = FixtureEstimate((0.6, 0.2, TABLE_Z_M), 0.0)
    camera = Camera.from_fovy(61.1, np.eye(3), np.array([0.6, 0.2, 0.20]))
    image = np.full((camera.height, camera.width, 3), 200, dtype=np.uint8)

    assert refine_seat(image, camera, "hex_m36", prior) is None
    assert refine_seat(image, camera, "tray", prior) is None


def test_replay_drops_measurements_when_hex_fit_is_rejected():
    seat_id = "hex_m36"
    image, camera, centre, _, origin, yaw = _seat_view(seat_id)
    _, jpeg = cv2.imencode(".jpg", np.full_like(image, 200))
    row = {
        "kind": "seat", "name": seat_id, "xy": centre.tolist(), "fovy": 61.1,
        "camera_position": camera.position.tolist(), "camera_rotation": camera.rotation.tolist(),
        "prior": asdict(FixtureEstimate((*origin, TABLE_Z_M), yaw)), "hex_yaw_rad": yaw,
        "error_mm": 0.5, "confidence": 0.4, "refined_yaw_rad": yaw, "yaw_error_deg": 0.0,
    }

    replayed = evaluate_row(row, jpeg.tobytes())

    assert replayed["error_mm"] is None
    assert replayed["hex_yaw_rad"] == yaw
    assert {"confidence", "refined_yaw_rad", "yaw_error_deg"}.isdisjoint(replayed)
    assert row["confidence"] == 0.4


def test_part_refinement_preserves_track_and_fits_washer_origin():
    kit = KIT["washer_m33"]
    centre = np.array([0.49, 0.19])
    camera = Camera.from_fovy(61.1, rotation_z(0.72), np.r_[centre + [0.010, 0], TABLE_Z_M + 0.20])
    image = np.full((camera.height, camera.width, 3), (55, 72, 83), dtype=np.uint8)
    angles = np.arange(120) * (2 * np.pi / 120)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    _fill(image, camera, centre, TABLE_Z_M, circle * kit.outer_diameter * 0.0005, (200, 200, 200))
    _fill(image, camera, centre, TABLE_Z_M + kit.height * 0.001,
          circle * kit.outer_diameter * 0.0005, (200, 200, 200))
    _fill(image, camera, centre, TABLE_Z_M, circle * kit.inner_diameter * 0.0005, (55, 72, 83))
    prior = PartEstimate("tracked-washer", kit.part_id, (*tuple(centre + [0.01, 0]), TABLE_Z_M), (1, 0, 0, 0))

    refined = refine_part(image, camera, prior)

    assert refined is not None
    assert refined.track_id == prior.track_id
    assert refined.part_id == prior.part_id
    assert refined.start_state == StartState.FLAT
    assert np.linalg.norm(refined.position[:2] - centre) < 0.001
    assert refine_part(image[:, :100], camera, prior) is None
    assert refine_part(np.zeros_like(image), camera, prior) is None
