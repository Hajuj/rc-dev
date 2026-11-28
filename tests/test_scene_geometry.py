"""Scene-reader geometry (policy/learned/scene_geometry.py): pixel <-> base frame with the FK camera, the fixture
fit from keypoints, part poses in the controller's conventions."""
from __future__ import annotations

import math

import numpy as np
import pytest

from policy.common.config import HOME_Q, TABLE_Z_M
from policy.common.kit import KIT, SEATS
from policy.common.types import StartState
from policy.learned.scene_geometry import (
    FIXTURE_KEYPOINTS, angle_error, fit_fixture, fixture_keypoints_base, keypoint_heights, part_orientation,
    rest_height, robust_fit_fixture, standing_state, symmetry_order)


@pytest.fixture(scope="module")
def home_camera():
    pytest.importorskip("mujoco")
    from policy.kinematics import Kinematics
    from policy.perception.camera import camera_from_mujoco

    pose = Kinematics().wrist_camera(HOME_Q)
    return camera_from_mujoco(pose.position, pose.rotation)


def test_pixel_base_round_trip_with_fk_camera(home_camera):
    """A point at a known height, projected into the HOME wrist view and cast back onto its plane, returns."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        point = np.array([rng.uniform(0.35, 0.7), rng.uniform(-0.45, 0.25), TABLE_Z_M + rng.uniform(0.0, 0.12)])
        pixel = home_camera.project(point[None])
        back = home_camera.backproject_to_plane(pixel, point[2])[0]
        assert np.allclose(back, point, atol=1e-9)


def test_one_pixel_is_about_two_millimetres_at_home(home_camera):
    """The accuracy budget: a 1 px error at the image centre moves the table point by less than 3 mm."""
    a, b = home_camera.backproject_to_plane(np.array([[320.0, 180.0], [321.0, 180.0]]), TABLE_Z_M)
    assert 0.0005 < np.linalg.norm(a - b) < 0.003


def test_keypoints_cover_every_seat_at_the_top_face():
    assert set(SEATS) <= set(FIXTURE_KEYPOINTS)
    points = fixture_keypoints_base((0.6, 0.0), 0.0)
    assert points.shape == (len(FIXTURE_KEYPOINTS), 3)
    assert np.allclose(points[:, 2], keypoint_heights())
    seat = FIXTURE_KEYPOINTS.index("hex_m30")
    assert np.allclose(points[seat, :2], (0.6 + 0.07735, 0.0775))


@pytest.mark.parametrize("xy,yaw", [((0.56, 0.02), -1.34), ((0.61, -0.05), 0.4), ((0.5, 0.06), 2.9)])
def test_fixture_fit_recovers_the_pose(home_camera, xy, yaw):
    """Keypoints -> pixels in the wrist view -> back onto their known heights -> rigid fit = the pose."""
    points = fixture_keypoints_base(xy, yaw)
    pixels = home_camera.project(points)
    observed = np.array([home_camera.backproject_to_plane(px[None], z)[0, :2] for px, z in zip(pixels, points[:, 2])])
    (x, y), fitted_yaw, rms = fit_fixture(observed, FIXTURE_KEYPOINTS)
    assert math.dist((x, y), xy) < 1e-6 and abs(math.remainder(fitted_yaw - yaw, math.tau)) < 1e-6 and rms < 1e-6


def test_fixture_fit_with_a_subset_and_noise():
    rng = np.random.default_rng(1)
    points = fixture_keypoints_base((0.58, 0.01), -1.2)[:, :2]
    keep = [0, 2, 3, 5, 7]
    noisy = points[keep] + rng.normal(0, 0.0005, (len(keep), 2))
    (x, y), yaw, rms = fit_fixture(noisy, [FIXTURE_KEYPOINTS[i] for i in keep])
    assert math.dist((x, y), (0.58, 0.01)) < 0.0015 and abs(yaw + 1.2) < math.radians(0.6) and rms < 0.002


def test_robust_fit_drops_a_wrong_keypoint():
    points = fixture_keypoints_base((0.58, 0.01), -1.2)[:, :2].copy()
    points[4] += (0.03, -0.02)                      # one keypoint detected on the wrong feature
    (x, y), yaw, rms, used = robust_fit_fixture(points, FIXTURE_KEYPOINTS, [1.0] * len(points))
    assert used == len(points) - 1 and math.dist((x, y), (0.58, 0.01)) < 1e-6 and abs(yaw + 1.2) < 1e-6


def test_fit_needs_two_points():
    assert fit_fixture(np.zeros((1, 2)), FIXTURE_KEYPOINTS[:1]) is None
    assert fit_fixture(np.full((3, 2), np.nan), FIXTURE_KEYPOINTS[:3]) is None


def test_part_orientation_matches_the_controller_conventions():
    from policy.controller.grasp import classify_bolt, classify_nut, quat_to_matrix

    lying = quat_to_matrix(part_orientation("bolt_m24x70", "lying", 0.7))
    assert classify_bolt(lying[:, 0]) == StartState.LYING
    assert math.isclose(math.atan2(lying[1, 0], lying[0, 0]), 0.7, abs_tol=1e-9)
    # Engine scenes: a lying M24x70 rests with its head direction 4.89° above the horizontal.
    assert math.isclose(math.degrees(math.asin(lying[2, 0])), 4.89, abs_tol=0.1)
    upright = quat_to_matrix(part_orientation("bolt_m24x70", "on_head", 0.0))
    assert classify_bolt(upright[:, 0]) == StartState.ON_HEAD and upright[2, 0] < -0.999
    tilted = quat_to_matrix(part_orientation("bolt_m30x100", "on_head", -1.3, math.radians(30)))
    assert classify_bolt(tilted[:, 0]) == StartState.ON_HEAD
    assert math.isclose(math.atan2(tilted[1, 0], tilted[0, 0]), -1.3, abs_tol=1e-9)
    assert math.isclose(math.degrees(math.acos(-tilted[2, 0])), 30.0, abs_tol=1e-6)
    flat = quat_to_matrix(part_orientation("nut_m30", "flat", 0.3))
    assert classify_nut(flat) == StartState.FLAT and math.isclose(math.atan2(flat[1, 0], flat[0, 0]), 0.3, abs_tol=1e-9)
    edge = quat_to_matrix(part_orientation("nut_m30", "on_edge", 2.0))
    assert classify_nut(edge) == StartState.ON_EDGE
    assert math.isclose(math.atan2(edge[1, 2], edge[0, 2]), 2.0, abs_tol=1e-9)
    for rot in (lying, upright, tilted, flat, edge):
        assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-9) and math.isclose(np.linalg.det(rot), 1.0, abs_tol=1e-9)


def test_rest_heights_and_symmetry():
    assert math.isclose(rest_height("nut_m24", "flat"), 0.5 * KIT["nut_m24"].height * 1e-3)
    assert math.isclose(rest_height("nut_m24", "on_edge"), 0.018)
    assert math.isclose(rest_height("washer_m33", "flat"), 0.0025)
    assert math.isclose(rest_height("bolt_m30x100", "on_head"), 0.05935)
    # Engine scenes: an M30x100 leaning 30.3° on its head has its origin 62.7 mm above the table.
    assert abs(rest_height("bolt_m30x100", "on_head", math.radians(30.3)) - 0.0627) < 0.001
    assert (symmetry_order("nut_m24", "flat"), symmetry_order("nut_m24", "on_edge")) == (6, 2)
    assert (symmetry_order("bolt_m16x50", "lying"), symmetry_order("washer_m33", "flat")) == (1, 0)
    assert standing_state(0.2) == "on_head" and standing_state(0.7) == "leaning"
    assert math.isclose(angle_error(0.1, 0.1 + math.pi / 3, 6), 0.0, abs_tol=1e-9)
    assert math.isclose(angle_error(0.0, 0.2, 1), 0.2)
