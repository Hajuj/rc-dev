import math

import numpy as np
import pytest

from policy.common.types import PartEstimate
from policy.controller.grasp import quat_to_matrix
from policy.kinematics import Pose
from policy.learned.held_pose import observe_held_bolt
from policy.learned.scene_reader import PartDetection
from policy.perception.camera import Camera


def test_held_pose_uses_image_at_lift_height_not_table_projection() -> None:
    bolt = PartEstimate("bolt", "bolt_m24x70", (0.5, 0.0, 0.03), (1.0, 0.0, 0.0, 0.0))
    pickup = Pose(np.array([0.5, 0.0, 0.14]), np.eye(3))
    lifted = Pose(np.array([0.5, 0.0, 0.44]), np.eye(3))
    camera = Camera.from_fovy(45, np.eye(3), np.array([0.4, 0.0, 0.6]))
    measured = np.array([0.507, 0.01, 0.33])
    yaw = math.radians(12)
    detection = PartDetection(bolt.part_id, "lying", 0.9, (0.7, 0.0, 0.03), yaw,
                              tuple(camera.project(measured)[0]))
    held = observe_held_bolt(bolt, pickup, lifted, camera, [detection])
    assert held is not None and held.track_id == bolt.track_id
    np.testing.assert_allclose(held.position, measured)
    np.testing.assert_allclose(quat_to_matrix(held.orientation)[:, 0], [math.cos(yaw), math.sin(yaw), 0.0])


@pytest.mark.parametrize(("offset", "yaw", "kit"), [
    (0.08, 0.0, "bolt_m24x70"), (0.0, math.pi, "bolt_m24x70"), (0.0, 0.0, "bolt_m30x100"),
])
def test_held_pose_rejects_unmatched_detections(offset, yaw, kit) -> None:
    bolt = PartEstimate("bolt", "bolt_m24x70", (0.5, 0.0, 0.03), (1.0, 0.0, 0.0, 0.0))
    pickup = Pose(np.array([0.5, 0.0, 0.14]), np.eye(3))
    lifted = Pose(np.array([0.5, 0.0, 0.44]), np.eye(3))
    camera = Camera.from_fovy(45, np.eye(3), np.array([0.4, 0.0, 0.6]))
    detection = PartDetection(kit, "lying", 0.9, bolt.position, yaw,
                              tuple(camera.project([0.5 + offset, 0.0, 0.33])[0]))
    assert observe_held_bolt(bolt, pickup, lifted, camera, [detection]) is None
