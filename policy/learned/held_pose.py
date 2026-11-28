"""Observe an in-hand bolt near its expected grasp transform, without projecting it onto the table."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from policy.common.types import PartEstimate
from policy.controller.grasp import quat_to_matrix
from policy.kinematics import Pose
from policy.learned.scene_geometry import _matrix_quat
from policy.learned.scene_reader import PartDetection
from policy.perception.camera import Camera, rotation_z

MAX_CENTER_SHIFT_M = 0.025
MAX_HEADING_SHIFT_RAD = math.radians(35)


def reframe_held_part(part: PartEstimate, measured: Pose, commanded: Pose) -> PartEstimate:
    rotation = commanded.rotation @ measured.rotation.T
    position = commanded.position + rotation @ (np.asarray(part.position) - measured.position)
    return replace(part, position=tuple(float(v) for v in position),
                   orientation=_matrix_quat(rotation @ quat_to_matrix(part.orientation)))


def observe_held_bolt(
    part: PartEstimate, pickup: Pose, lifted: Pose, camera: Camera, detections: Sequence[PartDetection],
) -> PartEstimate | None:
    relative = lifted.rotation @ pickup.rotation.T
    prior = lifted.position + relative @ (np.asarray(part.position) - pickup.position)
    rotation = relative @ quat_to_matrix(part.orientation)
    candidates: list[tuple[float, np.ndarray, PartDetection]] = []
    for detection in detections:
        if detection.kit_id != part.part_id:
            continue
        point = camera.backproject_to_plane(np.asarray([detection.pixel]), float(prior[2]))[0]
        error = float(np.linalg.norm(point - prior))
        if error <= MAX_CENTER_SHIFT_M:
            candidates.append((error, point, detection))
    if not candidates:
        return None
    _, point, detection = min(candidates, key=lambda c: c[0])
    axis = rotation[:, 0]
    if np.linalg.norm(axis[:2]) > 0.3:
        if detection.yaw is None:
            return None
        correction = math.remainder(detection.yaw - math.atan2(axis[1], axis[0]), math.tau)
        if abs(correction) > MAX_HEADING_SHIFT_RAD:
            return None
        rotation = rotation_z(correction) @ rotation
    return replace(part, position=tuple(float(x) for x in point), orientation=_matrix_quat(rotation),
                   confidence=detection.score)
