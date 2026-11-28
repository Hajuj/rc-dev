"""Grip a nut that stands on one of its side flats, as it stands, across its two faces.

For the tray any resting pose counts, so such a nut need not be pushed over first: the push costs a hundred steps
and a second look, and a light nut slides along the table instead of toppling. The fingertips come down either
side of the nut's faces with their ends just above the table.
"""
from __future__ import annotations

import math

import numpy as np

from policy.common.kit import KitPart
from policy.common.types import PartEstimate
from policy.config import ControllerParams
from policy.controller.grasp import MM, GraspCandidate, quat_to_matrix
from policy.controller.pads import fingertip_depth


def nut_edge_grasp(part: PartEstimate, kit: KitPart, params: ControllerParams) -> GraspCandidate:
    """TCP pose over a nut on edge with the fingers opening along its (horizontal) axis."""
    axis = quat_to_matrix(part.orientation)[:, 2]
    axis_yaw = math.atan2(axis[1], axis[0])
    bottom = part.position[2] - 0.5 * kit.across_flats * MM
    drop = fingertip_depth(kit.height * MM, params) + params.nut_edge_tip_clearance_m
    position = np.array([part.position[0], part.position[1], bottom + drop])
    # TCP +y is the direction the fingers open in: 90 degrees ahead of the TCP heading.
    return GraspCandidate(position, (axis_yaw - math.pi / 2, axis_yaw + math.pi / 2), drop_m=drop)
