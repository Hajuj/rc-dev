"""The fingertip arc and the opening-for-gap fit match the embedded gripper model."""
from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.kit import KIT  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate  # noqa: E402
from policy.config import DEFAULT_PARAMS, ControllerParams  # noqa: E402
from policy.controller.bolt_clearance import BoltClearance  # noqa: E402
from policy.controller.pads import fingertip_depth, fingertip_low_point, opening_for_gap  # noqa: E402
from policy.controller.washer_place import washer_closure, washer_grasp, washer_opening  # noqa: E402
from policy.kinematics import Kinematics, Pose, down_rotation  # noqa: E402

MM = 1e-3


def _pads_in_tcp(model: BoltClearance, q: np.ndarray, opening: float) -> tuple[float, float]:
    """(gap between the pads' faces, depth of the lowest fingertip below the TCP) of the embedded model."""
    angle = (1.0 - opening) * model.gripper_range
    model.data.qpos[model.jaws] = (angle, angle, -angle) * 2
    model.data.qpos[:6] = q
    mujoco.mj_fwdPosition(model.model, model.data)
    site = model.model.site("gripperframe").id
    tcp, rot = model.data.site_xpos[site], model.data.site_xmat[site].reshape(3, 3)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    inner, depth = [], 0.0
    for geom in model.finger_pads:
        corners = model.data.geom_xpos[geom] + (signs * model.model.geom_size[geom]) @ \
            model.data.geom_xmat[geom].reshape(3, 3).T
        local = (corners - tcp) @ rot
        inner.append(float(np.min(np.abs(local[:, 1]))))
        depth = max(depth, float(local[:, 2].max()))
    return sum(inner), depth


@pytest.fixture(scope="module")
def gripper() -> tuple[BoltClearance, np.ndarray]:
    q = Kinematics().solve_ik(Pose(np.array([0.6, -0.3, TABLE_Z_M + 0.3]), down_rotation(0.0)), HOME_Q).q
    return BoltClearance(DEFAULT_PARAMS), q


@pytest.mark.parametrize("opening", [1.0, 0.8, 0.6, 0.5, 0.4, 0.35, 0.3, 0.2])
def test_pad_fit_matches_the_embedded_model(gripper, opening: float) -> None:
    model, q = gripper
    gap, depth = _pads_in_tcp(model, q, opening)
    assert abs(fingertip_depth(gap, DEFAULT_PARAMS) - depth) < 0.2 * MM
    assert abs(opening_for_gap(gap, DEFAULT_PARAMS) - opening) < 0.01


@pytest.mark.parametrize("kit_id", ["washer_m33", "washer_m20", "washer_m16"])
def test_washer_grasp_keeps_the_fingertips_off_the_table(gripper, kit_id: str) -> None:
    """Closed on the rim, the fingertips are above the table and below the washer's top face, whatever its size."""
    model, q = gripper
    kit = KIT[kit_id]
    part = PartEstimate("w", kit_id, (0.6, -0.3, TABLE_Z_M + 0.5 * kit.height * MM), (1.0, 0.0, 0.0, 0.0))
    grasp = washer_grasp(part, FixtureEstimate((0.5, 0.1, TABLE_Z_M), 0.0), DEFAULT_PARAMS)
    _, depth = _pads_in_tcp(model, q, opening_for_gap(kit.outer_diameter * MM, DEFAULT_PARAMS))
    fingertip = grasp.position[2] - depth - TABLE_Z_M
    assert 0.5 * MM < fingertip < 0.6 * kit.height * MM
    assert grasp.drop_m == pytest.approx(grasp.position[2] - TABLE_Z_M)


def test_washer_closure_slows_down_before_the_rim() -> None:
    params = ControllerParams(washer_close_steps=8, washer_release_steps=4)
    part = PartEstimate("w", "washer_m33", (0.6, -0.3, TABLE_Z_M), (1.0, 0.0, 0.0, 0.0))
    rim = KIT["washer_m33"].outer_diameter * MM
    closure = washer_closure(part, params)
    assert closure[0] == pytest.approx(opening_for_gap(rim + params.washer_preclose_margin_m, params))
    assert len(closure) == params.washer_preclose_steps + params.washer_close_steps
    assert all(b <= a for a, b in zip(closure, closure[1:]))
    assert closure[-1] < opening_for_gap(rim, params) < closure[0]
    slow = np.diff(closure[params.washer_preclose_steps:])
    assert np.max(np.abs(slow)) < 0.02                    # a fraction of the ~0.13 per step of a snap closure
    opening = washer_opening(part, params)
    assert len(opening) == 4 and all(b >= a for a, b in zip(opening, opening[1:]))
    assert washer_closure(part, DEFAULT_PARAMS) == [] or DEFAULT_PARAMS.washer_close_steps > 0


@pytest.mark.parametrize("tilt_rad", [0.0, 0.3, -0.3])
@pytest.mark.parametrize("gap_m", [0.016, 0.024, 0.060])
def test_fingertip_low_point_matches_the_embedded_model(gripper, tilt_rad: float, gap_m: float) -> None:
    """Lowest pad corner under a gripper tilted about its x axis, against the model's pad boxes."""
    model, _ = gripper
    kin = Kinematics()
    tilt = np.array([[1, 0, 0], [0, np.cos(tilt_rad), -np.sin(tilt_rad)], [0, np.sin(tilt_rad), np.cos(tilt_rad)]])
    rotation = down_rotation(0.4) @ tilt
    position = np.array([0.6, -0.3, TABLE_Z_M + 0.25])
    q = kin.solve_ik(Pose(position, rotation), HOME_Q).q
    angle = (1.0 - opening_for_gap(gap_m, DEFAULT_PARAMS)) * model.gripper_range
    model.data.qpos[model.jaws] = (angle, angle, -angle) * 2
    model.data.qpos[:6] = q
    mujoco.mj_fwdPosition(model.model, model.data)
    pads = model.finger_pads
    reach = np.sum(np.abs(model.data.geom_xmat[pads, 6:]) * model.model.geom_size[pads], axis=1)
    lowest = float(np.min(model.data.geom_xpos[pads, 2] - reach)) - float(kin.tcp(q).position[2])
    assert fingertip_low_point(rotation, gap_m, DEFAULT_PARAMS) == pytest.approx(lowest, abs=0.4 * MM)
