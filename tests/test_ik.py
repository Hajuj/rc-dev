"""B05: IK round-trip, IK branch choice with arm/table clearance at every seat, and look poses."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import ELBOW_INDEX, ELBOW_LIMIT_RAD, HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.kit import FIXTURE_TOP_Z, SEATS, TRAY_FLOOR_Z, TRAY_INNER_X, TRAY_INNER_Y  # noqa: E402
from policy.kinematics import (  # noqa: E402
    CLEARANCE_MARGIN_M, Kinematics, Pose, down_rotation, joints_in_safety_ranges, nearest_equivalent)
from policy.safety import SAFETY_BOX_MARGIN_M  # noqa: E402

# Fixture nominal pose in the base frame (pack engine/rc_engine/assets/cell/cell.json `fixture.nominal`)
# and the public variation (assets/variation/public.json `fixture_pose`).
FIXTURE_XY = (0.594, 0.009)
FIXTURE_YAW = math.radians(-90.0)
FIXTURE_DXY = 0.04
FIXTURE_DYAW = math.radians(15.0)
MM = 1e-3


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


def fixture_poses() -> list[tuple[float, float, float]]:
    """Nominal plus the corners of the public ±4 cm / ±15° range."""
    poses = [(FIXTURE_XY[0], FIXTURE_XY[1], FIXTURE_YAW)]
    for dx, dy, dyaw in itertools.product((-FIXTURE_DXY, FIXTURE_DXY), (-FIXTURE_DXY, FIXTURE_DXY),
                                          (-FIXTURE_DYAW, FIXTURE_DYAW)):
        poses.append((FIXTURE_XY[0] + dx, FIXTURE_XY[1] + dy, FIXTURE_YAW + dyaw))
    return poses


def seat_points(fx: float, fy: float, yaw: float) -> dict[str, np.ndarray]:
    """Base-frame centre of every seat's mouth (holes, pockets at the top face; tray at its floor centre)."""
    c, s = math.cos(yaw), math.sin(yaw)

    def world(x_mm: float, y_mm: float, z_mm: float) -> np.ndarray:
        x, y = x_mm * MM, y_mm * MM
        return np.array([fx + c * x - s * y, fy + s * x + c * y, TABLE_Z_M + z_mm * MM])

    points = {sid: world(seat.xy[0], seat.xy[1], FIXTURE_TOP_Z) for sid, seat in SEATS.items()}
    points["tray"] = world(sum(TRAY_INNER_X) / 2, sum(TRAY_INNER_Y) / 2, TRAY_FLOOR_Z)
    return points


def test_clearance_checks_every_arm_primitive(kin: Kinematics) -> None:
    """Guards the Linux bug where numpy-int vs mjtGeom comparisons emptied the list (clearance = inf)."""
    names = {kin.model.geom(g).name for g in kin._clearance_geoms}
    for required in ("upper_arm_collision", "forearm_collision", "wrist_1_collision", "wrist_2_collision",
                     "wrist_3_collision", "wrist_camera_collision"):
        assert required in names
    home, _ = kin.table_clearance(HOME_Q)
    assert math.isfinite(home) and home > 0.1
    into_table = np.array(HOME_Q)
    into_table[1] = 0.6  # shoulder swung down: the upper arm goes into the table
    assert kin.table_clearance(into_table)[0] < 0.0


def test_nearest_equivalent_wraps_toward_reference() -> None:
    q = np.array([0.0, 0.0, 0.0, 3.0, 0.0, -3.0])
    ref = np.array([0.0, 0.0, 0.0, 3.0 - 2 * math.pi, 0.0, -3.0 + 2 * math.pi])
    np.testing.assert_allclose(nearest_equivalent(q, ref), ref)
    # J1 (HOME ± 90°) never wraps: no 2π equivalent lies inside its safety range.
    assert nearest_equivalent(np.array([3.0, 0, 0, 0, 0, 0]), np.array([3.0 - 2 * math.pi, 0, 0, 0, 0, 0]))[0] == 3.0


def test_ik_round_trip_under_1mm(kin: Kinematics) -> None:
    """Random reachable, clear configurations: FK -> IK from a perturbed seed -> FK within 1 mm."""
    rng = np.random.default_rng(0)
    checked, failures = 0, []
    while checked < 100:
        q = np.array(HOME_Q) + rng.uniform(-1.0, 1.0, 6)
        if (abs(q[ELBOW_INDEX]) > ELBOW_LIMIT_RAD - 0.05 or kin.table_clearance(q)[0] < CLEARANCE_MARGIN_M + 0.02
                or not joints_in_safety_ranges(q) or kin.safety_box_margin(q) < SAFETY_BOX_MARGIN_M + 0.02):
            continue
        checked += 1
        target = kin.tcp(q)
        result = kin.solve_ik(target, q + rng.uniform(-0.3, 0.3, 6))
        err = float(np.linalg.norm(kin.tcp(result.q).position - target.position))
        if not result.ok or err > 1e-3:
            failures.append((q.round(3).tolist(), err, result.clearance_m))
    assert not failures, f"{len(failures)} of {checked} failed, first: {failures[0]}"


@pytest.mark.parametrize("approach", ["vertical", "horizontal"])
def test_seat_poses_reachable_with_table_clearance(kin: Kinematics, approach: str) -> None:
    """Over every seat across the fixture range: some IK branch reaches the TCP pose with the arm clear.

    vertical: gripper pointing down, 2-15 cm above the seat mouth (pre-place / insert).
    horizontal: tool axis horizontal 15 cm above the table over each hole (api.md's wrist-1 case).
    """
    failures = []
    for fx, fy, fyaw in fixture_poses():
        for sid, point in seat_points(fx, fy, fyaw).items():
            if approach == "horizontal" and not sid.startswith("bore"):
                continue
            heights = (0.02, 0.08, 0.15) if approach == "vertical" else (None,)
            for h in heights:
                found = False
                for yaw in np.linspace(-math.pi, math.pi, 8, endpoint=False):
                    if approach == "vertical":
                        target = Pose(point + np.array([0.0, 0.0, h]), down_rotation(yaw))
                    else:
                        z = np.array([math.cos(yaw), math.sin(yaw), 0.0])  # approach axis horizontal
                        x = np.array([0.0, 0.0, -1.0])
                        target = Pose(np.array([point[0], point[1], TABLE_Z_M + 0.15]),
                                      np.column_stack([x, np.cross(z, x), z]))
                    if kin.solve_ik(target, HOME_Q).ok:
                        found = True
                        break
                if not found:
                    failures.append((round(fx, 3), round(fy, 3), round(math.degrees(fyaw)), sid, h))
    assert not failures, f"{len(failures)} unreachable seat poses, first: {failures[:3]}"


def test_look_pose_over_every_seat(kin: Kinematics) -> None:
    for sid, point in seat_points(FIXTURE_XY[0], FIXTURE_XY[1], FIXTURE_YAW).items():
        result = kin.look_pose(point[:2], 0.25, HOME_Q)
        assert result.ok, (sid, result)
        cam = kin.wrist_camera(result.q)
        np.testing.assert_allclose(cam.position, [point[0], point[1], TABLE_Z_M + 0.25], atol=1e-3)
        assert cam.rotation[2, 2] > 0.999  # camera +z up = looking straight down
