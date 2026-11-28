"""B18: goal-image seat occupancy and the TaskSpec reconciliation, on synthetic top-down renders."""
from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from policy.common.config import HOME_Q
from policy.common.kit import FIXTURE_TOP_Z, KIT, SEATS, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
from policy.perception.camera import Camera, camera_from_mujoco, quat_wxyz_to_matrix
from policy.perception.fixture import cyan_mask
from policy.taskspec.config import GOAL_ARM_Q
from policy.taskspec.goal_diff import fixture_to_base, goal_occupancy, reconcile

TABLE_Z = -0.187
TOP_Z_LOCAL = 0.115
BG_BGR = (45, 55, 70)          # dark wood
CYAN_BGR = (242, 201, 69)      # fixture rgba (0.27, 0.79, 0.95)
POCKET_BGR = (180, 150, 50)    # shaded cyan pocket floor
BORE_BGR = (25, 25, 25)        # dark opening
PART_BGR = (158, 156, 153)     # grey PLA
IDENTITY = (1.0, 0.0, 0.0, 0.0)


def camera_over(fixture: FixtureEstimate, height: float = 0.6) -> Camera:
    x, y, _ = fixture.position
    return Camera.from_fovy(61.1, np.eye(3), np.array([x, y, TABLE_Z + TOP_Z_LOCAL + height]))


def _poly(fixture: FixtureEstimate, cam: Camera, local_xy: np.ndarray, z: float = TOP_Z_LOCAL) -> np.ndarray:
    local = np.column_stack([local_xy, np.full(len(local_xy), z)])
    return np.round(cam.project(fixture_to_base(fixture, local))).astype(np.int32)


def _circle(seat_id: str, r_mm: float, n: int = 6) -> np.ndarray:
    cx, cy = SEATS[seat_id].xy
    k = np.arange(n) * 2 * math.pi / n
    return np.column_stack([cx + r_mm * np.cos(k), cy + r_mm * np.sin(k)]) / 1000.0


def _draw_nut(image: np.ndarray, fixture: FixtureEstimate, cam: Camera, seat_id: str, part_id: str) -> None:
    seat = SEATS[seat_id]
    nut = KIT[part_id]
    z = (seat.floor_z + nut.height) / 1000.0
    cv2.fillPoly(image, [_poly(fixture, cam, _circle(seat_id, nut.across_flats / math.sqrt(3)), z)], PART_BGR)
    cv2.fillPoly(image, [_poly(fixture, cam, _circle(seat_id, nut.metric / 2, 48), z)], POCKET_BGR)


def render(fixture: FixtureEstimate, cam: Camera, filled: set[str]) -> np.ndarray:
    img = np.zeros((cam.height, cam.width, 3), np.uint8)
    img[:] = BG_BGR
    body = np.array([[-130, -125], [120, -125], [120, 125], [-130, 125]], float) / 1000.0
    cv2.fillPoly(img, [_poly(fixture, cam, body)], CYAN_BGR)
    for seat_id, seat in SEATS.items():
        r = seat.size / 2
        if seat.kind is SeatKind.HOLE:
            cv2.fillPoly(img, [_poly(fixture, cam, _circle(seat_id, r, 24))], BORE_BGR)
        else:
            cv2.fillPoly(img, [_poly(fixture, cam, _circle(seat_id, r / math.cos(math.pi / 6), 6))], POCKET_BGR)
        if seat_id in filled:
            cv2.fillPoly(img, [_poly(fixture, cam, _circle(seat_id, r * 0.95, 24))], PART_BGR)
    return img


POSES = [
    FixtureEstimate((0.594, 0.009, TABLE_Z), math.radians(-90.0)),
    FixtureEstimate((0.63, -0.03, TABLE_Z), math.radians(-75.0)),
    FixtureEstimate((0.55, 0.05, TABLE_Z), math.radians(-125.0)),
]


@pytest.mark.parametrize("fixture", POSES)
@pytest.mark.parametrize("filled", [set(), {"hex_m30", "bore_m16"}, {"bore_m24"}, set(SEATS)])
def test_occupancy_finds_exactly_the_filled_seats(fixture: FixtureEstimate, filled: set[str]) -> None:
    cam = camera_over(fixture)
    diff = goal_occupancy(render(fixture, cam, filled), cam, fixture)
    assert diff.filled_seats() == filled
    assert diff.empty_seats() == set(SEATS) - filled


def test_seats_outside_the_image_are_undecided() -> None:
    fixture = POSES[0]
    cam = camera_over(FixtureEstimate((0.594 + 1.5, 0.009, TABLE_Z), 0.0))
    diff = goal_occupancy(render(fixture, cam, {"hex_m30"}), cam, fixture)
    assert diff.filled_seats() == set() and diff.empty_seats() == set()


@pytest.mark.parametrize(("seat_id", "part_id"), [
    ("hex_m24", "nut_m24"), ("hex_m30", "nut_m30"), ("hex_m36", "nut_m36"),
    ("hex_m30", "nut_m24"), ("hex_m36", "nut_m24"), ("hex_m36", "nut_m30"),
    ("hex_m36", "nut_m12"),
])
def test_seated_nut_is_detected_despite_its_open_centre(seat_id: str, part_id: str) -> None:
    fixture = POSES[1]
    cam = camera_over(fixture)
    image = render(fixture, cam, set())
    _draw_nut(image, fixture, cam, seat_id, part_id)
    diff = goal_occupancy(image, cam, fixture)
    assert diff.filled_seats() == {seat_id}
    nut_track = PartEstimate("nut", part_id, (0.8, -0.3, -0.18), IDENTITY)
    scene = SceneEstimate(fixture, (nut_track,))
    assert reconcile(TaskSpec(()), diff, scene).placements == (Placement("nut", seat_id, SeatKind.HEX_POCKET),)


def test_clipped_nut_rim_does_not_mark_bound_pocket_empty() -> None:
    fixture = POSES[0]
    cam = replace(camera_over(fixture), width=64, position=np.array([0.614865, -0.06835, 0.528]))
    image = render(fixture, cam, set())
    _draw_nut(image, fixture, cam, "hex_m30", "nut_m30")
    _draw_nut(image, fixture, cam, "hex_m36", "nut_m36")
    diff = goal_occupancy(image, cam, fixture)
    assert "hex_m30" not in diff.empty_seats()
    assert diff.filled_seats() == {"hex_m36"}
    scene = SceneEstimate(fixture, (PartEstimate("nut", "nut_m30", (0.8, -0.3, -0.18), IDENTITY),))
    spec = TaskSpec((Placement("nut", "hex_m30", SeatKind.HEX_POCKET),))
    assert reconcile(spec, diff, scene).placements == spec.placements


def test_equally_supported_rings_prefer_the_larger_nut() -> None:
    fixture = POSES[0]
    cam = replace(camera_over(fixture), width=64, position=np.array([0.547472, -0.06835, 0.528]))
    diff = goal_occupancy(render(fixture, cam, {"hex_m36"}), cam, fixture)
    assert diff.filled_seats() == {"hex_m36"}
    assert diff.seats["hex_m36"].visible < 1.0
    scene = SceneEstimate(fixture, (PartEstimate("nut", "nut_m36", (0.8, -0.3, -0.18), IDENTITY),))
    assert reconcile(TaskSpec(()), diff, scene).placements == (Placement("nut", "hex_m36", SeatKind.HEX_POCKET),)


def test_open_washer_counts_as_filled_and_reconciles_without_adding_a_bolt() -> None:
    fixture = POSES[0]
    cam = camera_over(fixture)
    seat_id = "bore_m30"
    image = render(fixture, cam, set())
    washer = KIT["washer_m33"]
    z = TOP_Z_LOCAL + washer.height / 1000.0
    cv2.fillPoly(image, [_poly(fixture, cam, _circle(seat_id, washer.outer_diameter / 2, 48), z)], PART_BGR)
    cv2.fillPoly(image, [_poly(fixture, cam, _circle(seat_id, washer.inner_diameter / 2, 48), z)], BORE_BGR)
    diff = goal_occupancy(image, cam, fixture)
    assert diff.filled_seats() == {seat_id}
    assert diff.empty_seats() == set(SEATS) - {seat_id}
    assert diff.seats[seat_id].part_id == washer.part_id
    bolt = PartEstimate("b30", "bolt_m30x100", (0.7, -0.2, -0.18), IDENTITY)
    part = PartEstimate("w33", washer.part_id, (0.8, -0.3, -0.18), IDENTITY)
    assert reconcile(TaskSpec(()), diff, SceneEstimate(fixture, (bolt,))).placements == ()
    assert reconcile(TaskSpec(()), diff, SceneEstimate(fixture, (bolt, part))).placements == (
        Placement("w33", seat_id, SeatKind.HOLE),
    )
    scene = SceneEstimate(fixture, (bolt, part))
    for unbound in (Placement("", seat_id), Placement("", "", SeatKind.HOLE), Placement("w33", "")):
        assert reconcile(TaskSpec((unbound,)), diff, scene).placements == (
            Placement("w33", seat_id, SeatKind.HOLE),
        )
    assert reconcile(TaskSpec((Placement("b30", ""),)), diff, scene).placements == (
        Placement("b30", ""), Placement("w33", seat_id, SeatKind.HOLE),
    )


def test_solid_bolt_head_is_not_a_washer() -> None:
    assert _diff({"bore_m30"}).seats["bore_m30"].part_id == ""


def test_goal_arm_pose_matches_home() -> None:
    assert GOAL_ARM_Q == HOME_Q


def test_recorded_goal_projects_seats_inside_fixture() -> None:
    pytest.importorskip("mujoco")
    from policy.kinematics import Kinematics

    episode = os.environ.get("RC_B18_GOAL_EPISODE")
    if not episode:
        pytest.skip("set RC_B18_GOAL_EPISODE to an a4979fcf B35 recording with the fixture visible")
    folder = Path(episode)
    image = cv2.imread(str(folder / "goal" / "wrist.jpg"))
    assert image is not None
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    x, y, z, *quat = meta["fixture_pose"]
    rotation = quat_wxyz_to_matrix(np.asarray(quat))
    fixture = FixtureEstimate((x, y, z), math.atan2(rotation[1, 0], rotation[0, 0]))
    pose = Kinematics().wrist_camera(GOAL_ARM_Q)
    camera = camera_from_mujoco(pose.position, pose.rotation)
    assert image.shape[:2] == (camera.height, camera.width)
    contours, _ = cv2.findContours(cyan_mask(image), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert contours, "no cyan fixture in the recorded goal"
    fixture_outline = max(contours, key=cv2.contourArea)
    for seat_id, seat in SEATS.items():
        local = np.array([[*seat.xy, FIXTURE_TOP_Z]]) / 1000.0
        pixel, = camera.project(fixture_to_base(fixture, local))
        assert np.isfinite(pixel).all(), seat_id
        assert cv2.pointPolygonTest(fixture_outline, tuple(pixel), False) >= 0, (seat_id, pixel)


SCENE = SceneEstimate(POSES[0], (
    PartEstimate("b16", "bolt_m16x50", (0.7, -0.3, -0.18), IDENTITY),
    PartEstimate("b24", "bolt_m24x70", (0.7, -0.2, -0.18), IDENTITY),
    PartEstimate("n30", "nut_m30", (0.85, -0.1, -0.18), IDENTITY),
))


def _diff(filled: set[str]):
    cam = camera_over(POSES[0])
    return goal_occupancy(render(POSES[0], cam, filled), cam, POSES[0])


def test_agreeing_goal_raises_confidence_and_keeps_the_spec() -> None:
    spec = TaskSpec((Placement("b16", "bore_m16", SeatKind.HOLE), Placement("n30", "hex_m30", SeatKind.HEX_POCKET)),
                    confidence=0.6)
    out = reconcile(spec, _diff({"bore_m16", "hex_m30"}), SCENE)
    assert out.placements == spec.placements and out.confidence > spec.confidence


def test_wrong_pocket_moves_to_the_filled_one() -> None:
    spec = TaskSpec((Placement("n30", "hex_m36", SeatKind.HEX_POCKET),), confidence=0.4)
    out = reconcile(spec, _diff({"hex_m30"}), SCENE)
    assert [(p.part_track_id, p.seat) for p in out.placements] == [("n30", "hex_m30")]


def test_missing_placement_is_added_from_the_goal() -> None:
    spec = TaskSpec((Placement("b16", "bore_m16", SeatKind.HOLE),), confidence=0.4)
    out = reconcile(spec, _diff({"bore_m16", "hex_m30"}), SCENE)
    assert sorted((p.part_track_id, p.seat) for p in out.placements) == [("b16", "bore_m16"), ("n30", "hex_m30")]


def test_tray_placements_are_untouched() -> None:
    spec = TaskSpec((Placement("b24", "tray", SeatKind.TRAY),))
    assert reconcile(spec, _diff(set()), SCENE).placements == spec.placements


def test_zero_parsed_placements_builds_spec_from_goal_occupancy() -> None:
    spec = TaskSpec((), confidence=0.0)
    out = reconcile(spec, _diff({"bore_m16", "hex_m30"}), SCENE)
    assert sorted((p.part_track_id, p.seat) for p in out.placements) == [("b16", "bore_m16"), ("n30", "hex_m30")]
    assert any("parse had 0" in n for n in out.notes)


def test_zero_parsed_placements_falls_back_to_nearest_size_part() -> None:
    # Nut M24 in larger pocket hex_m36 (no exact matching_seat match).
    scene = SceneEstimate(POSES[0], (
        PartEstimate("n24", "nut_m24", (0.85, -0.1, -0.18), IDENTITY),
        PartEstimate("w30", "washer_m30", (0.75, -0.2, -0.18), IDENTITY),
    ))
    out = reconcile(TaskSpec((), confidence=0.0), _diff({"hex_m36", "bore_m24"}), scene)
    assert sorted((p.part_track_id, p.seat) for p in out.placements) == [("n24", "hex_m36"), ("w30", "bore_m24")]


def test_unbound_empty_arrow_is_filled_in_place_from_goal() -> None:
    spec = TaskSpec((
        Placement("b16", "bore_m16", SeatKind.HOLE),
        Placement("", "", SeatKind.HEX_POCKET),
    ), confidence=0.3)
    out = reconcile(spec, _diff({"bore_m16", "hex_m30"}), SCENE)
    assert [(p.part_track_id, p.seat) for p in out.placements] == [("b16", "bore_m16"), ("n30", "hex_m30")]


def test_unbound_part_with_known_seat_is_bound_from_goal() -> None:
    spec = TaskSpec((Placement("", "hex_m30", SeatKind.HEX_POCKET),), confidence=0.3)
    out = reconcile(spec, _diff({"hex_m30"}), SCENE)
    assert [(p.part_track_id, p.seat) for p in out.placements] == [("n30", "hex_m30")]


def test_bound_part_with_empty_seat_is_bound_from_goal() -> None:
    spec = TaskSpec((Placement("n30", "", SeatKind.HEX_POCKET),), confidence=0.3)
    out = reconcile(spec, _diff({"hex_m36"}), SCENE)
    assert [(p.part_track_id, p.seat) for p in out.placements] == [("n30", "hex_m36")]


def test_zero_parsed_placements_with_empty_goal_stays_zero_confidence() -> None:
    spec = TaskSpec((), confidence=0.0)
    out = reconcile(spec, _diff(set()), SCENE)
    assert out.placements == ()
    assert out.confidence == 0.0


def test_excluded_part_is_not_bound_by_fallback() -> None:
    spec = TaskSpec((Placement("", "", SeatKind.HEX_POCKET),), confidence=0.3, excluded=("n30",))
    out = reconcile(spec, _diff({"hex_m30"}), SCENE)
    assert [(p.part_track_id, p.seat) for p in out.placements] == [("", "")]


def test_nearest_fallback_does_not_steal_later_exact_match() -> None:
    scene = SceneEstimate(POSES[0], (
        PartEstimate("n36", "nut_m36", (0.85, -0.1, -0.18), IDENTITY),
    ))
    out = reconcile(TaskSpec((), confidence=0.0), _diff({"hex_m24", "hex_m36"}), scene)
    assert [(p.part_track_id, p.seat) for p in out.placements] == [("n36", "hex_m36")]
