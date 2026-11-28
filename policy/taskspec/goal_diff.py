"""Goal-image cross-check (B18): which fixture seats are filled in the goal picture, and the TaskSpec fix-up.

The goal wrist image uses the same arm and fixture poses as the live step-0 image, so the live fixture
estimate applies.
Projected kit geometry distinguishes a seated nut, a bolt head, and a washer over an open bore.
When parse and goal-diff disagree on fixture seats, trust the goal-diff for seats, the parse for order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from policy.common.kit import FIXTURE_TOP_Z, KIT, SEATS, FixtureSeat, PartKind, SeatKind, matching_seat
from policy.common.types import FixtureEstimate, Placement, SceneEstimate, TaskSpec
from policy.perception import config as pconfig
from policy.perception.camera import Camera
from policy.perception.fixture import cyan_mask

from . import config as C


@dataclass(frozen=True)
class SeatOccupancy:
    seat_id: str
    filled: float      # fraction of visible seat samples that look like grey PLA
    visible: float     # fraction of seat samples that land inside the image
    washer_part_id: str = ""


@dataclass(frozen=True)
class GoalDiff:
    seats: dict[str, SeatOccupancy]

    def filled_seats(self) -> set[str]:
        return {s for s, o in self.seats.items() if o.visible >= C.GOAL_MIN_VISIBLE and o.filled >= C.GOAL_FILLED_MIN}

    def empty_seats(self) -> set[str]:
        return {s for s, o in self.seats.items() if o.visible >= C.GOAL_MIN_VISIBLE and o.filled <= C.GOAL_EMPTY_MAX}


def _seat_samples_local(seat_id: str) -> np.ndarray:
    """Fixture-local sample points (metres) on a disc inside the seat mouth, at the top-face height."""
    seat = SEATS[seat_id]
    radius = 0.5 * seat.size * C.GOAL_SAMPLE_RADIUS_FRACTION / 1000.0
    pts = [(0.0, 0.0)]
    for ring in range(1, C.GOAL_SAMPLE_RINGS + 1):
        r = radius * ring / C.GOAL_SAMPLE_RINGS
        n = 6 * ring
        pts += [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    xy = np.asarray(pts) + np.asarray(seat.xy) / 1000.0
    return np.column_stack([xy, np.full(len(xy), FIXTURE_TOP_Z / 1000.0)])


def _annulus_samples_local(seat: FixtureSeat, inner_diameter: float, outer_diameter: float,
                           z: float) -> np.ndarray:
    radius = (inner_diameter + outer_diameter) / 4
    n = 6 * C.GOAL_SAMPLE_RINGS
    theta = np.arange(n) * (2 * math.pi / n)
    x, y = seat.xy
    return np.column_stack((x + radius * np.cos(theta), y + radius * np.sin(theta),
                            np.full_like(theta, z))) / 1000.0


def fixture_to_base(fixture: FixtureEstimate, local: np.ndarray) -> np.ndarray:
    """Fixture-local points (metres, z above the table) -> base frame."""
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    fx, fy, fz = fixture.position
    return np.column_stack([fx + c * x - s * y, fy + s * x + c * y, fz + z])


def part_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean mask of grey-PLA-looking pixels (unsaturated, bright, not fixture cyan)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    grey = (hsv[..., 1] <= pconfig.PART_SAT_MAX) & (hsv[..., 2] >= pconfig.PART_VAL_MIN)
    return grey & (cyan_mask(bgr) == 0)


def _sample_score(mask: np.ndarray, camera: Camera, fixture: FixtureEstimate,
                  local: np.ndarray) -> tuple[float, float]:
    h, w = mask.shape
    u, v = camera.project(fixture_to_base(fixture, local)).T
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not inside.any():
        return 0.0, 0.0
    hits = mask[v[inside].astype(int), u[inside].astype(int)]
    return float(hits.mean()), float(inside.mean())


def goal_occupancy(goal_bgr: np.ndarray, camera: Camera, fixture: FixtureEstimate) -> GoalDiff:
    """Classify every fixture seat in the goal image as filled or not."""
    mask = part_mask(goal_bgr)
    out: dict[str, SeatOccupancy] = {}
    for seat_id, seat in SEATS.items():
        washer_part_id = ""
        if seat.kind is SeatKind.HEX_POCKET:
            nut = KIT[seat.part_id]
            samples = _annulus_samples_local(seat, nut.metric, nut.across_flats, seat.floor_z + nut.height)
            filled, visible = _sample_score(mask, camera, fixture, samples)
        else:
            filled, visible = _sample_score(mask, camera, fixture, _seat_samples_local(seat_id))
            if visible >= C.GOAL_MIN_VISIBLE and filled <= C.GOAL_EMPTY_MAX:
                for washer in KIT.values():
                    if washer.kind is not PartKind.WASHER or not washer.task_part or washer.outer_diameter <= seat.size:
                        continue
                    ring = _annulus_samples_local(seat, washer.inner_diameter, washer.outer_diameter,
                                                  FIXTURE_TOP_Z + washer.height)
                    rim, rim_visible = _sample_score(mask, camera, fixture, ring)
                    if rim_visible >= C.GOAL_MIN_VISIBLE and rim >= C.GOAL_FILLED_MIN:
                        filled, visible, washer_part_id = rim, min(visible, rim_visible), washer.part_id
                        break
        out[seat_id] = SeatOccupancy(seat_id, filled, visible, washer_part_id)
    return GoalDiff(out)


def _part_for_seat(seat_id: str, scene: SceneEstimate, taken: set[str], washer_part_id: str) -> str:
    """The matching observed part, or the unique washer for a detected open ring."""
    if washer_part_id:
        candidates = [p.track_id for p in scene.parts if p.track_id not in taken
                      and p.kit is not None and p.kit.part_id == washer_part_id]
        return candidates[0] if len(candidates) == 1 else ""
    for p in scene.parts:
        if p.track_id in taken or p.kit is None:
            continue
        seat = matching_seat(p.kit.part_id)
        if seat is not None and seat.seat_id == seat_id:
            return p.track_id
    return ""


def reconcile(spec: TaskSpec, diff: GoalDiff, scene: SceneEstimate) -> TaskSpec:
    """Fix the parse's fixture seats with the goal picture; returns the spec unchanged when they agree.

    * A placement into a seat the goal shows empty moves to a filled, unclaimed seat of the same kind
      (or is dropped when the goal shows the part's kind nowhere on the fixture).
    * A filled seat no placement claims gets the observed part that matches it.
    Bores already claimed in the parse keep their part and any attachment.
    """
    filled, empty = diff.filled_seats(), diff.empty_seats()
    claimed = {p.seat for p in spec.placements if p.seat in SEATS}
    notes = list(spec.notes)
    placements: list[Placement] = []
    changed = False
    for p in spec.placements:
        if p.seat in SEATS and p.seat in empty:
            kind = SEATS[p.seat].kind
            part = scene.part(p.part_track_id)
            part_id = part.kit.part_id if part is not None and part.kit is not None else ""
            spare = sorted(s for s in filled - claimed if SEATS[s].kind is kind
                           and (not diff.seats[s].washer_part_id or diff.seats[s].washer_part_id == part_id))
            if spare:
                notes.append(f"goal-diff: {p.part_track_id} {p.seat} -> {spare[0]}")
                claimed.add(spare[0])
                p = replace(p, seat=spare[0])
                changed = True
        placements.append(p)
    taken = {p.part_track_id for p in placements}
    for seat_id in sorted(filled - claimed):
        if SEATS[seat_id].kind is SeatKind.HOLE and any(p.seat == seat_id for p in placements):
            continue
        track = _part_for_seat(seat_id, scene, taken, diff.seats[seat_id].washer_part_id)
        if track:
            notes.append(f"goal-diff: added {track} -> {seat_id}")
            placements.append(Placement(track, seat_id, SEATS[seat_id].kind))
            taken.add(track)
            changed = True
    if not changed:
        agree = all(p.seat not in SEATS or p.seat in filled for p in spec.placements)
        return replace(spec, confidence=min(1.0, spec.confidence + (C.GOAL_AGREE_BONUS if agree else 0.0)))
    return replace(spec, placements=tuple(placements), notes=tuple(notes),
                   confidence=max(spec.confidence, C.GOAL_FIXED_CONFIDENCE))
