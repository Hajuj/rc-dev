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
    filled: float      # grey PLA fraction of the supporting band, or upper bound for ruling out occupancy
    visible: float     # in-frame fraction of the supporting band, or lower bound for ruling out occupancy
    part_id: str = ""    # kit id when different from the seat's default part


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


def _pocket_score(mask: np.ndarray, camera: Camera, fixture: FixtureEstimate,
                  seat: FixtureSeat) -> tuple[float, float, str]:
    nuts = sorted(
        (p for p in KIT.values() if p.kind is PartKind.NUT and p.across_flats < seat.size),
        key=lambda p: p.across_flats, reverse=True,
    )
    scores = []
    for nut in nuts:
        samples = _annulus_samples_local(seat, nut.metric, nut.across_flats, seat.floor_z + nut.height)
        filled, visible = _sample_score(mask, camera, fixture, samples)
        scores.append((filled, visible, nut.part_id))
    supported = [score for score in scores if score[0] >= C.GOAL_FILLED_MIN and score[1] >= C.GOAL_MIN_VISIBLE]
    if supported:
        filled, visible, part_id = max(supported, key=lambda score: score[0])
        return filled, visible, part_id if part_id != seat.part_id else ""
    return max(score[0] for score in scores), min(score[1] for score in scores), ""


def goal_occupancy(goal_bgr: np.ndarray, camera: Camera, fixture: FixtureEstimate) -> GoalDiff:
    """Classify every fixture seat in the goal image as filled or not."""
    mask = part_mask(goal_bgr)
    out: dict[str, SeatOccupancy] = {}
    for seat_id, seat in SEATS.items():
        part_id = ""
        if seat.kind is SeatKind.HEX_POCKET:
            filled, visible, part_id = _pocket_score(mask, camera, fixture, seat)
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
                        filled, visible, part_id = rim, min(visible, rim_visible), washer.part_id
                        break
        out[seat_id] = SeatOccupancy(seat_id, filled, visible, part_id)
    return GoalDiff(out)


def _part_for_seat(seat_id: str, scene: SceneEstimate, taken: set[str],
                   diff: GoalDiff, *, allow_nearest: bool = False) -> str:
    """The unique image-identified part, or the observed part whose matching seat this is.

    When `allow_nearest` is True and no exact `matching_seat` exists, fall back to the nearest-size
    unclaimed part of a compatible kind (nut for hex pocket; bolt or washer for hole), then any
    unclassified part.
    """
    occupancy = diff.seats.get(seat_id)
    if occupancy is not None and occupancy.part_id:
        candidates = [p.track_id for p in scene.parts if p.track_id not in taken and p.part_id == occupancy.part_id]
        return candidates[0] if len(candidates) == 1 else ""
    for p in scene.parts:
        if p.track_id in taken or p.kit is None:
            continue
        seat = matching_seat(p.kit.part_id)
        if seat is not None and seat.seat_id == seat_id:
            return p.track_id
    if not allow_nearest:
        return ""
    seat = SEATS[seat_id]
    seat_metric = KIT[seat.part_id].metric
    compatible = (PartKind.NUT,) if seat.kind is SeatKind.HEX_POCKET else (PartKind.BOLT, PartKind.WASHER)
    cands = [p for p in scene.parts if p.track_id not in taken and p.kit is not None and p.kit.kind in compatible]
    if cands:
        # Prefer task parts, then parts that fit in the seat (metric <= seat_metric), then closest metric.
        cands.sort(key=lambda p: (
            not p.kit.task_part,
            p.kit.metric > seat_metric,
            abs(p.kit.metric - seat_metric),
            0 if p.kit.kind is PartKind.BOLT else 1,
        ))
        return cands[0].track_id
    unknown = [p for p in scene.parts if p.track_id not in taken and p.kit is None]
    return unknown[0].track_id if unknown else ""


def _seats_for_part(spare: list[str], part_track_id: str, scene: SceneEstimate, diff: GoalDiff) -> list[str]:
    part = scene.part(part_track_id)
    part_id = part.part_id if part else ""
    detected = [s for s in spare if diff.seats[s].part_id and diff.seats[s].part_id == part_id]
    return detected or [s for s in spare if not diff.seats[s].part_id]


def _seat_for_part(part_track_id: str, seat_kind: SeatKind | None, spare: list[str],
                   scene: SceneEstimate, diff: GoalDiff) -> str:
    """Pick the best unclaimed filled seat for a bound part: exact matching_seat first, else nearest size."""
    spare = _seats_for_part(spare, part_track_id, scene, diff)
    if not spare:
        return ""
    part = next((p for p in scene.parts if p.track_id == part_track_id), None)
    if part is not None and part.kit is not None:
        m = matching_seat(part.kit.part_id)
        if m is not None and m.seat_id in spare:
            return m.seat_id
        want_kind = seat_kind or (SeatKind.HEX_POCKET if part.kit.kind is PartKind.NUT else SeatKind.HOLE)
        typed = [s for s in spare if SEATS[s].kind is want_kind] or spare
        return min(typed, key=lambda s: (KIT[SEATS[s].part_id].metric < part.kit.metric,
                                         abs(KIT[SEATS[s].part_id].metric - part.kit.metric)))
    typed = [s for s in spare if seat_kind is None or SEATS[s].kind is seat_kind] or spare
    return typed[0]


def reconcile(spec: TaskSpec, diff: GoalDiff, scene: SceneEstimate) -> TaskSpec:
    """Fix the parse's fixture seats with the goal picture; returns the spec unchanged when they agree.

    * A placement into a seat the goal shows empty moves to a filled, unclaimed seat of the same kind.
    * A still-unbound placement (`->`, `part->`, or `->seat`) is bound from unclaimed filled seats in
      the goal picture (exact `matching_seat()` first, then nearest-size compatible part).
    * When the parse produced 0 placements, build the spec from `goal_occupancy` alone (exact match
      first, then nearest-size fallback) and record it in `notes`.
    * Any remaining filled seat no placement claims gets the observed part that matches it.
    Image-derived part IDs constrain goal bindings. Bound placements keep their part and any attachment.
    """
    filled, empty = diff.filled_seats(), diff.empty_seats()
    parsed_empty = len(spec.placements) == 0
    claimed = {p.seat for p in spec.placements if p.part_track_id and p.seat in SEATS}
    taken = {p.part_track_id for p in spec.placements if p.part_track_id} | set(spec.excluded)
    notes = list(spec.notes)
    placements: list[Placement] = []
    changed = False

    # Pass 1: adjust bound placements whose seat is empty in the goal; defer unbound placements.
    pending_unbound: list[int] = []
    for p in spec.placements:
        is_bound = bool(p.part_track_id) and bool(p.seat or p.on)
        if not is_bound:
            pending_unbound.append(len(placements))
            placements.append(p)
            continue
        if p.seat in SEATS and p.seat in empty:
            kind = SEATS[p.seat].kind
            spare = sorted(s for s in filled - claimed if SEATS[s].kind is kind)
            spare = _seats_for_part(spare, p.part_track_id, scene, diff)
            if spare:
                notes.append(f"goal-diff: {p.part_track_id} {p.seat} -> {spare[0]}")
                claimed.add(spare[0])
                p = replace(p, seat=spare[0])
                changed = True
        placements.append(p)

    # Pass 2: bind still-unbound placements from unclaimed filled seats in the goal image.
    for idx in pending_unbound:
        p = placements[idx]
        if p.part_track_id and not (p.seat or p.on):
            spare = sorted(s for s in filled - claimed
                           if p.seat_kind is None or SEATS[s].kind is p.seat_kind)
            seat_id = _seat_for_part(p.part_track_id, p.seat_kind, spare, scene, diff)
            if seat_id:
                notes.append(f"goal-diff: bound seat {p.part_track_id} -> {seat_id}")
                placements[idx] = replace(p, seat=seat_id, seat_kind=SEATS[seat_id].kind)
                claimed.add(seat_id)
                changed = True
        elif not p.part_track_id and p.seat in SEATS:
            seat_id = p.seat
            if seat_id in empty or seat_id in claimed:
                spare = sorted(s for s in filled - claimed if SEATS[s].kind is SEATS[seat_id].kind)
                if spare:
                    seat_id = spare[0]
                elif seat_id in claimed:
                    continue
            track = _part_for_seat(seat_id, scene, taken, diff, allow_nearest=True)
            if track:
                notes.append(f"goal-diff: bound part {track} -> {seat_id}")
                placements[idx] = replace(p, part_track_id=track, seat=seat_id, seat_kind=SEATS[seat_id].kind)
                taken.add(track)
                claimed.add(seat_id)
                changed = True
        elif not p.part_track_id and not (p.seat or p.on):
            spare = sorted(s for s in filled - claimed
                           if p.seat_kind is None or SEATS[s].kind is p.seat_kind) or sorted(filled - claimed)
            matched = False
            for allow_nearest in (False, True):
                for seat_id in spare:
                    track = _part_for_seat(seat_id, scene, taken, diff, allow_nearest=allow_nearest)
                    if track:
                        notes.append(f"goal-diff: bound unbound -> {track}->{seat_id}")
                        placements[idx] = replace(p, part_track_id=track, seat=seat_id, seat_kind=SEATS[seat_id].kind)
                        taken.add(track)
                        claimed.add(seat_id)
                        changed = True
                        matched = True
                        break
                if matched:
                    break

    # Pass 3: add any remaining unclaimed filled seats — exact matching_seat first so fallback never steals one.
    for allow_nearest in ((False, True) if parsed_empty else (False,)):
        for seat_id in sorted(filled - claimed):
            if SEATS[seat_id].kind is SeatKind.HOLE and any(p.seat == seat_id for p in placements):
                continue
            track = _part_for_seat(seat_id, scene, taken, diff, allow_nearest=allow_nearest)
            if track:
                notes.append(f"goal-diff: added {track} -> {seat_id}")
                placements.append(Placement(track, seat_id, SEATS[seat_id].kind))
                taken.add(track)
                claimed.add(seat_id)
                changed = True

    if parsed_empty and placements:
        notes.append(f"goal-diff: built {len(placements)} placement(s) from goal_occupancy (parse had 0)")

    if not changed:
        agree = bool(spec.placements) and all(p.seat not in SEATS or p.seat in filled for p in spec.placements)
        return replace(spec, confidence=min(1.0, spec.confidence + (C.GOAL_AGREE_BONUS if agree else 0.0)))
    return replace(spec, placements=tuple(placements), notes=tuple(notes),
                   confidence=max(spec.confidence, C.GOAL_FIXED_CONFIDENCE))
