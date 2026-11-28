"""Bind a `Program` to the observed parts -> `TaskSpec` (B17).

Re-run it whenever the scene estimate improves (a close look resolves a part's size): the program is
fixed by the instruction, the binding is not.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from policy.common.kit import KIT, SEATS, FixtureSeat, KitPart, PartKind, SeatKind, matching_seat
from policy.common.types import PartEstimate, Placement, SceneEstimate, TaskSpec

from . import config as C
from .grammar import POSE_STANDING, SEAT_HOLE, SEAT_POCKET, SEAT_TRAY, PartRef, Program, SeatRef

_SIZE_INDEX = {"min": 0, "mid": None, "max": -1}


@dataclass(frozen=True)
class _Pick:
    part: PartEstimate | None
    confidence: float
    note: str = ""


def _kit_kind(p: PartEstimate) -> PartKind | None:
    kit = p.kit
    return kit.kind if kit else None


def _size_key(kit: KitPart | None) -> tuple[float, float, float]:
    if kit is None:
        return (0.0, 0.0, 0.0)
    return (float(kit.metric), kit.length or kit.outer_diameter, kit.across_flats or kit.height)


def _dims(kit: KitPart) -> tuple[float, ...]:
    """Sizes an instruction may name a part by: M-size, bolt length and shank, nut across-flats, washer diameters."""
    return tuple(float(d) for d in (kit.metric, kit.length, kit.shank_diameter, kit.across_flats,
                                    kit.outer_diameter, kit.inner_diameter) if d)


def tray_centre(scene: SceneEstimate) -> tuple[float, float]:
    """Tray floor centre in the base frame (metres) from the fixture estimate."""
    fx, fy, _ = scene.fixture.position
    lx, ly = (v / 1000.0 for v in C.TRAY_CENTRE_LOCAL_MM)
    c, s = math.cos(scene.fixture.yaw), math.sin(scene.fixture.yaw)
    return (fx + c * lx - s * ly, fy + s * lx + c * ly)


def _reference_xy(scene: SceneEstimate, reference: str) -> tuple[float, float]:
    return tray_centre(scene) if reference == "tray" else (0.0, 0.0)


def _candidates(ref: PartRef, scene: SceneEstimate, used: set[str],
                any_part: bool = False) -> tuple[list[PartEstimate], float]:
    """Parts the reference can mean, best-informed first; the float is a confidence cap.
    Task parts come before clutter unless `any_part` (parts to leave alone may well be clutter)."""
    fresh = [p for p in scene.parts if p.track_id not in used and not p.in_seat] or \
            [p for p in scene.parts if p.track_id not in used]
    if ref.kind is None:
        known = [p for p in fresh if p.kit and (p.kit.task_part or any_part or ref.metric or ref.length_mm)]
        return known, 1.0 if known else C.UNRESOLVED_CONFIDENCE
    of_kind = [p for p in fresh if _kit_kind(p) is ref.kind]
    task = [p for p in of_kind if p.kit and p.kit.task_part]
    if task and not (ref.metric or ref.length_mm or any_part):
        return task, 1.0
    if of_kind:
        return of_kind, 1.0
    unknown = [p for p in fresh if p.kit is None]
    return unknown, C.UNRESOLVED_CONFIDENCE


def _filter_size(ref: PartRef, cands: list[PartEstimate], strict: bool = False) -> list[PartEstimate]:
    """Keep the parts of the named size; when none has it, keep all (or none when `strict`)."""
    out = cands
    if ref.metric is not None:
        out = [p for p in out if p.kit and p.kit.metric == ref.metric] or ([] if strict else out)
    if ref.length_mm is not None:
        out = [p for p in out if p.kit and any(abs(d - ref.length_mm) <= C.SIZE_MATCH_TOL_MM for d in _dims(p.kit))]             or ([] if strict else out)
    return out


def _pick(ref: PartRef, scene: SceneEstimate, used: set[str], avoid: bool = False) -> _Pick:
    cands, cap = _candidates(ref, scene, used, any_part=avoid)
    cands = _filter_size(ref, cands, strict=avoid)
    if not cands:
        return _Pick(None, 0.0, f"no part for {ref}")
    if ref.near:
        rx, ry = _reference_xy(scene, ref.near)
        cands = sorted(cands, key=lambda p: math.hypot(p.position[0] - rx, p.position[1] - ry), reverse=ref.far)
        return _Pick(cands[0], cap)
    if ref.size:
        ordered = sorted(cands, key=lambda p: _size_key(p.kit))
        if any(p.kit is None for p in ordered):
            cap = min(cap, C.AMBIGUOUS_CONFIDENCE)
        idx = _SIZE_INDEX[ref.size]
        chosen = ordered[len(ordered) // 2] if idx is None else ordered[idx]
        ties = [p for p in ordered if _size_key(p.kit) == _size_key(chosen.kit)]
        return _Pick(chosen, cap if len(ties) == 1 else min(cap, C.AMBIGUOUS_CONFIDENCE))
    if len(cands) > 1:
        return _Pick(cands[0], min(cap, C.AMBIGUOUS_CONFIDENCE), f"{len(cands)} candidates for {ref}")
    return _Pick(cands[0], cap)


def _washer_hole(kit: KitPart) -> FixtureSeat | None:
    """The hole a washer lies over: the largest bolt whose shank passes the washer's bore."""
    holes = [s for s in SEATS.values() if s.kind is SeatKind.HOLE and KIT[s.part_id].shank_diameter < kit.inner_diameter]
    return max(holes, key=lambda s: s.size) if holes else None


def _explicit_seat(ref: SeatRef, kind: SeatKind) -> FixtureSeat | None:
    seats = sorted((s for s in SEATS.values() if s.kind is kind), key=lambda s: s.size)
    if ref.metric is not None:
        hit = [s for s in seats if KIT[s.part_id].metric == ref.metric]
        if hit:
            return hit[0]
    if ref.size_mm is not None:
        hit = [s for s in seats if abs(s.size - ref.size_mm) <= C.SIZE_MATCH_TOL_MM]
        if hit:
            return hit[0]
    if ref.size:
        idx = _SIZE_INDEX[ref.size]
        return seats[len(seats) // 2] if idx is None else seats[idx]
    return None


def _natural_seat_kind(kit: KitPart) -> SeatKind:
    return SeatKind.HEX_POCKET if kit.kind is PartKind.NUT else SeatKind.HOLE


def _seat(ref: SeatRef, part: PartEstimate | None, scene: SceneEstimate | None = None) -> tuple[str, SeatKind | None, float]:
    """(seat id, kind, confidence) for one part."""
    if ref.kind == SEAT_TRAY:
        return "tray", SeatKind.TRAY, 1.0
    wanted = {SEAT_HOLE: SeatKind.HOLE, SEAT_POCKET: SeatKind.HEX_POCKET}.get(ref.kind)
    kit = part.kit if part else None
    if ref.match_part is not None and scene is not None:
        owner = _pick(ref.match_part, scene, set())
        if owner.part is not None and owner.part.kit is not None:
            owner_seat = matching_seat(owner.part.kit.part_id)
            if owner_seat is not None:
                conf = owner.confidence if (wanted is None or wanted is owner_seat.kind) else min(owner.confidence, C.AMBIGUOUS_CONFIDENCE)
                return owner_seat.seat_id, owner_seat.kind, conf
    if ref.offset != 0 and kit is not None:
        base = _washer_hole(kit) if kit.kind is PartKind.WASHER else matching_seat(kit.part_id)
        if base is not None:
            kind = wanted or base.kind
            seats = sorted((s for s in SEATS.values() if s.kind is kind), key=lambda s: s.size)
            if base in seats:
                idx = seats.index(base) + ref.offset
                if 0 <= idx < len(seats):
                    return seats[idx].seat_id, seats[idx].kind, 1.0
    explicit_kind = wanted or (_natural_seat_kind(kit) if kit is not None and ref.explicit else None)
    if explicit_kind is not None:
        explicit = _explicit_seat(ref, explicit_kind)
        if explicit is not None:
            return explicit.seat_id, explicit.kind, 1.0
    if kit is None:
        return "", wanted, C.UNRESOLVED_CONFIDENCE
    seat = _washer_hole(kit) if kit.kind is PartKind.WASHER else matching_seat(kit.part_id)
    if seat is None:
        return "", wanted, C.UNRESOLVED_CONFIDENCE
    conf = 1.0 if (wanted is None or wanted is seat.kind) else C.AMBIGUOUS_CONFIDENCE
    if not ref.kind and not ref.match:
        conf = min(conf, C.AMBIGUOUS_CONFIDENCE)
    return seat.seat_id, seat.kind, conf


def _expand(ref: PartRef, scene: SceneEstimate, used: set[str], previous: list[PartEstimate]) -> list[_Pick]:
    if ref.pronoun:
        return [_Pick(p, 1.0) for p in previous] or [_Pick(None, 0.0, "pronoun without antecedent")]
    if ref.plural:
        cands, cap = _candidates(ref, scene, used)
        return [_Pick(p, cap) for p in sorted(cands, key=lambda p: _size_key(p.kit))] or [_Pick(None, 0.0)]
    return [_pick(ref, scene, used)]


def resolve(program: Program, scene: SceneEstimate) -> TaskSpec:
    """Bind every step to observed track ids and concrete seat ids. Unresolved parts get track id ""."""
    placements: list[Placement] = []
    notes: list[str] = []
    confidence = 1.0 if program.steps else 0.0
    used: set[str] = set()
    placed_seat: dict[str, tuple[str, SeatKind | None]] = {}
    excluded: list[str] = []
    for ref in program.avoid:                  # "the nut stays put": never pick it
        avoided = _pick(ref, scene, used, avoid=True)
        if avoided.part is not None and avoided.confidence >= 1.0:
            used.add(avoided.part.track_id)
            excluded.append(avoided.part.track_id)
    previous: list[PartEstimate] = []
    for step in program.steps:
        picks = _expand(step.part, scene, used, previous)
        previous = []
        for pick in picks:
            part = pick.part
            if part is not None:
                used.add(part.track_id)
                previous.append(part)
            if pick.note:
                notes.append(pick.note)
            on_id = ""
            if step.on is not None:
                # The washer or bolt may have been placed by an earlier step: only exclude the part itself.
                on_pick = _pick(step.on, scene, {part.track_id} if part else set())
                on_id = on_pick.part.track_id if on_pick.part else ""
                confidence = min(confidence, on_pick.confidence)
            if step.on is not None and not step.seat.kind and not step.seat.match:
                seat_id, seat_kind, seat_conf = "", None, 1.0     # washer onto a standing bolt
            elif (step.on is not None and part is not None and part.kit is not None
                  and part.kit.kind is PartKind.BOLT and not step.seat.explicit
                  and on_id in placed_seat and placed_seat[on_id][1] is SeatKind.HOLE):
                seat_id, seat_kind = placed_seat[on_id]           # bolt through a washer already placed over a hole
                seat_conf = 1.0
            else:
                seat_id, seat_kind, seat_conf = _seat(step.seat, part, scene)
            confidence = min(confidence, pick.confidence, seat_conf)
            pose = POSE_STANDING if step.pose == POSE_STANDING else ""
            if part is not None and seat_id:
                placed_seat[part.track_id] = (seat_id, seat_kind)
            placements.append(Placement(part.track_id if part else "", seat_id, seat_kind, on=on_id, pose=pose))
    return TaskSpec(tuple(placements), ordered=program.ordered, instruction=program.text,
                    confidence=confidence, notes=tuple(notes), excluded=tuple(excluded))
