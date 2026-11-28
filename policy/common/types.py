"""Shared dataclasses between perception, taskspec, controller and the expert.

Frames: positions in metres and quaternions (w, x, y, z) in the UR `base_link` frame (z up,
tabletop at z = -0.187), the same frame as `proprio.ee_pos`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .kit import KIT, KitPart, SeatKind

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


class StartState(str, Enum):
    """How a part rests before it is picked; it decides the grasp."""

    FLAT = "flat"                # nut/washer face down
    ON_EDGE = "on_edge"          # nut standing on a flat
    LYING = "lying"              # bolt on its side
    ON_HEAD = "on_head"          # bolt standing on its head (shank up)
    LEANING = "leaning"          # bolt leaning against the fixture
    HEAD_UP = "head_up"          # bolt standing on its shank tip (rare)
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FixtureEstimate:
    """Fixture pose: footprint centre on the table, yaw about z (rad) in the base frame."""

    position: Vec3
    yaw: float
    confidence: float = 1.0


@dataclass(frozen=True)
class PartEstimate:
    """One observed part. `part_id` is a kit id (`bolt_m16x50`) when the size is resolved, else ""."""

    track_id: str
    part_id: str
    position: Vec3
    orientation: Quat
    start_state: StartState = StartState.UNKNOWN
    confidence: float = 1.0
    in_seat: str = ""            # seat id it already rests in, "" if none

    @property
    def kit(self) -> KitPart | None:
        return KIT.get(self.part_id)


@dataclass(frozen=True)
class SceneEstimate:
    """What the policy believes about the scene. The expert fills it from engine ground truth."""

    fixture: FixtureEstimate
    parts: tuple[PartEstimate, ...] = ()
    privileged: bool = False     # True when built from engine state (expert / datagen)
    step: int = 0

    def part(self, track_id: str) -> PartEstimate | None:
        return next((p for p in self.parts if p.track_id == track_id), None)


@dataclass(frozen=True)
class Placement:
    """One goal, mirroring the engine's `Goal`: part -> seat, optionally `on` another part, optionally a pose.

    seat: "tray", a fixture seat id (`bore_m16`, `hex_m30`), or "" for a washer `on` a standing bolt.
    """

    part_track_id: str
    seat: str
    seat_kind: SeatKind | None = None
    on: str = ""                 # track id of the washer (bolt through washer) or bolt (washer on bolt)
    pose: str = ""               # "standing" for a bolt on its head in the tray


@dataclass(frozen=True)
class TaskSpec:
    """The ordered program the controller executes."""

    placements: tuple[Placement, ...]
    ordered: bool = False        # True when the instruction fixes the order ("then")
    instruction: str = ""
    confidence: float = 1.0
    notes: tuple[str, ...] = field(default_factory=tuple)
    excluded: tuple[str, ...] = field(default_factory=tuple)
