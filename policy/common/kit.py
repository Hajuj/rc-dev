"""The SimReady Hardware kit and the printed fixture: the single source of part and seat geometry.

Parts: "SimReady Hardware" by projectsim (https://huggingface.co/datasets/projectsim/simready-hardware,
revision 827f45cdffe63ae699351fdba58c50de73e4d40a), CC BY 4.0, as converted in
pack/engine/rc_engine/assets/fasteners/ (VENDORED.md). Fixture: pack/engine/rc_engine/assets/fixture/fixture_v3.json.
All lengths in millimetres. Fixture coordinates are fixture-local: origin at the footprint centre on the
table, +x away from the robot, z up.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

SIMREADY_REPO = "projectsim/simready-hardware"
SIMREADY_REVISION = "827f45cdffe63ae699351fdba58c50de73e4d40a"
SIMREADY_ATTRIBUTION = (
    '"SimReady Hardware" by projectsim, https://huggingface.co/datasets/projectsim/simready-hardware, '
    "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)."
)


class PartKind(str, Enum):
    BOLT = "bolt"
    NUT = "nut"
    WASHER = "washer"


class SeatKind(str, Enum):
    TRAY = "tray"
    HOLE = "hole_vertical"
    HEX_POCKET = "hex_pocket"


@dataclass(frozen=True)
class KitPart:
    """One kit part. Bolts: d shank, length, head_height k, across_flats s. Nuts: s, height m.
    Washers: inner/outer diameter, thickness."""

    part_id: str
    kind: PartKind
    metric: int
    across_flats: float = 0.0
    height: float = 0.0
    shank_diameter: float = 0.0
    length: float = 0.0
    inner_diameter: float = 0.0
    outer_diameter: float = 0.0
    mass_g: float = 0.0
    task_part: bool = True


KIT: dict[str, KitPart] = {
    p.part_id: p
    for p in (
        KitPart("bolt_m16x50", PartKind.BOLT, 16, across_flats=24, height=10, shank_diameter=16, length=50, mass_g=9.2),
        KitPart("bolt_m24x70", PartKind.BOLT, 24, across_flats=36, height=15, shank_diameter=24, length=70, mass_g=29.7),
        KitPart("bolt_m30x100", PartKind.BOLT, 30, across_flats=46, height=18.7, shank_diameter=30, length=100, mass_g=64.5),
        KitPart("nut_m24", PartKind.NUT, 24, across_flats=36, height=21.5, mass_g=10.6),
        KitPart("nut_m30", PartKind.NUT, 30, across_flats=46, height=25.6, mass_g=21.0),
        KitPart("nut_m36", PartKind.NUT, 36, across_flats=55, height=31, mass_g=36.2),
        KitPart("washer_m33", PartKind.WASHER, 33, height=5, inner_diameter=34, outer_diameter=60, mass_g=6.5),
        KitPart("nut_m12", PartKind.NUT, 12, across_flats=18, height=10.8, mass_g=1.4, task_part=False),
        KitPart("nut_m16", PartKind.NUT, 16, across_flats=24, height=14.8, mass_g=3.3, task_part=False),
        KitPart("nut_m20", PartKind.NUT, 20, across_flats=30, height=18, mass_g=6.2, task_part=False),
        KitPart("washer_m12", PartKind.WASHER, 12, height=2.5, inner_diameter=13, outer_diameter=24, mass_g=0.5, task_part=False),
        KitPart("washer_m16", PartKind.WASHER, 16, height=3, inner_diameter=17, outer_diameter=30, mass_g=1.0, task_part=False),
        KitPart("washer_m20", PartKind.WASHER, 20, height=3, inner_diameter=21, outer_diameter=37, mass_g=1.5, task_part=False),
    )
}


@dataclass(frozen=True)
class FixtureSeat:
    """A seat on the fixture. `xy` is fixture-local; `size` is the bore diameter or the pocket's
    across-flats; `floor_z` is the seat floor height; `part_id` is the kit part it takes."""

    seat_id: str
    kind: SeatKind
    xy: tuple[float, float]
    size: float
    depth: float
    floor_z: float
    part_id: str


FIXTURE_TOP_Z = 115.0
TRAY_INNER_X = (-121.0, -26.0)
TRAY_INNER_Y = (-111.0, 111.0)
TRAY_FLOOR_Z = 4.0

SEATS: dict[str, FixtureSeat] = {
    s.seat_id: s
    for s in (
        FixtureSeat("bore_m16", SeatKind.HOLE, (7.2, 3.5), 20.0, 55.0, 60.0, "bolt_m16x50"),
        FixtureSeat("bore_m24", SeatKind.HOLE, (7.2, 86.0), 28.0, 75.0, 40.0, "bolt_m24x70"),
        FixtureSeat("bore_m30", SeatKind.HOLE, (7.2, -82.5), 35.0, 105.0, 10.0, "bolt_m30x100"),
        FixtureSeat("hex_m24", SeatKind.HEX_POCKET, (77.35, -82.5), 41.0, 10.0, FIXTURE_TOP_Z - 10.0, "nut_m24"),
        FixtureSeat("hex_m30", SeatKind.HEX_POCKET, (77.35, 77.5), 51.0, 13.0, FIXTURE_TOP_Z - 13.0, "nut_m30"),
        FixtureSeat("hex_m36", SeatKind.HEX_POCKET, (77.35, -5.0), 60.0, 15.0, FIXTURE_TOP_Z - 15.0, "nut_m36"),
    )
}


def matching_seat(part_id: str) -> FixtureSeat | None:
    """The hole or hex pocket that matches a kit part, or None (washers, clutter)."""
    for seat in SEATS.values():
        if seat.part_id == part_id:
            return seat
    return None
