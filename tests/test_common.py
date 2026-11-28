"""Shared types and kit tables; cross-checked against the pack when pack/ is present."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from policy.common import HOME_Q, KIT, SEATS, PartKind, SeatKind, matching_seat
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec

PACK_ASSETS = Path(__file__).resolve().parents[1] / "pack" / "engine" / "rc_engine" / "assets"


def test_every_fixture_seat_takes_a_kit_task_part() -> None:
    for seat in SEATS.values():
        assert KIT[seat.part_id].task_part
        assert matching_seat(seat.part_id) is seat


def test_kit_has_seven_task_parts_and_six_clutter() -> None:
    assert sum(p.task_part for p in KIT.values()) == 7
    assert sum(not p.task_part for p in KIT.values()) == 6
    assert matching_seat("washer_m33") is None


def test_dataclasses_compose() -> None:
    part = PartEstimate("p0", "bolt_m16x50", (0.5, 0.0, -0.18), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(FixtureEstimate((0.59, 0.0, -0.187), 0.0), (part,))
    spec = TaskSpec((Placement("p0", "bore_m16", SeatKind.HOLE),))
    assert scene.part("p0").kit.kind is PartKind.BOLT
    assert spec.placements[0].seat in SEATS


@pytest.mark.skipif(not PACK_ASSETS.exists(), reason="pack/ not unzipped")
def test_seats_match_fixture_json() -> None:
    fixture = json.loads((PACK_ASSETS / "fixture" / "fixture_v3.json").read_text())
    for bore in fixture["bores"]:
        seat = SEATS[bore["id"]]
        assert seat.xy == tuple(bore["xy"]) and seat.size == bore["diameter"] and seat.floor_z == bore["floor_z"]
    for pocket in fixture["hex_pockets"]:
        seat = SEATS[pocket["id"]]
        assert seat.xy == tuple(pocket["xy"]) and seat.size == pocket["across_flats"] and seat.depth == pocket["depth"]


@pytest.mark.skipif(not PACK_ASSETS.exists(), reason="pack/ not unzipped")
def test_home_q_matches_engine() -> None:
    text = (PACK_ASSETS.parent / "embodiment.py").read_text()
    line = next(l for l in text.splitlines() if l.startswith("HOME_Q"))
    engine = tuple(float(v) for v in line.split("(", 1)[1].rstrip(")").split(","))
    assert engine == HOME_Q


@pytest.mark.skipif(not PACK_ASSETS.exists(), reason="pack/ not unzipped")
def test_kit_ids_match_fastener_manifest() -> None:
    manifest = (PACK_ASSETS / "fasteners" / "manifest.json").read_text()
    for part_id in KIT:
        assert part_id in manifest
