"""B17: instruction parser. Every public instruction and a paraphrase set resolve to the right TaskSpec."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from policy.common.kit import KIT
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate, TaskSpec
from policy.taskspec import parse, parse_text

TASKS_DIR = Path(__file__).resolve().parents[1] / "pack" / "engine" / "rc_engine" / "assets" / "tasks"
# Nominal fixture pose in the base frame (pack cell.json `fixture.nominal`): tray toward +y.
FIXTURE = FixtureEstimate((0.594, 0.009, -0.187), math.radians(-90.0))
IDENTITY = (1.0, 0.0, 0.0, 0.0)
CLUTTER_XY = [(0.62, -0.42), (0.80, -0.42), (0.95, -0.25), (0.50, -0.30)]


def scene_of(parts: dict[str, tuple[str, tuple[float, float]]]) -> SceneEstimate:
    """track id -> (kit id, xy) as a privileged scene."""
    return SceneEstimate(FIXTURE, tuple(
        PartEstimate(tid, kit_id, (xy[0], xy[1], -0.18), IDENTITY) for tid, (kit_id, xy) in parts.items()
    ), privileged=True)


def placements(spec: TaskSpec) -> list[tuple[str, str, str, str]]:
    return [(p.part_track_id, p.seat, p.on, p.pose) for p in spec.placements]


# ------------------------------------------------------------------------------------- public tasks

def _public_cases() -> list[tuple[str, SceneEstimate, list[tuple[str, str, str, str]]]]:
    cases = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        task = json.loads(path.read_text())
        variants = task.get("variants") or [task]
        for variant in variants:
            parts = {p["id"]: (p["part"], tuple(p["spawn"]["xy"])) for p in variant["parts"]}
            for i, c in enumerate(task.get("clutter", [])):
                parts[f"clutter{i}"] = (c["part"], CLUTTER_XY[i % len(CLUTTER_XY)])
            scene = scene_of(parts)
            goals = [(g["part"], g.get("seat", ""), g.get("on", ""), g.get("pose", "")) for g in variant["goals"]]
            for inst in variant.get("instructions") or task.get("instructions", []):
                text = inst if isinstance(inst, str) else inst["text"]
                cases.append((text, scene, goals))
    return cases


PUBLIC = _public_cases() if TASKS_DIR.exists() else []


@pytest.mark.skipif(not PUBLIC, reason="pack/ not unzipped")
@pytest.mark.parametrize("text,scene,goals", PUBLIC, ids=[c[0][:60] for c in PUBLIC])
def test_public_instruction(text: str, scene: SceneEstimate, goals: list) -> None:
    spec = parse(text, scene)
    assert sorted(placements(spec)) == sorted(goals), text
    assert spec.confidence == 1.0, (text, spec.notes)


def test_public_instruction_count() -> None:
    if TASKS_DIR.exists():
        assert len(PUBLIC) >= 25


# --------------------------------------------------------------------------------------- paraphrases

S_TWO_BOLTS = scene_of({"bolt_m16x50": ("bolt_m16x50", (0.70, -0.30)), "bolt_m30x100": ("bolt_m30x100", (0.70, -0.12)),
                        "c0": ("nut_m12", CLUTTER_XY[0])})
S_THREE_BOLTS = scene_of({k: (k, xy) for k, xy in (("bolt_m16x50", (0.70, -0.30)), ("bolt_m24x70", (0.80, -0.20)),
                                                   ("bolt_m30x100", (0.70, -0.12)))})
S_TWO_NUTS = scene_of({"nut_m24": ("nut_m24", (0.85, -0.10)), "nut_m36": ("nut_m36", (0.75, -0.30)),
                       "c0": ("nut_m12", (0.65, -0.25))})
S_BOLT_NUT = scene_of({"bolt_m16x50": ("bolt_m16x50", (0.70, -0.30)), "nut_m30": ("nut_m30", (0.85, -0.10)),
                       "c0": ("washer_m12", CLUTTER_XY[0])})
S_WASHER_BOLT = scene_of({"washer_m33": ("washer_m33", (0.80, -0.25)), "bolt_m30x100": ("bolt_m30x100", (0.70, -0.12)),
                          "c0": ("nut_m16", CLUTTER_XY[0])})
S_WASHER_BOLT24 = scene_of({"washer_m33": ("washer_m33", (0.80, -0.25)), "bolt_m24x70": ("bolt_m24x70", (0.70, -0.12)),
                            "c0": ("nut_m16", CLUTTER_XY[0])})
S_NUTS_24_30 = scene_of({"nut_m24": ("nut_m24", (0.85, -0.10)), "nut_m30": ("nut_m30", (0.75, -0.30)),
                         "c0": ("washer_m12", CLUTTER_XY[0])})
S_NUTS_BOLT = scene_of({"nut_m24": ("nut_m24", (0.85, -0.10)), "nut_m36": ("nut_m36", (0.75, -0.30)),
                        "bolt_m24x70": ("bolt_m24x70", (0.65, -0.20))})


def one(kit_id: str) -> SceneEstimate:
    return scene_of({kit_id: (kit_id, (0.72, -0.22)), "c0": ("washer_m16", CLUTTER_XY[0]), "c1": ("nut_m20", CLUTTER_XY[1])})


B16, B24, B30 = "bolt_m16x50", "bolt_m24x70", "bolt_m30x100"
N24, N30, N36, W33 = "nut_m24", "nut_m30", "nut_m36", "washer_m33"

# (instruction, scene, expected placements (part, seat, on, pose), ordered)
PARAPHRASES: list[tuple[str, SceneEstimate, list[tuple[str, str, str, str]], bool]] = [
    # -> tray
    ("Put the nut in the tray.", one(N30), [(N30, "tray", "", "")], False),
    ("Drop the washer in the tray please.", one(W33), [(W33, "tray", "", "")], False),
    ("Move the M24 nut to the tray", S_TWO_NUTS, [(N24, "tray", "", "")], False),
    ("Place the larger nut in the tray", S_TWO_NUTS, [(N36, "tray", "", "")], False),
    ("Put the smallest nut in the tray", S_TWO_NUTS, [(N24, "tray", "", "")], False),
    ("Put the bolt into the tray", one(B24), [(B24, "tray", "", "")], False),
    ("Pick the nut up and put it in the tray", one(N36), [(N36, "tray", "", "")], False),
    ("Grab the washer, then drop it into the tray.", one(W33), [(W33, "tray", "", "")], False),
    ("Carry the larger washer to the tray", one(W33), [(W33, "tray", "", "")], False),
    ("Place the thinnest bolt in the tray", S_THREE_BOLTS, [(B16, "tray", "", "")], False),
    ("Put the bolt farthest from the robot into the tray", S_TWO_BOLTS, [(B16, "tray", "", "")], False),
    ("Put the bolt closest to the robot in the tray", S_TWO_BOLTS, [(B30, "tray", "", "")], False),
    ("Put the M 16 bolt into the bin", S_THREE_BOLTS, [(B16, "tray", "", "")], False),
    # bolt -> hole
    ("Insert the bolt into its hole", one(B30), [(B30, "bore_m30", "", "")], False),
    ("Put the M24 bolt in the matching hole", S_THREE_BOLTS, [(B24, "bore_m24", "", "")], False),
    ("Insert the longest bolt into the hole that fits it", S_THREE_BOLTS, [(B30, "bore_m30", "", "")], False),
    ("Insert the shortest bolt into the 20 mm hole", S_THREE_BOLTS, [(B16, "bore_m16", "", "")], False),
    ("Put the medium bolt in its bore", S_THREE_BOLTS, [(B24, "bore_m24", "", "")], False),
    ("Slot the 70 mm bolt into its hole", S_THREE_BOLTS, [(B24, "bore_m24", "", "")], False),
    ("Insert the M30x100 bolt into the largest hole", S_THREE_BOLTS, [(B30, "bore_m30", "", "")], False),
    ("Insert the M30 × 100 bolt into the hole that matches its size", S_THREE_BOLTS, [(B30, "bore_m30", "", "")], False),
    ("Seat the bolt", one(B16), [(B16, "bore_m16", "", "")], False),
    ("Put the M16 bolt in the M16 hole", S_THREE_BOLTS, [(B16, "bore_m16", "", "")], False),
    ("Insert the 16 mm bolt into its hole", S_THREE_BOLTS, [(B16, "bore_m16", "", "")], False),
    ("Put the bigger bolt into the hole that matches its size", S_TWO_BOLTS, [(B30, "bore_m30", "", "")], False),
    ("Insert the screw into its hole", one(B24), [(B24, "bore_m24", "", "")], False),
    ("Put the bolt next to the tray in its hole", S_TWO_BOLTS, [(B30, "bore_m30", "", "")], False),
    ("Insert the bolt that is shorter into the hole that matches its size", S_TWO_BOLTS, [(B16, "bore_m16", "", "")], False),
    ("Put the smaller of the two bolts in its matching hole", S_TWO_BOLTS, [(B16, "bore_m16", "", "")], False),
    ("Fit the long bolt into the correct hole", S_TWO_BOLTS, [(B30, "bore_m30", "", "")], False),
    # nut -> hex pocket
    ("Seat the nut in its hex pocket", one(N24), [(N24, "hex_m24", "", "")], False),
    ("Put the larger nut into the hexagonal pocket that matches its size", S_TWO_NUTS, [(N36, "hex_m36", "", "")], False),
    ("Place the smaller nut in the matching hex socket", S_TWO_NUTS, [(N24, "hex_m24", "", "")], False),
    ("Put the M36 nut in the 60 mm pocket", S_TWO_NUTS, [(N36, "hex_m36", "", "")], False),
    ("Drop the nut into the hex hole that fits it", one(N30), [(N30, "hex_m30", "", "")], False),
    ("Place the M30 nut in the 51 mm hex pocket", one(N30), [(N30, "hex_m30", "", "")], False),
    ("Place the nut in the 41 mm pocket", one(N24), [(N24, "hex_m24", "", "")], False),
    ("Seat the nut", one(N36), [(N36, "hex_m36", "", "")], False),
    ("Put the nut farther from the tray in its pocket", S_TWO_NUTS, [(N36, "hex_m36", "", "")], False),
    ("Put the nut nearer the tray in its hex pocket", S_TWO_NUTS, [(N24, "hex_m24", "", "")], False),
    ("Put the nut in the hex pocket with the right size", one(N30), [(N30, "hex_m30", "", "")], False),
    # washer shapes
    ("Lay the washer flat over the 35 mm hole", S_WASHER_BOLT, [(W33, "bore_m30", "", "")], False),
    ("Put the washer over the matching hole", S_WASHER_BOLT, [(W33, "bore_m30", "", "")], False),
    ("Place the washer over the largest hole", S_WASHER_BOLT, [(W33, "bore_m30", "", "")], False),
    ("Insert the bolt through the washer into its hole", S_WASHER_BOLT, [(B30, "bore_m30", W33, "")], False),
    ("Push the M30 bolt through the washer and into the 35 mm bore", S_WASHER_BOLT, [(B30, "bore_m30", W33, "")], False),
    ("Insert the bolt with the washer under its head into the 35 mm hole", S_WASHER_BOLT, [(B30, "bore_m30", W33, "")], False),
    ("Put the washer on the hole, then push the bolt through the washer into the hole", S_WASHER_BOLT,
     [(W33, "bore_m30", "", ""), (B30, "bore_m30", W33, "")], True),
    ("Slide the washer onto the bolt", S_WASHER_BOLT, [(W33, "", B30, "")], False),
    ("Put the washer around the bolt standing on its head", S_WASHER_BOLT, [(W33, "", B30, "")], False),
    ("Drop the washer onto the standing bolt", S_WASHER_BOLT, [(W33, "", B30, "")], False),
    ("Stand the bolt on its head in the tray, then put the washer onto it", S_WASHER_BOLT,
     [(B30, "tray", "", "standing"), (W33, "", B30, "")], True),
    ("Put the washer in the tray and the bolt in its hole", S_WASHER_BOLT, [(W33, "tray", "", ""), (B30, "bore_m30", "", "")], False),
    # standing in the tray
    ("Stand the bolt on its head in the tray", one(B24), [(B24, "tray", "", "standing")], False),
    ("Place the bolt upright in the tray, head down", one(B24), [(B24, "tray", "", "standing")], False),
    ("Stand the bolt on its head", one(B16), [(B16, "tray", "", "standing")], False),
    ("Put the short bolt in the tray standing on its head", S_TWO_BOLTS, [(B16, "tray", "", "standing")], False),
    # two placements, order
    ("Put both nuts in their pockets", S_TWO_NUTS, [(N24, "hex_m24", "", ""), (N36, "hex_m36", "", "")], False),
    ("Put the two bolts in the tray", S_TWO_BOLTS, [(B16, "tray", "", ""), (B30, "tray", "", "")], False),
    ("Fit each nut into the pocket that matches it", S_TWO_NUTS, [(N24, "hex_m24", "", ""), (N36, "hex_m36", "", "")], False),
    ("First put the larger nut in its pocket, then the smaller one in its pocket", S_TWO_NUTS,
     [(N36, "hex_m36", "", ""), (N24, "hex_m24", "", "")], True),
    ("Seat the nut after inserting the bolt", S_BOLT_NUT, [(B16, "bore_m16", "", ""), (N30, "hex_m30", "", "")], True),
    ("Insert the bolt before seating the nut", S_BOLT_NUT, [(B16, "bore_m16", "", ""), (N30, "hex_m30", "", "")], True),
    ("Put the nut in its pocket and the bolt in its hole, in any order", S_BOLT_NUT,
     [(N30, "hex_m30", "", ""), (B16, "bore_m16", "", "")], False),
    ("Put the bolt and the nut in the tray", S_BOLT_NUT, [(B16, "tray", "", ""), (N30, "tray", "", "")], False),
    ("Put the bolt and the nut into their matching seats", S_BOLT_NUT, [(B16, "bore_m16", "", ""), (N30, "hex_m30", "", "")], False),
    ("Place the bolt in its hole, then the nut in its pocket", S_BOLT_NUT, [(B16, "bore_m16", "", ""), (N30, "hex_m30", "", "")], True),
    ("Seat the nut in its pocket; insert the bolt into its hole.", S_BOLT_NUT, [(N30, "hex_m30", "", ""), (B16, "bore_m16", "", "")], False),
    ("Put the larger of the two nuts into its hex pocket, then the bolt into its hole", S_NUTS_BOLT,
     [(N36, "hex_m36", "", ""), (B24, "bore_m24", "", "")], True),
    ("Insert the M24 bolt, then put the smaller nut in the tray", S_NUTS_BOLT, [(B24, "bore_m24", "", ""), (N24, "tray", "", "")], True),
    ("Put the bolt in its hole and then the larger nut in its pocket", S_NUTS_BOLT,
     [(B24, "bore_m24", "", ""), (N36, "hex_m36", "", "")], True),
    ("Put the larger nut in its pocket, then the other nut in the tray", S_TWO_NUTS,
     [(N36, "hex_m36", "", ""), (N24, "tray", "", "")], True),
    # nut into a larger pocket (explicit size, anaphoric "one", colon heading, offset, negated matching seat)
    ("Drop the M24 nut into the biggest hex pocket", one(N24), [(N24, "hex_m36", "", "")], False),
    ("Set the nut in the 60 mm socket, not the one that matches it", one(N24), [(N24, "hex_m36", "", "")], False),
    ("Place the nut one pocket size up", one(N24), [(N24, "hex_m30", "", "")], False),
    ("Put the M24 nut into the next larger pocket", one(N24), [(N24, "hex_m30", "", "")], False),
    ("Put the smaller nut in the tray. Next larger nut goes in its pocket.", S_TWO_NUTS,
     [(N24, "tray", "", ""), (N36, "hex_m36", "", "")], True),
    ("In its spot the larger nut stays put; move the nuts into the tray.", S_TWO_NUTS,
     [(N24, "tray", "", "")], False),
    ("Seat each nut one size up", S_NUTS_24_30, [(N24, "hex_m30", "", ""), (N30, "hex_m36", "", "")], False),
    ("Seat the nut in the largest one", one(N24), [(N24, "hex_m36", "", "")], False),
    ("Put the bigger nut into the largest hex pocket and the smaller nut into the middle one", S_NUTS_24_30,
     [(N30, "hex_m36", "", ""), (N24, "hex_m30", "", "")], False),
    ("Move both nuts one size up: the small nut in the 51 mm pocket, the big nut in the largest one", S_NUTS_24_30,
     [(N24, "hex_m30", "", ""), (N30, "hex_m36", "", "")], False),
    ("Each nut goes one pocket size up.", S_NUTS_24_30,
     [(N24, "hex_m30", "", ""), (N30, "hex_m36", "", "")], False),
    # bolt into a larger hole
    ("Drive the M24 bolt into the 35 mm bore", one(B24), [(B24, "bore_m30", "", "")], False),
    ("Put the bolt into the largest bore, not the matching one", one(B24), [(B24, "bore_m30", "", "")], False),
    ("Put the bolt into the largest bore, not the one that matches the bolt", one(B24), [(B24, "bore_m30", "", "")], False),
    ("Drop the bolt one hole size up", one(B16), [(B16, "bore_m24", "", "")], False),
    # bolt through washer (non-M30 bolt/hole, bolt-matched washer hole, mid-clause order adverb, larger hole)
    ("Set the washer over the bore that fits the bolt, then drive the bolt through the washer into that bore",
     S_WASHER_BOLT24, [(W33, "bore_m24", "", ""), (B24, "bore_m24", W33, "")], True),
    ("Cover the bolt's hole with the washer first, then feed the bolt through the washer",
     S_WASHER_BOLT24, [(W33, "bore_m24", "", ""), (B24, "bore_m24", W33, "")], True),
    ("Place the washer on the 28 mm bore first; the M24 bolt then passes through it",
     S_WASHER_BOLT24, [(W33, "bore_m24", "", ""), (B24, "bore_m24", W33, "")], True),
    ("Put the washer over the 35 mm hole first, then push the M24 bolt through it",
     S_WASHER_BOLT24, [(W33, "bore_m30", "", ""), (B24, "bore_m30", W33, "")], True),
    # washer over a non-M30 hole
    ("Rest the washer flat over the M16 hole", one(W33), [(W33, "bore_m16", "", "")], False),
    ("Place the washer over the 28 mm bore", one(W33), [(W33, "bore_m24", "", "")], False),
]


def test_at_least_sixty_paraphrases() -> None:
    assert len(PARAPHRASES) >= 60


@pytest.mark.parametrize("text,scene,expected,ordered", PARAPHRASES, ids=[p[0][:60] for p in PARAPHRASES])
def test_paraphrase(text: str, scene: SceneEstimate, expected: list, ordered: bool) -> None:
    spec = parse(text, scene)
    got = placements(spec)
    if ordered:
        assert got == expected, text
    else:
        assert sorted(got) == sorted(expected), text
    assert spec.ordered == ordered, text
    assert spec.confidence >= 0.99, (text, spec.notes)


# ------------------------------------------------------------------------------------------ robustness

def test_unknown_parts_give_low_confidence_not_errors() -> None:
    scene = SceneEstimate(FIXTURE, (PartEstimate("t0", "", (0.7, -0.2, -0.18), IDENTITY),
                                    PartEstimate("t1", "", (0.8, -0.2, -0.18), IDENTITY)))
    spec = parse("Insert the smaller bolt into its hole, then seat the nut in its hex pocket.", scene)
    assert len(spec.placements) == 2
    assert spec.confidence < 0.5


def test_ambiguous_bare_kind_is_flagged() -> None:
    spec = parse("Put the bolt in the tray", S_THREE_BOLTS)
    assert len(spec.placements) == 1 and spec.confidence < 0.99


def test_rereolve_after_sizes_known() -> None:
    program = parse_text("Insert the smaller bolt into the hole that matches its size")
    from policy.taskspec import resolve
    blind = SceneEstimate(FIXTURE, (PartEstimate("a", "", (0.7, -0.3, -0.18), IDENTITY),
                                    PartEstimate("b", "", (0.7, -0.1, -0.18), IDENTITY)))
    assert resolve(program, blind).confidence < 0.5
    seen = SceneEstimate(FIXTURE, (PartEstimate("a", B30, (0.7, -0.3, -0.18), IDENTITY),
                                   PartEstimate("b", B16, (0.7, -0.1, -0.18), IDENTITY)))
    spec = resolve(program, seen)
    assert placements(spec) == [("b", "bore_m16", "", "")] and spec.confidence == 1.0


def test_parse_never_raises_on_garbage() -> None:
    rng = random.Random(0)
    vocab = ["bolt", "nut", "washer", "tray", "hole", "pocket", "then", "and", "it", "the", "m24", "20mm", ",", "on",
             "through", "smaller", "standing", "after", "before", "its", "one", "both", "", "€", "\n", "999999mm"]
    scenes = [S_TWO_BOLTS, S_WASHER_BOLT, SceneEstimate(FIXTURE, ())]
    for _ in range(500):
        text = " ".join(rng.choice(vocab) for _ in range(rng.randint(0, 25)))
        spec = parse(text, rng.choice(scenes))
        assert isinstance(spec, TaskSpec)
        for p in spec.placements:
            assert p.seat in ("", "tray") or p.seat.startswith(("bore_", "hex_"))
    assert parse("", S_TWO_BOLTS).placements == ()
    assert parse("Do a little dance.", S_TWO_BOLTS).confidence == 0.0


def test_kit_ids_in_tests_exist() -> None:
    for kit_id in (B16, B24, B30, N24, N30, N36, W33):
        assert kit_id in KIT


# ---------------------------------------------------------------------- held-out: tools/tasks_extra

EXTRA_DIR = Path(__file__).resolve().parents[1] / "tools" / "tasks_extra"


def _extra_cases() -> list[tuple[str, SceneEstimate, list[tuple[str, str, str, str]]]]:
    cases = []
    for path in sorted(EXTRA_DIR.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        for variant in task.get("variants") or [task]:
            parts = {p["id"]: (p["part"], tuple(p["spawn"]["xy"])) for p in variant["parts"]}
            for i, c in enumerate(task.get("clutter", [])):
                parts[f"clutter{i}"] = (c["part"], CLUTTER_XY[i % len(CLUTTER_XY)])
            scene = scene_of(parts)
            goals = [(g["part"], g.get("seat", ""), g.get("on", ""), g.get("pose", "")) for g in variant["goals"]]
            for inst in variant.get("instructions") or task.get("instructions", []):
                if isinstance(inst, str):          # `when` phrasings depend on the spawn draw
                    cases.append((inst, scene, goals))
    return cases


def test_tasks_extra_phrasings_resolve_to_their_goals() -> None:
    cases = _extra_cases()
    if not cases:
        pytest.skip("no tools/tasks_extra tasks")
    wrong = [text for text, scene, goals in cases if sorted(placements(parse(text, scene))) != sorted(goals)]
    assert not wrong, wrong
    assert len(cases) >= 200
