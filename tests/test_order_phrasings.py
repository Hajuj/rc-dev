"""Grounding red-team cases. Order words that put the prerequisite AFTER the main clause ("A once B", "A, but first B", "A. Before that, B").

On an ordered task the engine counts goals only in order (rc_engine tabletop.py), so running A before B turns a
completed repetition into a partial one. The washer under a bolt must go down first whatever the wording."""
from __future__ import annotations

import math

import pytest

from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate, TaskSpec
from policy.taskspec import parse

FIXTURE = FixtureEstimate((0.594, 0.009, -0.187), math.radians(-90.0))
IDENTITY = (1.0, 0.0, 0.0, 0.0)
BOLT_NUT = {"b16": ("bolt_m16x50", 0.45, 0.25), "b24": ("bolt_m24x70", 0.40, 0.30), "n30": ("nut_m30", 0.50, -0.25)}
WASHER_BOLT = {"b30": ("bolt_m30x100", 0.45, 0.25), "w": ("washer_m33", 0.40, 0.30)}
NUT = "seat the nut in its matching hex pocket"
BOLT = "insert the smaller bolt into its matching hole"
BOLT_IN = "the smaller bolt is in its matching hole"
BOLT_THEN_NUT = [("b16", "bore_m16", ""), ("n30", "hex_m30", "")]


def _scene(parts: dict[str, tuple[str, float, float]]) -> SceneEstimate:
    return SceneEstimate(FIXTURE, tuple(PartEstimate(t, k, (x, y, -0.18), IDENTITY) for t, (k, x, y) in parts.items()),
                         privileged=True)


def _placements(spec: TaskSpec) -> list[tuple[str, str, str]]:
    return [(p.part_track_id, p.seat, p.on) for p in spec.placements]


def _cap(text: str) -> str:
    return text[0].upper() + text[1:]


PREREQUISITE_LAST = [
    f"{_cap(NUT)} once {BOLT_IN}.",
    f"{_cap(NUT)} as soon as {BOLT_IN}.",
    f"{_cap(NUT)} when {BOLT_IN}.",
    f"{_cap(NUT)} after {BOLT_IN}.",
    f"{_cap(NUT)}, after {BOLT_IN}.",
    f"{_cap(NUT)}, once {BOLT_IN}.",
    f"{_cap(NUT)}, but first {BOLT}.",
    "Seat the nut in its pocket, but first, put the smaller bolt in its hole.",
    f"{_cap(NUT)}, first {BOLT}.",
    f"{_cap(NUT)}. Before that, {BOLT}.",
    f"{_cap(NUT)}; before that, {BOLT}.",
    f"Do not {NUT} until {BOLT_IN}.",
    f"Don't {NUT} until {BOLT_IN}.",
]
PREREQUISITE_FIRST = [
    f"{_cap(BOLT)}, then {NUT}.",
    f"First {BOLT}, then {NUT}.",
    f"{_cap(BOLT)}. After that, {NUT}.",
    f"{_cap(BOLT)}; once that is done, {NUT}.",
    f"{_cap(BOLT)}, and when that is done {NUT}.",
    f"Once {BOLT_IN}, {NUT}.",
    f"When {BOLT_IN}, {NUT}.",
    f"After {BOLT_IN}, {NUT}.",
    f"Before you {NUT}, {BOLT}.",
    f"{_cap(BOLT)} before you {NUT}.",
]


@pytest.mark.parametrize("text", PREREQUISITE_LAST + PREREQUISITE_FIRST)
def test_bolt_runs_before_nut(text: str) -> None:
    spec = parse(text, _scene(BOLT_NUT))
    assert _placements(spec) == BOLT_THEN_NUT, text
    assert spec.ordered, text


@pytest.mark.parametrize("text", [
    "Insert the bolt through the washer into its matching hole, but first lay the washer over that hole.",
    "Insert the bolt through the washer into its matching hole. Before that, lay the washer over that hole.",
    "Lay the washer over the matching hole, then insert the bolt through the washer into its matching hole.",
])
def test_washer_goes_down_before_the_bolt_through_it(text: str) -> None:
    out = _placements(parse(text, _scene(WASHER_BOLT)))
    assert out == [("w", "bore_m30", ""), ("b30", "bore_m30", "w")], text


def test_two_bolts_trailing_condition() -> None:
    spec = parse("Put the M24 bolt in its matching hole once the M16 bolt is in its matching hole.", _scene(BOLT_NUT))
    assert [p[:2] for p in _placements(spec)] == [("b16", "bore_m16"), ("b24", "bore_m24")]
    assert spec.ordered


def test_single_step_with_when_stays_one_placement() -> None:
    spec = parse("Put the bolt in the tray when you are ready.", _scene({"b16": ("bolt_m16x50", 0.45, 0.25)}))
    assert _placements(spec) == [("b16", "tray", "")]


def test_goal_reader_keeps_the_parsers_choice_between_identical_parts() -> None:
    """The goal state says "one nut_m30 in the tray", not which one: the parser's spatial choice must stand."""
    from policy.learned.goal_reader import combine
    from policy.learned.goal_state import GoalState

    scene = _scene({"nA": ("nut_m30", 0.80, -0.40), "nB": ("nut_m30", 0.55, 0.20)})
    spec = parse("Put the nut nearer the tray in the tray.", scene)
    assert _placements(spec) == [("nB", "tray", "")]
    combined = combine(spec, GoalState(tray={"nut_m30": 1}, confidence=0.99), scene)
    assert _placements(combined) == [("nB", "tray", "")]


@pytest.mark.parametrize("text, nut_first", [
    ("Please seat the nut in its hex pocket, but only once you have stood the smaller bolt in its own hole.", False),
    ("Seat the nut in its matching hex pocket, before that bolt goes into its matching hole.", True),  # "that bolt"
])
def test_review_cases(text: str, nut_first: bool) -> None:
    out = _placements(parse(text, _scene({"b16": ("bolt_m16x50", 0.45, 0.25), "n30": ("nut_m30", 0.50, -0.25)})))
    expected = [("b16", "bore_m16", ""), ("n30", "hex_m30", "")]
    assert out == (expected[::-1] if nut_first else expected), text


@pytest.mark.parametrize("text, nut_first", [
    ("Put the nut in its pocket, first, and then put the bolt in its hole.", True),
    ("Put the bolt in its hole, once it is seated put the nut in its pocket.", False),
    ("Put the nut in its pocket, and after it the bolt in its hole.", True),
    ("Seat the nut, but first place the bolt.", False),
    ("Seat the nut, after placing the bolt.", False),
])
def test_placement_order_with_comma_modifiers(text: str, nut_first: bool) -> None:
    scene = _scene({"b16": BOLT_NUT["b16"], "n30": BOLT_NUT["n30"]})
    spec = parse(text, scene)
    assert spec.ordered
    expected = BOLT_THEN_NUT[::-1] if nut_first else BOLT_THEN_NUT
    assert [part for part, _, _ in _placements(spec)] == [part for part, _, _ in expected]
    if "in its" in text:
        assert _placements(spec) == expected


def test_but_first_resolves_elliptical_prerequisite() -> None:
    spec = parse("Put the larger bolt in its hole, but first put the smaller in its hole.", _scene(BOLT_NUT))
    assert spec.ordered
    assert _placements(spec) == [("b16", "bore_m16", ""), ("b24", "bore_m24", "")]


def test_but_first_resolves_a_smaller_one_before_reordering() -> None:
    text = ("Put the larger bolt in its hole, but first put the smaller one in its hole, "
            "once it is seated put the nut in its pocket.")
    spec = parse(text, _scene(BOLT_NUT))
    assert spec.ordered
    assert _placements(spec) == [("b16", "bore_m16", ""), ("b24", "bore_m24", ""), ("n30", "hex_m30", "")]


def test_but_first_keeps_upright_instruction_with_its_bolt() -> None:
    text = ("Put the nut in its pocket, but first put the larger bolt in the tray, "
            "once it is placed turn it upright.")
    spec = parse(text, _scene(BOLT_NUT))
    assert spec.ordered
    assert _placements(spec) == [("b24", "tray", ""), ("n30", "hex_m30", "")]
    assert spec.placements[0].pose == "standing"


def test_pronoun_condition_keeps_its_seat() -> None:
    """ "Once it covers the M24 hole": "it" is the washer, not the previous action."""
    text = ("Start with the washer. Once it covers the M24 hole, push the bolt through it into that hole "
            "until the head seats on the washer.")
    out = _placements(parse(text, _scene({"b24": ("bolt_m24x70", 0.45, 0.25), "w": ("washer_m33", 0.40, 0.30)})))
    assert out == [("w", "bore_m24", ""), ("b24", "bore_m24", "w")]


@pytest.mark.parametrize("text", [
    "When you're done, the tray should contain the washer and the nut.",
    "When finished, the M16 bolt should be in the 20 mm hole and the M24 bolt in the 28 mm hole.",
])
def test_end_state_when_is_not_an_order(text: str) -> None:
    scene = _scene({"b16": ("bolt_m16x50", 0.45, 0.25), "b24": ("bolt_m24x70", 0.40, 0.30),
                    "w": ("washer_m33", 0.40, -0.30), "n30": ("nut_m30", 0.50, -0.25)})
    assert not parse(text, scene).ordered


@pytest.mark.parametrize("tray_first", [True, False])
def test_goal_reader_keeps_each_twins_destination(tray_first: bool) -> None:
    from policy.learned.goal_reader import combine
    from policy.learned.goal_state import GoalState

    scene = _scene({"nA": ("nut_m30", 0.80, -0.40), "nB": ("nut_m30", 0.55, 0.20)})
    tray, pocket = "put the nut nearer the tray in the tray", "seat the other nut in its matching hex pocket"
    text = f"First {tray}, then {pocket}." if tray_first else f"First {pocket}, then {tray}."
    spec = parse(text, scene)
    state = GoalState(seats={"hex_m30": "nut_m30"}, tray={"nut_m30": 1}, confidence=0.99)
    assert sorted(_placements(combine(spec, state, scene))) == sorted(_placements(spec))
    assert ("nB", "tray", "") in _placements(spec)


def test_goal_reader_corrects_the_destination_but_keeps_the_twin() -> None:
    """The parser picked the right nut but the wrong seat; the reader's seat and the parser's nut both stand."""
    from policy.common.types import Placement
    from policy.learned.goal_reader import combine
    from policy.learned.goal_state import GoalState

    scene = _scene({"nA": ("nut_m30", 0.80, -0.40), "nB": ("nut_m30", 0.55, 0.20)})
    spec = TaskSpec((Placement("nB", "hex_m30"),), instruction="Move the nut nearer the tray to the collection area.")
    combined = combine(spec, GoalState(tray={"nut_m30": 1}, confidence=0.99), scene)
    assert _placements(combined) == [("nB", "tray", "")]
