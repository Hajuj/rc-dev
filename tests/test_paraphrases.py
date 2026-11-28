"""Resolve the B36 instruction corpus against labeled scenes."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate
from policy.taskspec import parse

DATA = Path(__file__).with_name("data") / "paraphrases.jsonl"
FIXTURE = FixtureEstimate((0.594, 0.009, -0.187), math.radians(-90.0))
IDENTITY = (1.0, 0.0, 0.0, 0.0)
CASES = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]


def test_paraphrase_corpus_size() -> None:
    assert len({case["text"] for case in CASES}) == len(CASES) >= 300


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case,
            id=f"L{line:03d}",
            marks=(
                pytest.mark.xfail(reason="known parser gap (B36)", raises=AssertionError, strict=False)
                if case.get("xfail") else ()
            ),
        )
        for line, case in enumerate(CASES, 1)
    ],
)
def test_paraphrase(case: dict) -> None:
    scene = SceneEstimate(
        FIXTURE,
        tuple(PartEstimate(track, kit, (x, y, -0.18), IDENTITY) for track, (kit, x, y) in case["scene"].items()),
        privileged=True,
    )
    spec = parse(case["text"], scene)
    actual = [(p.part_track_id, p.seat, p.on, p.pose) for p in spec.placements]
    expected = [tuple(p) for p in case["expected"]]
    if case["ordered"]:
        assert actual == expected, case["text"]
    else:
        assert Counter(actual) == Counter(expected), case["text"]
    assert spec.ordered == case["ordered"], case["text"]
