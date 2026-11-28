"""Our extra task pack (tools/tasks_extra): well-formed, public, covers the kit, valid seats and parts."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from policy.common.kit import KIT, SEATS, matching_seat
from tools.tasks_extra.validate import ENGINE_DIR, PACK_DIR, coverage, load_task_docs, scenes

TASKS = load_task_docs()
MIN_TASKS = 20


def test_every_file_is_one_wellformed_task() -> None:
    files = sorted(PACK_DIR.glob("*.json"))
    assert files
    for path in files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["kind"] == "tabletop", path.name
        assert path.stem == doc["task_id"], path.name


def test_enough_unique_public_tasks() -> None:
    ids = [t["task_id"] for t in TASKS]
    assert len(ids) >= MIN_TASKS
    assert len(set(ids)) == len(ids)
    for t in TASKS:
        assert t["visibility"] == "public", t["task_id"]  # hidden tasks get no render_pose ground truth
        assert "wire_id" not in t, t["task_id"]  # wire ids 1-4 belong to the organizers' tasks


def test_every_kit_part_is_used() -> None:
    used = coverage(TASKS)["used"]
    assert set(KIT) <= used
    assert used <= set(KIT)


def test_instruction_pools_are_varied() -> None:
    for t in TASKS:
        pool = t["instructions"]
        assert 8 <= len(pool) <= 12, t["task_id"]
        assert isinstance(pool[0], str), t["task_id"]  # the unconditional fallback


@pytest.mark.parametrize("task", TASKS, ids=[t["task_id"] for t in TASKS])
def test_goals_name_known_parts_and_seats(task: dict) -> None:
    for scene in scenes(task):
        kit_of = {p["id"]: p["part"] for p in scene["parts"]}
        for goal in scene["goals"]:
            part = kit_of[goal["part"]]
            assert KIT[part].task_part, goal
            seat = goal.get("seat")
            if seat is None:  # a washer on a standing bolt
                assert part.startswith("washer") and kit_of[goal["on"]].startswith("bolt"), goal
            elif seat == "tray":
                assert goal.get("pose", "standing") == "standing", goal
            else:
                assert seat in SEATS, goal
                if not part.startswith("washer"):
                    assert matching_seat(part) is SEATS[seat], goal
            if goal.get("on"):
                assert goal["on"] in kit_of, goal
        for decoy in scene.get("decoys", []):
            assert decoy["part"] in kit_of
            assert all(s == "tray" or s in SEATS for s in decoy["not_in"]), decoy


@pytest.mark.skipif(not (ENGINE_DIR / "rc_engine" / "packs.py").is_file(), reason="contestant pack not unzipped")
def test_engine_load_packs_accepts_the_pack() -> None:
    # A subprocess: the engine reads JSON in the locale encoding, and without MuJoCo the validator
    # installs a stand-in module that must not leak into this test session.
    run = subprocess.run([sys.executable, "-X", "utf8", str(PACK_DIR / "validate.py")],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert f"registered {len(TASKS)} tasks" in run.stdout
