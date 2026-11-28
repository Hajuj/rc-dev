"""Goal-image reader (policy/learned): label vocabulary, binding to observed parts, parser + reader combination."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec
from policy.learned.goal_reader import GoalReader, combine, placements_from_state
from policy.learned.goal_state import GoalState, decode, encode, state_from_goals

ROOT = Path(__file__).resolve().parents[1]
TASK_DIRS = [ROOT / "tools" / "tasks_extra", ROOT / "tools" / "eval" / "tasks_holdout"]


def _task_goals() -> list[tuple[str, list[tuple[str, str, str, str]]]]:
    out = []
    for folder in TASK_DIRS:
        for path in sorted(folder.glob("*.json")):
            doc = json.loads(path.read_text())
            for i, scene in enumerate(doc.get("variants") or [doc]):
                kit = {p["id"]: p["part"] for p in scene["parts"]}
                goals = [(kit[g["part"]], g.get("seat", ""), kit.get(g.get("on", ""), ""), g.get("pose", ""))
                         for g in scene["goals"]]
                out.append((f"{doc['task_id']}#{i}", goals))
    return out


def test_task_files_found():
    assert len(_task_goals()) >= 40


@pytest.mark.parametrize("name,goals", _task_goals())
def test_goal_state_round_trip(name, goals):
    """Every proxy and held-out task's goals survive goals -> state -> class indices -> state -> goals."""
    state = decode(encode(state_from_goals(goals)))
    assert Counter(state.goals()) == Counter(goals), name


def _scene(parts: dict[str, str]) -> SceneEstimate:
    estimates = tuple(PartEstimate(track, kit_id, (0.6, -0.2, -0.18), (1.0, 0.0, 0.0, 0.0)) for track, kit_id in parts.items())
    return SceneEstimate(FixtureEstimate((0.59, 0.0, -0.187), 0.0), estimates)


def test_combine_keeps_the_parser_when_both_agree():
    scene = _scene({"a": "bolt_m16x50", "b": "nut_m30"})
    parsed = TaskSpec((Placement("b", "hex_m30"), Placement("a", "bore_m16")), ordered=True)
    state = state_from_goals([("bolt_m16x50", "bore_m16", "", ""), ("nut_m30", "hex_m30", "", "")])
    assert combine(parsed, state, scene) is parsed


def test_combine_drops_a_decoy_the_parser_added():
    scene = _scene({"short": "bolt_m16x50", "long": "bolt_m30x100"})
    parsed = TaskSpec((Placement("short", "tray"), Placement("long", "tray")))
    state = state_from_goals([("bolt_m16x50", "tray", "", "")])
    assert [p.part_track_id for p in combine(parsed, state, scene).placements] == ["short"]


def test_combine_fixes_the_seat_and_keeps_the_parser_order():
    scene = _scene({"small": "nut_m24", "large": "nut_m30"})
    parsed = TaskSpec((Placement("large", "hex_m30"), Placement("small", "hex_m24")), ordered=True)
    state = state_from_goals([("nut_m24", "hex_m30", "", ""), ("nut_m30", "hex_m36", "", "")])
    out = combine(parsed, state, scene)
    assert [(p.part_track_id, p.seat) for p in out.placements] == [("large", "hex_m36"), ("small", "hex_m30")]
    assert out.ordered


def test_combine_puts_the_washer_before_the_bolt_through_it():
    scene = _scene({"bolt": "bolt_m24x70", "washer": "washer_m33"})
    parsed = TaskSpec((Placement("bolt", "bore_m24"), Placement("washer", "bore_m30")))
    state = state_from_goals([("washer_m33", "bore_m24", "", ""), ("bolt_m24x70", "bore_m24", "washer_m33", "")])
    out = combine(parsed, state, scene)
    assert [(p.part_track_id, p.seat, p.on) for p in out.placements] == [("washer", "bore_m24", ""), ("bolt", "bore_m24", "washer")]


def test_combine_abstains_when_unsure_or_unbound():
    scene = _scene({"a": "bolt_m16x50"})
    parsed = TaskSpec((Placement("a", "tray"),))
    unsure = GoalState(seats={"bore_m16": "bolt_m16x50"}, confidence=0.5)
    assert combine(parsed, unsure, scene) is parsed
    assert combine(parsed, None, scene) is parsed
    unseen = state_from_goals([("nut_m36", "hex_m36", "", "")])       # no such part identified in the scene
    assert placements_from_state(unseen, scene) is None
    assert combine(parsed, unseen, scene) is parsed


def test_washer_on_standing_bolt_binds_both_parts():
    scene = _scene({"w": "washer_m33", "b": "bolt_m30x100"})
    state = state_from_goals([("washer_m33", "", "bolt_m30x100", "")])
    assert placements_from_state(state, scene) == (Placement("w", "", on="b"),)


def test_reader_without_weights_is_none(tmp_path):
    assert GoalReader.load(tmp_path) is None


def test_network_shapes_and_read(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import numpy as np

    from policy.learned.goal_net import VIEWS, build_net
    from policy.learned.goal_state import HEAD_SIZES

    net = build_net().eval()
    with torch.inference_mode():
        out = net(torch.zeros(2, len(VIEWS), 6, 72, 128))
    assert {k: tuple(v.shape) for k, v in out.items()} == {k: (2, *v) for k, v in HEAD_SIZES.items()}
    reader = GoalReader(net, torch.device("cpu"))
    frames = {view: np.zeros((72, 128, 3), np.uint8) for view in VIEWS}
    state = reader.read(frames, frames)
    assert isinstance(state, GoalState) and 0.0 <= state.confidence <= 1.0
    assert reader.read({"wrist": frames["wrist"]}, frames) is None    # a missing view never raises


def test_one_standing_twin_does_not_stand_the_other():
    goals = [("bolt_m16x50", "tray", "", "standing"), ("bolt_m16x50", "tray", "", "")]
    assert Counter(decode(encode(state_from_goals(goals))).goals()) == Counter(goals)


def test_instruction_pool_inside_the_output_folder_survives(tmp_path):
    from tools.eval.packs import build_task_packs

    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"bolt_to_tray": ["Put it in the tray."]}))
    build_task_packs(tmp_path, instructions=pool)
    profile = json.loads((tmp_path / "profiles" / "eval.json").read_text())
    assert profile["instructions"] == {"bolt_to_tray": ["Put it in the tray."]}


def test_entry_bind_uses_the_goal_state(monkeypatch):
    """TeamPolicy._bind: a confident goal state drops the decoy the parser added; without one the parser stands."""
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    import sys

    if str(ROOT / "rc_sdk") not in sys.path:      # the starter SDK is a folder, not an installed package
        sys.path.insert(0, str(ROOT / "rc_sdk"))
    from policy import entry

    policy = entry.TeamPolicy()
    scene = _scene({"short": "bolt_m16x50", "long": "bolt_m30x100"})
    parsed = TaskSpec((Placement("short", "tray"), Placement("long", "tray")))
    monkeypatch.setattr("policy.taskspec.parse", lambda instruction, scene: parsed)
    ep = entry.EpisodeContext("e1")
    ep.scene = scene
    policy._act_deadline = float("inf")
    policy._bind(ep, {"instruction": "x"}, 0)
    assert [p.part_track_id for p in ep.spec.placements] == ["short", "long"]
    ep.goal_state = state_from_goals([("bolt_m16x50", "tray", "", "")])
    policy._bind(ep, {"instruction": "x"}, 0)
    assert [p.part_track_id for p in ep.spec.placements] == ["short"]
