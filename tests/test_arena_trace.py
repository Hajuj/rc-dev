"""Pure parts of tools/eval/arena_trace.py: log parsing, goal shapes and the first-failing-stage classifier."""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("modal")
os.environ["RC_ARENA_TRACE_PURE"] = "1"  # no commit packing, no Modal image: classifier only

from tools.eval import arena_trace as at  # noqa: E402

TASK_HOLE = {"task_id": "t_hole", "visibility": "public",
             "parts": [{"id": "bolt", "part": "bolt_m24x70"}], "goals": [{"part": "bolt", "seat": "bore_m24"}]}
TASK_ORDERED = {"task_id": "t_ord", "visibility": "public", "ordered": True,
                "parts": [{"id": "washer", "part": "washer_m33"}, {"id": "nut", "part": "nut_m24"}],
                "goals": [{"part": "washer", "seat": "tray"}, {"part": "nut", "seat": "hex_m24"}]}
BASE = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def _bind(placements, parts, conf=0.9):
    return "[trace] " + json.dumps({"eid": "e1", "step": 40, "ev": "bind", "fixture_conf": conf,
                                    "parts": parts, "placements": placements})


def _ctl(idx, phase, step, notes=()):
    return "[trace] " + json.dumps({"eid": "e1", "step": step, "ev": "ctl", "idx": idx, "phase": phase,
                                    "notes": list(notes)})


def _episode(lines, rise=0.0, final_goals=None, **row):
    start = {"part_bolt": [0.5, -0.2, 0.01]}
    points = [{"step": 10, "parts": {"part_bolt": [0.5, -0.2, 0.01 + rise]}}]
    ep = {"seed": 0, "success": False, "end_reason": "step_limit", "steps": 1200, "log_lines": lines,
          "trace": {"reset": {"parts": start, "base": BASE}, "points": points, "final": {"first_met": [-1]}}}
    if final_goals is not None:
        ep["final_eval"] = {"goals": final_goals, "order_ok": True, "violations": []}
    return {**ep, **row}


PART_OK = [{"track": "p0", "kit": "bolt_m24x70", "pos": [0.5, -0.2, 0.01]}]
PLACE_OK = [{"track": "p0", "kit": "bolt_m24x70", "seat": "bore_m24", "on": "", "on_kit": "", "pose": ""}]


def test_goal_shapes():
    kits = {"b": "bolt_m16x50", "w": "washer_m33", "n": "nut_m24"}
    assert at.goal_shape([{"part": "b", "seat": "tray"}], kits) == "tray"
    assert at.goal_shape([{"part": "b", "seat": "tray", "pose": "standing"}], kits) == "standing"
    assert at.goal_shape([{"part": "b", "seat": "bore_m16"}], kits) == "hole"
    assert at.goal_shape([{"part": "w", "seat": "bore_m30"}], kits) == "washer_hole"
    assert at.goal_shape([{"part": "n", "seat": "hex_m24"}], kits) == "pocket"
    assert at.goal_shape([{"part": "w", "on": "b"}], kits) == "on_bolt"
    assert at.goal_shape([{"part": "w", "seat": "tray"}, {"part": "n", "seat": "tray"}], kits) == "multi"


def test_variant_by_seed():
    task = {"variants": [{"parts": [{"id": "a", "part": "nut_m24"}], "goals": [{"part": "a", "seat": "tray"}]},
                         {"parts": [{"id": "a", "part": "nut_m30"}], "goals": [{"part": "a", "seat": "tray"}]}]}
    assert at.part_kits(at.variant_of(task, 3)["parts"]) == {"a": "nut_m30"}


def test_parse_summary_line():
    line = ("[entry] abc123 step 57: fixture (0.612, -0.044) yaw 0.120 conf 0.93; 2/3 parts classified; "
            "2 placements [p0->bore_m30, ->hex_m24] conf 0.80; goal ok")
    s = at.parse_summary(line)
    assert s["eid"] == "abc123" and s["step"] == 57 and s["fixture_conf"] == pytest.approx(0.93)
    assert (s["classified"], s["detected"]) == (2, 3)
    assert s["placements"] == [("p0", "bore_m30"), ("", "hex_m24")]


def test_split_log_by_reset_offsets():
    text = "boot\n[entry] a step 1\n" + '[rc_sdk] x "POST /act HTTP/1.1" 200\n' + "[entry] b step 2\n"
    first = len("boot\n")
    second = text.index("[entry] b")
    out = at.split_log(text, {"a": first, "b": second})
    assert out == {"a": ["[entry] a step 1"], "b": ["[entry] b step 2"]}


def test_world_to_base_rotation():
    base = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # 180 deg about z
    assert at.world_to_base([1.5, 2.0, 0.3], base) == pytest.approx([-0.5, 0.0, 0.3])


def test_success_is_ok():
    assert at.classify({"seed": 0, "success": True}, TASK_HOLE)["stage"] == "ok"


def test_timeout_before_lift():
    ep = _episode([_bind(PLACE_OK, PART_OK)], end_reason="act_budget_exceeded", steps=300)
    assert at.classify(ep, TASK_HOLE)["stage"] == "timeout"


def test_safety_stop_after_lift_is_classified_by_progress():
    ep = _episode([_bind(PLACE_OK, PART_OK), _ctl(0, "pregrasp", 40)], rise=0.08, end_reason="protective_stop",
                  final_goals=[{"met": False, "pose_ok": False, "released": True, "at_rest": True,
                                "wrong_seat": None, "distance": 0.1, "measures": None}])
    out = at.classify(ep, TASK_HOLE)
    assert out["stage"] == "place" and out["end"] == "protective_stop"


def test_no_bind_is_perception():
    assert at.classify(_episode([]), TASK_HOLE)["stage"] == "perception"


def test_low_fixture_conf_and_unbound_part_are_perception():
    assert at.classify(_episode([_bind(PLACE_OK, PART_OK, conf=0.3)]), TASK_HOLE)["stage"] == "perception"
    unbound = [dict(PLACE_OK[0], track="", kit="")]
    assert at.classify(_episode([_bind(unbound, PART_OK)]), TASK_HOLE)["stage"] == "perception"


def test_misclassified_goal_part_is_perception():
    parts = [dict(PART_OK[0], kit="bolt_m30x100")]
    out = at.classify(_episode([_bind(PLACE_OK, parts)]), TASK_HOLE)
    assert out["stage"] == "perception" and "classified as bolt_m30x100" in out["cause"]


def test_wrong_seat_is_parse():
    wrong = [dict(PLACE_OK[0], seat="bore_m30")]
    assert at.classify(_episode([_bind(wrong, PART_OK)]), TASK_HOLE)["stage"] == "parse"


def test_not_lifted_is_grasp_and_lifted_is_place():
    lines = [_bind(PLACE_OK, PART_OK), _ctl(0, "pregrasp", 40), _ctl(0, "descend", 80), _ctl(0, "grasp", 120)]
    unmet = [{"met": False, "pose_ok": False, "released": True, "at_rest": True, "wrong_seat": None,
              "distance": 0.05, "measures": [{"label": "bolt_m24x70 tilt", "err": 0.3, "tol": 0.1}]}]
    grasp = at.classify(_episode(lines, rise=0.005, final_goals=unmet), TASK_HOLE)
    assert grasp["stage"] == "grasp" and "not lifted" in grasp["cause"]
    place = at.classify(_episode(lines, rise=0.09, final_goals=unmet), TASK_HOLE)
    assert place["stage"] == "place" and "tilt" in place["cause"]


def test_ordering():
    parts = [{"track": "p0", "kit": "washer_m33", "pos": [0.4, -0.3, 0.0]},
             {"track": "p1", "kit": "nut_m24", "pos": [0.6, -0.3, 0.0]}]
    places = [{"track": "p0", "kit": "washer_m33", "seat": "tray"}, {"track": "p1", "kit": "nut_m24", "seat": "hex_m24"}]
    ep = {"seed": 0, "success": False, "end_reason": "step_limit", "log_lines": [_bind(places, parts)],
          "trace": {"reset": {"parts": {"part_washer": [0.4, -0.3, 0.0], "part_nut": [0.6, -0.3, 0.0]}, "base": BASE},
                    "points": [{"step": 10, "parts": {"part_washer": [0.4, -0.3, 0.1],
                                                       "part_nut": [0.6, -0.3, 0.1]}}],
                    "final": {"first_met": [500, 300]}},
          "final_eval": {"goals": [{"met": True}, {"met": True}], "order_ok": False, "violations": []}}
    assert at.classify(ep, TASK_ORDERED)["stage"] == "ordering"
    swapped = list(reversed(places))
    ep["log_lines"] = [_bind(swapped, parts)]
    assert at.classify(ep, TASK_ORDERED)["stage"] == "parse"


def test_report_tables():
    rows = [{"task": "t_hole", "profile": p, "seed": s, "shape": "hole", "stage": st, "cause": c, "evidence": "e",
             "end": "step_limit"}
            for p, s, st, c in [("public", 0, "ok", "ok"), ("eval", 0, "grasp", "x"), ("eval", 1, "grasp", "x")]]
    report = at.render_report(rows, {"commit": "c", "hooks": True})
    assert "| t_hole | hole | s0 ok | s0 grasp · s1 grasp |" in report
    assert "| grasp | 2 | 67% |" in report
    assert "**grasp: x** ×2" in report
