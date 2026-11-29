import runpy
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]


def test_b33_eval_selects_every_extra_task_and_leaves_room_to_profile(monkeypatch) -> None:
    script_dir = ROOT / "tools" / "train" / "perception"
    monkeypatch.syspath_prepend(str(script_dir))
    eval_script = runpy.run_path(str(script_dir / "eval_parts_classify.py"))
    task_ids = eval_script["_task_ids"](None, ROOT / "tools" / "tasks_extra")
    assert len(task_ids) == 29 and len(set(task_ids)) == 29
    assert eval_script["_reset_options"]("eval", 0) == {"profile": "eval"}
    assert eval_script["_reset_options"]("public", 0) == {"profile": "public", "room": "workshop"}


def test_kit_metrics_separate_bolt_states(monkeypatch) -> None:
    script_dir = ROOT / "tools" / "train" / "perception"
    monkeypatch.syspath_prepend(str(script_dir))
    eval_script = runpy.run_path(str(script_dir / "eval_parts_classify.py"))
    row = dict(task="sample", seed=0, part_id="bolt_m16x50", pred_part_id="bolt_m16x50",
               xy_mm=2.0, latency_ms=12.0)
    summaries = eval_script["_kit_summaries"]([
        dict(row, state="lying", pred_state="lying"),
        dict(row, seed=1, state="on_head", pred_state="leaning", pred_part_id="bolt_m24x70", xy_mm=6.0),
    ])
    result = next(r for r in summaries if r["part_id"] == "bolt_m16x50")
    assert result["kind_size_pct"] == result["state_pct"] == 50.0
    assert result["by_state"]["lying"]["state_correct"] == 1
    assert result["by_state"]["on_head"]["state_correct"] == 0
    assert result["xy_mm"] == {"median": 4.0, "p95": 5.8, "max": 6.0}
    assert result["xy_under_3mm"] == 1
    assert result["latency_ms"]["p95"] == 12.0
    assert {"part_id": "nut_m36", "parts": 0} in summaries


def test_classifier_metrics_exclude_failed_captures_but_count_unresolved_views(monkeypatch) -> None:
    script_dir = ROOT / "tools" / "train" / "perception"
    monkeypatch.syspath_prepend(str(script_dir))
    summary = runpy.run_path(str(script_dir / "eval_parts_classify.py"))["_summary"]
    scored = dict(task="sample", seed=0, part_id="bolt_m16x50", state="lying",
                  pred_part_id="bolt_m16x50", pred_state="lying", xy_mm=2.0, latency_ms=12.0)
    unresolved = dict(scored, seed=1, pred_part_id="", pred_state="unknown", xy_mm=10.0)
    rejected = dict(unresolved, seed=2, xy_mm=None, latency_ms=None, capture_status="plan_rejected")
    stopped = dict(rejected, seed=3, capture_status="protective_stop")

    result = summary([scored, unresolved, rejected, stopped])
    assert result["parts"] == 4 and result["views"] == 2
    assert result["capture_failures"] == 2
    assert result["capture_failures_by_reason"] == {"plan_rejected": 1, "protective_stop": 1}
    assert result["kind_size_pct"] == result["state_pct"] == 50.0
    assert result["xy_mm"] == {"median": 6.0, "p95": 9.6, "max": 10.0}
    assert result["xy_under_3mm"] == 1

    no_views = summary([rejected, stopped])
    assert no_views["views"] == 0 and no_views["capture_failures"] == 2
    assert no_views["kind_size_pct"] is no_views["state_pct"] is no_views["xy_mm"] is None


def test_arm_eval_stops_sending_actions_at_protective_stop(monkeypatch) -> None:
    script_dir = ROOT / "tools" / "train" / "perception"
    monkeypatch.syspath_prepend(str(script_dir))
    monkeypatch.syspath_prepend(str(ROOT / "rc_sdk"))
    eval_script = runpy.run_path(str(script_dir / "eval_parts_classify.py"))
    response = {"episode_id": "ep", "done": True, "info": {
        "protective_stop": {"limit": "speed:tcp", "value": 0.7, "step": 2},
    }}
    calls = []

    def step(engine, path, payload):
        calls.append((path, len(payload["action"]["actions"])))
        return response

    def queue(episode, xy, height):
        episode.look_actions.extend([{}] * 20)
        return True

    policy = SimpleNamespace(state=SimpleNamespace(tracker=SimpleNamespace(reset=lambda: None)),
                             cfg=SimpleNamespace(gripper_open=1.0), _queue_look=queue)
    monkeypatch.setitem(eval_script["_arm_look"].__globals__, "post", step)
    episode = SimpleNamespace(episode_id="ep", look_actions=deque())
    render, status, final = eval_script["_arm_look"]("engine", {"step": 0}, (0, 0), policy, episode)
    assert render is None and status == "protective_stop" and final is response
    assert calls == [("/step", 16)]
    stops = {}
    eval_script["_record_stop"](final, stops, "task", 0)
    eval_script["_record_stop"](final, stops, "task", 0)
    assert eval_script["_safety_report"](stops)["counts"] == {
        "box": 0, "J1": 0, "J3": 0, "flange_speed": 1, "other": 0,
    }
