import runpy
from pathlib import Path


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
