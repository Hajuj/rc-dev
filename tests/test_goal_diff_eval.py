"""Evaluation of B35 goal images and labels with the B18 policy classifier."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import pytest

from test_goal_diff import POSES, camera_over, render
from tools.eval.goal_diff_eval import evaluate, main


def _episode(root: Path, label: str, goals: list[dict[str, str]], filled: set[str]) -> Path:
    fixture = POSES[0]
    half = fixture.yaw / 2
    folder = root / label
    (folder / "goal").mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({
        "task": "test",
        "fixture_pose": [*fixture.position, math.cos(half), 0, 0, math.sin(half)],
        "goals": goals,
    }), encoding="utf-8")
    image = render(fixture, camera_over(fixture), filled)
    assert cv2.imwrite(str(folder / "goal" / "wrist.jpg"), image)
    return folder


def test_report_compares_unique_bore_and_pocket_goals(tmp_path: Path) -> None:
    _episode(tmp_path, "agree", [{"seat": "bore_m16"}, {"seat": "bore_m16"}, {"seat": "tray"}, {"on": "bolt"}],
             {"bore_m16"})
    _episode(tmp_path, "miss", [{"seat": "hex_m24"}], {"bore_m16"})
    _episode(tmp_path / ".recording-incomplete", "unpublished", [], set())
    report = evaluate(tmp_path, camera_over(POSES[0]))
    assert "Scenes: 2 across 1 tasks; exact seat match: 1/2" in report
    assert "| bore_m16 | 1 | 1 | 0 | 0 |" in report
    assert "| hex_m24 | 0 | 0 | 1 | 1 |" in report
    assert "| hex_m30 | 0 | 0 | 2 | 0 |" in report
    assert "| tray " not in report
    assert "Misses (1 scenes):" in report
    assert "- miss: FP bore_m16" in report and "FN hex_m24" in report


def test_missing_goal_cannot_count_as_empty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("mujoco")
    folder = _episode(tmp_path, "missing", [], set())
    (folder / "goal" / "wrist.jpg").unlink()
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path)])
    assert exc.value.code == 1
    assert "missing goal image:" in capsys.readouterr().err
