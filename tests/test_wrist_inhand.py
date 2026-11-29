"""Wrist in-hand datagen packaging and CNN evaluation helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.datagen.wrist_inhand import yaw_rotation
from tools.datagen.wrist_inhand_package import _load_rows, write_parquet


def test_yaw_rotation_is_proper_rotation():
    for yaw in (-1.2, 0.0, 0.37):
        rotation = yaw_rotation(yaw)
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        np.testing.assert_allclose(rotation[:, 2], [0.0, 0.0, 1.0])


def _row(tmp_path: Path, frame: str, seed: int, grasp: str, part: str) -> dict:
    image = tmp_path / "frames" / f"{frame}.jpg"
    image.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 36), (12, 34, 56)).save(image, quality=90)
    return {
        "frame_id": frame,
        "image_path": f"frames/{frame}.jpg",
        "task": "ex_bolt_m16_to_hole",
        "seed": seed,
        "profile": "public",
        "engine_step": 1,
        "capture_index": 0,
        "capture_kind": "insert",
        "move": {},
        "joint_pos": [0.0] * 6,
        "gripper": 0.1,
        "wrist_camera_position": [0.0] * 3,
        "wrist_camera_rotation": [float(x) for x in np.eye(3).ravel()],
        "tcp_position": [0.0] * 3,
        "tcp_rotation": [float(x) for x in np.eye(3).ravel()],
        "gt_bolt_position": [0.0] * 3,
        "gt_bolt_axis": [1.0, 0.0, 0.0],
        "gt_bolt_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "gt_tip_tcp": [0.0] * 3,
        "gt_axis_tcp": [1.0, 0.0, 0.0],
        "estimated_bolt_position": [0.0] * 3,
        "estimated_bolt_axis": [1.0, 0.0, 0.0],
        "estimated_tip_tcp": [0.0] * 3,
        "estimated_axis_tcp": [1.0, 0.0, 0.0],
        "part_track_id": "part0",
        "part_body": "part_bolt",
        "part_id": part,
        "bolt_kit": {"name": part, "kind": "bolt", "metric": 16, "shank_diameter": 0.016, "length": 0.05, "height": 0.01},
        "start_state": "standing",
        "seat": "back_left",
        "grasp_z_zz": -1.0 if grasp == "top_down" else -0.9,
        "grasp_type": grasp,
        "near_head_pick": False,
        "held_offset_y_m": 0.0,
        "held_offset_z_m": 0.0,
    }


def test_write_parquet_types_and_dedupe(tmp_path):
    pytest.importorskip("pyarrow")
    rows = [_row(tmp_path, "a", 0, "top_down", "bolt_m16x50"),
            _row(tmp_path, "b", 1, "tilted", "bolt_m24x70")]
    rows.append(dict(rows[0]))
    metadata = tmp_path / "metadata" / "rows.jsonl"
    metadata.parent.mkdir()
    metadata.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = _load_rows(tmp_path)
    assert len(loaded) == 2

    parquet_dir = tmp_path / "parquet"
    files = write_parquet(loaded, tmp_path, parquet_dir)
    assert len(files) == 1
    table_rows = list(parquet_dir.glob("*.parquet"))
    assert len(table_rows) == 1

    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(table_rows[0])
    assert table.num_rows == 2
    assert pa.types.is_binary(table.schema.field("image").type)
    assert table.column("seed").to_pylist() == [0, 1]
    assert table.column("grasp_type").to_pylist() == ["top_down", "tilted"]
    assert len(table.column("image")[0].as_py()) > 100
    meta = json.loads(table.column("metadata_json")[0].as_py())
    assert "image_jpeg_b64" not in meta


def test_metrics_and_seed_split():
    torch = pytest.importorskip("torch")
    from tools.train.wrist_inhand.train import metrics, split_rows

    rows = [{"seed": seed} for seed in range(4)]
    train, validation = split_rows(rows, val_seed_start=2)
    assert [row["seed"] for row in train] == [0, 1]
    assert [row["seed"] for row in validation] == [2, 3]

    val_rows = [{"grasp_type": "top_down", "part_id": "bolt_m16x50"},
                {"grasp_type": "tilted", "part_id": "bolt_m30x80"}]
    target = torch.zeros((2, 6))
    target[:, 3] = 1.0
    prediction = target.clone()
    prediction[0, 0] = 0.25
    prediction[1, 1] = -0.5
    result = metrics(val_rows, prediction.numpy(), target.numpy())
    assert result["overall"]["mae_x_mm"] == pytest.approx(0.125)
    assert result["overall"]["mae_y_mm"] == pytest.approx(0.25)
    assert result["groups"]["top_down"]["n"] == 1
    assert result["groups"]["tilted/bolt_m30x80"]["mae_y_mm"] == pytest.approx(0.5)
    assert result["overall"]["axis_mae_deg"] == pytest.approx(0.0)
