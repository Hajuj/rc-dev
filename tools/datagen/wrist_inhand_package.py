"""Parquet packaging helpers for wrist in-hand captures (importable without the Modal client)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((root / "metadata").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        # The controller's exact vertical grasps are about -1.0; its tilted near-head picks are about -0.955
        # (the failure mode this dataset measures), so do not use a loose -0.9 boundary.
        row["grasp_type"] = "top_down" if float(row["grasp_z_zz"]) < -0.99 else "tilted"
        unique.setdefault(row["frame_id"], row)
    return [unique[key] for key in sorted(unique)]


def _flatten_row(row: dict[str, Any], image: bytes) -> dict[str, Any]:
    kit = row["bolt_kit"]
    keys = (
        "frame_id", "task", "profile", "capture_kind", "joint_pos", "wrist_camera_position",
        "wrist_camera_rotation", "tcp_position", "tcp_rotation", "gt_bolt_position", "gt_bolt_axis",
        "gt_tip_tcp", "gt_axis_tcp", "estimated_bolt_position", "estimated_bolt_axis", "estimated_tip_tcp",
        "estimated_axis_tcp", "part_track_id", "part_body", "part_id", "start_state", "seat", "grasp_type")
    keep = {key: row[key] for key in keys}
    keep.update({
        "image": image,
        "seed": int(row["seed"]),
        "engine_step": int(row["engine_step"]),
        "capture_index": int(row["capture_index"]),
        "gripper": float(row["gripper"]),
        "grasp_z_zz": float(row["grasp_z_zz"]),
        "near_head_pick": bool(row["near_head_pick"]),
        "bolt_metric": int(kit["metric"]),
        "bolt_shank_diameter_mm": float(kit["shank_diameter"]),
        "bolt_length_mm": float(kit["length"]),
        "bolt_head_height_mm": float(kit["height"]),
        "metadata_json": json.dumps(row, separators=(",", ":")),
    })
    return keep


def write_parquet(rows: list[dict[str, Any]], root: Path, out_dir: Path, rows_per_shard: int = 512) -> list[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    for shard, start in enumerate(range(0, len(rows), rows_per_shard)):
        flattened = []
        for row in rows[start:start + rows_per_shard]:
            flattened.append(_flatten_row(row, (root / row["image_path"]).read_bytes()))
        name = f"train-{shard:05d}-of-{((len(rows) - 1) // rows_per_shard):05d}.parquet"
        pq.write_table(pa.Table.from_pylist(flattened), out_dir / name, compression="zstd")
        files.append(name)
    return files
