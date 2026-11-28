"""Metric accuracy of the scene reader on scene shards: what the policy's perception gets right, in millimetres.

    RC_WEIGHTS_DIR=<snapshot> python -m tools.eval.scene_reader_eval --data runs/<dir>/data --out runs/<dir>/reader-eval

For every `test-*` shard (fixed task files the reader never trained on) and every wrist view kind (HOME, high
look, low look) it runs `SceneReader.read` on the stored frame with the stored FK camera and compares with the
label: detection recall and precision, kit-id accuracy, start state, xy error, yaw error (modulo the part's
symmetry), fixture xy and yaw error. Parts whose centre lies in the gripper's part of the image are also reported
separately. A part counts as visible when it is in the frame with at least MIN_VISIBLE_PX pixels showing.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from policy.learned.scene_geometry import angle_error, symmetry_order
from policy.learned.scene_reader import SceneReader
from policy.perception.camera import Camera
from tools.train.scene_reader.train import MIN_VISIBLE_PX, VIEW_FRAMES

MATCH_RADIUS_M = 0.03
GRIPPER_ROW = 200            # image rows from here down are partly covered by the gripper in every wrist view


def _camera(view: dict) -> Camera:
    cam = view["camera"]
    return Camera(cam["focal_px"], 640, 360, np.asarray(cam["rot"], float).reshape(3, 3), np.asarray(cam["pos"], float))


def _decode(handle, span: list[int]) -> np.ndarray:
    import cv2

    handle.seek(span[0])
    return cv2.imdecode(np.frombuffer(handle.read(span[1]), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def evaluate(reader: SceneReader, shard: Path) -> dict[str, dict]:
    stats: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    with (shard / "frames.bin").open("rb") as frames, (shard / "labels.jsonl").open() as labels:
        for line in labels:
            label = json.loads(line)
            scene = label["scene"]
            for view_name, frame_name in VIEW_FRAMES.items():
                view = scene["views"].get(view_name)
                if view is None or frame_name not in label["views"]:
                    continue
                reading = reader.read(_decode(frames, label["views"][frame_name]), _camera(view))
                bucket = stats[view_name]
                bucket["frames"].append(1)
                if reading is None:
                    continue
                visible_keypoints = sum(1 for _, _, inside, hidden in view["keypoints"] if inside and not hidden)
                if visible_keypoints >= 6:
                    bucket["fixture_expected"].append(1)
                    if reading.fixture is not None:
                        bucket["fixture_xy_mm"].append(1000 * math.dist(reading.fixture.position[:2], scene["fixture"][:2]))
                        bucket["fixture_yaw_deg"].append(abs(math.degrees(math.remainder(
                            reading.fixture.yaw - scene["fixture"][2], math.tau))))
                used: set[int] = set()
                for part, seen in zip(scene["parts"], view["parts"]):
                    if not seen["in_frame"] or seen["visible_px"] < MIN_VISIBLE_PX or seen["hidden_by"] == "robot":
                        continue
                    groups = [bucket] + ([stats[view_name + " near gripper"]] if seen["px"][1] >= GRIPPER_ROW else [])
                    near = [(math.dist(d.position[:2], part["pos"][:2]), i) for i, d in enumerate(reading.parts)
                            if i not in used and math.dist(d.position[:2], part["pos"][:2]) < MATCH_RADIUS_M]
                    for group in groups:
                        group["parts"].append(1)
                    if not near:
                        continue
                    error, index = min(near)
                    used.add(index)
                    detection = reading.parts[index]
                    order = symmetry_order(part["kit"], part["state"])
                    for group in groups:
                        group["found"].append(1)
                        group["kit_ok"].append(float(detection.kit_id == part["kit"]))
                        group["state_ok"].append(float(detection.state == part["state"]))
                        group["xy_mm"].append(1000 * error)
                        if order and part["yaw"] is not None and detection.yaw is not None and \
                                part["state"] in ("lying", "flat", "on_edge"):
                            group["yaw_deg"].append(math.degrees(angle_error(detection.yaw, part["yaw"], order)))
                bucket["detections"].append(len(reading.parts))
                bucket["matched"].append(len(used))
    out = {}
    for name, bucket in stats.items():
        parts, found = len(bucket["parts"]), len(bucket["found"])
        row = {"parts": parts, "recall": found / max(parts, 1),
               "kit_ok": float(np.mean(bucket["kit_ok"])) if found else float("nan"),
               "state_ok": float(np.mean(bucket["state_ok"])) if found else float("nan"),
               "xy_median_mm": _percentile(bucket["xy_mm"], 50), "xy_p95_mm": _percentile(bucket["xy_mm"], 95),
               "yaw_median_deg": _percentile(bucket["yaw_deg"], 50), "yaw_p95_deg": _percentile(bucket["yaw_deg"], 95)}
        if "frames" in bucket:
            detections = sum(bucket["detections"])
            row |= {"frames": len(bucket["frames"]), "precision": sum(bucket["matched"]) / max(detections, 1),
                    "fixture_found": len(bucket["fixture_xy_mm"]) / max(len(bucket["fixture_expected"]), 1),
                    "fixture_xy_median_mm": _percentile(bucket["fixture_xy_mm"], 50),
                    "fixture_xy_p95_mm": _percentile(bucket["fixture_xy_mm"], 95),
                    "fixture_yaw_median_deg": _percentile(bucket["fixture_yaw_deg"], 50),
                    "fixture_yaw_p95_deg": _percentile(bucket["fixture_yaw_deg"], 95)}
        out[name] = row
    return out


def table(results: dict[str, dict[str, dict]]) -> str:
    head = ("| shard | view | parts | recall | precision | kit id | state | xy med / p95 mm | yaw med / p95 ° | "
            "fixture found | fixture xy med / p95 mm | fixture yaw med / p95 ° |")
    lines = [head, "|" + "---|" * 12]
    for shard, views in results.items():
        for view, r in views.items():
            fixture = (f"{r['fixture_found']:.0%} | {r['fixture_xy_median_mm']:.2f} / {r['fixture_xy_p95_mm']:.2f} | "
                       f"{r['fixture_yaw_median_deg']:.2f} / {r['fixture_yaw_p95_deg']:.2f}") if "frames" in r else "– | – | –"
            precision = f"{r['precision']:.1%}" if "frames" in r else "–"
            lines.append(f"| {shard} | {view} | {r['parts']} | {r['recall']:.1%} | {precision} | {r['kit_ok']:.1%} | "
                         f"{r['state_ok']:.1%} | {r['xy_median_mm']:.1f} / {r['xy_p95_mm']:.1f} | "
                         f"{r['yaw_median_deg']:.1f} / {r['yaw_p95_deg']:.1f} | {fixture} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="directory holding test-* shards")
    ap.add_argument("--weights", type=Path, default=None, help="snapshot directory (default: RC_WEIGHTS_DIR)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    reader = SceneReader.load(args.weights or os.environ["RC_WEIGHTS_DIR"])
    if reader is None:
        raise SystemExit("scene reader weights not found")
    results = {shard.name: evaluate(reader, shard) for shard in sorted(args.data.glob("test-*")) if shard.is_dir()}
    text = table(results)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "scene_reader_eval.md").write_text(text + "\n")
        (args.out / "scene_reader_eval.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
