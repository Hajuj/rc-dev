"""Evaluate goal-wrist seat occupancy against B35 episode metadata.

    python -m tools.eval.goal_diff_eval /path/to/b35-recordings
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from policy.common.kit import SEATS, SeatKind  # noqa: E402
from policy.common.types import FixtureEstimate  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402
from policy.perception.camera import Camera, camera_from_mujoco, quat_wxyz_to_matrix  # noqa: E402
from policy.taskspec import config  # noqa: E402
from policy.taskspec.goal_diff import goal_occupancy  # noqa: E402

EVAL_SEATS = tuple(seat_id for seat_id, seat in SEATS.items() if seat.kind in (SeatKind.HOLE, SeatKind.HEX_POCKET))


def evaluate(root: Path, camera: Camera) -> str:
    metadata = sorted(path for path in root.rglob("meta.json")
                      if not any(part.startswith(".recording-") for part in path.relative_to(root).parts))
    if not metadata:
        raise ValueError(f"no recorded episodes with meta.json under {root}")

    counts: dict[str, Counter[str]] = {seat: Counter() for seat in EVAL_SEATS}
    misses: list[str] = []
    tasks: set[str] = set()
    for path in metadata:
        image_path = path.parent / "goal" / "wrist.jpg"
        if not image_path.is_file():
            raise ValueError(f"missing goal image: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not decode goal image: {image_path}")
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            x, y, z, qw, qx, qy, qz = (float(v) for v in meta["fixture_pose"])
            if not all(map(math.isfinite, (x, y, z, qw, qx, qy, qz))) or not math.hypot(qw, qx, qy, qz):
                raise ValueError("fixture pose must be finite with a nonzero quaternion")
            rotation = quat_wxyz_to_matrix((qw, qx, qy, qz))
            fixture = FixtureEstimate((x, y, z), math.atan2(rotation[1, 0], rotation[0, 0]))
            truth = {g.get("seat") for g in meta["goals"] if g.get("seat") in EVAL_SEATS}
            tasks.add(meta["task"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid episode metadata in {path}: {exc}") from exc
        occupancy = goal_occupancy(image, camera, fixture)
        filled = occupancy.filled_seats()
        errors: list[str] = []
        for seat in EVAL_SEATS:
            expected, predicted = seat in truth, seat in filled
            outcome = ("TP" if expected else "FP") if predicted else ("FN" if expected else "TN")
            counts[seat][outcome] += 1
            if expected != predicted:
                score = occupancy.seats[seat]
                errors.append(f"{outcome} {seat} (filled={score.filled:.3f}, visible={score.visible:.3f})")
        if errors:
            misses.append(f"- {path.parent.relative_to(root)}: {'; '.join(errors)}")

    lines = [f"Scenes: {len(metadata)} across {len(tasks)} tasks; exact seat match: "
             f"{len(metadata) - len(misses)}/{len(metadata)}", "",
             "| Seat | TP | FP | TN | FN |", "| --- | ---: | ---: | ---: | ---: |"]
    for seat, count in counts.items():
        lines.append(f"| {seat} | {count['TP']} | {count['FP']} | {count['TN']} | {count['FN']} |")
    return "\n".join([*lines, "", f"Misses ({len(misses)} scenes):", *(misses or ["- None"])])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, help="directory containing B35 episodes")
    args = parser.parse_args(argv)
    pose = Kinematics().wrist_camera(config.GOAL_ARM_Q)
    camera = camera_from_mujoco(pose.position, pose.rotation)
    try:
        print(evaluate(args.recordings, camera))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
