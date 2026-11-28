"""B13a eval: step-0 part detection (wrist home view) vs engine ground truth (`render_pose`).

    python tools/train/perception/eval_parts.py --seeds 0-49 [--out runs/<HHMM>-b13a]

Matches detections to ground-truth parts greedily within --match-mm on the table plane. Reports recall
per kit kind, false positives and xy error. GT xy is the part body origin.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for p in (REPO_ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_fixture import ROOMS, body_pose, parse_seeds, post  # noqa: E402
from policy.perception.camera import wrist_camera  # noqa: E402
from policy.perception.parts import detect_parts  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default="http://127.0.0.1:8090")
    ap.add_argument("--seeds", default="0-49")
    ap.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    ap.add_argument("--match-mm", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    found, total, false_pos, errors = defaultdict(int), defaultdict(int), 0, defaultdict(list)
    misses: list[str] = []
    for task in args.tasks.split(","):
        for i, seed in enumerate(parse_seeds(args.seeds)):
            r = post(args.engine, "/reset", {"task_id": task, "seed": seed, "max_steps": 1200, "render_pose": True,
                                             "options": {"room": ROOMS[i % len(ROOMS)]}})
            rp = r["render_pose"]
            bodies, base_z = rp["bodies"], rp["bodies"]["base_link"][2]
            cam = wrist_camera(*body_pose(bodies, "tool0", base_z))
            img = cv2.imdecode(np.frombuffer(base64.b64decode(r["observation"]["images"]["wrist"]), np.uint8),
                               cv2.IMREAD_COLOR)
            dets = [np.array(d.position[:2]) for d in detect_parts(img, cam)]
            gts = [(pid, body_pose(bodies, name, base_z)[0][:2]) for name, (pid, _) in rp["parts"].items()]
            pairs = sorted(((float(np.linalg.norm(d - g)), di, gi) for di, d in enumerate(dets)
                            for gi, (_, g) in enumerate(gts)))
            used_d, used_g = set(), set()
            for dist, di, gi in pairs:
                if dist * 1000 > args.match_mm or di in used_d or gi in used_g:
                    continue
                used_d.add(di), used_g.add(gi)
                kind = gts[gi][0]
                found[kind] += 1
                errors[kind].append(dist * 1000)
            for gi, (pid, _) in enumerate(gts):
                total[pid] += 1
                if gi not in used_g:
                    misses.append(f"{task}:{seed}:{rp['room']}:{pid}")
            false_pos += len(dets) - len(used_d)
            if args.out and (len(used_g) < len(gts) or len(dets) > len(used_d)):
                for d in dets:
                    uv = cam.project(np.array([[d[0], d[1], -0.175]]))[0]
                    cv2.circle(img, (int(uv[0]), int(uv[1])), 5, (0, 0, 255), 1)
                cv2.imwrite(str(args.out / f"{task}_s{seed}.jpg"), img)

    all_err = np.concatenate([np.array(v) for v in errors.values()]) if errors else np.array([np.nan])
    summary = {
        "recall": round(sum(found.values()) / max(sum(total.values()), 1), 3),
        "per_kind": {k: f"{found[k]}/{total[k]}" for k in sorted(total)},
        "false_positives": false_pos,
        "xy_mm": {"median": round(float(np.median(all_err)), 1), "p95": round(float(np.percentile(all_err, 95)), 1),
                  "max": round(float(np.max(all_err)), 1)},
        "xy_mm_by_kind_median": {k: round(float(np.median(v)), 1) for k, v in sorted(errors.items())},
        "misses": misses[:20],
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    if args.out:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
