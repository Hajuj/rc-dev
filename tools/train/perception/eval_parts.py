"""B13a eval: step-0 part detection (wrist + side views) vs engine ground truth (`render_pose`).

    python tools/train/perception/eval_parts.py --seeds 0-49 [--profile public|eval] [--tasks public|extra|...] [--all-rooms] [--out runs/<HHMM>-b13a]

Matches detections to ground-truth parts greedily within --match-mm on the table plane. Reports overall
and per-kit-part recall, false positives per episode, xy median/p95 error, and step-0 latency.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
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
from policy.perception.fixture import estimate_fixture
from policy.perception.parts import detect_parts  # noqa: E402

PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def _resolve_tasks(spec: str) -> list[str]:
    if spec == "public":
        return list(PUBLIC_TASKS)
    if spec == "extra":
        extra_dir = REPO_ROOT / "tools" / "tasks_extra"
        return sorted(p.stem for p in extra_dir.glob("*.json"))
    return [t.strip() for t in spec.split(",") if t.strip()]


def _decode_bgr(b64: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default="http://127.0.0.1:8090")
    ap.add_argument("--seeds", default="0-49")
    ap.add_argument("--tasks", default="public", help="'public', 'extra', or comma-separated task IDs")
    ap.add_argument("--profile", default="public", choices=("public", "eval"))
    ap.add_argument("--all-rooms", action="store_true", help="Run every seed in all 4 rooms (public profile)")
    ap.add_argument("--wrist-only", action="store_true", help="Disable side cameras (wrist-only baseline)")
    ap.add_argument("--with-fixture", action="store_true",
                    help="Pass estimate_fixture()'s pose to detect_parts, as TeamPolicy does (PR #44)")
    ap.add_argument("--match-mm", type=float, default=30.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    tasks = _resolve_tasks(args.tasks)
    seeds = parse_seeds(args.seeds)

    found, total, false_pos, errors = defaultdict(int), defaultdict(int), 0, defaultdict(list)
    latencies_ms: list[float] = []
    misses: list[str] = []
    episodes = 0

    for task in tasks:
        for i, seed in enumerate(seeds):
            if args.profile == "eval":
                opt_list = [{"profile": "eval"}]
            elif args.all_rooms:
                opt_list = [{"room": rm} for rm in ROOMS]
            else:
                opt_list = [{"room": ROOMS[i % len(ROOMS)]}]

            for opts in opt_list:
                r = post(
                    args.engine,
                    "/reset",
                    {"task_id": task, "seed": seed, "max_steps": 1200, "render_pose": True, "options": opts},
                )
                rp = r["render_pose"]
                bodies, base_z = rp["bodies"], rp["bodies"]["base_link"][2]
                cam = wrist_camera(*body_pose(bodies, "tool0", base_z))
                raw_imgs = r["observation"]["images"]
                wrist_bgr = _decode_bgr(raw_imgs["wrist"])
                left_bgr = None if args.wrist_only else _decode_bgr(raw_imgs["left"])
                right_bgr = None if args.wrist_only else _decode_bgr(raw_imgs["right"])

                t0 = time.perf_counter()
                fixture = estimate_fixture(wrist_bgr, cam) if args.with_fixture else None
                estimates = detect_parts(wrist_bgr, cam, left_bgr=left_bgr, right_bgr=right_bgr, fixture=fixture)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                episodes += 1

                dets = [np.array(d.position[:2]) for d in estimates]
                gts = [(pid, body_pose(bodies, name, base_z)[0][:2]) for name, (pid, _) in rp["parts"].items()]
                pairs = sorted(
                    (
                        (float(np.linalg.norm(d - g)), di, gi)
                        for di, d in enumerate(dets)
                        for gi, (_, g) in enumerate(gts)
                    )
                )
                used_d, used_g = set(), set()
                for dist, di, gi in pairs:
                    if dist * 1000 > args.match_mm or di in used_d or gi in used_g:
                        continue
                    used_d.add(di)
                    used_g.add(gi)
                    kind = gts[gi][0]
                    found[kind] += 1
                    errors[kind].append(dist * 1000.0)
                for gi, (pid, _) in enumerate(gts):
                    total[pid] += 1
                    if gi not in used_g:
                        misses.append(f"{task}:{seed}:{rp['room']}:{pid}")
                false_pos += len(dets) - len(used_d)
                if args.out and (len(used_g) < len(gts) or len(dets) > len(used_d)):
                    vis = wrist_bgr.copy()
                    for d in dets:
                        uv = cam.project(np.array([[d[0], d[1], -0.175]]))[0]
                        if np.all(np.isfinite(uv)):
                            cv2.circle(vis, (int(uv[0]), int(uv[1])), 5, (0, 0, 255), 1)
                    cv2.imwrite(str(args.out / f"{task}_s{seed}_{rp['room']}.jpg"), vis)

    all_err = np.concatenate([np.array(v) for v in errors.values()]) if errors else np.array([np.nan])
    lat_arr = np.array(latencies_ms) if latencies_ms else np.array([np.nan])
    summary = {
        "profile": args.profile,
        "tasks": len(tasks),
        "episodes": episodes,
        "recall": round(sum(found.values()) / max(sum(total.values()), 1), 4),
        "found": sum(found.values()),
        "total": sum(total.values()),
        "false_positives": false_pos,
        "fp_per_ep": round(false_pos / max(episodes, 1), 3),
        "xy_mm": {
            "median": round(float(np.median(all_err)), 2),
            "p95": round(float(np.percentile(all_err, 95)), 2),
            "max": round(float(np.max(all_err)), 2),
        },
        "latency_ms": {
            "median": round(float(np.median(lat_arr)), 1),
            "p95": round(float(np.percentile(lat_arr, 95)), 1),
            "max": round(float(np.max(lat_arr)), 1),
        },
        "per_kind": {
            k: {
                "found": found[k],
                "total": total[k],
                "recall": round(found[k] / max(total[k], 1), 3),
                "xy_med_mm": round(float(np.median(errors[k])), 1) if errors[k] else None,
                "xy_p95_mm": round(float(np.percentile(errors[k], 95)), 1) if errors[k] else None,
            }
            for k in sorted(total)
        },
        "misses": misses[:20],
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    if args.out:
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
