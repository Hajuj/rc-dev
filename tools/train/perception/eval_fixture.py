"""B12 eval: fixture pose from the step-0 wrist view vs engine ground truth (`render_pose`).

    python tools/train/perception/eval_fixture.py --seeds 0-49 [--engine http://127.0.0.1:8090] [--out runs/<HHMM>-b12]

The wrist camera pose comes from the ground-truth `tool0` pose here (perception isolated from FK);
at runtime it comes from FK on `joint_pos`. Writes failing/worst frames to --out.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policy.perception.camera import quat_wxyz_to_matrix, wrist_camera  # noqa: E402
from policy.perception.fixture import estimate_fixture  # noqa: E402

ROOMS = ("workshop", "office", "industrial_bay", "real_cell")


def post(engine: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(engine + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)


def parse_seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def body_pose(bodies: dict, name: str, base_z: float) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(bodies[name], float)
    return v[:3] - np.array([0.0, 0.0, base_z]), quat_wxyz_to_matrix(v[3:])


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default="http://127.0.0.1:8090")
    ap.add_argument("--seeds", default="0-49")
    ap.add_argument("--tasks", default="", help="comma list (default: every task the engine serves)")
    ap.add_argument("--rooms", default="cycle", help="'cycle' through the 4 rooms, 'seed' (engine draws), or one room")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    tasks = args.tasks.split(",") if args.tasks else [
        t["task_id"] for t in json.load(urllib.request.urlopen(args.engine + "/tasks", timeout=60))["tasks"]]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for task in tasks:
        for i, seed in enumerate(parse_seeds(args.seeds)):
            body: dict = {"task_id": task, "seed": seed, "max_steps": 1200, "render_pose": True}
            if args.rooms == "cycle":
                body["options"] = {"room": ROOMS[i % len(ROOMS)]}
            elif args.rooms != "seed":
                body["options"] = {"room": args.rooms}
            r = post(args.engine, "/reset", body)
            rp = r["render_pose"]
            bodies, base_z = rp["bodies"], rp["bodies"]["base_link"][2]
            tool_p, tool_r = body_pose(bodies, "tool0", base_z)
            fix_p, fix_r = body_pose(bodies, "fixture", base_z)
            gt_yaw = math.degrees(math.atan2(fix_r[1, 0], fix_r[0, 0]))
            img = cv2.imdecode(np.frombuffer(base64.b64decode(r["observation"]["images"]["wrist"]), np.uint8),
                               cv2.IMREAD_COLOR)
            est = estimate_fixture(img, wrist_camera(tool_p, tool_r))
            row = {"task": task, "seed": seed, "room": rp["room"], "ok": est is not None}
            if est is not None:
                row["xy_mm"] = 1000.0 * float(np.hypot(est.position[0] - fix_p[0], est.position[1] - fix_p[1]))
                row["yaw_deg"] = abs(wrap_deg(math.degrees(est.yaw) - gt_yaw))
                row["conf"] = est.confidence
            rows.append(row)
            bad = est is None or row["xy_mm"] > 1.0 or row["yaw_deg"] > 0.5
            if args.out and bad:
                cv2.imwrite(str(args.out / f"{task}_s{seed}_{rp['room']}.jpg"), img)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    ok = [r for r in rows if r["ok"]]
    xy = np.array([r["xy_mm"] for r in ok]) if ok else np.array([np.nan])
    yaw = np.array([r["yaw_deg"] for r in ok]) if ok else np.array([np.nan])
    summary = {
        "n": len(rows), "found": len(ok),
        "xy_mm": {"median": float(np.median(xy)), "p95": float(np.percentile(xy, 95)), "max": float(np.max(xy))},
        "yaw_deg": {"median": float(np.median(yaw)), "p95": float(np.percentile(yaw, 95)), "max": float(np.max(yaw))},
        "within_1mm_0.5deg": sum(1 for r in ok if r["xy_mm"] < 1.0 and r["yaw_deg"] < 0.5),
        "within_5mm_1deg": sum(1 for r in ok if r["xy_mm"] < 5.0 and r["yaw_deg"] < 1.0),
    }
    print("SUMMARY " + json.dumps(summary), flush=True)
    if args.out:
        (args.out / "summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
