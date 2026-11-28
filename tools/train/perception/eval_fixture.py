"""B12 eval: fixture pose from the step-0 wrist view (with optional side-view fallback) vs engine GT.

Live engine:
    python tools/train/perception/eval_fixture.py --seeds 0-49 [--engine http://127.0.0.1:8090] [--out runs/<HHMM>-b12]

Saved dataset (collected on Modal):
    python tools/train/perception/eval_fixture.py --data-dir /tmp/b12-eval-a4979fcf [--out runs/<HHMM>-b12]

The wrist camera pose comes from the ground-truth `tool0` pose here (perception isolated from FK);
at runtime it comes from FK on `joint_pos`. Writes failing/worst frames to --out.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import time
import urllib.request
from collections import defaultdict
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
    req = urllib.request.Request(
        engine + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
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


def task_family(task_id: str) -> str:
    """Group task IDs into coarse task families for reporting."""
    if task_id in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
        return task_id
    if task_id.startswith("ex_"):
        if "washer" in task_id:
            return "ex_washer"
        if any(k in task_id for k in ("two_", "and_nut", "then_nut")):
            return "ex_multi_part"
        if any(k in task_id for k in ("larger", "longer", "shorter", "smaller")):
            return "ex_comparative"
        if "nut" in task_id:
            return "ex_nut"
        if "bolt" in task_id:
            return "ex_bolt"
    return task_id.split("_")[0]


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["ok"]]
    xy = np.array([r["xy_mm"] for r in ok]) if ok else np.array([np.nan])
    yaw = np.array([r["yaw_deg"] for r in ok]) if ok else np.array([np.nan])
    ms = np.array([r["ms"] for r in rows]) if rows else np.array([np.nan])
    return {
        "n": len(rows),
        "found": len(ok),
        "found_pct": round(100.0 * len(ok) / max(len(rows), 1), 2),
        "xy_mm": {
            "median": round(float(np.median(xy)), 3),
            "p95": round(float(np.percentile(xy, 95)), 3),
            "max": round(float(np.max(xy)), 3),
        },
        "yaw_deg": {
            "median": round(float(np.median(yaw)), 3),
            "p95": round(float(np.percentile(yaw, 95)), 3),
            "max": round(float(np.max(yaw)), 3),
        },
        "confidently_wrong": sum(1 for r in ok if r["xy_mm"] > 5.0 and r["conf"] > 0.5),
        "within_2mm_0.5deg": sum(1 for r in ok if r["xy_mm"] < 2.0 and r["yaw_deg"] < 0.5),
        "within_5mm_1deg": sum(1 for r in ok if r["xy_mm"] < 5.0 and r["yaw_deg"] < 1.0),
        "ms": {
            "p50": round(float(np.median(ms)), 2),
            "p95": round(float(np.percentile(ms, 95)), 2),
            "max": round(float(np.max(ms)), 2),
        },
    }


def _eval_one(
    img: np.ndarray,
    tool_p: np.ndarray,
    tool_r: np.ndarray,
    fix_p: np.ndarray,
    fix_r: np.ndarray,
    *,
    task: str,
    seed: int,
    room: str,
    split: str = "live",
    side_views: dict[str, np.ndarray] | None = None,
) -> dict:
    gt_yaw = math.degrees(math.atan2(fix_r[1, 0], fix_r[0, 0]))
    cam = wrist_camera(tool_p, tool_r)
    t0 = time.perf_counter()
    est = estimate_fixture(img, cam, side_views=side_views)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    row: dict = {
        "split": split,
        "task": task,
        "family": task_family(task),
        "seed": seed,
        "room": room,
        "ok": est is not None,
        "ms": elapsed_ms,
    }
    if est is not None:
        row["xy_mm"] = 1000.0 * float(np.hypot(est.position[0] - fix_p[0], est.position[1] - fix_p[1]))
        row["yaw_deg"] = abs(wrap_deg(math.degrees(est.yaw) - gt_yaw))
        row["conf"] = est.confidence
    return row


def _eval_dataset(data_dir: Path, splits: set[str] | None, use_side: bool, out_dir: Path | None) -> list[dict]:
    index = json.loads((data_dir / "index.json").read_text())
    rows: list[dict] = []
    for item in index:
        split = item.get("split", "default")
        if splits and split not in splits:
            continue
        img = cv2.imread(str(data_dir / f"{item['key']}__wrist.jpg"))
        side_views = None
        if use_side:
            side_views = {}
            for side in ("left", "right"):
                p = data_dir / f"{item['key']}__{side}.jpg"
                if p.exists():
                    side_views[side] = cv2.imread(str(p))
        base_z = float(item["base_z"])
        t_v = np.asarray(item["tool0"], float)
        f_v = np.asarray(item["fixture"], float)
        row = _eval_one(
            img,
            t_v[:3] - np.array([0.0, 0.0, base_z]),
            quat_wxyz_to_matrix(t_v[3:]),
            f_v[:3] - np.array([0.0, 0.0, base_z]),
            quat_wxyz_to_matrix(f_v[3:]),
            task=item["task"],
            seed=int(item["seed"]),
            room=item["room"],
            split=split,
            side_views=side_views,
        )
        rows.append(row)
        bad = (not row["ok"]) or row["xy_mm"] > 2.0 or row["yaw_deg"] > 0.5
        if out_dir and bad:
            cv2.imwrite(str(out_dir / f"{item['key']}.jpg"), img)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default="http://127.0.0.1:8090")
    ap.add_argument("--data-dir", type=Path, default=None, help="offline eval on a saved dataset directory")
    ap.add_argument("--splits", default="", help="comma list of splits to evaluate with --data-dir")
    ap.add_argument("--seeds", default="0-49")
    ap.add_argument("--tasks", default="", help="comma list (default: every task the engine serves)")
    ap.add_argument("--rooms", default="cycle", help="'cycle' through the 4 rooms, 'seed' (engine draws), 'all', or one room")
    ap.add_argument("--profile", type=Path, default=None, help="optional engine variation profile JSON")
    ap.add_argument("--side-fallback", action="store_true", help="pass left/right side views to estimate_fixture")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)

    if args.data_dir is not None:
        splits = {s for s in args.splits.split(",") if s} or None
        rows = _eval_dataset(args.data_dir, splits, args.side_fallback, args.out)
    else:
        tasks = args.tasks.split(",") if args.tasks else [
            t["task_id"] for t in json.load(urllib.request.urlopen(args.engine + "/tasks", timeout=60))["tasks"]
        ]
        profile_opts = json.loads(args.profile.read_text()) if args.profile else {}
        has_profile = "profile" in profile_opts
        rows = []
        for task in tasks:
            for i, seed in enumerate(parse_seeds(args.seeds)):
                if has_profile:
                    room_list = ["seed"]
                elif args.rooms == "all":
                    room_list = list(ROOMS)
                else:
                    room_list = [ROOMS[i % len(ROOMS)] if args.rooms == "cycle" else args.rooms]
                for room_arg in room_list:
                    body: dict = {"task_id": task, "seed": seed, "max_steps": 1200, "render_pose": True}
                    opts = dict(profile_opts)
                    if room_arg != "seed" and not has_profile:
                        opts["room"] = room_arg
                    if opts:
                        body["options"] = opts
                    r = post(args.engine, "/reset", body)
                    rp = r["render_pose"]
                    bodies, base_z = rp["bodies"], rp["bodies"]["base_link"][2]
                    tool_p, tool_r = body_pose(bodies, "tool0", base_z)
                    fix_p, fix_r = body_pose(bodies, "fixture", base_z)
                    images = r["observation"]["images"]
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(images["wrist"]), np.uint8), cv2.IMREAD_COLOR)
                    side_views = None
                    if args.side_fallback:
                        side_views = {
                            s: cv2.imdecode(np.frombuffer(base64.b64decode(images[s]), np.uint8), cv2.IMREAD_COLOR)
                            for s in ("left", "right")
                            if s in images
                        }
                    row = _eval_one(
                        img, tool_p, tool_r, fix_p, fix_r,
                        task=task, seed=seed, room=rp["room"], side_views=side_views,
                    )
                    rows.append(row)
                    bad = (not row["ok"]) or row["xy_mm"] > 2.0 or row["yaw_deg"] > 0.5
                    if args.out and bad:
                        cv2.imwrite(str(args.out / f"{task}_s{seed}_{rp['room']}.jpg"), img)
                    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    by_split: dict[str, list[dict]] = defaultdict(list)
    by_room: dict[str, list[dict]] = defaultdict(list)
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
        by_room[r["room"]].append(r)
        by_family[r["family"]].append(r)

    report = {
        "overall": summarize(rows),
        "by_split": {k: summarize(v) for k, v in sorted(by_split.items())},
        "by_room": {k: summarize(v) for k, v in sorted(by_room.items())},
        "by_family": {k: summarize(v) for k, v in sorted(by_family.items())},
    }
    print("SUMMARY " + json.dumps(report, indent=2), flush=True)
    if args.out:
        (args.out / "summary.json").write_text(json.dumps({"report": report, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
