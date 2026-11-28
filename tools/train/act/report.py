"""Summaries of ActPolicy rollouts (tools/train/act/rollout.py). Stdlib only: the Modal entrypoint imports it locally."""
from __future__ import annotations

import statistics
from collections import Counter


def stage(row: dict) -> str:
    """The furthest milestone a repetition got to."""
    if row["success"]:
        return "completed"
    if row["protective_stop"]:
        return f"protective stop ({row['protective_stop']})"
    if row["grasped"]:
        near = row["goal_dist_min_m"] is not None and row["goal_dist_min_m"] < 0.05
        return "grasped, carried to the goal, not completed" if near else "grasped, not carried to the goal"
    if row["reached"]:
        return "reached the part, no grasp"
    return "never reached the part"


def summary_table(rows: list[dict]) -> str:
    """Per task: completed/N, mean points, mean Q and its limiting measurement, median steps, stops, stages."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["task"], []).append(row)
    groups["ALL"] = rows
    lines = ["| task | completed/N | mean pts | mean Q | limited by | median steps | protective stops | "
             "max flange m/s | max TCP force N | furthest stage of the failures |", "|---|---|---|---|---|---|---|---|---|---|"]
    for task, reps in groups.items():
        done = [r for r in reps if r["success"]]
        limits = Counter(r["quality_limit"] for r in done if r.get("quality_limit")).most_common(1)
        stops = Counter(r["protective_stop"].split("=")[0] for r in reps if r["protective_stop"])
        fails = Counter(stage(r).split(" (")[0] for r in reps if not r["success"]).most_common(3)
        lines.append(
            f"| {task} | {len(done)}/{len(reps)} | {statistics.fmean(r['points'] for r in reps):.1f} | "
            f"{statistics.fmean(r['quality'] for r in done):.2f} | " if done else
            f"| {task} | 0/{len(reps)} | {statistics.fmean(r['points'] for r in reps):.1f} | – | ")
        lines[-1] += (
            f"{limits[0][0] if limits else '–'} | {statistics.median(r['steps'] for r in done) if done else '–'} | "
            f"{', '.join(f'{k} ×{v}' for k, v in stops.items()) or '0'} | "
            f"{max(r['flange_peak_mps'] for r in reps):.2f} | {max(r['tcp_force_peak_n'] for r in reps):.0f} | "
            f"{', '.join(f'{k} ×{v}' for k, v in fails) or '–'} |")
    return "\n".join(lines)
