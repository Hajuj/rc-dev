"""First failing stage of every failed episode of a `policy_suite` run, by task shape.

    python -m tools.eval.diagnose runs/<dir>/suite-eval/episodes.json [more episodes.json ...] --out runs/<dir>/REPORT.md

Reads only what the suite recorded (the policy never sees any of it): the policy's scene and TaskSpec against
ground truth at binding time, the controller's phase timeline and notes, the engine's end-of-episode goal states,
protective stops and force peaks. Stages, in the order they are checked:

- `protective stop:<limit>`, `force` (a rep with a peak of 150 N or more fails the arena gate even when completed);
- `perception`: a goal part not in the scene, with the wrong kit id, or more than PERCEPTION_TOL_MM off;
- `parse`: the bound placements differ from the task's goals although perception was right;
- `unsupported:<shape>`: the controller skipped the placement as unsupported;
- for the first goal (in the policy's own order) that is not met at the end, from the controller's notes and
  phases for that placement: `grasp` (no reachable grasp or push, empty gripper after lift, gave up),
  `reorient/regrasp` (lay-down, no fresh pose, upright pose, slipped while turning), `insert` (over the seat
  but not seated, jammed, alignment), `place` (released, but the part is not in its seat: wrong place or fell
  out; also a decoy or wrong-seat violation), `ordering`, `timeout:<phase>` (still working on it at the last step).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

PERCEPTION_TOL_MM = 5.0
FORCE_LIMIT_N = 150.0
MAX_STEPS = 1200
NEAR_SEAT_MM = 40.0
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")
_REORIENT = ("lay", "fresh pose", "upright", "reorientation", "slipped during reorientation")
_INSERT = ("no reachable pose over", "pad clearance", "align", "insertion", "insert")
_GRASP = ("no reachable grasp", "no reachable push", "giving up", "empty bolt grasp", "still on edge",
          "not retrying bolt pickup", "retraction", "set-down")
_AFTER_GRASP = ("over_seat", "align_bolt", "insert", "release", "retreat", "verify", "reorient", "lay_down",
                "lay_release")


def _shape_of_goal(episode: dict, index: int) -> str:
    shapes = [s for s in episode["shapes"] if s not in ("ordered", "decoy")]
    return shapes[index] if index < len(shapes) else (shapes[0] if shapes else "?")


def first_failing_stage(episode: dict) -> tuple[str, str]:
    """(stage, shape of the goal it belongs to) for a failed episode; ("", "") for a completed, clean one."""
    shapes = [s for s in episode["shapes"] if s not in ("ordered", "decoy")]
    all_shapes = " + ".join(shapes) or "?"
    if episode.get("protective_stop"):
        return f"protective stop:{episode['protective_stop']}", all_shapes
    if episode.get("peak_force_n", 0.0) >= FORCE_LIMIT_N:
        return "force", all_shapes
    if episode["success"]:
        return "", ""
    if episode.get("error"):
        return "error", all_shapes
    perception = episode.get("perception") or {}
    if not perception.get("scene"):
        return "perception", all_shapes
    if perception.get("goal_found", 0) < perception.get("goal_parts", 0) or \
            perception.get("goal_kit_ok", 0) < perception.get("goal_parts", 0) or \
            (perception.get("goal_xy_mm") or 0.0) > PERCEPTION_TOL_MM:
        return "perception", all_shapes
    if perception.get("spec_ok") is False:
        return "parse", all_shapes
    goals = episode.get("goals") or []
    notes = [n.lower() for n in episode.get("notes") or []]
    timeline = episode.get("timeline") or []
    # The policy's placement order, by ground-truth part name ("part->seat"), from the suite's binding record.
    order = [entry.split("->")[0] for entry in perception.get("spec") or []]
    unmet = [g for g in goals if not g["met"]]
    if not unmet:
        return ("ordering" if "order" in episode.get("violations", []) else
                "place" if episode.get("violations") else f"timeout:{timeline[-1][2] if timeline else '?'}"), all_shapes
    goal = min(unmet, key=lambda g: order.index(g["part"]) if g["part"] in order else len(order))
    index = order.index(goal["part"]) if goal["part"] in order else 0
    shape = _shape_of_goal(episode, goals.index(goal))
    for note in notes:
        if "unsupported" in note:
            return f"unsupported:{shape}", shape
    if goal.get("wrong_seat") or "decoy" in episode.get("violations", []):
        return "place", shape
    phases = [entry[2] for entry in timeline if entry[1] == index]
    moved_on = any(entry[1] > index for entry in timeline)
    relevant = [n for n in notes if any(key in n for key in (*_REORIENT, *_INSERT, *_GRASP))]
    if relevant:
        note = relevant[0]
        if any(key in note for key in _REORIENT):
            return "reorient/regrasp", shape
        if any(key in note for key in _INSERT) and "grasp" not in note:
            return "insert", shape
        return "grasp", shape
    retried = any(entry[3] > 0 for entry in timeline if entry[1] == index and len(entry) > 3)
    if moved_on or "release" in phases or "retreat" in phases:
        near = goal["distance_mm"] <= NEAR_SEAT_MM
        return ("insert" if near and "tray" not in goal["seat"] else "place"), shape
    if episode["steps"] >= MAX_STEPS:
        last = phases[-1] if phases else (timeline[-1][2] if timeline else "?")
        if retried and not any(p in _AFTER_GRASP for p in phases[-3:]):
            return "grasp", shape
        return f"timeout:{last}", shape
    return "place", shape


def diagnose(rows: list[dict]) -> dict:
    by_shape: dict[str, Counter] = defaultdict(Counter)
    by_task: dict[str, Counter] = defaultdict(Counter)
    buckets: Counter = Counter()
    per_seed: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        stage, goal_shape = first_failing_stage(row)
        shapes = sorted({s for s in row["shapes"] if s not in ("ordered", "decoy")}) or ["?"]
        for shape in shapes:                       # like the suite tables: a task counts under every shape it has
            by_shape[shape]["episodes"] += 1
            by_shape[shape]["completed"] += int(bool(row["success"]))
        for shape in ([goal_shape] if goal_shape in shapes else shapes) if stage else []:
            by_shape[shape][stage] += 1
        by_task[row["task"]]["episodes"] += 1
        by_task[row["task"]]["completed"] += int(bool(row["success"]))
        if stage:
            by_task[row["task"]][stage] += 1
            buckets[f"{goal_shape} x {stage}"] += 1
        if row["task"] in PUBLIC:
            detail = "completed" if row["success"] and not stage else f"{stage or 'failed'} ({goal_shape})"
            goals = ", ".join(f"{g['part']}->{g['seat']} {'met' if g['met'] else 'unmet %.0f mm' % g['distance_mm']}"
                              for g in row.get("goals") or [])
            per_seed[row["task"]].append(f"seed {row['seed']}: {detail}; steps {row['steps']}; {goals}; "
                                         f"notes {row.get('notes') or []}")
    return {"by_shape": by_shape, "by_task": by_task, "buckets": buckets, "per_seed": per_seed, "n": len(rows),
            "completed": sum(1 for r in rows if r["success"])}


def _table(groups: dict[str, Counter], first: str) -> str:
    stages = sorted({k for c in groups.values() for k in c if k not in ("episodes", "completed")})
    lines = [f"| {first} | episodes | completed | " + " | ".join(stages) + " |", "|---|---|---|" + "---|" * len(stages)]
    for name in sorted(groups):
        c = groups[name]
        lines.append(f"| {name} | {c['episodes']} | {c['completed']} | " +
                     " | ".join(str(c[s]) if c[s] else "–" for s in stages) + " |")
    return "\n".join(lines)


def render(label: str, result: dict) -> str:
    public = {k: v for k, v in result["by_task"].items() if k in PUBLIC}
    parts = [f"## {label}: {result['completed']}/{result['n']} completed",
             "First failing stage by task shape (a task counts under every shape it contains; a failure is counted "
             "under the shape of the goal that failed):", _table(result["by_shape"], "shape"),
             "Public tasks:", _table(public, "task") if public else "(none in this run)"]
    for task in PUBLIC:
        if result["per_seed"].get(task):
            parts.append(f"{task}, per seed:\n" + "\n".join(f"- {line}" for line in result["per_seed"][task]))
    parts.append("Largest failure buckets (shape x stage: count): " +
                 "; ".join(f"{k}: {v}" for k, v in result["buckets"].most_common(8)))
    parts.append("Per task:\n" + _table(result["by_task"], "task"))
    return "\n\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("episodes", nargs="+", help="label=path/to/episodes.json (label optional)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    sections = []
    for item in args.episodes:
        label, _, path = item.rpartition("=")
        rows = json.loads(Path(path).read_text())
        sections.append(render(label or path, diagnose(rows)))
    text = "\n\n".join(sections)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
