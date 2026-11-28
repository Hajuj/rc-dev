"""Failure analysis: run one policy commit on hidden-style tasks and name the FIRST failing stage of every episode.

    MODAL_PROFILE=hajuj modal run -m tools.eval.arena_trace [--tasks all|extra|holdout|a,b] [--seeds 0-2] \
        [--profiles public,eval] [--revision <weights sha>] [--pairs 4] [--shard-size 12] [--budget-usd 3] \
        [--no-hooks] [--label arena-trace] [--resume runs/<HHMM>-arena-trace/partial.jsonl]

Each finished shard is appended to runs/<HHMM>-<label>/partial.jsonl, so a killed client loses nothing: `--resume`
keeps those episodes and runs only the rest. Engine warm-up hung (3 x 90 s, shard lost) on A10/A10G containers in
the 18:14 run and never on L40S: `RC_EVAL_GPUS=L40S,L4` avoids them; `RC_EVAL_MAX_CONTAINERS` caps the fan-out.

The policy is `RC_EVAL_COMMIT` (default: EE #114's commit, below), packed by tools/eval/modal_eval.py's image, with the
weights pulled from Hugging Face like the judged /weights mount. Tasks: tools/tasks_extra/*.json plus the held-out
tasks on branch origin/arch/holdout (read with `git show`, never checked out); one engine `--task-packs` dir holds
them with tools/eval/profiles/eval.json. Episodes go through the pack's runner in judged mode exactly like
tools/eval/run_eval.run_episodes, with the engine client wrapped so every /reset and /step asks for `render_pose`
(public-visibility tasks only): part body poses every 10 steps and at the end, plus the engine snapshot's
`goal_first_met`. After the episodes the container rebuilds each task in-process and re-scores the final snapshot
with the engine's own `evaluate()` (per goal: seat test, released, at rest, wrong seat, failing measurements).

Policy logs: each server's whole log is kept and split per episode by the log offset at each /reset. With hooks on
(default) the policy server runs through a small launcher that patches `TeamPolicy._act` to print extra
`[trace] {json}` lines (scene, TaskSpec with part kinds, controller phase changes and notes); actions are unchanged.

Output: runs/<HHMM>-<label>/episodes.json (rows, traces, per-episode log lines) and report.md (stage per task x
profile x seed, stage counts by goal shape, top concrete causes). The classifier below is pure and unit-tested.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COMMIT = "22470155ef9745ad73a9d82b5f3f70933c493337"  # EE #114, PR #32 cand-1715
DEFAULT_WEIGHTS_REVISION = "a67a2c5dee192e70beb93ebf559ee45835dc0eab"
HOLDOUT_REF = "origin/arch/holdout"
HOLDOUT_DIR = "tools/eval/tasks_holdout"
TASKS_EXTRA = REPO_ROOT / "tools" / "tasks_extra"

TRACE_EVERY = 10
LIFT_M = 0.02                 # a goal part counts as lifted once its body rises this far above its start z
PERCEIVE_RADIUS_M = 0.04      # a policy part estimate within this xy distance of a goal part "sees" it
FIXTURE_MIN_CONF = 0.5
EARLY_END_REASONS = ("protective_stop", "act_budget_exceeded")
TIMEOUT_CODES = ("policy_timeout", "act_budget_exceeded")
STAGES = ("ok", "safety_stop", "timeout", "perception", "parse", "grasp", "place", "ordering", "other", "unknown")
SHAPES = ("tray", "hole", "pocket", "washer_hole", "standing", "on_bolt", "multi")
STAGE_ORDER = {s: i for i, s in enumerate(STAGES)}

# Pure-only mode: tests import the classifier without packing a commit or building the Modal image.
PURE = os.environ.get("RC_ARENA_TRACE_PURE") == "1"


# ----------------------------------------------------------------------------------------------- task helpers

def variant_of(task: dict[str, Any], seed: int) -> dict[str, Any]:
    """The concrete scene a seed plays (engine: seed % len(variants)); {parts, goals, decoys}."""
    variants = task.get("variants") or []
    scene = variants[seed % len(variants)] if variants else task
    return {"parts": scene.get("parts", task.get("parts", [])), "goals": scene.get("goals", task.get("goals", [])),
            "decoys": scene.get("decoys", task.get("decoys", []))}


def part_kits(parts: list[dict[str, Any]]) -> dict[str, str]:
    """Task part id -> kit id."""
    return {p["id"]: p["part"] for p in parts}


def kind_of(kit: str) -> str:
    """'bolt_m16x50' -> 'bolt'."""
    return kit.split("_", 1)[0] if kit else ""


def goal_shape(goals: list[dict[str, Any]], kits: dict[str, str]) -> str:
    """tray, hole, pocket, washer_hole, standing, on_bolt, or multi (more than one goal)."""
    if len(goals) != 1:
        return "multi"
    goal = goals[0]
    seat, kind = goal.get("seat", ""), kind_of(kits.get(goal["part"], ""))
    if not seat:
        return "on_bolt"
    if seat == "tray":
        return "standing" if goal.get("pose") == "standing" else "tray"
    if seat.startswith("hex_"):
        return "pocket"
    if seat.startswith("bore_"):
        return "washer_hole" if kind == "washer" else "hole"
    return "multi"


def expected_placements(goals: list[dict[str, Any]], kits: dict[str, str]) -> list[tuple[str, str, str, str]]:
    """Each goal as (part kit, seat, kit of the part it rests on, pose), in goal order."""
    return [(kits.get(g["part"], "?"), g.get("seat", ""), kits.get(g["on"], "?") if g.get("on") else "",
             g.get("pose", "")) for g in goals]


# ------------------------------------------------------------------------------------------------ log parsing

SUMMARY = re.compile(
    r"\[entry\] (?P<eid>\S+) step (?P<step>\d+): fixture \((?P<fx>-?[\d.]+), (?P<fy>-?[\d.]+)\) yaw (?P<yaw>-?[\d.]+) "
    r"conf (?P<fconf>-?[\d.]+); (?P<classified>\d+)/(?P<detected>\d+) parts classified; (?P<n>\d+) placements "
    r"\[(?P<placements>.*)\] conf (?P<sconf>-?[\d.]+); goal (?P<goal>\w+)")
ACCESS_LINE = re.compile(r'"(GET|POST) /\w+ HTTP/1\.[01]" \d{3}')
TRACE_LINE = re.compile(r"^\[trace\] (\{.*\})\s*$")


def parse_summary(line: str) -> dict[str, Any] | None:
    """TeamPolicy's one bind line per episode -> fields; placements as [(track id, seat-or-on target)]."""
    match = SUMMARY.search(line)
    if not match:
        return None
    raw = match.group("placements").strip()
    placements = []
    for item in (s.strip() for s in raw.split(", ")) if raw else ():
        track, _, target = item.partition("->")
        placements.append((track.strip(), target.strip()))
    return {"eid": match.group("eid"), "step": int(match.group("step")),
            "fixture": [float(match.group("fx")), float(match.group("fy"))], "yaw": float(match.group("yaw")),
            "fixture_conf": float(match.group("fconf")), "classified": int(match.group("classified")),
            "detected": int(match.group("detected")), "n_placements": int(match.group("n")),
            "placements": placements, "spec_conf": float(match.group("sconf")), "goal": match.group("goal")}


def parse_trace_lines(lines: list[str]) -> list[dict[str, Any]]:
    out = []
    for line in lines:
        match = TRACE_LINE.match(line.strip())
        if match:
            try:
                out.append(json.loads(match.group(1)))
            except ValueError:
                continue
    return out


def split_log(text: str, offsets: dict[str, int]) -> dict[str, list[str]]:
    """Cut one policy server's log (bytes offsets taken at each /reset) into per-episode non-access lines."""
    data = text.encode(errors="replace")
    order = sorted(offsets.items(), key=lambda kv: kv[1])
    out: dict[str, list[str]] = {}
    for i, (eid, start) in enumerate(order):
        end = order[i + 1][1] if i + 1 < len(order) else len(data)
        chunk = data[start:end].decode(errors="replace").splitlines()
        out[eid] = [line for line in chunk if line.strip() and not ACCESS_LINE.search(line)]
    return out


# ------------------------------------------------------------------------------------------------ geometry

def quat_to_matrix(q: list[float]) -> list[list[float]]:
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def world_to_base(p: list[float], base: list[float] | None) -> list[float]:
    """World point -> UR base_link frame (base = [x, y, z, qw, qx, qy, qz] of base_link); identity without it."""
    if not base:
        return list(p[:3])
    r = quat_to_matrix(base[3:7])
    d = [p[i] - base[i] for i in range(3)]
    return [sum(r[j][i] * d[j] for j in range(3)) for i in range(3)]


# ------------------------------------------------------------------------------------------------ classifier

def _bind_info(trace_events: list[dict[str, Any]], summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """The TaskSpec as bound: the hook's `bind` event when present, else the summary line (no part kinds)."""
    bind = next((e for e in trace_events if e.get("ev") == "bind"), None)
    if bind is not None:
        return {"source": "hook", **bind}
    if summary is not None:
        return {"source": "summary", "step": summary["step"], "fixture_conf": summary["fixture_conf"],
                "classified": summary["classified"], "detected": summary["detected"],
                "placements": [{"track": t, "target": tgt} for t, tgt in summary["placements"]]}
    return None


def _lift(trace: dict[str, Any], part_ids: list[str]) -> dict[str, float]:
    """Per task part id: highest rise (m) of its body above its start z over the sampled poses."""
    start = (trace.get("reset") or {}).get("parts") or {}
    rise: dict[str, float] = {}
    for pid in part_ids:
        body = f"part_{pid}"
        if body not in start:
            continue
        z0 = start[body][2]
        zs = [pt["parts"][body][2] for pt in trace.get("points", []) if body in (pt.get("parts") or {})]
        rise[pid] = max([z - z0 for z in zs], default=0.0)
    return rise


def _perception_problem(bind: dict[str, Any], scene_parts: list[dict[str, Any]], goals: list[dict[str, Any]],
                        kits: dict[str, str], trace: dict[str, Any], lifted: set[str]) -> str | None:
    """Fixture missing/unsure, an unbound placement, or a goal part misclassified (or, if it was never lifted,
    not detected within PERCEIVE_RADIUS_M: a part the controller did pick was seen well enough)."""
    if bind.get("fixture_conf") is not None and bind["fixture_conf"] < FIXTURE_MIN_CONF:
        return f"fixture conf {bind['fixture_conf']:.2f} < {FIXTURE_MIN_CONF}"
    for p in bind.get("placements", []):
        if not p.get("track"):
            return f"placement ->{p.get('target') or p.get('seat') or p.get('on')} has no part bound"
    if not scene_parts:
        return None  # summary only: part kinds unknown, decided by the parse step
    reset = trace.get("reset") or {}
    base = reset.get("base")
    start = reset.get("parts") or {}
    for goal in goals:
        pid, kit = goal["part"], kits.get(goal["part"], "?")
        body = f"part_{pid}"
        if body not in start:
            continue
        truth = world_to_base(start[body], base)
        near = sorted(((math.dist(truth[:2], sp["pos"][:2]), sp) for sp in scene_parts), key=lambda t: t[0])
        if not near or near[0][0] > PERCEIVE_RADIUS_M:
            if pid in lifted:
                continue
            gap = f"{near[0][0] * 1000:.0f} mm" if near else "no estimates"
            return f"goal part {kit} not detected (nearest estimate {gap})"
        if near[0][1].get("kit") != kit:
            got = near[0][1].get("kit") or "unclassified"
            return f"goal part {kit} classified as {got}"
    return None


def _parse_problem(bind: dict[str, Any], goals: list[dict[str, Any]], kits: dict[str, str],
                   ordered: bool) -> str | None:
    want = expected_placements(goals, kits)
    places = bind.get("placements", [])
    if bind.get("source") == "summary":  # only seats and counts are known
        got_targets = sorted(p["target"] for p in places)
        want_targets = sorted(seat or "on" for _, seat, _, _ in want)
        if len(places) != len(want):
            return f"{len(places)} placements for {len(want)} goals"
        if [t for t in got_targets if not t.startswith("p")] != [t for t in want_targets if t != "on"]:
            return f"seats {got_targets} != goals {want_targets}"
        return None
    got = [(p.get("kit") or "", p.get("seat") or "", p.get("on_kit") or "", p.get("pose") or "") for p in places]
    if len(got) != len(want):
        return f"{len(got)} placements {got} for {len(want)} goals {want}"
    if sorted(got) != sorted(want):
        return f"placements {got} != goals {want}"
    if ordered and got != want:
        return f"order {got} != goals {want}"
    return None


def _controller_reached(events: list[dict[str, Any]], index: int) -> set[str]:
    return {e.get("phase", "") for e in events if e.get("ev") == "ctl" and e.get("idx") == index}


def _notes(events: list[dict[str, Any]]) -> list[str]:
    return [n for e in events if e.get("ev") == "ctl" for n in (e.get("notes") or [])]


def classify(ep: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    """First failing stage of one episode -> {stage, cause, evidence, end, shape}."""
    seed = int(ep["seed"])
    scene = variant_of(task, seed)
    goals, kits = scene["goals"], part_kits(scene["parts"])
    ordered = bool(task.get("ordered"))
    shape = goal_shape(goals, kits)
    end = (ep.get("protective_stop_label") or ep.get("end_reason") or ep.get("failure_code")
           or ("step_limit" if int(ep.get("steps") or 0) >= 1200 else ""))
    out = {"shape": shape, "end": end, "stage": "unknown", "cause": "", "evidence": ""}
    if ep.get("success"):
        return {**out, "stage": "ok", "cause": "ok"}
    trace = ep.get("trace") or {}
    lines = ep.get("log_lines") or []
    events = parse_trace_lines(lines)
    summary = next((s for s in map(parse_summary, lines) if s), None)
    bind = _bind_info(events, summary)
    rise = _lift(trace, [g["part"] for g in goals])
    lifted = {pid for pid, r in rise.items() if r > LIFT_M}
    final = ep.get("final_eval") or {}
    ev_goals = final.get("goals") or []
    first_met = (trace.get("final") or {}).get("first_met") or []

    early = ep.get("end_reason") in EARLY_END_REASONS or ep.get("failure_code") in TIMEOUT_CODES
    if early and not lifted:
        stage = "safety_stop" if ep.get("end_reason") == "protective_stop" else "timeout"
        stop = ep.get("protective_stop") or {}
        ev = (f"stop {stop.get('limit')}={stop.get('value')} at step {stop.get('step')}" if stop
              else f"{ep.get('failure_code') or ep.get('end_reason')} at step {ep.get('steps')}, "
                   f"/act {ep.get('policy_seconds')} s")
        phase = next((f"{e.get('phase')}#{e.get('idx')}" for e in reversed(events) if e.get("ev") == "ctl"), "survey")
        return {**out, "stage": stage, "cause": f"{stage} before any lift ({'bound' if bind else 'unbound'}, "
                                                f"last phase {phase.split('#')[0]})", "evidence": ev}

    if bind is None:
        scene_ev = next((e for e in events if e.get("ev") == "scene"), None)
        cause = "no TaskSpec bound (fixture never found)" if scene_ev is None else "no TaskSpec bound after survey"
        ev = (f"scene at step {scene_ev.get('step')}" if scene_ev else "no [entry] summary line") + \
             f"; end {end} at step {ep.get('steps')}"
        errs = [line for line in lines if "failed" in line or "Traceback" in line][:2]
        return {**out, "stage": "perception", "cause": cause, "evidence": "; ".join([ev, *errs])}

    scene_parts = bind.get("parts") or []
    problem = _perception_problem(bind, scene_parts, goals, kits, trace, lifted)
    if problem:
        return {**out, "stage": "perception", "cause": _generic(problem), "evidence": _bind_evidence(bind, problem)}
    problem = _parse_problem(bind, goals, kits, ordered)
    if problem:
        return {**out, "stage": "parse", "cause": _generic(problem), "evidence": _bind_evidence(bind, problem)}

    met = [bool(g.get("met")) for g in ev_goals] if ev_goals else [fm >= 0 for fm in first_met]
    # Spec placements in the controller's order, mapped to goal indices by (kit, seat, on, pose).
    order = _spec_goal_order(bind, goals, kits)
    notes = _notes(events)
    for spec_i, gi in enumerate(order):
        if gi is None or (gi < len(met) and met[gi]):
            continue
        pid = goals[gi]["part"]
        kit = kits.get(pid, "?")
        phases = _controller_reached(events, spec_i)
        # A placement's notes land on its own events and, for the last ones ("giving up"), the next index's first.
        notes = [n for e in events if e.get("ev") == "ctl" and e.get("idx", 0) <= spec_i + 1
                 for n in (e.get("notes") or [])]
        if pid not in lifted:
            if not phases and events and any(e.get("ev") == "ctl" for e in events):
                skipped = [n for n in notes if "skipped unsupported" in n]
                if skipped:
                    return {**out, "stage": "grasp", "cause": f"controller skipped {kind_of(kit)} as unsupported",
                            "evidence": skipped[0]}
                return {**out, "stage": "other", "cause": f"goal {spec_i + 1} never attempted ({end})",
                        "evidence": f"controller never reached placement {spec_i}; steps {ep.get('steps')}"}
            ev = (f"{kit} rose {rise.get(pid, 0.0) * 1000:.0f} mm max; phases {sorted(phases)}; "
                  f"notes {notes[-3:]}")
            return {**out, "stage": "grasp", "cause": _grasp_cause(kit, phases, notes, ep), "evidence": ev}
        gs = ev_goals[gi] if gi < len(ev_goals) else {}
        return {**out, "stage": "place", "cause": _place_cause(kit, goals[gi], gs, first_met, gi),
                "evidence": _place_evidence(kit, gs, rise.get(pid, 0.0), notes)}
    if ordered and ev_goals and all(met) and not final.get("order_ok", True):
        return {**out, "stage": "ordering", "cause": "goals met in the wrong order",
                "evidence": f"goal_first_met {first_met}"}
    if final.get("violations"):
        return {**out, "stage": "other", "cause": "decoy/order violation", "evidence": str(final["violations"])}
    if ev_goals and all(met):
        return {**out, "stage": "other", "cause": f"all goals met at the end but not held ({end})",
                "evidence": f"steps {ep.get('steps')}, doneness {ep.get('doneness')}"}
    if not ev_goals:
        return {**out, "stage": "unknown", "cause": "no final evaluation",
                "evidence": f"first_met {first_met}, doneness {ep.get('doneness')}, rise {rise}"}
    return {**out, "stage": "unknown", "cause": "unmatched", "evidence": f"met {met}, rise {rise}"}


def _spec_goal_order(bind: dict[str, Any], goals: list[dict[str, Any]], kits: dict[str, str]) -> list[int | None]:
    """Goal index of each spec placement (spec order); summary-only binds map seats; unmatched -> None."""
    want = expected_placements(goals, kits)
    used: set[int] = set()
    order: list[int | None] = []
    for p in bind.get("placements", []):
        if bind.get("source") == "summary":
            key = lambda i: want[i][1] == p.get("target") or (not want[i][1] and p.get("target", "").startswith("p"))
        else:
            got = (p.get("kit") or "", p.get("seat") or "", p.get("on_kit") or "", p.get("pose") or "")
            key = lambda i, got=got: want[i] == got
        match = next((i for i in range(len(want)) if i not in used and key(i)), None)
        if match is not None:
            used.add(match)
        order.append(match)
    order += [i for i in range(len(want)) if i not in used]  # goals the spec never planned
    return order


def normalize_note(note: str) -> str:
    """Controller note without track ids and numbers: 'pregrasp: p0 still on edge after 4 pushes' ->
    'pregrasp: <part> still on edge after <n> pushes'."""
    text = re.sub(r"\bp\d+\b", "<part>", note)
    text = re.sub(r"\(.*?\)", "", text)
    return re.sub(r"\s+", " ", re.sub(r"-?\d+(\.\d+)?", "<n>", text)).strip()


def _grasp_cause(kit: str, phases: set[str], notes: list[str], ep: dict[str, Any]) -> str:
    kind = kind_of(kit)
    gave_up = any("giving up" in n for n in notes)
    reasons = [normalize_note(n) for n in notes if "giving up" not in n]
    if reasons:
        main = Counter(reasons).most_common(1)[0][0]
        return f"{kind}: {main}{' (gave up)' if gave_up else ''}"
    if "grasp" in phases or "lift" in phases:
        return f"{kind} closed on but not lifted (missed/slipped)"
    if "descend" in phases:
        return f"{kind} descent never reached grasp"
    if not phases:
        return f"{kind} never approached"
    return f"{kind} not lifted (phases {','.join(sorted(phases))})"


def _place_cause(kit: str, goal: dict[str, Any], gs: dict[str, Any], first_met: list[int], gi: int) -> str:
    kind, seat = kind_of(kit), goal.get("seat") or f"on {goal.get('on')}"
    if gi < len(first_met) and first_met[gi] >= 0:
        return f"{kind} seated in {seat} then knocked out / moved"
    if gs.get("wrong_seat"):
        return f"{kind} ended in wrong seat"
    if gs and not gs.get("released"):
        return f"{kind} still held at end"
    if gs.get("pose_ok") and not gs.get("at_rest"):
        return f"{kind} in {seat} but not at rest"
    bad = [m["label"].split(" ", 1)[-1] for m in gs.get("measures") or [] if m["err"] > m["tol"]]
    if bad:
        return f"{kind} -> {_seat_kind(seat)}: out of tolerance ({', '.join(sorted(set(bad)))})"
    if gs.get("measures") is None and gs:
        return f"{kind} -> {_seat_kind(seat)}: not in seat (seat test failed outright)"
    return f"{kind} -> {_seat_kind(seat)}: not seated"


def _seat_kind(seat: str) -> str:
    return "tray" if seat == "tray" else "hole" if seat.startswith("bore") else "pocket" if seat.startswith(
        "hex") else seat


def _place_evidence(kit: str, gs: dict[str, Any], rise: float, notes: list[str]) -> str:
    measures = ", ".join(_measure_text(m) for m in (gs.get("measures") or []) if m["err"] > m["tol"])
    dist = gs.get("distance")
    return (f"{kit} rose {rise * 1000:.0f} mm; end dist {dist * 1000:.0f} mm; " if dist is not None else
            f"{kit} rose {rise * 1000:.0f} mm; ") + \
        f"pose_ok {gs.get('pose_ok')} released {gs.get('released')} at_rest {gs.get('at_rest')} " \
        f"wrong_seat {gs.get('wrong_seat')}; {measures or 'measures n/a'}; notes {notes[-2:]}"


def _measure_text(m: dict[str, Any]) -> str:
    """Angles (tilt, alignment, yaw) in degrees, lengths in mm: 'err/tol'."""
    if any(w in m["label"] for w in ("tilt", "alignment", "yaw", "angle")):
        return f"{m['label']} {math.degrees(m['err']):.1f}/{math.degrees(m['tol']):.1f}deg"
    return f"{m['label']} {m['err'] * 1000:.1f}/{m['tol'] * 1000:.1f}mm"


def _bind_evidence(bind: dict[str, Any], problem: str) -> str:
    parts = ", ".join(f"{p.get('track')}:{p.get('kit') or '?'}@({p['pos'][0]:.3f},{p['pos'][1]:.3f})"
                      for p in bind.get("parts") or [])
    places = ", ".join(f"{p.get('track')}:{p.get('kit', '')}->{p.get('seat') or p.get('target') or ''}"
                       f"{'/on ' + p['on_kit'] if p.get('on_kit') else ''}{'/' + p['pose'] if p.get('pose') else ''}"
                       for p in bind.get("placements") or [])
    return f"{problem}; step {bind.get('step')}; fixture conf {bind.get('fixture_conf')}; parts [{parts}]; " \
           f"placements [{places}]"


def _generic(problem: str) -> str:
    """Problem text without numbers and track ids, so the same cause counts once."""
    text = re.sub(r"\(nearest estimate [^)]*\)", "", problem)
    text = re.sub(r"conf -?[\d.]+", "conf <x>", text)
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text) if text.startswith(("placements", "order", "seats")) else text
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------------------------------- report

def stage_table(rows: list[dict[str, Any]]) -> str:
    """(a) task x profile -> 's0 stage · s1 stage · ...'."""
    profiles = sorted({r["profile"] for r in rows}, key=lambda p: (p != "public", p))
    cells: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    shapes: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: (r["task"], r["profile"], r["seed"])):
        cells[r["task"]][r["profile"]].append(f"s{r['seed']} {r['stage']}")
        shapes[r["task"]] = r["shape"]
    lines = ["| task | shape | " + " | ".join(profiles) + " |", "|---|---|" + "---|" * len(profiles)]
    for task in sorted(cells):
        lines.append(f"| {task} | {shapes[task]} | " + " | ".join(" · ".join(cells[task][p]) or "–"
                                                                   for p in profiles) + " |")
    return "\n".join(lines)


def summary_table(rows: list[dict[str, Any]]) -> str:
    """(b) stage -> count, share, per-shape counts, example tasks."""
    n = len(rows) or 1
    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_stage[r["stage"]].append(r)
    lines = ["| stage | count | share | " + " | ".join(SHAPES) + " | example tasks |",
             "|---|---|---|" + "---|" * len(SHAPES) + "---|"]
    for stage in sorted(by_stage, key=lambda s: STAGE_ORDER.get(s, 99)):
        items = by_stage[stage]
        shape_counts = Counter(r["shape"] for r in items)
        examples = ", ".join(t for t, _ in Counter(r["task"] for r in items).most_common(3))
        lines.append(f"| {stage} | {len(items)} | {len(items) / n:.0%} | "
                     + " | ".join(str(shape_counts.get(s, 0) or "") for s in SHAPES) + f" | {examples} |")
    totals = Counter(r["shape"] for r in rows)
    lines.append("| **all** | " + f"{len(rows)} | 100% | " + " | ".join(str(totals.get(s, 0)) for s in SHAPES) + " | |")
    return "\n".join(lines)


def top_causes(rows: list[dict[str, Any]], k: int = 5) -> list[tuple[str, int, dict[str, Any]]]:
    """(c) the k most common (stage, cause) among failures, with one example row each."""
    failed = [r for r in rows if r["stage"] != "ok"]
    counts = Counter((r["stage"], r["cause"]) for r in failed)
    out = []
    for (stage, cause), count in counts.most_common(k):
        example = next(r for r in failed if (r["stage"], r["cause"]) == (stage, cause))
        out.append((f"{stage}: {cause}", count, example))
    return out


def render_report(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    ok = sum(r["stage"] == "ok" for r in rows)
    head = (f"# Arena trace: first failing stage per episode\n\npolicy {meta.get('commit')} · weights "
            f"{meta.get('weights')} · pack {meta.get('pack')} · {len(rows)} episodes ({ok} ok) · seeds "
            f"{meta.get('seeds')} · profiles {meta.get('profiles')} · /act budget {meta.get('act_budget_s')} s · "
            f"hooks {'on' if meta.get('hooks') else 'off'} · est. ${meta.get('est_usd')}\n")
    causes = "\n".join(f"{i + 1}. **{label}** ×{count}: {ex['task']} s{ex['seed']} {ex['profile']}: {ex['evidence']}"
                       for i, (label, count, ex) in enumerate(top_causes(rows)))
    ends = Counter(r["end"] for r in rows if r["stage"] != "ok")
    return "\n".join([head, "## (a) Stage per task x profile x seed\n", stage_table(rows),
                      "\n## (b) Stage counts by goal shape\n", summary_table(rows),
                      "\n## (c) Most common concrete causes\n", causes,
                      f"\nEnd reasons of failed episodes: {dict(ends)}", ""])


# ------------------------------------------------------------------------------------- policy-side trace hook

# Runs as the policy server's main module: patches TeamPolicy._act to print [trace] JSON lines (logging only; the
# returned action is the original's), then starts rc_sdk's server with the argv the PolicyServer passed.
HOOK_SOURCE = r'''
import json, sys
import policy.entry as entry

_orig_act = entry.TeamPolicy._act

def _emit(msg):
    print("[trace] " + json.dumps(msg, separators=(",", ":"), default=str), flush=True)

def _r(v, n=4):
    return [round(float(x), n) for x in v]

def _part(p):
    return {"track": p.track_id, "kit": p.part_id, "pos": _r(p.position), "state": getattr(p.start_state, "value", str(p.start_state)),
            "conf": round(float(p.confidence), 3), "in_seat": p.in_seat}

def _act(self, obs):
    action = _orig_act(self, obs)
    try:
        ep = self.episode
        step = obs.get("step")
        mem = self.__dict__.setdefault("_trace_mem", {})
        if mem.get("eid") != ep.episode_id:
            mem.clear()
            mem["eid"] = ep.episode_id
        eid = ep.episode_id
        if ep.scene is not None and not mem.get("scene"):
            mem["scene"] = 1
            f = ep.scene.fixture
            _emit({"eid": eid, "step": step, "ev": "scene", "fixture": _r(f.position), "yaw": round(float(f.yaw), 4),
                   "fixture_conf": round(float(f.confidence), 3), "fixture_looks": ep.fixture_looks,
                   "parts": [_part(p) for p in ep.scene.parts]})
        if ep.spec is not None and not mem.get("spec"):
            mem["spec"] = 1
            sc, sp = ep.scene, ep.spec
            def kit(track):
                part = sc.part(track) if track else None
                return part.part_id if part is not None else ""
            _emit({"eid": eid, "step": step, "ev": "bind", "fixture": _r(sc.fixture.position),
                   "yaw": round(float(sc.fixture.yaw), 4), "fixture_conf": round(float(sc.fixture.confidence), 3),
                   "parts": [_part(p) for p in sc.parts],
                   "placements": [{"track": p.part_track_id, "kit": kit(p.part_track_id), "seat": p.seat,
                                   "on": p.on, "on_kit": kit(p.on), "pose": p.pose} for p in sp.placements],
                   "ordered": bool(sp.ordered), "spec_conf": round(float(sp.confidence), 3),
                   "notes": list(sp.notes), "instruction": sp.instruction})
        c = ep.controller
        if c is not None and ep.spec is not None:
            st = c.state
            key = [st.placement_index, getattr(st.phase, "value", str(st.phase)), st.retries,
                   getattr(st, "topples", 0), len(st.notes)]
            if key != mem.get("ctl"):
                new = st.notes[mem.get("nnotes", 0):]
                mem["ctl"], mem["nnotes"] = key, len(st.notes)
                _emit({"eid": eid, "step": step, "ev": "ctl", "idx": key[0], "phase": key[1], "retries": key[2],
                       "topples": key[3], "notes": [str(n) for n in new], "grip": self.state.gripper})
    except Exception as exc:
        print(f"[trace] hook error {exc!r}", flush=True)
    return action

entry.TeamPolicy._act = _act

from rc_sdk.server import main
main(sys.argv[1:])
'''


def install_hook(directory: Path) -> str:
    """Write the hook and a `python` stand-in that PolicyServer runs as `<it> -m rc_sdk --port N`."""
    import sys

    directory.mkdir(parents=True, exist_ok=True)
    hook = directory / "trace_hook.py"
    hook.write_text(HOOK_SOURCE)
    launcher = directory / "trace-python"
    launcher.write_text(f'#!/bin/sh\n# drop "-m rc_sdk"; the hook starts rc_sdk itself\nshift 2\n'
                        f'exec "{sys.executable}" "{hook}" "$@"\n')
    launcher.chmod(0o755)
    return str(launcher)


# ---------------------------------------------------------------------------------------- engine-side recording

def _pose_sample(response: dict[str, Any]) -> dict[str, Any] | None:
    pose = response.get("render_pose")
    if not isinstance(pose, dict):
        return None
    bodies = pose.get("bodies") or {}
    parts = {name: [round(float(v), 5) for v in bodies[name][:3]] for name in (pose.get("parts") or {})
             if name in bodies}
    sim = response.get("simulator_state") or {}
    return {"step": int(response.get("step", 0)), "parts": parts, "doneness": response.get("doneness"),
            "score": response.get("score"), "first_met": sim.get("goal_first_met"), "hold": sim.get("hold")}


def record_traces(engine: Any, log_path: Path | None) -> dict[str, dict[str, Any]]:
    """Wrap the runner's EngineClient: /reset and /step ask for render_pose; keep samples every TRACE_EVERY steps,
    the last response (final pose + snapshot), the reset info and the policy log offset at reset."""
    traces: dict[str, dict[str, Any]] = {}
    reset, step = engine.reset, engine.step

    def traced_reset(task_id: str, seed: int, **options: Any) -> dict[str, Any]:
        offset = log_path.stat().st_size if log_path is not None and log_path.is_file() else 0
        data = reset(task_id, seed, **options, render_pose=True)
        pose = data.get("render_pose") or {}
        bodies = pose.get("bodies") or {}
        sim = data.get("simulator_state") or {}
        sample = _pose_sample(data) or {}
        traces[data["episode_id"]] = {
            "task": task_id, "seed": seed, "log_offset": offset, "points": [], "last": None,
            "reset": {"parts": sample.get("parts", {}), "part_kits": {k: v[0] for k, v in (pose.get("parts") or {}).items()},
                      "base": bodies.get("base_link"), "fixture": bodies.get("fixture"),
                      "variant": pose.get("variant", sim.get("variant")), "room": pose.get("room"),
                      "instruction": (data.get("observation") or {}).get("instruction"),
                      "goal_metadata": data.get("goal_metadata"), "start_dist": sim.get("start_dist"),
                      "sim_parts": sim.get("parts"), "clutter": sim.get("clutter"), "render_pose": bool(pose)}}
        return data

    def traced_step(episode_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        data = step(episode_id, *args, **{**kwargs, "render_pose": True})
        trace = traces.get(episode_id)
        if trace is not None:
            trace["last"] = data
            at = int(data.get("step", 0))
            if at % TRACE_EVERY == 0 or data.get("done"):
                sample = _pose_sample(data)
                if sample is not None:
                    trace["points"].append(sample)
        return data

    engine.reset, engine.step = traced_reset, traced_step
    return traces


def finish_trace(trace: dict[str, Any]) -> dict[str, Any]:
    """Replace the kept last response by its pose sample (`final`) and its snapshot (`final_state`)."""
    last = trace.pop("last", None) or {}
    final = _pose_sample(last) or {}
    if final and (not trace["points"] or trace["points"][-1]["step"] != final["step"]):
        trace["points"].append(final)
    trace["final"] = final
    trace["final_state"] = last.get("simulator_state")
    return trace


# ------------------------------------------------------------------------------------------------- Modal app

if not PURE:
    os.environ.setdefault("RC_EVAL_COMMIT", DEFAULT_COMMIT)  # before modal_eval packs the policy source
    from tools.eval.modal_eval import GPUS, MAX_CONTAINERS, POLICY_BASE_PORT, eval_image
    from tools.run_meta import app_tags

    POLICY_COMMIT = os.environ["RC_EVAL_COMMIT"]
    app = modal.App("rc-arena-trace", tags=app_tags("rc-arena-trace"))

    @app.function(image=eval_image, gpu=GPUS, cpu=8.0, memory=32768, timeout=2 * 3600,
                  max_containers=min(10, MAX_CONTAINERS), secrets=[modal.Secret.from_name("huggingface")],
                  include_source=False, retries=modal.Retries(max_retries=1, initial_delay=1.0))
    def trace_shard(jobs: list[list[Any]], tasks: dict[str, dict[str, Any]], weights_repo: str,
                    revision: str | None, settings: dict[str, Any]) -> dict[str, Any]:
        return _trace_shard(jobs, tasks, weights_repo, revision, settings)


def _trace_shard(jobs: list[list[Any]], tasks: dict[str, dict[str, Any]], weights_repo: str, revision: str | None,
                 settings: dict[str, Any]) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from tools.eval.modal_engine import EngineProcesses, _nvidia_name
    from tools.eval.modal_eval import ENGINE_READY_S, ENGINE_RESTARTS
    from tools.eval.packs import build_task_packs
    from tools.eval.run_eval import PolicyServer
    from tools.hf_pull import pull

    started = time.perf_counter()
    weights, sha = pull(weights_repo, revision or None, out_dir="/tmp/weights")
    packs = build_task_packs("/tmp/rc-arena-packs", with_tasks=False)
    for task_id, doc in tasks.items():
        (packs / f"{task_id}.json").write_text(json.dumps(doc))
    python = install_hook(Path("/tmp/arena-hook")) if settings.get("hooks", True) else None
    job_list = [tuple(j) for j in jobs]
    work = [lane for lane in (job_list[i::settings["pairs"]] for i in range(settings["pairs"])) if lane]
    logs = [Path(f"/tmp/policy-{i}.log") for i in range(len(work))]
    with EngineProcesses(len(work), extra_args=("--task-packs", str(packs)), log_dir=Path("/tmp"),
                         health_timeout_s=ENGINE_READY_S, restarts=ENGINE_RESTARTS) as engines, ExitStack() as stack:
        servers = [stack.enter_context(PolicyServer(weights, **({"python": python} if python else {}),
                                                    port=POLICY_BASE_PORT + i, log_path=logs[i]))
                   for i in range(len(work))]
        with ThreadPoolExecutor(max_workers=len(work)) as pool:
            results = list(pool.map(lambda i: _run_lane(engines.urls[i], servers[i].url, logs[i], work[i], settings),
                                    range(len(work))))
        gl = engines.gl
    rows = [row for rows, _ in results for row in rows]
    errors = [e for _, errs in results for e in errs]
    try:
        _evaluate_finals(rows, packs, gl)
    except Exception as exc:  # noqa: BLE001 - the classifier falls back to first_met; say why
        errors.append(f"final evaluation failed: {exc!r}"[:600])
    full_logs = {}
    for i, path in enumerate(logs):
        text = path.read_text(errors="replace") if path.is_file() else ""
        full_logs[", ".join(f"{t}/{s}/{p}" for t, s, p in work[i])] = "\n".join(
            line for line in text.splitlines() if not ACCESS_LINE.search(line))
    return {"rows": rows, "errors": errors, "policy_logs": full_logs, "weights_sha": sha, "gpu": _nvidia_name(),
            "seconds": round(time.perf_counter() - started, 1)}


def _run_lane(engine_url: str, policy_url: str, log_path: Path, jobs: list[tuple[str, int, str]],
              settings: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    from tools.eval.run_eval import EvalConfig

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    groups = [(key, [seed for _, seed, _ in grp]) for key, grp in groupby(jobs, key=lambda j: (j[0], j[2]))]
    for i, ((task, profile), seeds) in enumerate(groups):
        config = EvalConfig([task], seeds, profile, None, settings["act_budget_s"], None)
        try:
            rows += _run_traced(engine_url, policy_url, log_path, config, warmup_acts=3 if i == 0 else 0)
        except BaseException as exc:  # noqa: BLE001 - SystemExit from the runner too; reported, never silent
            errors.append(f"{task}/{profile} seeds {seeds}: {exc!r}"[:600])
    return rows, errors


def _run_traced(engine_url: str, policy_url: str, log_path: Path, config: Any, warmup_acts: int) -> list[dict]:
    """tools.eval.run_eval.run_episodes plus the render_pose/log-offset recorder; rows carry trace + log lines."""
    from tools.eval.run_eval import READY_TIMEOUT_S, _runner, record_protective_stops

    practice, episode, engine_client, policy_client = _runner()
    engine = engine_client.EngineClient(engine_url)
    stops = record_protective_stops(engine)
    traces = record_traces(engine, log_path)
    policy = policy_client.PolicyClient(policy_url, act_timeout=10.0, connect_timeout=5.0, retries=0)
    settings = episode.EpisodeSettings(episode_timeout=config.act_budget_s, judged=True, max_steps=config.max_steps)
    try:
        practice.wait_for_engine(engine, READY_TIMEOUT_S, engine_url)
        practice._wait("policy", practice._policy_ready(policy), READY_TIMEOUT_S)
        if warmup_acts > 0:
            practice.startup_and_warmup(engine, policy, task_id=config.tasks[0], acts=warmup_acts,
                                        ready_timeout=READY_TIMEOUT_S)
        _, results, _ = practice.practice(engine, policy, tasks_filter=config.tasks, seeds=config.seeds,
                                          journal_dir=None, settings=settings,
                                          episode_options=config.episode_options())
    finally:
        engine.close()
        policy.close()
    time.sleep(0.5)  # let the policy server flush the last episode's lines
    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    per_episode = split_log(text, {eid: t["log_offset"] for eid, t in traces.items()})
    rows = practice.episode_rows(results)
    for row, result in zip(rows, results):
        eid = result.episode_id
        stop = stops.get(eid)
        row.update(profile=config.profile, episode_id=eid, doneness=result.doneness,
                   policy_seconds=round(float(result.policy_seconds), 3), protective_stop=stop,
                   protective_stop_label=f"protective_stop:{stop['limit']}" if stop and stop.get("limit") else None,
                   trace=finish_trace(traces[eid]) if eid in traces else None, log_lines=per_episode.get(eid, []))
    return rows


def _evaluate_finals(rows: list[dict[str, Any]], packs: Path, gl: str) -> None:
    """Re-score each final snapshot in-process with the engine's evaluate(): per-goal seat test and measurements."""
    import importlib
    import sys

    os.environ.setdefault("MUJOCO_GL", gl)
    os.environ.setdefault("PYOPENGL_PLATFORM", gl)
    if "/opt/engine" not in sys.path:
        sys.path.insert(0, "/opt/engine")
    mujoco = importlib.import_module("mujoco")
    numpy = importlib.import_module("numpy")
    catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()
    importlib.import_module("rc_engine.packs").load_packs(packs, catalog)
    parse_options = importlib.import_module("rc_engine.tasks.variation").parse_options
    envs: dict[str, Any] = {}
    for row in rows:
        trace = row.get("trace") or {}
        snap = trace.get("final_state")
        if not isinstance(snap, dict) or not snap.get("state"):
            continue
        try:
            env = envs.get(row["task"]) or envs.setdefault(row["task"], catalog.make(row["task"]))
            env.configure_episode("three_view", 0, None)
            if row["profile"] == "public":
                env.reset(int(row["seed"]))
            else:
                env.reset(int(row["seed"]), options={"profile": parse_options({"profile": row["profile"]})})
            start_check = [round(x, 6) for x in env._start_dist] == [round(x, 6) for x in snap.get("start_dist", [])]
            m, d = env.model, env.data
            mujoco.mj_setState(m, d, numpy.asarray(snap["state"], dtype=float), mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(m, d)
            env._first_met = list(snap.get("goal_first_met", env._first_met))
            env._start_dist = list(snap.get("start_dist", env._start_dist))
            env.step_count = int(snap.get("step", 0))
            ev = env.evaluate()
            goals = []
            for gs in ev.goals:
                measures = env.goal_measures(gs.goal)
                goals.append({"part": gs.goal.part, "seat": gs.goal.seat, "on": gs.goal.on, "pose": gs.goal.pose,
                              "pose_ok": bool(gs.pose_ok), "released": bool(gs.released), "at_rest": bool(gs.at_rest),
                              "wrong_seat": gs.wrong_seat, "met": bool(gs.met), "distance": float(gs.distance),
                              "doneness": float(gs.doneness),
                              "measures": None if measures is None else
                              [{"label": ms.label, "err": float(ms.err), "tol": float(ms.tol)} for ms in measures]})
            row["final_eval"] = {"goals": goals, "order_ok": bool(ev.order_ok), "violations": list(ev.violations),
                                 "decoys_clear": bool(ev.decoys_clear), "doneness": float(ev.doneness),
                                 "start_dist_match": start_check}
        except Exception as exc:  # noqa: BLE001 - one bad episode never loses the rest
            row["final_eval_error"] = repr(exc)[:300]


# ------------------------------------------------------------------------------------------- local entrypoint

def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def load_tasks(spec: str) -> dict[str, dict[str, Any]]:
    """all | extra | holdout | comma-separated ids from either set."""
    extra = {p.stem: json.loads(p.read_text()) for p in sorted(TASKS_EXTRA.glob("*.json"))}
    names = _git("ls-tree", "--name-only", f"{HOLDOUT_REF}:{HOLDOUT_DIR}").split()
    holdout = {Path(n).stem: json.loads(_git("show", f"{HOLDOUT_REF}:{HOLDOUT_DIR}/{n}"))
               for n in names if n.endswith(".json")}
    pool = {**extra, **holdout}
    if spec == "all":
        chosen = pool
    elif spec == "extra":
        chosen = extra
    elif spec == "holdout":
        chosen = holdout
    else:
        ids = [t for t in spec.split(",") if t]
        missing = [t for t in ids if t not in pool]
        if missing:
            raise SystemExit(f"unknown tasks: {missing}")
        chosen = {t: pool[t] for t in ids}
    bad = [t for t, doc in chosen.items() if doc.get("visibility") != "public" or doc.get("task_id") != t]
    if bad:
        raise SystemExit(f"render_pose needs public tasks whose task_id matches the file: {bad}")
    return chosen


def _seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in (p for p in spec.split(",") if p):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return out


COST_PER_EPISODE_USD = 0.008  # tools/eval/shards.py (A10G/L4, 4 pairs per container)
COST_MARGIN = 1.25            # 12-episode shards amortize start-up better than modal_eval's 8


if not PURE:
    @app.local_entrypoint()
    def main(tasks: str = "all", seeds: str = "0-2", profiles: str = "public,eval",
             weights_repo: str = "rc-policy-weights", revision: str = DEFAULT_WEIGHTS_REVISION, pairs: int = 4,
             shard_size: int = 12, act_budget: float = 60.0, budget_usd: float = 3.0, no_hooks: bool = False,
             label: str = "arena-trace", resume: str = "") -> None:
        from tools.eval.modal_engine import estimate_usd
        from tools.eval.run_eval import _pack_revision
        from tools.hf_pull import resolve_repo_id

        task_docs = load_tasks(tasks)
        seed_list = _seeds(seeds)
        profile_list = [p for p in profiles.split(",") if p]
        jobs = [[t, s, p] for t in task_docs for p in profile_list for s in seed_list]
        out_dir = REPO_ROOT / "runs" / f"{time.strftime('%H%M')}-{label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        partial = out_dir / "partial.jsonl"  # one line per finished shard: a dead client loses nothing done
        rows: list[dict[str, Any]] = []
        errors: list[str] = []
        logs: dict[str, str] = {}
        spend = 0.0
        shas: set[str] = set()
        if resume:  # a previous run's partial.jsonl: keep its episodes, run only the rest
            for line in Path(resume).read_text().splitlines():
                done = json.loads(line)
                rows += done["rows"]
                logs.update(done["policy_logs"])
                shas.add(done["weights_sha"])
                spend += done.get("usd", 0.0)
                partial.open("a").write(line + "\n")
            have = {(r["task"], int(r["seed"]), r["profile"]) for r in rows}
            jobs = [j for j in jobs if (j[0], j[1], j[2]) not in have]
        planned = round(len(jobs) * COST_PER_EPISODE_USD * COST_MARGIN, 2)
        if planned > budget_usd:
            raise SystemExit(f"planned ${planned:.2f} for {len(jobs)} episodes is over --budget-usd {budget_usd}")
        shards = [jobs[i:i + shard_size] for i in range(0, len(jobs), shard_size)]
        repo = resolve_repo_id(weights_repo)
        settings = {"pairs": pairs, "act_budget_s": act_budget, "hooks": not no_hooks}
        print(f"[arena_trace] policy {POLICY_COMMIT[:8]} · {len(task_docs)} tasks x {len(profile_list)} profiles x "
              f"{len(seed_list)} seeds = {len(jobs)} episodes in {len(shards)} containers (planned <= ${planned})",
              flush=True)
        started = time.perf_counter()
        for out in trace_shard.map(shards, kwargs={"tasks": task_docs, "weights_repo": repo, "revision": revision,
                                                   "settings": settings}, order_outputs=False, return_exceptions=True):
            if isinstance(out, BaseException):
                errors.append(f"shard failed: {out!r}"[:600])
                continue
            for row in out["rows"]:  # the full snapshot was only needed for the in-container re-score
                if row.get("trace"):
                    row["trace"].pop("final_state", None)
            usd = estimate_usd(out["seconds"], out["gpu"])
            with partial.open("a") as fh:
                fh.write(json.dumps({"rows": out["rows"], "policy_logs": out["policy_logs"],
                                     "weights_sha": out["weights_sha"], "usd": usd, "errors": out["errors"]}) + "\n")
            rows += out["rows"]
            errors += out["errors"]
            logs.update(out["policy_logs"])
            shas.add(out["weights_sha"])
            spend += usd
            print(f"[arena_trace] shard done: {len(out['rows'])} episodes in {out['seconds']} s on {out['gpu']}; "
                  f"{len(rows)} rows ({len(jobs)} episodes this launch)", flush=True)
        for row in rows:
            row.update(classify(row, task_docs[row["task"]]))
        meta = {"commit": POLICY_COMMIT, "weights": f"{repo}@{(min(shas) if shas else revision)[:7]}",
                "pack": _pack_revision(), "seeds": seeds, "profiles": profiles, "act_budget_s": act_budget,
                "hooks": not no_hooks, "est_usd": round(spend, 2), "wall_s": round(time.perf_counter() - started, 1),
                "episodes_launched": len(jobs), "episodes_returned": len(rows), "resumed_from": resume or None}
        (out_dir / "episodes.json").write_text(json.dumps({"meta": meta, "errors": errors, "policy_logs": logs,
                                                           "tasks": task_docs, "episodes": rows}))
        report = render_report(rows, meta)
        if errors:
            report += "\n## Infra errors\n\n" + "\n".join(f"- {e}" for e in errors) + "\n"
        (out_dir / "report.md").write_text(report)
        print(report)
        print(f"saved {out_dir.relative_to(REPO_ROOT)}/episodes.json and report.md (est. ${spend:.2f})", flush=True)
