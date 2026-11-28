"""Privileged proxy-suite run: the shared Controller on engine ground truth, in-process with rendering off.

What it answers: with perfect perception and a perfect TaskSpec, which task shapes can the controller finish, at
what Q and in how many steps? That is the ceiling for every architecture built on the scripted skills, and it
runs in seconds (about 700 steps/s per core), so it also serves as the objective for tuning (B32).

    PYTHONPATH=pack/engine python -m tools.eval.expert_suite --seeds 0-4 --profile public
    PYTHONPATH=pack/engine python -m tools.eval.expert_suite --seeds 0-4 --profile eval --out runs/<HHMM>-suite

Tasks: `--suite proxy` = the public ones plus `tools/tasks_extra`; `--suite holdout` = `tools/eval/tasks_holdout`
(shapes tasks_extra lacks; score on it, never tune on it); `--suite all` = both. `--profile eval` uses our wider
profile (tools/eval/profiles/eval.json). It never scores a real policy: `tools/eval/run_eval.py` does that.
"""
from __future__ import annotations

import argparse
import importlib
import json
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tools.eval.packs import build_task_packs

MAX_STEPS = 1200
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
_SEAT_KINDS = (("bore_", "hole"), ("hex_", "pocket"), ("tray", "tray"))

_catalog: Any = None       # per-process engine catalog (public tasks + the pack directory)
_controller: Any = None    # per-process Controller


@dataclass
class Episode:
    task: str
    seed: int
    profile: str
    room: str | None
    shapes: list[str]
    success: bool = False
    steps: int = 0
    points: float = 0.0
    quality: float = 0.0
    limited_by: str | None = None
    doneness: float = 0.0
    speed_scaled_steps: int = 0
    protective_stop: str | None = None   # the limit that ended the rep (pack a4979fcf: always enforced)
    peak_force_n: float = 0.0            # engine safety peaks (control-step means): measured, not enforced in sim;
    peak_momentum: float = 0.0           # the arena gate fails a rep at 150 N / 25 kg m/s / 300 W
    peak_power_w: float = 0.0
    goals: list = field(default_factory=list)     # per goal at the end: part, seat, met, pose_ok, distance, ...
    timeline: list = field(default_factory=list)  # (step, placement index, controller phase) at every change
    violations: list = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0


def goal_shape(kind: str, seat: str, on: str | None, pose: str | None) -> str:
    """One label per goal, e.g. `bolt->hole`, `bolt->tray standing`, `washer->on bolt`, `bolt->hole via washer`."""
    seat_kind = next((label for prefix, label in _SEAT_KINDS if seat and seat.startswith(prefix)), seat or "")
    if on and not seat:
        return f"{kind}->on bolt"
    label = f"{kind}->{seat_kind}"
    if on:
        label += " via washer"
    if pose:
        label += f" {pose}"
    return label


def _init_worker(packs_dir: str, params_path: str | None) -> None:
    """Build the catalog and the controller once per process (model compilation is the slow part)."""
    global _catalog, _controller
    tasks = importlib.import_module("rc_engine.tasks")  # dev-only: pack/engine on PYTHONPATH
    packs = importlib.import_module("rc_engine.packs")
    from policy.config import load_params
    from policy.controller import Controller
    from policy.kinematics import Kinematics

    _catalog = tasks.builtin_catalog()
    packs.load_packs(packs_dir, _catalog)
    _controller = Controller(Kinematics(), load_params(params_path))
    if hasattr(_controller, "visual_recovery"):
        _controller.visual_recovery = True     # the ceiling of the camera policy, which turns it on


def _run(job: tuple[str, int, str, str | None]) -> Episode:
    task_id, seed, profile, room = job
    episode = Episode(task_id, seed, profile, room, [])
    started = time.perf_counter()
    try:
        _drive(episode)
    except Exception as exc:  # noqa: BLE001 - one broken task must not stop the sweep
        episode.error = f"{type(exc).__name__}: {exc}"
    episode.seconds = round(time.perf_counter() - started, 2)
    return episode


def _drive(episode: Episode) -> None:
    """One episode, driven exactly like tools.expert.expert.run_episode, plus reset options and the full result."""
    from policy.episode import EpisodeState
    from policy.safety import validate_action
    from tools.expert.expert import scene_from_engine, task_spec_from_engine

    joint_delta = importlib.import_module("rc_engine.schema").JointDelta
    env = _catalog.make(episode.task)
    env.render = False
    options = {k: v for k, v in (("profile", episode.profile), ("room", episode.room)) if v and v != "public"}
    obs = env.reset(seed=episode.seed, options=options or None)
    kinds = {name: part.part.shape for name, part in env._parts.items()}  # noqa: SLF001 - no public part table
    episode.shapes = [goal_shape(kinds.get(g.part, "?"), g.seat, g.on, g.pose) for g in env.task.goals]
    if env.task.ordered:
        episode.shapes.append("ordered")
    if getattr(env.task, "decoys", None):
        episode.shapes.append("decoy")
    _controller.reset()
    state = EpisodeState(_controller.kin)
    spec = task_spec_from_engine(env.task)
    step, result = 0, None
    max_steps = min(MAX_STEPS, int(getattr(env, "max_steps", 0) or MAX_STEPS))
    while step < max_steps and not (result is not None and result.done):
        state.begin_step("suite", step)
        if getattr(_controller, "drop_recovery_xy", None) is not None:
            _controller.resolve_drop_recovery(True, bool(spec.ordered))   # the privileged scene is always fresh
        actions = _controller.plan(scene_from_engine(env, step), spec, tuple(state.target), state.gripper,
                                   observed_gripper=float(obs.gripper))
        record_phase(episode, _controller, step)
        action = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        for values, gripper in validate_action(state.commit("suite", step, action)):
            result = env.step(joint_delta(tuple(values), gripper))
            obs, step = result.obs, step + 1
            scaled = ((result.limits or {}).get("speed_scaled") or {})
            episode.speed_scaled_steps += int(bool(scaled.get("tcp_speed") or scaled.get("elbow_speed")))
            stop = (result.limits or {}).get("protective_stop")
            if stop and episode.protective_stop is None:
                episode.protective_stop = str(stop.get("limit"))
            if result.done or step >= max_steps:
                break
    episode.steps = step
    record_peaks(episode, result)
    record_goals(episode, env)
    episode.notes = list(_controller.state.notes)[:4]
    if result is not None:
        episode.success, episode.points = bool(result.success), float(result.score)
        episode.quality, episode.limited_by = float(result.quality or 0.0), result.quality_limit
        episode.doneness = float(result.doneness)


FORCE_LIMIT_N, MOMENTUM_LIMIT, POWER_LIMIT_W = 150.0, 25.0, 300.0   # engine arm_limits.SAFETY_LIMITS


def record_peaks(episode: Episode, result: Any) -> None:
    """The episode's force / momentum / power peaks from its last step result."""
    peaks = ((getattr(result, "limits", None) or {}).get("safety_peaks") or {}) if result is not None else {}
    episode.peak_force_n = round(float(peaks.get("tcp_force_n", 0.0)), 1)
    episode.peak_momentum = round(float(peaks.get("momentum_kg_m_s", 0.0)), 2)
    episode.peak_power_w = round(float(peaks.get("power_w", 0.0)), 1)


def record_goals(episode: Episode, env: Any) -> None:
    """Where every goal stands when the episode ends (the engine's own evaluation of the last step)."""
    evaluation = getattr(env, "last_eval", None)
    if evaluation is None:
        return
    episode.goals = [{"part": g.goal.part, "seat": g.goal.seat or f"on {g.goal.on}", "met": bool(g.met),
                      "pose_ok": bool(g.pose_ok), "released": bool(g.released), "at_rest": bool(g.at_rest),
                      "wrong_seat": g.wrong_seat, "distance_mm": round(1000 * float(g.distance), 1),
                      "doneness": round(float(g.doneness), 2), "limit": g.quality_limit} for g in evaluation.goals]
    episode.violations = [str(v) for v in evaluation.violations]
    if not evaluation.order_ok:
        episode.violations.append("order")
    if not evaluation.decoys_clear:
        episode.violations.append("decoy")


def record_phase(episode: Episode, controller: Any, step: int) -> None:
    """Append (step, placement index, phase) when the controller moved on since the last call."""
    state = getattr(controller, "state", None)
    if state is None:
        return
    entry = [step, int(state.placement_index), state.phase.value, int(state.retries), int(state.topples),
             len(state.notes)]
    if not episode.timeline or episode.timeline[-1][1:] != entry[1:]:
        episode.timeline.append(entry)


def over_limits(episode: Episode) -> bool:
    return (episode.peak_force_n >= FORCE_LIMIT_N or episode.peak_momentum >= MOMENTUM_LIMIT
            or episode.peak_power_w >= POWER_LIMIT_W)


def summarise(rows: list[Episode]) -> dict[str, float | int | str]:
    done = [r for r in rows if r.success]
    limits = defaultdict(int)
    for r in done:
        if r.limited_by:
            limits[r.limited_by] += 1
    return {
        "n": len(rows), "completed": len(done), "completion": round(len(done) / len(rows), 3) if rows else 0.0,
        "mean_points": round(statistics.fmean(r.points for r in rows), 2) if rows else 0.0,
        "mean_q": round(statistics.fmean(r.quality for r in done), 3) if done else 0.0,
        "median_steps": int(statistics.median(r.steps for r in done)) if done else 0,
        "limited_by": ", ".join(f"{k}×{v}" for k, v in sorted(limits.items(), key=lambda kv: -kv[1])[:2]),
        "speed_scaled_reps": sum(1 for r in rows if r.speed_scaled_steps),
        "protective_stops": ", ".join(f"{k}×{v}" for k, v in Counter(
            r.protective_stop for r in rows if r.protective_stop).most_common(3)),
        "errors": sum(1 for r in rows if r.error),
        "over_force": sum(1 for r in rows if r.peak_force_n >= FORCE_LIMIT_N),
        "over_limits": sum(1 for r in rows if over_limits(r)),
        "max_force": max((r.peak_force_n for r in rows), default=0.0),
    }


def table(groups: dict[str, list[Episode]], first: str) -> str:
    head = (f"| {first} | N | completed | mean pts | mean Q | median steps | limited by | speed-scaled reps | "
            f"protective stops | reps ≥150 N (max N) | reps over force/momentum/power | errors |")
    lines = [head, "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, rows in groups.items():
        s = summarise(rows)
        lines.append(f"| {name} | {s['n']} | {s['completed']} ({s['completion']:.0%}) | {s['mean_points']:.1f} | "
                     f"{s['mean_q']:.2f} | {s['median_steps'] or '–'} | {s['limited_by'] or '–'} | "
                     f"{s['speed_scaled_reps']} | {s['protective_stops'] or '–'} | "
                     f"{s['over_force']} ({s['max_force']:.0f}) | {s['over_limits']} | {s['errors']} |")
    return "\n".join(lines)


def report(rows: list[Episode], header: str) -> str:
    by_task: dict[str, list[Episode]] = defaultdict(list)
    by_shape: dict[str, list[Episode]] = defaultdict(list)
    for r in rows:
        by_task[r.task].append(r)
        for shape in sorted(set(r.shapes)) or ["?"]:
            by_shape[shape].append(r)
    split = {"public tasks": [r for r in rows if r.task in PUBLIC_TASKS],
             "proxy tasks (tasks_extra)": [r for r in rows if r.task.startswith("ex_")],
             "held-out tasks (tasks_holdout)": [r for r in rows if r.task.startswith("ho_")], "ALL": rows}
    return "\n\n".join([header, table({k: v for k, v in split.items() if v}, "split"),
                        "A task counts under every shape it contains (multi-goal tasks appear in several rows).",
                        table(dict(sorted(by_shape.items())), "shape"), table(dict(sorted(by_task.items())), "task")])


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for chunk in text.split(","):
        lo, _, hi = chunk.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def run_suite(tasks: list[str] | None, seeds: list[int], profile: str, room: str | None, params: str | None,
              workers: int, suite: str = "proxy") -> list[Episode]:
    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=suite != "holdout", with_holdout=suite != "proxy")
        if tasks is None:
            public = PUBLIC_TASKS if suite != "holdout" else ()
            tasks = sorted([*public, *(p.stem for p in Path(packs_dir).glob("*.json"))])
        jobs = [(t, s, profile, room) for t in tasks for s in seeds]
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(packs_dir, params)) as pool:
            return list(pool.map(_run, jobs, chunksize=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", default=None, help="comma-separated task ids (default: every task of --suite)")
    ap.add_argument("--suite", choices=("proxy", "holdout", "all"), default="proxy",
                    help="proxy = public + tasks_extra; holdout = tools/eval/tasks_holdout; all = both")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--profile", choices=("public", "eval"), default="public")
    ap.add_argument("--room", default=None, help="e.g. real_cell (not with --profile eval)")
    ap.add_argument("--params", default=None, help="ControllerParams JSON (the /weights/config.json format)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="directory for episodes.json and report.md")
    ap.add_argument("--label", default="privileged controller")
    args = ap.parse_args()
    started = time.perf_counter()
    rows = run_suite(args.tasks.split(",") if args.tasks else None, parse_seeds(args.seeds), args.profile, args.room,
                     args.params, args.workers, args.suite)
    header = (f"{args.label} · suite {args.suite} · profile {args.profile}{' · room ' + args.room if args.room else ''} · "
              f"seeds {args.seeds} · {len(rows)} episodes · {time.perf_counter() - started:.0f} s")
    text = report(rows, header)
    print(text)
    for r in rows:
        if r.error:
            print(f"ERROR {r.task} seed {r.seed}: {r.error}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "episodes.json").write_text(json.dumps([asdict(r) for r in rows], indent=1))
        (args.out / "report.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
