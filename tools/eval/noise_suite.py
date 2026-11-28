"""How accurate must perception be? The shared Controller on engine ground truth with controlled errors.

The privileged ceiling (`expert_suite`) hands the controller the live ground-truth scene on every step. A camera
policy cannot: it perceives at step 0 (arm at HOME) and again only when it chooses to look. This tool measures what
that costs, one factor at a time, and so sets the accuracy targets of the scene reader:

- `live`: ground truth every step (the ceiling).
- `frozen`: the step-0 ground truth for the whole episode (one look, perfect).
- `relook`: frozen, refreshed whenever the controller starts a pick again after a topple, a failed grasp or a
  washer check (what a policy that returns to HOME to look again would have).
- any of them with errors of a fixed size and random direction on part xy, part yaw, fixture xy, fixture yaw.

    PYTHONPATH=pack/engine python -m tools.eval.noise_suite --tasks <ids> --seeds 0-4 --out runs/<HHMM>-noise
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tools.eval import expert_suite
from tools.eval.expert_suite import Episode, goal_shape, parse_seeds, summarise
from tools.eval.packs import build_task_packs


@dataclass(frozen=True)
class Condition:
    """One row of the table. Errors have exactly this size; the direction (or sign) is random per part."""

    name: str
    mode: str = "relook"          # live | frozen | relook
    part_xy_mm: float = 0.0
    part_yaw_deg: float = 0.0
    fixture_xy_mm: float = 0.0
    fixture_yaw_deg: float = 0.0


def default_conditions() -> list[Condition]:
    rows = [Condition("live ground truth (ceiling)", "live"), Condition("frozen step-0 scene", "frozen"),
            Condition("relook, no error", "relook")]
    rows += [Condition(f"part xy ±{v:g} mm", part_xy_mm=v) for v in (1, 2, 3, 5, 10)]
    rows += [Condition(f"part yaw ±{v:g}°", part_yaw_deg=v) for v in (3, 5, 10, 15)]
    rows += [Condition(f"fixture xy ±{v:g} mm", fixture_xy_mm=v) for v in (1, 2, 3, 5)]
    rows += [Condition(f"fixture yaw ±{v:g}°", fixture_yaw_deg=v) for v in (0.5, 1, 2)]
    rows += [Condition("combined: part 2 mm/5°, fixture 1 mm/0.5°", part_xy_mm=2, part_yaw_deg=5, fixture_xy_mm=1,
                       fixture_yaw_deg=0.5),
             Condition("combined: part 3 mm/10°, fixture 2 mm/1°", part_xy_mm=3, part_yaw_deg=10, fixture_xy_mm=2,
                       fixture_yaw_deg=1)]
    return rows


def _yaw_quat(yaw: float, quat: tuple[float, ...]) -> tuple[float, float, float, float]:
    """`quat` (w, x, y, z) turned by `yaw` about the base z axis."""
    cw, cz = math.cos(yaw / 2), math.sin(yaw / 2)
    w, x, y, z = quat
    return (cw * w - cz * z, cw * x - cz * y, cw * y + cz * x, cw * z + cz * w)


def perturb(scene: Any, condition: Condition, rng: np.random.Generator) -> Any:
    """The scene with the condition's errors applied (new random directions on every call)."""
    def offset(size_mm: float) -> tuple[float, float]:
        angle = rng.uniform(0, 2 * math.pi)
        return size_mm * 1e-3 * math.cos(angle), size_mm * 1e-3 * math.sin(angle)

    fx, fy = offset(condition.fixture_xy_mm)
    fixture = replace(scene.fixture, position=(scene.fixture.position[0] + fx, scene.fixture.position[1] + fy,
                                               scene.fixture.position[2]),
                      yaw=scene.fixture.yaw + math.radians(condition.fixture_yaw_deg) * rng.choice((-1.0, 1.0)))
    parts = []
    for part in scene.parts:
        dx, dy = offset(condition.part_xy_mm)
        yaw = math.radians(condition.part_yaw_deg) * rng.choice((-1.0, 1.0))
        parts.append(replace(part, position=(part.position[0] + dx, part.position[1] + dy, part.position[2]),
                             orientation=_yaw_quat(yaw, part.orientation)))
    return replace(scene, fixture=fixture, parts=tuple(parts))


def refresh_key(controller: Any) -> tuple[int, int, int, int]:
    """Changes whenever the controller is about to plan a pick from the scene again (new placement, topple, failed
    grasp, washer check): the moments a camera policy must look again."""
    st = controller.state
    return (st.placement_index, st.topples, st.retries, st.bore_retries)


def _run(job: tuple[str, int, str, Condition]) -> Episode:
    task_id, seed, profile, condition = job
    episode = Episode(task_id, seed, profile, None, [])
    started = time.perf_counter()
    try:
        _drive(episode, condition)
    except Exception as exc:  # noqa: BLE001 - one broken task must not stop the sweep
        episode.error = f"{type(exc).__name__}: {exc}"
    episode.seconds = round(time.perf_counter() - started, 2)
    return episode


def _drive(episode: Episode, condition: Condition) -> None:
    from policy.controller.state_machine import Phase
    from policy.episode import EpisodeState
    from policy.safety import validate_action
    from tools.expert.expert import scene_from_engine, task_spec_from_engine

    controller = expert_suite._controller  # noqa: SLF001 - the per-process controller of the suite
    joint_delta = importlib.import_module("rc_engine.schema").JointDelta
    env = expert_suite._catalog.make(episode.task)  # noqa: SLF001
    env.render = False
    obs = env.reset(seed=episode.seed, options={"profile": episode.profile} if episode.profile != "public" else None)
    kinds = {name: part.part.shape for name, part in env._parts.items()}  # noqa: SLF001
    episode.shapes = [goal_shape(kinds.get(g.part, "?"), g.seat, g.on, g.pose) for g in env.task.goals]
    controller.reset()
    state = EpisodeState(controller.kin)
    spec = task_spec_from_engine(env.task)
    rng = np.random.default_rng(1000 + episode.seed)
    scene = perturb(scene_from_engine(env, 0), condition, rng)
    key = refresh_key(controller)
    step, result = 0, None
    while step < expert_suite.MAX_STEPS and not (result is not None and result.done):
        state.begin_step("noise", step)
        if condition.mode == "live":
            scene = perturb(scene_from_engine(env, step), condition, rng)
        elif condition.mode == "relook" and not controller._queue and (  # noqa: SLF001
                refresh_key(controller) != key or controller.state.phase == Phase.VERIFY):
            key = refresh_key(controller)
            scene = perturb(scene_from_engine(env, step), condition, rng)
        actions = controller.plan(scene, spec, tuple(state.target), state.gripper, observed_gripper=float(obs.gripper))
        action = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        for values, gripper in validate_action(state.commit("noise", step, action)):
            result = env.step(joint_delta(tuple(values), gripper))
            obs, step = result.obs, step + 1
            stop = (result.limits or {}).get("protective_stop")
            if stop and episode.protective_stop is None:
                episode.protective_stop = str(stop.get("limit"))
            if result.done or step >= expert_suite.MAX_STEPS:
                break
    episode.steps = step
    episode.notes = list(controller.state.notes)[:4]
    if result is not None:
        episode.success, episode.points = bool(result.success), float(result.score)
        episode.quality, episode.limited_by = float(result.quality or 0.0), result.quality_limit
        episode.doneness = float(result.doneness)


SHAPE_COLUMNS = ("tray", "nut->pocket", "washer->hole")


def _column(shapes: list[str]) -> str:
    if any(s == "nut->pocket" for s in shapes):
        return "nut->pocket"
    if any(s == "washer->hole" for s in shapes):
        return "washer->hole"
    return "tray"


def table(results: dict[str, list[Episode]]) -> str:
    head = "| condition | all | " + " | ".join(SHAPE_COLUMNS) + " | mean Q (done) | median steps | stops |"
    lines = [head, "|---|---|" + "---|" * (len(SHAPE_COLUMNS) + 3)]
    for name, rows in results.items():
        s = summarise(rows)
        cells = []
        for column in SHAPE_COLUMNS:
            sub = [r for r in rows if _column(r.shapes) == column]
            cells.append(f"{sum(r.success for r in sub)}/{len(sub)}")
        stops = sum(1 for r in rows if r.protective_stop)
        lines.append(f"| {name} | {s['completed']}/{s['n']} | " + " | ".join(cells) +
                     f" | {s['mean_q']:.2f} | {s['median_steps'] or '–'} | {stops} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", required=True, help="comma-separated task ids")
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--profile", choices=("public", "eval"), default="public")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    tasks, seeds, conditions = args.tasks.split(","), parse_seeds(args.seeds), default_conditions()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=True, with_holdout=True)
        jobs = [(t, s, args.profile, c) for c in conditions for t in tasks for s in seeds]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=expert_suite._init_worker,  # noqa: SLF001
                                 initargs=(packs_dir, None)) as pool:
            episodes = list(pool.map(_run, jobs, chunksize=4))
    per = len(tasks) * len(seeds)
    results = {c.name: episodes[i * per:(i + 1) * per] for i, c in enumerate(conditions)}
    text = (f"noise sensitivity · profile {args.profile} · {len(tasks)} tasks × seeds {args.seeds} · "
            f"{time.perf_counter() - started:.0f} s\n\n" + table(results))
    print(text)
    for r in episodes:
        if r.error:
            print(f"ERROR {r.task} seed {r.seed}: {r.error}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"noise-{args.profile}.md").write_text(text + "\n")
        (args.out / f"noise-{args.profile}.json").write_text(json.dumps(
            {name: [asdict(r) for r in rows] for name, rows in results.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
