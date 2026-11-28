"""Goal-scene dataset: random legal tasks -> the six images of a reset (3 live, 3 goal) + the goal state as label.

Every reset renders the goal views with the goal parts seated, and the task JSON says what sits where, so labels
are free and no expert is needed. Tasks are sampled from the whole goal grammar (any kit part, any legal seat,
stacks, standing, twins, decoys, clutter) and validated by the engine itself, so the set covers hidden-task shapes
that no fixed task file has. Used by the goal-image reader (`tools/train/goal_reader`, `policy/learned/goal_reader`).

    PYTHONPATH=pack/engine MUJOCO_GL=cgl python -m tools.datagen.goal_scenes --out runs/<HHMM>-goal/shard-0 \
        --tasks 20 --seeds-per-task 6 --seed 0

One shard = `labels.jsonl` (one JSON per sample) + `frames.bin` (JPEG bytes back to back; each label holds
`views: {name: [offset, length]}` with names live_wrist, live_left, live_right, goal_wrist, goal_left, goal_right).
Rendered from SimReady Hardware meshes ("SimReady Hardware" by projectsim, CC BY 4.0).
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import math
import random
import tempfile
import time
from pathlib import Path
from typing import Any

from tools.eval.packs import build_task_packs

VIEWS = ("wrist", "left", "right")
BOLTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")
NUTS = ("nut_m24", "nut_m30", "nut_m36")
SMALL = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")
BORES = ("bore_m16", "bore_m24", "bore_m30")
POCKETS = ("hex_m24", "hex_m30", "hex_m36")
# Sampling weights: the seven task parts dominate, the clutter-sized parts appear as task parts now and then.
PART_WEIGHTS = {**{p: 6 for p in BOLTS}, **{p: 6 for p in NUTS}, "washer_m33": 8, **{p: 1 for p in SMALL}}
MIN_PAD_GAP_M = 0.11
JPEG_QUALITY = 90
MAX_ATTEMPTS = 60


def kind_of(kit_id: str) -> str:
    return kit_id.split("_", 1)[0]


def _spawn(rng: random.Random, kit_id: str, taken: list[tuple[float, float]], bounds: tuple) -> dict | None:
    """A spawn pad away from the other pads. The engine rejects pads on the fixture or out of reach."""
    (x_lo, x_hi), (y_lo, y_hi), reach = bounds
    for _ in range(40):
        x = rng.uniform(x_lo + 0.05, x_hi - 0.05)
        # Most pads on the parts' side of the fixture (-y), like the public tasks; some anywhere legal.
        y = rng.uniform(y_lo + 0.05, -0.08) if rng.random() < 0.8 else rng.uniform(y_lo + 0.05, y_hi - 0.05)
        if math.hypot(x, y) > reach - 0.06 or any(math.hypot(x - tx, y - ty) < MIN_PAD_GAP_M for tx, ty in taken):
            continue
        taken.append((x, y))
        spawn: dict[str, Any] = {"xy": [round(x, 3), round(y, 3)], "jitter": [0.03, 0.02], "yaw_deg": 0,
                                 "yaw_jitter_deg": 180 if kind_of(kit_id) == "bolt" else 30}
        if kind_of(kit_id) == "bolt":
            spawn["pose"] = rng.choice(["lying", "lying", "standing", {"lying": 2, "standing": 1, "leaning": 1}])
        elif kind_of(kit_id) == "nut":
            spawn["pose"] = rng.choice(["lying", {"lying": 1, "on_edge": 1}])
        return spawn
    return None


def _destination(rng: random.Random, kit_id: str) -> str:
    kind = kind_of(kit_id)
    if kind == "bolt":
        return rng.choices(["tray", "standing", "bore", "via_washer"], [3, 1.5, 5, 1.5])[0]
    if kind == "nut":
        return rng.choices(["tray", "pocket"], [3, 6])[0]
    return rng.choices(["tray", "bore", "on_bolt", "under_bolt"], [3, 3, 1.5, 1.5])[0]


def random_task_doc(rng: random.Random, task_id: str, bounds: tuple) -> dict | None:
    """One random task in the engine's JSON schema, or None when the draw cannot be laid out.
    Legality (fit, stacks, spawn) is left to the engine's validator: the caller drops what it rejects."""
    kit_ids = list(PART_WEIGHTS)
    n_parts = rng.choices([1, 2, 3, 4], [3, 5, 3, 1])[0]
    chosen = rng.choices(kit_ids, [PART_WEIGHTS[k] for k in kit_ids], k=n_parts)
    names = [f"p{i}" for i in range(n_parts)]
    taken: list[tuple[float, float]] = []
    parts, goals, used_seats = [], [], set()
    n_goals = rng.randint(1, n_parts)
    order = list(range(n_parts))
    rng.shuffle(order)
    goal_idx, has_goal = order[:n_goals], set()
    for i in range(n_parts):
        spawn = _spawn(rng, chosen[i], taken, bounds)
        if spawn is None:
            return None
        parts.append({"id": names[i], "part": chosen[i], "spawn": spawn})

    def partner(kind: str, exclude: int) -> int | None:
        options = [j for j in range(n_parts) if j != exclude and j not in has_goal and kind_of(chosen[j]) == kind]
        return rng.choice(options) if options else None

    for i in goal_idx:
        if i in has_goal:
            continue
        dest = _destination(rng, chosen[i])
        seat = rng.choice(BORES if dest in ("bore", "via_washer", "under_bolt") else POCKETS)
        if dest == "tray":
            goals.append({"part": names[i], "seat": "tray"})
        elif dest == "standing":
            goals.append({"part": names[i], "seat": "tray", "pose": "standing"})
        elif dest in ("bore", "pocket"):
            if seat in used_seats:
                continue
            used_seats.add(seat)
            goals.append({"part": names[i], "seat": seat})
        elif dest in ("via_washer", "under_bolt"):  # washer over a hole, bolt through it
            other = partner("washer" if dest == "via_washer" else "bolt", i)
            if other is None or seat in used_seats:
                continue
            bolt, washer = (i, other) if dest == "via_washer" else (other, i)
            used_seats.add(seat)
            goals.append({"part": names[washer], "seat": seat})
            goals.append({"part": names[bolt], "seat": seat, "on": names[washer]})
            has_goal.add(other)
        else:  # washer around a bolt that stands on its head and has no goal
            other = partner("bolt", i)
            if other is None:
                continue
            parts[other]["spawn"]["pose"] = "standing"
            goals.append({"part": names[i], "on": names[other]})
            has_goal.add(other)  # the base bolt takes no goal of its own
        has_goal.add(i)
    if not goals:
        return None
    clutter = [{"part": p} for p in rng.sample(SMALL, rng.randint(0, 4))]
    return {"task_id": task_id, "kind": "tabletop", "visibility": "public", "instruction": "Do the task.",
            "description": "random goal-scene task", "parts": parts, "goals": goals, "clutter": clutter,
            "ordered": len(goals) > 1 and rng.random() < 0.3}


def _jpeg(frame: Any) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


class Engine:
    """In-process engine access (dev-only: pack/engine on PYTHONPATH), with our eval profile mounted."""

    def __init__(self) -> None:
        self.tabletop = importlib.import_module("rc_engine.tasks.tabletop")
        variation = importlib.import_module("rc_engine.tasks.variation")
        self._packs = tempfile.TemporaryDirectory(prefix="rc-packs-")
        build_task_packs(self._packs.name, with_tasks=False)
        variation.load_eval_profile(Path(self._packs.name))
        self.bounds = (self.tabletop.SPAWN_X, self.tabletop.SPAWN_Y, self.tabletop.SPAWN_REACH)

    def make(self, doc: dict) -> Any:
        task = self.tabletop.TableTask.from_json(doc, default_visibility="public")
        env = self.tabletop.TabletopEnv(task)
        env.render = True
        return env


def capture(env: Any, seed: int, profile: str, room: str | None = None) -> tuple[dict, dict[str, bytes]]:
    """Reset once and return (label, {view name: JPEG bytes})."""
    options = {k: v for k, v in (("profile", profile), ("room", room)) if v and v != "public"}
    obs = env.reset(seed=seed, options=options or None)
    goal = env.episode_goal.frames()
    frames = {**{f"live_{v}": _jpeg(obs.images[v]) for v in VIEWS}, **{f"goal_{v}": _jpeg(goal[v]) for v in VIEWS}}
    kit = {name: part.part.part_id for name, part in env._parts.items()}  # noqa: SLF001 - no public part table
    fixture = env.model.body("fixture").id
    xmat = env.data.xmat[fixture]
    label = {
        "task": env.task.task_id, "seed": seed, "profile": profile, "room": room, "ordered": bool(env.task.ordered),
        "goals": [[kit[g.part], g.seat, kit.get(g.on, ""), g.pose] for g in env.task.goals],
        "goal_parts": [g.part for g in env.task.goals],
        "parts": [[name, kit_id] for name, kit_id in kit.items() if env.part_pose(name)[0][2] > -0.1],
        "fixture_xy_yaw_world": [float(env.data.xpos[fixture][0]), float(env.data.xpos[fixture][1]),
                                 float(math.atan2(xmat[3], xmat[0]))],
        "goal_wrist_joint_pos": [float(v) for v in env.episode_goal.capture.get("wrist_joint_pos", [])],
    }
    return label, frames


class ShardWriter:
    def __init__(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self._bin = (out / "frames.bin").open("wb")
        self._labels = (out / "labels.jsonl").open("w")
        self.count = 0

    def add(self, label: dict, frames: dict[str, bytes]) -> None:
        views = {}
        for name, data in frames.items():
            views[name] = [self._bin.tell(), len(data)]
            self._bin.write(data)
        self._labels.write(json.dumps({**label, "views": views}) + "\n")
        self.count += 1

    def close(self) -> None:
        self._bin.close()
        self._labels.close()


def generate(out: Path, n_tasks: int, seeds_per_task: int, seed: int, eval_share: float = 0.5,
             fixed_tasks: list[dict] | None = None) -> int:
    """Write one shard. `fixed_tasks` (task JSON docs) replaces random sampling, for test sets from task files."""
    rng = random.Random(seed)
    engine = Engine()
    writer = ShardWriter(out)
    made = attempts = 0
    started = time.perf_counter()
    while made < (len(fixed_tasks) if fixed_tasks is not None else n_tasks) and attempts < n_tasks * MAX_ATTEMPTS + 100:
        attempts += 1
        doc = fixed_tasks[made] if fixed_tasks is not None else random_task_doc(rng, f"rand_{seed}_{made}", engine.bounds)
        if doc is None:
            continue
        try:
            env = engine.make(doc)
        except (ValueError, KeyError, TypeError):
            if fixed_tasks is not None:
                raise
            continue
        try:
            for k in range(seeds_per_task):
                profile = "eval" if rng.random() < eval_share else "public"
                episode_seed = rng.randrange(1_000_000) if fixed_tasks is None else k
                try:
                    writer.add(*capture(env, episode_seed, profile))
                except Exception as exc:  # noqa: BLE001 - an unreachable layout for one seed: skip it
                    print(f"[goal_scenes] skip {doc['task_id']} seed {episode_seed}: {exc!r}"[:300], flush=True)
        finally:
            env.close()
        made += 1
    writer.close()
    print(f"[goal_scenes] {out}: {writer.count} samples from {made} tasks ({attempts} draws) in "
          f"{time.perf_counter() - started:.0f} s", flush=True)
    return writer.count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", type=int, default=20)
    ap.add_argument("--seeds-per-task", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task-files", default=None, help="directories of task JSONs (comma-separated) instead of random")
    args = ap.parse_args()
    fixed = None
    if args.task_files:
        fixed = [json.loads(p.read_text()) for d in args.task_files.split(",") for p in sorted(Path(d).glob("*.json"))]
        fixed = [doc for doc in fixed if doc.get("kind") == "tabletop"]
    generate(args.out, args.tasks, args.seeds_per_task, args.seed, fixed_tasks=fixed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
