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
JPEG_QUALITY = 90
MAX_ATTEMPTS = 60


def kind_of(kit_id: str) -> str:
    return kit_id.split("_", 1)[0]


JITTER_M = (0.03, 0.02)


def _spawn(rng: random.Random, kit_id: str, taken: list[tuple[float, float, float]], layout: dict) -> dict | None:
    """A spawn pad that passes the engine's `_check_spawn_layout`: inside the spawn bounds and reach, clear of the
    fixture, and far enough from the pads already `taken` (x, y, footprint) that two parts never spawn touching.
    Sampled in the base frame, written in the task JSON's reference frame (the engine adds its layout shift)."""
    (x_lo, x_hi), (y_lo, y_hi) = layout["x"], layout["y"]
    (jx, jy), radius = JITTER_M, layout["footprint"][kit_id]
    margin = radius + layout["fixture_clearance"]
    (fx_lo, fx_hi), (fy_lo, fy_hi) = layout["fixture_x"], layout["fixture_y"]
    for _ in range(60):
        x = rng.uniform(x_lo + jx, x_hi - jx)
        # Most pads on the parts' side of the fixture (-y), like the public tasks; some anywhere legal.
        y = rng.uniform(y_lo + jy, -0.08) if rng.random() < 0.8 else rng.uniform(y_lo + jy, y_hi - jy)
        if math.hypot(abs(x) + jx, abs(y) + jy) > layout["reach"]:
            continue
        if fx_lo - margin < x + jx and x - jx < fx_hi + margin and fy_lo - margin < y + jy and y - jy < fy_hi + margin:
            continue
        spread = 2 * math.hypot(jx, jy) + 0.012
        if any(math.hypot(x - tx, y - ty) < radius + other + spread for tx, ty, other in taken):
            continue
        taken.append((x, y, radius))
        shift_x, shift_y = layout["shift"]
        spawn: dict[str, Any] = {"xy": [round(x - shift_x, 4), round(y - shift_y, 4)], "jitter": list(JITTER_M),
                                 "yaw_deg": 0, "yaw_jitter_deg": 180 if kind_of(kit_id) == "bolt" else 30}
        if kind_of(kit_id) == "bolt":
            spawn["pose"] = rng.choice(["lying", "lying", "standing", {"lying": 2, "standing": 1, "leaning": 1}])
        elif kind_of(kit_id) == "nut":
            spawn["pose"] = rng.choice(["lying", {"lying": 1, "on_edge": 1}])
        return spawn
    return None


GOAL_COUNT_WEIGHTS = {1: 35, 2: 45, 3: 15, 4: 5}
SHAPE_WEIGHTS = {"bolt_hole": 22, "nut_pocket": 22, "washer_hole": 8, "tray": 24, "tray_standing": 7,
                 "via_washer": 9, "on_bolt": 8}
MAX_PARTS = 4                  # engine limit per task
TWIN_SHARE = 0.25              # a tray goal repeats a kit part already going to the tray this often


def _weighted(rng: random.Random, kit_ids: list[str]) -> str:
    return rng.choices(kit_ids, [PART_WEIGHTS[k] for k in kit_ids])[0]


def random_task_doc(rng: random.Random, task_id: str, layout: dict, legal: dict) -> dict | None:
    """One random task in the engine's JSON schema, drawn goal-first so that multi-goal scenes, stacks, twins and
    standing bolts are common. `legal` (from `Engine.legal_table`) keeps every draw inside the grammar."""
    n_goals = rng.choices(list(GOAL_COUNT_WEIGHTS), list(GOAL_COUNT_WEIGHTS.values()))[0]
    parts: list[dict] = []
    goals: list[dict] = []
    taken: list[tuple[float, float, float]] = []
    used_seats: set[str] = set()
    tray_kits: list[str] = []

    def add_part(kit_id: str, pose: str | None = None) -> str | None:
        if len(parts) >= MAX_PARTS:
            return None
        spawn = _spawn(rng, kit_id, taken, layout)
        if spawn is None:
            return None
        if pose:
            spawn["pose"] = pose
        parts.append({"id": f"p{len(parts)}", "part": kit_id, "spawn": spawn})
        return parts[-1]["id"]

    def free(seats: list[str]) -> list[str]:
        return [s for s in seats if s not in used_seats]

    for _ in range(12):
        if len(goals) >= n_goals or len(parts) >= MAX_PARTS:
            break
        shape = rng.choices(list(SHAPE_WEIGHTS), list(SHAPE_WEIGHTS.values()))[0]
        if shape in ("bolt_hole", "nut_pocket", "washer_hole"):
            kind = {"bolt_hole": "bolt", "nut_pocket": "nut", "washer_hole": "washer"}[shape]
            options = [(k, s) for k in PART_WEIGHTS if kind_of(k) == kind for s in free(legal["seat"].get(k, []))]
            if not options:
                continue
            kit_id = _weighted(rng, sorted({k for k, _ in options}))
            seat = rng.choice([s for k, s in options if k == kit_id])
            name = add_part(kit_id)
            if name:
                used_seats.add(seat)
                goals.append({"part": name, "seat": seat})
        elif shape == "tray":
            kit_id = rng.choice(tray_kits) if tray_kits and rng.random() < TWIN_SHARE else _weighted(rng, list(PART_WEIGHTS))
            name = add_part(kit_id)
            if name:
                tray_kits.append(kit_id)
                goals.append({"part": name, "seat": "tray"})
        elif shape == "tray_standing":
            name = add_part(rng.choice(BOLTS))
            if name:
                goals.append({"part": name, "seat": "tray", "pose": "standing"})
        elif shape == "via_washer":
            options = [(w, b, s) for (w, b), seats in legal["via_washer"].items() for s in free(seats)]
            if not options or len(parts) > MAX_PARTS - 2:
                continue
            washer_kit, bolt_kit, seat = rng.choice(options)
            washer, bolt = add_part(washer_kit), add_part(bolt_kit)
            if washer and bolt:
                used_seats.add(seat)
                goals += [{"part": washer, "seat": seat}, {"part": bolt, "seat": seat, "on": washer}]
        else:  # washer around a bolt that stands on its head and keeps its place
            if not legal["on_bolt"] or len(parts) > MAX_PARTS - 2:
                continue
            washer_kit, bolt_kit = rng.choice(legal["on_bolt"])
            washer, bolt = add_part(washer_kit), add_part(bolt_kit, pose="standing")
            if washer and bolt:
                goals.append({"part": washer, "on": bolt})
    if not goals:
        return None
    for _ in range(rng.choice([0, 0, 1, 1, 2])):          # parts with no goal: same-kind decoys and bystanders
        add_part(_weighted(rng, list(PART_WEIGHTS)))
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
        tt = self.tabletop
        self.layout = {"x": tt.SPAWN_X, "y": tt.SPAWN_Y, "reach": tt.SPAWN_REACH, "shift": tt.LAYOUT_SHIFT,
                       "fixture_x": tt.FOOTPRINT_X, "fixture_y": tt.FOOTPRINT_Y,
                       "fixture_clearance": tt._SPAWN_FIXTURE_CLEARANCE,  # noqa: SLF001 - the validator's own margin
                       "footprint": {k: tt.KIT[k].footprint for k in PART_WEIGHTS}}
        self.legal = self.legal_table()

    def _valid(self, parts: list[tuple[str, str]], goals: list[dict]) -> bool:
        """Does the engine's validator accept these goals? (`parts`: (kit id, start pose or ""), named p0, p1, ...)"""
        doc = {"task_id": "probe", "kind": "tabletop", "visibility": "public", "instruction": "probe", "goals": goals,
               "parts": [{"id": f"p{i}", "part": kit,
                          "spawn": {"xy": [0.75, -0.15 - 0.23 * i], **({"pose": pose} if pose else {})}}
                         for i, (kit, pose) in enumerate(parts)]}
        try:
            self.tabletop.TableTask.from_json(doc, default_visibility="public")
            return True
        except (ValueError, KeyError, TypeError):
            return False

    def legal_table(self) -> dict:
        """Every legal single placement and stack, asked of the engine's own validator."""
        kit_ids = list(PART_WEIGHTS)
        seat = {k: [s for s in (*BORES, *POCKETS) if self._valid([(k, "")], [{"part": "p0", "seat": s}])]
                for k in kit_ids}
        washers = [k for k in kit_ids if kind_of(k) == "washer"]
        via = {(w, b): [s for s in BORES if self._valid([(w, ""), (b, "")], [{"part": "p0", "seat": s},
                                                                              {"part": "p1", "seat": s, "on": "p0"}])]
               for w in washers for b in BOLTS}
        on_bolt = [(w, b) for w in washers for b in BOLTS
                   if self._valid([(w, ""), (b, "standing")], [{"part": "p0", "on": "p1"}])]
        return {"seat": seat, "via_washer": {k: v for k, v in via.items() if v}, "on_bolt": on_bolt}

    def make(self, doc: dict) -> Any:
        task = self.tabletop.TableTask.from_json(doc, default_visibility="public")
        env = self.tabletop.TabletopEnv(task)
        env.render = True
        return env


def capture(env: Any, seed: int, profile: str, room: str | None = None, scene: bool = False,
            keep: tuple[str, ...] | None = None) -> tuple[dict, dict[str, bytes]]:
    """Reset once and return (label, {view name: JPEG bytes}). `scene` adds the scene reader's label
    (`tools/datagen/scene_labels.py`: part poses, fixture keypoints, wrist camera) under "scene"; `keep` limits
    the stored views (e.g. ("live_wrist",)) to keep scene shards small."""
    options = {k: v for k, v in (("profile", profile), ("room", room)) if v and v != "public"}
    obs = env.reset(seed=seed, options=options or None)
    goal = env.episode_goal.frames()
    frames = {name: _jpeg(image) for name, image in (
        *((f"live_{v}", obs.images[v]) for v in VIEWS), *((f"goal_{v}", goal[v]) for v in VIEWS))
        if keep is None or name in keep}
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
    if scene:
        from tools.datagen.scene_labels import scene_views

        label["scene"], looks = scene_views(env, obs, random.Random(seed))
        frames.update({name: _jpeg(image) for name, image in looks.items()})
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
             fixed_tasks: list[dict] | None = None, scene: bool = False, keep: tuple[str, ...] | None = None,
             fixed_profile: str | None = None) -> int:
    """Write one shard. `fixed_tasks` (task JSON docs) replaces random sampling, for test sets from task files
    (seeds 0..seeds_per_task-1; `fixed_profile` then fixes the profile instead of drawing it)."""
    rng = random.Random(seed)
    engine = Engine()
    writer = ShardWriter(out)
    made = attempts = 0
    started = time.perf_counter()
    while made < (len(fixed_tasks) if fixed_tasks is not None else n_tasks) and attempts < n_tasks * MAX_ATTEMPTS + 100:
        attempts += 1
        doc = fixed_tasks[made] if fixed_tasks is not None else random_task_doc(rng, f"rand_{seed}_{made}", engine.layout, engine.legal)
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
                profile = fixed_profile or ("eval" if rng.random() < eval_share else "public")
                # Random tasks draw seeds from 1000 up, so no training scene shares a seed with the evals (0-59).
                episode_seed = rng.randrange(1000, 1_000_000) if fixed_tasks is None else k
                try:
                    writer.add(*capture(env, episode_seed, profile, scene=scene, keep=keep))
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
    ap.add_argument("--scene", action="store_true", help="add the scene reader's label (part poses, keypoints)")
    ap.add_argument("--keep", default=None, help="comma-separated views to store, e.g. live_wrist (default: all six)")
    ap.add_argument("--profile", default=None, help="fix the profile (public or eval) instead of drawing it")
    args = ap.parse_args()
    fixed = None
    if args.task_files:
        fixed = [json.loads(p.read_text()) for d in args.task_files.split(",") for p in sorted(Path(d).glob("*.json"))]
        fixed = [doc for doc in fixed if doc.get("kind") == "tabletop"]
    generate(args.out, args.tasks, args.seeds_per_task, args.seed, fixed_tasks=fixed, scene=args.scene,
             keep=tuple(args.keep.split(",")) if args.keep else None, fixed_profile=args.profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
