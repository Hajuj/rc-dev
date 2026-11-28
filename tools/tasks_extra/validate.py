"""Validate our extra task pack (tools/tasks_extra/*.json) against the engine (dev only).

    python tools/tasks_extra/validate.py [--pack DIR] [--engine pack/engine] [--reset-seeds N]

Registers every task with the engine's own `rc_engine.packs.load_packs(dir, catalog)`, so the
schema, spawn-layout, fit and stacking checks are the engine's. Without MuJoCo installed (a weak dev
laptop), a stand-in `mujoco` module lets the parsing code import: load_packs only parses and validates
JSON, so that run is still the engine's validation; building scenes and drawing episodes is not (use
--reset-seeds on a machine with the engine's requirements). Then prints the task count, kit parts used
vs missing (`policy/common/kit.py`) and the goal shapes covered.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACK_DIR = Path(__file__).resolve().parent
ENGINE_DIR = REPO / "pack" / "engine"
PUBLIC_WIRE_IDS = ("1", "2")


def load_task_docs(pack_dir: Path = PACK_DIR) -> list[dict]:
    """Every task object in the pack, as load_packs reads them (one task per file, or {"tasks": [...]})."""
    tasks: list[dict] = []
    for path in sorted(pack_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        tasks.extend([doc] if isinstance(doc, dict) and "task_id" in doc else doc["tasks"])
    return tasks


def scenes(task: dict) -> list[dict]:
    """The concrete scenes of a task: each variant merged with the shared fields, or the task itself."""
    if "variants" not in task:
        return [task]
    shared = {k: v for k, v in task.items() if k != "variants"}
    return [dict(shared, **v) for v in task["variants"]]


def goal_shape(goal: dict, kit_of: dict[str, str]) -> str:
    """A coarse label for a goal: '<kind> -> <seat kind>' plus stacking or pose."""
    kind = kit_of[goal["part"]].split("_")[0]
    seat = goal.get("seat", "")
    if not seat:
        return f"{kind} on standing bolt"
    where = "tray" if seat == "tray" else ("hole" if seat.startswith("bore_") else "hex pocket")
    label = f"{kind} -> {where}"
    if goal.get("pose"):
        label += f" ({goal['pose']})"
    if goal.get("on"):
        label += " through washer"
    return label


def coverage(tasks: list[dict]) -> dict:
    """Kit parts used (task parts and clutter), goal shapes, start poses and task features."""
    used: set[str] = set()
    shapes: Counter[str] = Counter()
    poses: dict[str, set[str]] = {}
    features: Counter[str] = Counter()
    for task in tasks:
        for scene in scenes(task):
            kit_of = {p["id"]: p["part"] for p in scene["parts"]}
            used.update(kit_of.values())
            used.update(c["part"] for c in scene.get("clutter", []))
            for p in scene["parts"]:
                pose = p["spawn"].get("pose", "lying")
                poses.setdefault(p["part"], set()).update([pose] if isinstance(pose, str) else pose)
            for g in scene["goals"]:
                shapes[goal_shape(g, kit_of)] += 1
        first = scenes(task)[0]
        if len(first["goals"]) > 1:
            features["two goals, ordered" if task.get("ordered") else "two goals, any order"] += 1
        if first.get("decoys"):
            features["decoys"] += 1
        if task.get("clutter"):
            features["clutter"] += 1
        if any(isinstance(i, dict) and i.get("when") for i in task.get("instructions", [])):
            features["conditional (nearest:...) phrasing"] += 1
        if task.get("spawn_swap"):
            features["spawn_swap"] += 1
        if "variants" in task:
            features["variants"] += 1
    return {"used": used, "shapes": shapes, "poses": poses, "features": features}


def _ensure_engine_importable(engine_dir: Path) -> bool:
    """Put the engine on sys.path; returns True when the real MuJoCo is present, else installs a stand-in."""
    sys.path.insert(0, str(engine_dir))
    try:
        import mujoco  # noqa: F401
        return True
    except ImportError:
        class _Anything:
            def __getattr__(self, _name: str) -> "_Anything":
                return _Anything()

            def __call__(self, *_a: object, **_k: object) -> "_Anything":
                return _Anything()

        stub = types.ModuleType("mujoco")
        stub.__getattr__ = lambda _name: _Anything()  # type: ignore[attr-defined]
        sys.modules["mujoco"] = stub
        return False


def engine_load(pack_dir: Path, engine_dir: Path, reset_seeds: int = 0) -> list[str]:
    """Register the pack with the engine's load_packs; returns the task ids. Raises on any invalid task."""
    real = _ensure_engine_importable(engine_dir)
    # Imported by name: rc_engine lives in pack/ (not in the judged image), and the repo import check
    # (tests/test_repo_imports.py) rejects static imports of it.
    import importlib

    load_packs = importlib.import_module("rc_engine.packs").load_packs
    Catalog = importlib.import_module("rc_engine.tasks").Catalog
    PUBLIC_IDS = importlib.import_module("rc_engine.tasks.tabletop").PUBLIC_IDS

    catalog = Catalog()
    for wire_id in PUBLIC_WIRE_IDS:  # the public tasks hold wire ids 1 and 2 on the judged engine
        catalog.wire_ids.add(wire_id)
    ids = load_packs(pack_dir, catalog)
    clash = sorted(set(ids) & set(PUBLIC_IDS))
    if clash:
        raise ValueError(f"task ids collide with the public tasks: {clash}")
    print(f"engine: load_packs registered {len(ids)} tasks "
          f"({'real MuJoCo' if real else 'MuJoCo stand-in: parse/validate only, no scene build'})")
    if reset_seeds:
        if not real:
            raise SystemExit("--reset-seeds needs the real engine requirements (mujoco)")
        for task_id in ids:
            env = catalog.make(task_id)
            for seed in range(reset_seeds):
                env.reset(seed)
            env.close()
            print(f"  reset ok: {task_id} x{reset_seeds}")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", type=Path, default=PACK_DIR)
    ap.add_argument("--engine", type=Path, default=ENGINE_DIR)
    ap.add_argument("--reset-seeds", type=int, default=0, help="also build each task and reset N seeds")
    args = ap.parse_args()
    if not sys.flags.utf8_mode:  # the engine reads JSON with the locale encoding ('±y' in fixture_v3.json)
        return subprocess.call([sys.executable, "-X", "utf8", *sys.argv])

    tasks = load_task_docs(args.pack)
    if args.engine.is_dir():
        engine_load(args.pack, args.engine, args.reset_seeds)
    else:
        print(f"engine: {args.engine} missing; skipped load_packs (unzip the contestant pack into pack/)")

    sys.path.insert(0, str(REPO))
    from policy.common.kit import KIT

    cov = coverage(tasks)
    missing = sorted(set(KIT) - cov["used"])
    print(f"tasks: {len(tasks)} ({sum(len(scenes(t)) for t in tasks)} scenes incl. variants)")
    print(f"kit parts used: {len(cov['used'] & set(KIT))}/{len(KIT)}; missing: {missing or 'none'}")
    unknown = sorted(cov["used"] - set(KIT))
    if unknown:
        print(f"parts not in policy/common/kit.py: {unknown}")
    print("goal shapes:")
    for shape, n in sorted(cov["shapes"].items()):
        print(f"  {shape}: {n}")
    print("start poses: " + "; ".join(f"{p} {sorted(s)}" for p, s in sorted(cov["poses"].items())))
    print("features: " + ", ".join(f"{k} {v}" for k, v in sorted(cov["features"].items())))
    return 1 if missing or unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
