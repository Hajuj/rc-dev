"""Generate a stratified, seeded test task pack, separate from the tuning tasks."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from tools.eval.packs import REPO_ROOT

PACK_REVISION = "a4979fcf"
DEV_SEED = 72001
FROZEN_SEED = 82001
ROLLOUT_SEED = 31001
FROZEN_IDENTITY = {
    "generator_seed": FROZEN_SEED,
    "manifest_sha256": "4ba5f2346a93b6d91600047d17412be89617f6990b9625e15a109e702df0f050",
}
# Bolts that start leaning on the fixture: a separate set, so that the frozen one above keeps its tasks and hash.
LEANING_SEED = 92001
LEANING_IDENTITY = {
    "generator_seed": LEANING_SEED,
    "manifest_sha256": "d0e1b110a1ed644c3befb05d9bc69832eb2fd339a193db9b5da9f3900bc8c35d",
}
FIXED_SETS = {"frozen": FROZEN_IDENTITY, "leaning": LEANING_IDENTITY}
MATRIX_MANIFEST = Path("_matrix/manifest.json")
STARTS = {"lying", "standing", "on_edge", "upside_down"}
UNSUPPORTED = {
    "upside_down": "The pack's start-pose schema does not support upside-down parts.",
    "nut_on_bolt": "The pack only scores bolt/washer stacks, not nuts on bolts.",
}


def matrix_identity(manifest: dict) -> dict:
    body = {key: value for key, value in manifest.items() if key != "matrix_identity"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"generator_seed": manifest["seed"], "manifest_sha256": hashlib.sha256(canonical).hexdigest()}


def load_matrix_identity(directory: Path) -> dict | None:
    path = directory / MATRIX_MANIFEST
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    identity = matrix_identity(manifest)
    if identity != manifest.get("matrix_identity"):
        raise ValueError(f"invalid matrix manifest identity: {path}")
    fixed = FIXED_SETS.get(manifest.get("seed_set"))
    if fixed is not None and identity != fixed:
        raise ValueError(f"{manifest['seed_set']} matrix differs from the benchmark: {path}")
    digests = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob("*.json")}
    if set(digests) != set(manifest["tasks"]) or digests != manifest.get("task_sha256"):
        raise ValueError(f"matrix task files do not match manifest: {path}")
    return identity


@dataclass(frozen=True, order=True)
class Placement:
    part: str
    start: str
    seat: str
    support: str = ""
    bore: str = ""


def normalized(phrase: str) -> str:
    return " ".join(re.findall(r"\w+", phrase.casefold()))


def public_phrasings(assets: Path) -> set[str]:
    def phrases(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("instruction", "text") and isinstance(item, str):
                    yield normalized(item)
                elif key == "instructions":
                    for entry in item:
                        if isinstance(entry, str):
                            yield normalized(entry)
                        else:
                            yield from phrases(entry)
                else:
                    yield from phrases(item)
        elif isinstance(value, list):
            for item in value:
                yield from phrases(item)

    return {text for path in sorted((assets / "tasks").glob("*.json"))
            for text in phrases(json.loads(path.read_text(encoding="utf-8")))}


def legal_placements(engine, starts: set[str] = STARTS) -> list[Placement]:
    """Enumerate with TableTask.from_json, as in goal_scenes.Engine.legal_table."""
    legal = []
    for key, part in sorted(engine.KIT.items()):
        for start in sorted(starts.intersection(engine.START_POSES[part.shape])):
            moves = [Placement(key, start, seat) for seat in engine.SEATS]
            moves.append(Placement(key, start, "tray_standing"))
            if part.shape == "washer":
                moves.extend(Placement(key, start, "washer_on_bolt", support.part_id)
                             for support in engine.KIT.values() if support.shape == "bolt")
            elif part.shape == "bolt":
                moves.extend(Placement(key, start, "bolt_through_washer", support.part_id, seat)
                             for support in engine.KIT.values() if support.shape == "washer"
                             for seat, definition in engine.SEATS.items() if definition.kind == "hole_vertical")
            for move in moves:
                parts, goals, _ = _assemble((move,))
                doc = {"task_id": "matrix_probe", "kind": "tabletop", "visibility": "public",
                       "instruction": "Probe", "goals": goals,
                       "parts": [{"id": f"p{i}", "part": kit, "spawn": {"xy": [0.55 + 0.31 * i, -0.35], "pose": pose}}
                                 for i, (kit, pose) in enumerate(parts)]}
                try:
                    engine.TableTask.from_json(doc)
                except ValueError:
                    continue
                legal.append(move)
    return sorted(legal)


def _part_words(key: str) -> str:
    kind, size = key.split("_")
    return f"the {size.split('x')[0].upper()} {kind}"


def _seat_words(seat: str) -> str:
    kind, size = seat.split("_")
    return f"the {size.upper()} {'bore' if kind == 'bore' else 'hex pocket'}"


def _assemble(moves: tuple[Placement, ...]) -> tuple[list[tuple[str, str]], list[dict], list[str]]:
    parts, goals, clauses = [], [], []
    for move in moves:
        name = f"p{len(parts)}"
        parts.append((move.part, move.start))
        words = _part_words(move.part)
        if move.seat == "washer_on_bolt":
            support = f"p{len(parts)}"
            parts.append((move.support, "standing"))
            goals.append({"part": name, "on": support})
            clauses.append(f"slide {words} over {_part_words(move.support)} standing on its head")
        elif move.seat == "bolt_through_washer":
            support = f"p{len(parts)}"
            parts.append((move.support, "lying"))
            goals.extend(({"part": support, "seat": move.bore}, {"part": name, "seat": move.bore, "on": support}))
            clauses.extend((f"center {_part_words(move.support)} over {_seat_words(move.bore)}",
                            f"insert {words} through that washer into {_seat_words(move.bore)}"))
        elif move.seat == "tray_standing":
            goals.append({"part": name, "seat": "tray", "pose": "standing"})
            clauses.append(f"stand {words} on its head in the tray")
        else:
            goals.append({"part": name, "seat": move.seat})
            if move.seat == "tray":
                clauses.append(f"transfer {words} into the tray")
            elif move.part.startswith("washer_"):
                clauses.append(f"center {words} over {_seat_words(move.seat)}")
            else:
                clauses.append(f"seat {words} in {_seat_words(move.seat)}")
    return parts, goals, clauses


def _instructions(clauses: list[str], ordered: bool, forbidden: set[str]) -> list[str]:
    joins = ("; then ", ", followed by ") if ordered else ("; also ", " and ")
    candidates = [prefix + join.join(clauses) + "." for prefix in ("Please ", "For this setup, ") for join in joins]
    pool = list(dict.fromkeys(text for text in candidates if normalized(text) not in forbidden))
    if not pool:
        raise ValueError("all generated phrasings collide with public tasks")
    return pool


def _task(engine, rng: random.Random, task_id: str, moves: tuple[Placement, ...],
          forbidden: set[str], ordered: bool, decoy: bool) -> tuple[dict, list[dict]]:
    parts, goals, clauses = _assemble(moves)
    exclusions, note = [], ""
    if decoy:
        used = {key for key, _ in parts}
        kinds = {engine.KIT[move.part].shape for move in moves}
        options = sorted(k for k, p in engine.KIT.items() if k not in used and p.shape in kinds)
        if options:
            key = rng.choice(options)
            start = next(move.start for move in moves if engine.KIT[move.part].shape == engine.KIT[key].shape)
            exclusions.append({"part": f"p{len(parts)}", "not_in": sorted({g.get("seat") or "tray" for g in goals})})
            if start == "leaning":
                # Only the goal bolt leans: a second one could leave it no room on the fixture's face, and the
                # engine would then lay it down. The exclusion is its own sentence, not an ordered step.
                parts.append((key, "lying"))
                note = f" Leave {_part_words(key)} alone."
            else:
                parts.append((key, start))
                clauses.append(f"leave {_part_words(key)} alone")
    doc = {"task_id": task_id, "kind": "tabletop", "visibility": "public", "ordered": ordered, "goals": goals,
           "instructions": [text + note for text in _instructions(clauses, ordered, forbidden)]}
    if exclusions:
        doc["decoys"] = exclusions
    # Sample on either side of the fixture in the reference task-file frame. The engine
    # validates clearances, reach, layout shift and pair separation against the pinned pack.
    for _ in range(512):
        doc["parts"] = [{"id": f"p{i}", "part": part, "spawn": {
            "xy": [round(rng.uniform(0.51, 0.88), 3),
                   round(rng.choice((-1, 1)) * rng.uniform(0.22, 0.39), 3)],
            "jitter": [0.01, 0.01], "yaw_deg": rng.randrange(-180, 180),
            "yaw_jitter_deg": 12, "pose": start,
        }} for i, (part, start) in enumerate(parts)]
        try:
            engine._check_spawn_layout(tuple(engine._parse_part(raw, engine.KIT) for raw in doc["parts"]))
        except ValueError:
            continue
        engine.TableTask.from_json(doc)
        modifier = "+".join(name for name, enabled in (("ordered", ordered), ("decoy", bool(exclusions))) if enabled)
        cells = [{**asdict(move), "kind": engine.KIT[move.part].shape,
                  "size": move.part.split("_")[1], "n_steps": len(goals),
                  "modifier": modifier or "plain"} for move in moves]
        return doc, cells
    raise ValueError(f"could not sample a legal layout for {task_id}")


def generate(pack: Path, out: Path, seed: int | None = None, *, seed_set: str = "dev") -> dict:
    if seed_set in FIXED_SETS:
        if seed is not None:
            raise ValueError(f"the {seed_set} generator seed cannot be changed")
        seed = FIXED_SETS[seed_set]["generator_seed"]
    elif seed_set == "dev":
        seed = DEV_SEED if seed is None else seed
        if seed in (FROZEN_SEED, LEANING_SEED):
            raise ValueError("the frozen and leaning generator seeds are reserved for their sets")
    else:
        raise ValueError(f"unknown seed set: {seed_set}")
    revision = (pack / "PUBLISHED_FROM").read_text(encoding="utf-8").strip()
    if not revision.startswith(PACK_REVISION):
        raise ValueError(f"need {PACK_REVISION} task pack, got {revision}")
    engine = importlib.import_module("rc_engine.tasks.tabletop")
    forbidden = public_phrasings(pack / "engine" / "rc_engine" / "assets")
    rng = random.Random(seed)
    legal = legal_placements(engine, {"leaning"} if seed_set == "leaning" else STARTS)
    basic = [move for move in legal if not move.support]
    stacks = [move for move in legal if move.seat == "bolt_through_washer"]
    plans = [((move,), bool(move.bore), decoy) for move in legal for decoy in (False, True)]
    for n_steps in () if seed_set == "leaning" else (2, 3):
        for i in range(9):
            while True:
                combo = tuple(rng.sample(basic, n_steps))
                if (n_steps == 3 and i % 3 == 0 and stacks):
                    stack = rng.choice(stacks)
                    combo = (stack, *combo[:1])
                ids = [p for move in combo for p in (move.part, move.support) if p]
                seats = [move.bore or move.seat for move in combo if not move.seat.startswith("tray")]
                if len(set(ids)) == len(ids) and len(seats) == len(set(seats)):
                    plans.append((combo, any(move.bore for move in combo) or i % 2 == 0, i % 3 == 0))
                    break
    out.mkdir(parents=True, exist_ok=False)
    registry = out / "_matrix"
    registry.mkdir()
    index, digests = {}, {}
    for i, (moves, ordered, decoy) in enumerate(plans):
        task_id = f"mx_{i:03}"
        task, cells = _task(engine, rng, task_id, moves, forbidden, ordered, decoy)
        data = (json.dumps(task, indent=2) + "\n").encode("utf-8")
        (out / f"{task_id}.json").write_bytes(data)
        digests[task_id] = hashlib.sha256(data).hexdigest()
        index[task_id] = cells
    manifest = {"seed": seed, "seed_set": seed_set, "pack": revision, "unsupported": UNSUPPORTED,
                "tasks": index, "task_sha256": digests}
    manifest["matrix_identity"] = matrix_identity(manifest)
    (out / MATRIX_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pack", type=Path, default=REPO_ROOT / "pack")
    parser.add_argument("--seed-set", choices=("dev", *FIXED_SETS), default="dev")
    parser.add_argument("--seed", type=int, help="override the development generator seed only")
    args = parser.parse_args()
    manifest = generate(args.pack, args.out, args.seed, seed_set=args.seed_set)
    print(f"{len(manifest['tasks'])} generated tasks in {args.out}")


if __name__ == "__main__":
    main()
