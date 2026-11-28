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
DEFAULT_SEED = 62001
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


def _fits(engine, part, seat) -> bool:
    try:
        engine._check_fit(part, seat)
    except ValueError:
        return False
    return True


def legal_placements(engine) -> list[Placement]:
    placements = set()
    for key, part in engine.KIT.items():
        for start in sorted(STARTS.intersection(engine.START_POSES[part.shape])):
            for seat_id, seat in engine.SEATS.items():
                if _fits(engine, part, seat):
                    placements.add(Placement(key, start, seat_id))
            if part.shape == "bolt":
                placements.add(Placement(key, start, "tray_standing"))
            for support in engine.KIT.values():
                if (part.shape == "washer" and support.shape == "bolt"
                        and support.diameter < part.hole < support.across_flats):
                    placements.add(Placement(key, start, "washer_on_bolt", support.part_id))
                if (part.shape == "bolt" and support.shape == "washer"
                        and part.diameter < support.hole < part.across_flats):
                    for seat_id, seat in engine.SEATS.items():
                        if seat.kind == "hole_vertical" and _fits(engine, part, seat) and _fits(engine, support, seat):
                            placements.add(Placement(key, start, "bolt_through_washer", support.part_id, seat_id))
    return sorted(placements)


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
          forbidden: set[str], ordered: bool) -> tuple[dict, list[dict]]:
    parts, goals, clauses = _assemble(moves)
    doc = {"task_id": task_id, "kind": "tabletop", "visibility": "public",
           "ordered": ordered, "goals": goals, "instructions": _instructions(clauses, ordered, forbidden)}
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
        cells = [{**asdict(move), "kind": engine.KIT[move.part].shape,
                  "size": move.part.split("_")[1], "n_steps": len(goals)} for move in moves]
        return doc, cells
    raise ValueError(f"could not sample a legal layout for {task_id}")


def generate(pack: Path, out: Path, seed: int = DEFAULT_SEED) -> dict:
    revision = (pack / "PUBLISHED_FROM").read_text(encoding="utf-8").strip()
    if not revision.startswith(PACK_REVISION):
        raise ValueError(f"need {PACK_REVISION} task pack, got {revision}")
    engine = importlib.import_module("rc_engine.tasks.tabletop")
    forbidden = public_phrasings(pack / "engine" / "rc_engine" / "assets")
    rng = random.Random(seed)
    legal = legal_placements(engine)
    basic = [move for move in legal if not move.support]
    stacks = [move for move in legal if move.seat == "bolt_through_washer"]
    plans = [((move,), bool(move.bore)) for move in legal for _ in range(2)]
    for n_steps in (2, 3):
        for i in range(9):
            while True:
                combo = tuple(rng.sample(basic, n_steps))
                if (n_steps == 3 and i % 3 == 0 and stacks):
                    stack = rng.choice(stacks)
                    combo = (stack, *combo[:1])
                ids = [p for move in combo for p in (move.part, move.support) if p]
                seats = [move.bore or move.seat for move in combo if not move.seat.startswith("tray")]
                if len(set(ids)) == len(ids) and len(seats) == len(set(seats)):
                    plans.append((combo, any(move.bore for move in combo) or i % 2 == 0))
                    break
    out.mkdir(parents=True, exist_ok=False)
    registry = out / "_matrix"
    registry.mkdir()
    index, digests = {}, {}
    for i, (moves, ordered) in enumerate(plans):
        task_id = f"mx_{i:03}"
        task, cells = _task(engine, rng, task_id, moves, forbidden, ordered)
        data = (json.dumps(task, indent=2) + "\n").encode("utf-8")
        (out / f"{task_id}.json").write_bytes(data)
        digests[task_id] = hashlib.sha256(data).hexdigest()
        index[task_id] = cells
    manifest = {"seed": seed, "pack": revision, "unsupported": UNSUPPORTED, "tasks": index, "task_sha256": digests}
    manifest["matrix_identity"] = matrix_identity(manifest)
    (out / MATRIX_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pack", type=Path, default=REPO_ROOT / "pack")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    manifest = generate(args.pack, args.out, args.seed)
    print(f"{len(manifest['tasks'])} generated tasks in {args.out}")


if __name__ == "__main__":
    main()
