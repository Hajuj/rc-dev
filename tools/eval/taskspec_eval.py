"""TaskSpec accuracy: does the instruction parser turn each episode's drawn instruction into the task's goals?

Privileged scene (engine ground truth: every part's kit id and pose), so this isolates language grounding from
perception. In-process, rendering off; one reset per episode and no stepping, so thousands of episodes per minute.

    PYTHONPATH=pack/engine python -m tools.eval.taskspec_eval --suite all --seeds 0-39
    PYTHONPATH=pack/engine python -m tools.eval.taskspec_eval --suite all --seeds 0-39 \
        --instructions runs/<dir>/novel_instructions.json        # unseen phrasings via the eval profile

`--instructions FILE` is `{"<task_id>" | "<task_id>#<variant>": [phrasing, ...]}`; it is mounted as the eval profile's
`instructions`, the engine's own mechanism for novel phrasings (variation.py), and forces `--profile eval`.
A placement list is correct when it names exactly the goal parts with their seat, `on` and pose, in the goal order
when the task is ordered. `--reader` scores another `(instruction, scene, env, obs) -> TaskSpec` callable the same way.
"""
from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.eval.expert_suite import PUBLIC_TASKS, goal_shape, parse_seeds
from tools.eval.packs import build_task_packs

_catalog: Any = None
_reader: Any = None
_render = False          # readers that look at images need the engine to render


@dataclass
class Row:
    task: str
    seed: int
    variant: int
    instruction: str
    shapes: list[str]
    ordered: bool
    correct: bool
    verdict: str            # ok | missing | extra | wrong_seat | wrong_order | error
    expected: list[list[str]]
    got: list[list[str]]
    confidence: float = 0.0
    error: str | None = None


def _parser_reader(instruction: str, scene: Any, env: Any, obs: Any) -> Any:
    from policy.taskspec import parse

    return parse(instruction, scene)


def _init_worker(packs_dir: str, reader: str | None) -> None:
    global _catalog, _reader, _render
    _render = bool(reader)
    _catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()  # dev-only: pack/engine on PYTHONPATH
    importlib.import_module("rc_engine.packs").load_packs(packs_dir, _catalog)
    if reader:
        module, _, name = reader.partition(":")
        _reader = getattr(importlib.import_module(module), name)
    else:
        _reader = _parser_reader


def judge(expected: list[tuple[str, ...]], got: list[tuple[str, ...]], ordered: bool) -> str:
    """Compare placements as (part, seat, on, pose) tuples."""
    want_parts, got_parts = [e[0] for e in expected], [g[0] for g in got]
    if set(got_parts) - set(want_parts) or len(got_parts) != len(set(got_parts)):
        return "extra"
    if set(want_parts) - set(got_parts):
        return "missing"
    if set(expected) != set(got):
        return "wrong_seat"
    if ordered and expected != got:
        return "wrong_order"
    return "ok"


def _run(job: tuple[str, int, str]) -> Row:
    from tools.expert.expert import scene_from_engine

    task_id, seed, profile = job
    env = _catalog.make(task_id)
    env.render = _render
    obs = env.reset(seed=seed, options={"profile": profile} if profile != "public" else None)
    kinds = {name: part.part.shape for name, part in env._parts.items()}  # noqa: SLF001 - no public part table
    goals = env.task.goals
    expected = [(g.part, g.seat, g.on, g.pose) for g in goals]
    row = Row(task_id, seed, int(getattr(env, "variant", 0)), env.spec.instruction,
              [goal_shape(kinds.get(g.part, "?"), g.seat, g.on, g.pose) for g in goals], bool(env.task.ordered),
              False, "error", [list(e) for e in expected], [])
    try:
        spec = _reader(env.spec.instruction, scene_from_engine(env), env, obs)
        got = [(p.part_track_id, p.seat, p.on, p.pose) for p in spec.placements]
        row.got, row.confidence = [list(g) for g in got], float(getattr(spec, "confidence", 0.0))
        row.verdict = judge(expected, got, row.ordered)
        row.correct = row.verdict == "ok"
    except Exception as exc:  # noqa: BLE001 - a reader crash is a miss, not a stopped sweep
        row.error = f"{type(exc).__name__}: {exc}"
    return row


def run(suite: str, seeds: list[int], profile: str, instructions: Path | None, reader: str | None,
        workers: int) -> list[Row]:
    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=suite != "holdout", with_holdout=suite != "proxy")
        if instructions is not None:
            profile_path = Path(packs_dir) / "profiles" / "eval.json"
            doc = json.loads(profile_path.read_text())
            doc["instructions"] = json.loads(instructions.read_text())
            profile_path.write_text(json.dumps(doc))
        public = PUBLIC_TASKS if suite != "holdout" else ()
        tasks = sorted([*public, *(p.stem for p in Path(packs_dir).glob("*.json"))])
        jobs = [(t, s, profile) for t in tasks for s in seeds]
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(packs_dir, reader)) as pool:
            return list(pool.map(_run, jobs, chunksize=8))


def _rate(rows: list[Row]) -> str:
    ok = sum(r.correct for r in rows)
    return f"{ok}/{len(rows)} ({ok / len(rows):.1%})" if rows else "–"


def report(rows: list[Row], header: str, max_misses: int = 40) -> str:
    groups = {"public tasks": [r for r in rows if r.task in PUBLIC_TASKS],
              "proxy tasks (tasks_extra)": [r for r in rows if r.task.startswith("ex_")],
              "held-out tasks (tasks_holdout)": [r for r in rows if r.task.startswith("ho_")], "ALL": rows}
    lines = [header, "", "| split | episodes correct | distinct phrasings correct | verdicts |", "|---|---|---|---|"]
    for name, group in groups.items():
        if not group:
            continue
        phrasings: dict[tuple[str, str], bool] = {}
        for r in group:
            key = (r.task, r.instruction)
            phrasings[key] = phrasings.get(key, True) and r.correct
        verdicts = Counter(r.verdict for r in group if not r.correct)
        lines.append(f"| {name} | {_rate(group)} | {sum(phrasings.values())}/{len(phrasings)} | "
                     f"{', '.join(f'{k}×{v}' for k, v in verdicts.most_common()) or '–'} |")
    by_task: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by_task[r.task].append(r)
    worst = sorted(((sum(r.correct for r in g) / len(g), t) for t, g in by_task.items()))
    lines += ["", "Tasks below 100%: " + (", ".join(f"{t} {rate:.0%}" for rate, t in worst if rate < 1) or "none")]
    seen: set[tuple[str, str, str]] = set()
    misses = []
    for r in rows:
        key = (r.task, r.instruction, r.verdict)
        if r.correct or key in seen:
            continue
        seen.add(key)
        misses.append(f"- `{r.task}` [{r.verdict}] \"{r.instruction}\" → got {r.got} want {r.expected}"
                      + (f" ({r.error})" if r.error else ""))
    lines += ["", f"Distinct missed phrasings: {len(misses)}", *misses[:max_misses]]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", choices=("proxy", "holdout", "all"), default="all")
    ap.add_argument("--seeds", default="0-39")
    ap.add_argument("--profile", choices=("public", "eval"), default="public")
    ap.add_argument("--instructions", type=Path, default=None, help="JSON pools mounted as the eval profile's instructions")
    ap.add_argument("--reader", default=None, help="module:callable(instruction, scene, env, obs) -> TaskSpec (default: the parser)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--label", default="parser")
    args = ap.parse_args()
    profile = "eval" if args.instructions else args.profile
    started = time.perf_counter()
    rows = run(args.suite, parse_seeds(args.seeds), profile, args.instructions, args.reader, args.workers)
    header = (f"{args.label} · suite {args.suite} · profile {profile} · "
              f"instructions {args.instructions.name if args.instructions else 'task pools'} · seeds {args.seeds} · "
              f"{len(rows)} episodes · {time.perf_counter() - started:.0f} s")
    text = report(rows, header)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "taskspec_rows.json").write_text(json.dumps([asdict(r) for r in rows], indent=1))
        (args.out / "taskspec_report.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
