"""Report per-cell camera-only results from an immutable skill matrix and Modal eval files."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from tools.tasks_extra.skill_matrix import FROZEN_IDENTITY, ROLLOUT_SEED, matrix_identity

FIELDS = ("kind", "size", "start", "seat", "support", "bore", "n_steps")
FROZEN_LIMIT = "The frozen matrix has no leaning bolt starts; its results do not measure those starts."
GAPS = {
    "Bolt into bore": (1, "The public assembly directly tests a bolt bore; size and pose transfer are plausible."),
    "Nut into hex pocket": (1, "The other required public assembly placement; transfer across kit sizes matters."),
    "Ordered or mixed assembly": (1, "The public assembly combines skills; ordered partial scoring is explicitly defined."),
    "Loose part to tray": (1, "The public tray task establishes the seat; other kit sizes and parts are plausible transfers."),
    "Standing tray": (2, "A legal orientation constraint beyond the public tray task."),
    "Washer/bolt stacks": (2, "Legal fixture/kit combinations, but not tested by either public task."),
    "Washer over bore": (2, "A legal bore placement beyond the public bolt/nut assembly."),
}


def cell_fields(manifest: dict) -> tuple[str, ...]:
    return (*FIELDS, "modifier") if "seed_set" in manifest else FIELDS


def grouped_cells(manifest: dict) -> dict[tuple, set[str]]:
    cases = defaultdict(set)
    fields = cell_fields(manifest)
    for task, cells in manifest["tasks"].items():
        for cell in cells:
            cases[tuple(cell[k] for k in fields)].add(task)
    return dict(cases)


def result_index(manifest: dict, result: dict, seed: int, profile: str, *,
                 legacy_identity: int | None = None) -> dict[str, dict]:
    identity = matrix_identity(manifest)
    if manifest.get("matrix_identity") != identity:
        raise ValueError("invalid matrix manifest identity")
    if "matrix_identity" not in result:
        if legacy_identity is None:
            raise ValueError("result is missing matrix identity; use --legacy-identity with the known generator seed")
        if legacy_identity != identity["generator_seed"]:
            raise ValueError("legacy generator seed does not match the manifest")
    elif result["matrix_identity"] != identity:
        raise ValueError("result matrix identity does not match the manifest")
    if not manifest["pack"].startswith(result["meta"]["pack"]):
        raise ValueError(f"result pack differs: {result['meta']['pack']}")
    if result["config"]["profile"] != profile or result["config"]["seeds"] != [seed]:
        raise ValueError("result seeds/profile do not match the benchmark")
    scheduled = set(result["config"]["tasks"])
    if unknown := scheduled - manifest["tasks"].keys():
        raise ValueError(f"scheduled tasks not in the matrix: {sorted(unknown)}")
    episodes = {}
    for row in result["episodes"]:
        task = row["task"]
        if task not in scheduled or task in episodes or row["seed"] != seed:
            raise ValueError(f"unexpected or duplicate episode: {task}, {row['seed']}")
        episodes[task] = row
    return episodes


def metrics(tasks: set[str], episodes: dict[str, dict]) -> tuple[int, int, int, float | None, float | None]:
    rows = [episodes[task] for task in sorted(tasks) if task in episodes]
    scores = [row["score"] for row in rows if row.get("score") is not None]
    partial = [row["score"] for row in rows if not row["success"] and row.get("score") is not None]
    return (sum(row["success"] for row in rows), len(rows), len(tasks),
            fmean(partial) if partial else None, fmean(scores) if scores else None)


def _headline(values: tuple) -> str:
    successes, returned, expected, partial, average = values
    if not expected:
        return "not run"
    partial = "—" if partial is None else f"{partial:.2f}"
    average = "—" if average is None else f"{average:.2f}"
    return f"{successes}/{returned} (of {expected}); {partial}; {average}"


def gap_families(manifest: dict) -> dict[str, set[str]]:
    groups = defaultdict(set)
    for task, cells in manifest["tasks"].items():
        if cells[0]["n_steps"] > 1:
            groups["Ordered or mixed assembly"].add(task)
        for cell in cells:
            seat = cell["seat"]
            if seat == "tray":
                family = "Loose part to tray"
            elif seat == "tray_standing":
                family = "Standing tray"
            elif seat in {"bolt_through_washer", "washer_on_bolt"}:
                family = "Washer/bolt stacks"
            elif seat.startswith("hex_"):
                family = "Nut into hex pocket"
            else:
                family = "Bolt into bore" if cell["kind"] == "bolt" else "Washer over bore"
            groups[family].add(task)
    return dict(groups)


def render(manifest: dict, results: dict[str, dict], seed: int, profile: str, *,
           legacy_identity: int | None = None) -> str:
    for label, value in results.items():
        if value.get("evaluation_mode", "camera") != "camera":
            raise ValueError(f"{label}: camera rankings require camera-only results; use --camera and --privileged")
    indexed = {label: result_index(manifest, value, seed, profile, legacy_identity=legacy_identity)
               for label, value in results.items()}
    scheduled = {label: set(result["config"]["tasks"]) for label, result in results.items()}
    tasks = set(manifest["tasks"])
    lines = ["# Held-out skill coverage matrix", "",
             f"Pack `{manifest['pack']}`; generator seed {manifest['seed']}; rollout seed {seed}; profile `{profile}`.",
             f"{len(tasks)} tasks; real policy entry points, camera-only (no privileged expert).", "",
             "Entries: **completed / returned (of scheduled); mean partial points on scored failures; mean points overall**.",
             "Only scheduled tasks count toward expected episodes; unscheduled cells are not run. Missing",
             "infrastructure episodes are not failures. Multi-step task results appear in each applicable",
             "cell, not as independent placement scores; the overall row counts each task once.", ""]
    if manifest.get("matrix_identity") == FROZEN_IDENTITY:
        lines.extend([FROZEN_LIMIT, ""])
    legacy = [label for label, result in results.items() if "matrix_identity" not in result]
    if legacy:
        lines.extend([f"**Unverified legacy matrix identity:** {', '.join(legacy)}; "
                      f"generator seed {legacy_identity} asserted by the caller.", ""])
    lines.extend(["| Pin | Code | Weights | App | Completion; partial; mean |",
                  "|---|---|---|---|---|"])
    for label, result in results.items():
        meta = result["meta"]
        lines.append(f"| {label} | {meta['commit']} | {meta['weights']} | {result.get('modal_app_id', '—')} | "
                     f"{_headline(metrics(scheduled[label], indexed[label]))} |")
    lines.extend(["", "## Per-cell results", "",
                  "| " + " | ".join([*cell_fields(manifest), *indexed]) + " |",
                  "|" + "---|" * (len(cell_fields(manifest)) + len(indexed))])
    for cell, members in sorted(grouped_cells(manifest).items()):
        parts = [str(x or "—") for x in cell]
        parts.extend(_headline(metrics(members & scheduled[label], rows)) for label, rows in indexed.items())
        lines.append("| " + " | ".join(parts) + " |")
    lines.extend(["", "## Gaps to prioritise", "",
                  "Priority 1 is grounded in the public tasks and the rules' assembly/partial-credit definitions;",
                  "priority 2 covers legally supported extrapolations. These are proxies, not claims about actual hidden tasks.",
                  "Within a priority, families with a larger observed miss fraction on B41 (or the last available pin) appear first.", "",
                  "| Priority | Family | Reference pin | Completion; partial; mean | Rationale |",
                  "|---|---|---|---|---|"])
    if indexed:
        reference = "B41" if "B41" in indexed else next(reversed(indexed))
        families = [(family, metrics(members & scheduled[reference], indexed[reference]))
                    for family, members in gap_families(manifest).items()]
        families.sort(key=lambda item: (GAPS[item[0]][0], item[1][0] / item[1][1] if item[1][1] else 1, item[0]))
        for family, values in families:
            priority, why = GAPS[family]
            lines.append(f"| {priority} | {family} | {reference} | {_headline(values)} | {why} |")
    lines.extend(["", "## Not scored by this engine", ""])
    lines.extend(f"- **{name}**: {reason}" for name, reason in manifest["unsupported"].items())
    return "\n".join(lines) + "\n"


def render_pair(manifest: dict, camera: dict, privileged: dict, seed: int, profile: str) -> str:
    if camera.get("evaluation_mode") != "camera" or privileged.get("evaluation_mode") != "privileged":
        raise ValueError("paired report needs one camera result and one privileged result")
    if camera["meta"] != privileged["meta"] or camera.get("weights_sha") != privileged.get("weights_sha"):
        raise ValueError("paired results must have identical policy and weight pins")
    def rollout_settings(result: dict) -> dict:
        config = result["config"]
        return {**config, "tasks": set(config["tasks"])}

    if rollout_settings(camera) != rollout_settings(privileged):
        raise ValueError("paired results must have identical rollout settings")
    indexed = {mode: result_index(manifest, value, seed, profile)
               for mode, value in (("camera", camera), ("oracle", privileged))}
    scheduled = {mode: set(value["config"]["tasks"])
                 for mode, value in (("camera", camera), ("oracle", privileged))}
    fields = cell_fields(manifest)
    lines = ["# Camera vs privileged skill matrix", "",
             f"{manifest.get('seed_set', 'legacy')} generator seed {manifest['seed']}; rollout seed {seed}; "
             f"pack `{manifest['pack']}`; profile `{profile}`.",
             f"Code `{camera['meta']['commit']}`, weights `{camera['meta']['weights']}`.", "",
             "Arms show completed / returned (of scheduled); mean partial points on failures; mean points.",
             "Deltas are oracle minus camera, on shared returned episodes. These compare the camera policy",
             "against its pinned controller with engine scene and goals, not a pure perception ablation.", ""]
    if manifest.get("matrix_identity") == FROZEN_IDENTITY:
        lines.extend([FROZEN_LIMIT, ""])
    lines.extend(["| " + " | ".join([*fields, "Camera", "Privileged", "Δ completion (pp); Δ points (paired N)"]) + " |",
                  "|" + "---|" * (len(fields) + 3)])
    groups = {("Overall", *("" for _ in fields[1:])): set(manifest["tasks"]),
              **dict(sorted(grouped_cells(manifest).items()))}
    for cell, members in groups.items():
        heads = [_headline(metrics(members & scheduled[mode], rows)) for mode, rows in indexed.items()]
        shared = members & indexed["camera"].keys() & indexed["oracle"].keys()
        delta = "—"
        if shared:
            cam, ora = (metrics(shared, rows) for rows in indexed.values())
            delta = f"{100 * (ora[0] - cam[0]) / len(shared):+.1f} pp; "
            if cam[4] is not None and ora[4] is not None and all(
                    rows[task].get("score") is not None for rows in indexed.values() for task in shared):
                delta += f"{ora[4] - cam[4]:+.2f}"
            else:
                delta += "—"
            delta += f" ({len(shared)})"
        lines.append("| " + " | ".join([*(str(x or "—") for x in cell), *heads, delta]) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("pins", nargs="*", metavar="LABEL=EPISODES_JSON")
    parser.add_argument("--seed", type=int, default=ROLLOUT_SEED)
    parser.add_argument("--profile", default="eval")
    parser.add_argument("--legacy-identity", type=int, metavar="GENERATOR_SEED",
                        help="allow results that predate identity recording, only for this known generator seed")
    parser.add_argument("--camera", type=Path)
    parser.add_argument("--privileged", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.camera or args.privileged:
        if not (args.camera and args.privileged) or args.pins or args.legacy_identity is not None:
            parser.error("pass --camera and --privileged together, without LABEL=... or --legacy-identity")
        print(render_pair(manifest, json.loads(args.camera.read_text()), json.loads(args.privileged.read_text()),
                          args.seed, args.profile), end="")
        return
    results = {}
    for pin in args.pins:
        label, path = pin.split("=", 1)
        results[label] = json.loads(Path(path).read_text(encoding="utf-8"))
    print(render(manifest, results, args.seed, args.profile, legacy_identity=args.legacy_identity), end="")


if __name__ == "__main__":
    main()
