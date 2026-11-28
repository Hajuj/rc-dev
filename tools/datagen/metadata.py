"""Dataset provenance and part labels from the pinned SimReady catalog."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from urllib.request import urlopen

from policy.common.kit import KIT, SIMREADY_ATTRIBUTION, SIMREADY_REPO, SIMREADY_REVISION


def index_catalog(catalog: list[dict], manifest: dict) -> dict[str, dict]:
    """Join engine kit IDs to exact source geometry, retaining all source material variants."""
    masters: dict[str, list[dict]] = {}
    for entry in catalog:
        masters.setdefault(entry["master"], []).append(entry)
    result = {}
    for part in manifest["parts"]:
        kit_id = Path(part["file"]).stem
        stem = part["source"]
        entries = masters.get(f"masters/{stem}.usda", [])
        size = f"M{KIT[kit_id].metric}"
        if not entries or {entry["nominal_size"] for entry in entries} != {size}:
            raise ValueError(f"missing or conflicting SimReady sizes for {kit_id} ({stem})")
        result[kit_id] = {
            "nominal_size": entries[0]["nominal_size"], "source_geometry": stem,
            "source_materials": {entry["material"]: entry["id"] for entry in entries},
        }
    return result


def load_catalog(manifest_path: Path) -> dict[str, dict]:
    manifest = json.loads(manifest_path.read_text())
    url = f"https://huggingface.co/datasets/{SIMREADY_REPO}"
    if manifest["source"]["dataset"] != url or manifest["source"]["revision"] != SIMREADY_REVISION:
        raise ValueError("engine fastener provenance does not match the policy kit")
    with urlopen(f"{url}/raw/{SIMREADY_REVISION}/catalog.json", timeout=30) as response:
        return index_catalog(json.load(response), manifest)


def protective_stop_counts(episodes: Iterable[dict]) -> dict[str, int]:
    return dict(sorted(Counter(stop["limit"] for episode in episodes
                               if (stop := episode["protective_stop"]) is not None).items()))


def _stop_summary(stats: dict) -> str:
    counts = stats.get("protective_stops", {})
    return ", ".join(f"`{limit}`: {count}" for limit, count in counts.items()) or "none"


def _provenance_text(provenance: dict) -> str:
    dirty = "dirty" if provenance["git_dirty"] else "clean"
    return f"Venue pack `{provenance['pack_revision']}`; Git commit `{provenance['git_sha']}` ({dirty} working tree)."


def dataset_card(repo_name: str, stats: dict, provenance: dict) -> str:
    clearance = "enabled" if stats.get("mjtgeom_int_clearance") else "not enabled"
    scope = ("All episodes are exported; LeRobot episode metadata includes a boolean `success` column."
             if stats["include_all"] else "Only successful episodes with `end_reason: done` are exported to LeRobot.")
    if not stats["lerobot_episodes"]:
        scope = "No episodes qualified for LeRobot export; only B35 data is available."
    lerobot_config = """- lerobot
configs:
- config_name: default
  data_files:
  - split: train
    path: "data/chunk-*/*.parquet"
""" if stats["lerobot_episodes"] else ""
    return f"""---
tags:
- robotics
{lerobot_config}---
# {repo_name}

Rendered Reality Check B07 expert rollouts. {_provenance_text(provenance)} The expert uses
simulator state to plan; the exported observations contain only images and proprioception.
Both successes and failures are retained in B35; see `episode_results.jsonl`. {scope}
The MuJoCo 4.0.1 arm clearance enum fix was {clearance} during capture.

- Episodes: {stats['episodes']}; completed: {stats['successes']}.
- LeRobot v3: {stats['lerobot_episodes']} episodes and {stats['frames']} training samples at 20 Hz.
- B35 capture: {stats['b35_jpegs']} JPEGs including the reset, terminal and goal views.
- Protective stops by limit: {_stop_summary(stats)}.

When present, LeRobot v3 lives at the dataset root. Each sample uses the measured joint positions
and gripper opening, measured joint velocities, and the next **commanded absolute
joint target** plus the gripper command. `next.done` marks the recorded endpoint.
Wrist, left and right video frames are 640 × 360. The feature schema matches
the organisers' `w3joe/reality-check-dataset@v3.0`; no palm pose is used.

Extract each `b35/*.tar` into one common directory to get the original B35
`meta.json`, `steps.jsonl`, `frames/{{wrist,left,right}}/` and `goal/`.
`episode_results.jsonl` maps each B35 archive to its LeRobot episode index (or null if excluded).
The B35 `parts` map
keeps the rendered material (grey PLA); `simready_parts` names the nominal
size and the catalog material variants of the source geometry per body.

## SimReady attribution

{SIMREADY_ATTRIBUTION} Source revision: `{SIMREADY_REVISION}`. The Reality Check
team converted, decimated and added simulator colliders to the parts. This dataset
contains simulated images and trajectories generated using those adapted parts.
"""


def perception_card(repo_name: str, stats: dict, provenance: dict) -> str:
    clearance = "enabled" if stats.get("mjtgeom_int_clearance") else "not enabled"
    return f"""---
tags:
- robotics
- perception
---
# {repo_name}

Simulator ground-truth labels from Reality Check. {_provenance_text(provenance)}
The arm executes a scripted scan, not an expert demonstration. Task success is
not a selection criterion.
The MuJoCo 4.0.1 arm clearance enum fix was {clearance} during capture.

- {stats['episodes']} episodes and {stats['b35_jpegs']} JPEGs, including goal views.
- Tasks: {', '.join(stats['tasks'])}.
- Rooms: {', '.join(stats['rooms'])}.
- Protective stops by limit: {_stop_summary(stats)}.
- Profiles: {', '.join(stats['profiles'])} (the latter terminology uses the engine's
  `eval` profile for the team's wider jitter, not the organisers' hidden evaluation).

The index is `episode_results.jsonl`. Its `split` field explicitly marks
held-out rooms as `eval`, independently of the jitter profile. Extract each listed `b35/*.tar` to get
`meta.json`, `steps.jsonl`, three synchronized wrist/left/right frame streams,
and goal views. `frame_every` in the metadata is the frame sampling stride;
ground-truth poses and proprioception are recorded on every simulator step.
`simready_parts` stores source nominal sizes and catalog material variants,
separate from the rendered part materials.

## SimReady attribution

{SIMREADY_ATTRIBUTION} Source revision: `{SIMREADY_REVISION}`. The Reality Check
team converted, decimated and added simulator colliders to the parts.
"""
