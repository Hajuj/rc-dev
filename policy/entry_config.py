"""Tunables of the entry point (`policy/entry.py`). Defaults here; `/weights/config.json` may override them.

`config.json` overrides go under a top-level `"entry"` object whose keys are field names of `EntryConfig`
(unknown keys are ignored with a log line). Stdlib only.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

CONFIG_FILE = "config.json"
CONFIG_SECTION = "entry"
PART_LOOK_HEIGHT_M = 0.20
FIXTURE_LOOK_HEIGHT_M = 0.42
FIXTURE_LOOK_OFFSETS_M = ((0.0, 0.0), (0.08, 0.0), (0.0, 0.08))
FAR_SURVEY_HEIGHT_M = 0.48
FAR_SURVEY_TARGETS_M = ((0.85, -0.15), (0.82, -0.20))
FAR_SURVEY_DEDUP_M = 0.025
LOOK_JOINT_STEP_RAD = 0.025
LOOK_SETTLE_STEPS = 8
LOOK_ASSOCIATION_M = 0.035
FIXTURE_RETRY_STEPS = 12
FIXTURE_DISAGREEMENT_M = 0.01
FIXTURE_DISAGREEMENT_RAD = math.radians(5)
LEARNED_FIXTURE_WEIGHTS_SUBDIRS = ("fixture_cnn", "perception/fixture")


@dataclass(frozen=True)
class EntryConfig:
    # Gripper target before the first action: the runner starts with the gripper open (api.md example: 1.0).
    gripper_open: float = 1.0
    # Step-0 perception + parse should finish well inside this; slower calls are logged.
    step0_warn_s: float = 1.0
    # A steady-state call slower than this is logged.
    step_warn_s: float = 0.1


def weights_dir() -> Path:
    """The runner exports RC_WEIGHTS_DIR=/weights."""
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def load_entry_config(directory: Path | None = None) -> EntryConfig:
    """Defaults, overridden by `<weights>/config.json` ["entry"] when present. Never raises."""
    cfg = EntryConfig()
    path = (directory or weights_dir()) / CONFIG_FILE
    try:
        if not path.is_file():
            return cfg
        section = json.loads(path.read_text(encoding="utf-8")).get(CONFIG_SECTION, {})
        known = {f.name: f for f in fields(EntryConfig)}
        updates = {}
        for key, value in section.items():
            if key not in known:
                print(f"[entry] config.json: ignoring unknown key {key!r}", flush=True)
                continue
            updates[key] = float(value)
        return replace(cfg, **updates)
    except Exception as exc:  # noqa: BLE001 - a bad config must not stop the policy
        print(f"[entry] config.json unreadable ({exc!r}); using defaults", flush=True)
        return cfg
