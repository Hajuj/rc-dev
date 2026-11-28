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


@dataclass(frozen=True)
class EntryConfig:
    # Gripper target before the first action: the runner starts with the gripper open (api.md example: 1.0).
    gripper_open: float = 1.0
    # Fixture pose assumed when the step-0 wrist view does not find it (public tasks' nominal pose).
    nominal_fixture_xy: tuple[float, float] = (0.594, 0.009)
    nominal_fixture_z: float = -0.187
    nominal_fixture_yaw: float = -math.pi / 2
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
            default = getattr(cfg, key)
            updates[key] = tuple(float(v) for v in value) if isinstance(default, tuple) else float(value)
        return replace(cfg, **updates)
    except Exception as exc:  # noqa: BLE001 - a bad config must not stop the policy
        print(f"[entry] config.json unreadable ({exc!r}); using defaults", flush=True)
        return cfg
