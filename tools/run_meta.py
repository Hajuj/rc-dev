"""Which Modal workspace a job runs in, how many GPUs it may fan out to, and where its spend is logged.

The workspace itself is chosen by Modal's own environment, never here: MODAL_TOKEN_ID + MODAL_TOKEN_SECRET (Devin,
CI) or MODAL_PROFILE (laptops), else the active profile in ~/.modal.toml. Nothing changes for anyone who sets none
of the RC_* variables below.

    RC_MODAL_WORKSPACE  label for logs/tags when a raw token is used (the token alone does not name its workspace)
    RC_MODAL_MAX_GPUS   cap on concurrent GPU containers for fan-out (.map / max_containers); unset = each tool's default
    RC_PERSON           who launched it (CLAUDE.md), e.g. Mohamad or Devin

No Modal import: this runs in tests and on machines without the client. See docs/modal-mohamad.md.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"  # git-ignored: local spend trail only; post totals on BOARD.md
SPEND_FILE = RUNS_DIR / "SPEND.md"
SPEND_HEADER = "\n## Per-run log (tools/run_meta.py)\n\n| time | person | workspace | run | app | GPUs | wall s | est. $ |\n|---|---|---|---|---|---|---|---|\n"


def modal_workspace(environ: Mapping[str, str] = os.environ) -> str:
    """Best label for the workspace Modal will bill, without a network call."""
    if environ.get("RC_MODAL_WORKSPACE"):
        return environ["RC_MODAL_WORKSPACE"]
    if environ.get("MODAL_TOKEN_ID"):
        return f"token:{environ['MODAL_TOKEN_ID'][:10]}"  # the id is not secret; the secret never leaves the env
    if environ.get("MODAL_PROFILE"):
        return environ["MODAL_PROFILE"]
    return _active_profile()


def _active_profile() -> str:
    try:
        import tomllib

        cfg = tomllib.loads((Path.home() / ".modal.toml").read_text())
    except (OSError, ValueError):
        return "unknown"
    active = [name for name, section in cfg.items() if isinstance(section, dict) and section.get("active")]
    return active[0] if active else (next(iter(cfg), "unknown"))


def person(environ: Mapping[str, str] = os.environ) -> str:
    return environ.get("RC_PERSON", "unknown")


def max_gpus(default: int, environ: Mapping[str, str] = os.environ) -> int:
    """RC_MODAL_MAX_GPUS if set (>= 1), else the calling tool's own default, so unset means no behaviour change."""
    raw = environ.get("RC_MODAL_MAX_GPUS", "").strip()
    if not raw:
        return default
    value = int(raw)
    if value < 1:
        raise ValueError(f"RC_MODAL_MAX_GPUS must be >= 1, got {raw!r}")
    return value


def app_tags(run: str, environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """modal.App(tags=...): `modal billing report --tag-names person,run` then splits spend by person and run."""
    return {"person": person(environ), "workspace": modal_workspace(environ), "run": run}


def record_run(name: str, app: str, gpus: int, wall_s: float, est_usd: float | None = None,
               extra: Mapping[str, Any] | None = None, runs_dir: Path = RUNS_DIR,
               environ: Mapping[str, str] = os.environ, now: float | None = None) -> Path:
    """Write runs/<HHMM>-<name>/meta.json and append one row to runs/SPEND.md. Returns the run directory."""
    stamp = time.localtime(time.time() if now is None else now)
    run_dir = runs_dir / f"{time.strftime('%H%M', stamp)}-{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "app": app, "person": person(environ), "workspace": modal_workspace(environ),
            "max_gpus": gpus, "wall_s": round(wall_s, 1), "est_usd": est_usd,
            "time": time.strftime("%Y-%m-%d %H:%M:%S %Z", stamp), **dict(extra or {})}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    spend = runs_dir / "SPEND.md"
    text = spend.read_text() if spend.exists() else "# Spend log\n"
    if SPEND_HEADER.strip() not in text:
        text += SPEND_HEADER
    usd = "?" if est_usd is None else f"{est_usd:.2f}"
    text += (f"| {time.strftime('%a %H:%M', stamp)} | {meta['person']} | {meta['workspace']} | {run_dir.name} | {app} "
             f"| {gpus} | {meta['wall_s']} | {usd} |\n")
    spend.write_text(text)
    return run_dir
