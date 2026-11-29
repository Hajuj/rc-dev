"""Assemble the engine's `--task-packs` directory for evals: our extra tasks plus our wider `eval` profile (B33).

The engine takes one pack directory and reads the eval profile from `<dir>/profiles/eval.json`, so this copies
`tools/tasks_extra/*.json` and `tools/eval/profiles/eval.json` into one directory:

    python -m tools.eval.packs /tmp/rc-packs        # then: python -m rc_engine --task-packs /tmp/rc-packs
    # reset with {"options": {"profile": "eval"}} for the wider ranges (not with options.room)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_EXTRA = REPO_ROOT / "tools" / "tasks_extra"
EVAL_PROFILE = REPO_ROOT / "tools" / "eval" / "profiles" / "eval.json"
# Held-out tasks: legal goal shapes tasks_extra does not cover. Scored, never tuned on (see its README).
TASKS_HOLDOUT = REPO_ROOT / "tools" / "eval" / "tasks_holdout"


def build_task_packs(out_dir: str | Path, with_tasks: bool = True, with_profile: bool = True,
                     with_holdout: bool = False) -> Path:
    """Fill `out_dir` (created, previous JSONs replaced) and return it."""
    out = Path(out_dir)
    (out / "profiles").mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    if with_tasks:
        for src in sorted(TASKS_EXTRA.glob("*.json")):
            shutil.copy2(src, out / src.name)
    if with_holdout:
        for src in sorted(TASKS_HOLDOUT.glob("*.json")):
            shutil.copy2(src, out / src.name)
    profile = out / "profiles" / "eval.json"
    if with_profile:
        shutil.copy2(EVAL_PROFILE, profile)
    elif profile.exists():
        profile.unlink()
    return out


if __name__ == "__main__":
    print(build_task_packs(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rc-packs"))
