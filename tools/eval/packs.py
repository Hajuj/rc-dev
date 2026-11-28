"""Assemble the engine's `--task-packs` directory for evals: our extra tasks plus our wider `eval` profile (B33).

The engine takes one pack directory and reads the eval profile from `<dir>/profiles/eval.json`, so this copies
`tools/tasks_extra/*.json` and `tools/eval/profiles/eval.json` into one directory:

    python -m tools.eval.packs /tmp/rc-packs        # then: python -m rc_engine --task-packs /tmp/rc-packs
    # reset with {"options": {"profile": "eval"}} for the wider ranges (not with options.room)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_EXTRA = REPO_ROOT / "tools" / "tasks_extra"
EVAL_PROFILE = REPO_ROOT / "tools" / "eval" / "profiles" / "eval.json"
# Held-out tasks: legal goal shapes tasks_extra does not cover. Scored, never tuned on (see its README).
TASKS_HOLDOUT = REPO_ROOT / "tools" / "eval" / "tasks_holdout"


def build_task_packs(out_dir: str | Path, with_tasks: bool = True, with_profile: bool = True,
                     with_holdout: bool = False, instructions: str | Path | None = None) -> Path:
    """Fill `out_dir` (created, previous JSONs replaced) and return it."""
    out = Path(out_dir)
    # Read the pool first: it may sit in `out_dir`, whose task JSONs are replaced below.
    pool = json.loads(Path(instructions).read_text()) if instructions is not None else None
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
        if pool is not None:
            # Unseen phrasings ride in the eval profile's `instructions` (variation.py), as the organisers' may:
            # an eval-profile episode then draws its instruction from this pool instead of the task's own.
            doc = json.loads(profile.read_text())
            doc["instructions"] = pool
            profile.write_text(json.dumps(doc, indent=1))
    elif profile.exists():
        profile.unlink()
    return out


if __name__ == "__main__":
    # python -m tools.eval.packs <dir> [instructions.json]: the second argument mounts unseen phrasings (see above)
    print(build_task_packs(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rc-packs",
                           instructions=sys.argv[2] if len(sys.argv) > 2 else None))
