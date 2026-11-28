#!/usr/bin/env python3
"""Check a submission candidate and print exactly what Matteo pastes into EngineExchange. Never submits.

    python tools/prepare_submission.py <model_repo> [--revision SHA]

1. Checks the model repo is public and ungated, pulls it like /weights (tools/hf_pull.py).
2. Runs scripts/selftest.py --weights <dir>; the last line must be ALL PASS.
3. Checks this repo's HEAD is committed and on origin (the judge fetches it from GitHub).
4. Prints repo URL + commit and model URL + revision.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.hf_pull import pull, resolve_repo_id  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, text=True, capture_output=True).stdout.strip()


def github_url(remote: str) -> str:
    if remote.startswith("git@github.com:"):
        remote = "https://github.com/" + remote[len("git@github.com:"):]
    return remote.removesuffix(".git")


def run_selftest(weights: Path) -> bool:
    proc = subprocess.run([sys.executable, "scripts/selftest.py", "--weights", str(weights)],
                          cwd=REPO_ROOT, text=True, capture_output=True)
    print(proc.stdout + proc.stderr, flush=True)
    lines = [l for l in proc.stdout.splitlines() if l.strip()]
    return proc.returncode == 0 and bool(lines) and lines[-1].strip() == "ALL PASS"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a submission candidate; prints what to paste.")
    parser.add_argument("model_repo")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi
    repo_id = resolve_repo_id(args.model_repo)
    info = HfApi().model_info(repo_id, revision=args.revision)
    if info.private or info.gated:
        print(f"FAIL: {repo_id} is private or gated; judging rejects it", flush=True)
        return 1

    weights, sha = pull(repo_id, args.revision)
    if not run_selftest(weights):
        print("FAIL: selftest did not end with ALL PASS; do not submit", flush=True)
        return 1

    problems = []
    git("fetch", "--quiet", "origin")
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        problems.append("uncommitted changes: the judge runs the commit, not your working tree")
    if subprocess.run(["git", "merge-base", "--is-ancestor", commit, "origin/main"], cwd=REPO_ROOT).returncode:
        problems.append("HEAD is not on origin/main yet: push it first")
    for p in problems:
        print(f"WARNING: {p}", flush=True)

    print("\n=== Paste into EngineExchange > Policy runs (Matteo submits) ===")
    print(f"GitHub repo:     {github_url(git('remote', 'get-url', 'origin'))}")
    print(f"Commit:          {commit}")
    print(f"Model:           https://huggingface.co/{repo_id}")
    print(f"Model revision:  {sha}")
    print("Then: update BOARD.md Pinned 'Last submission' and add a row to docs/results.md.", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
