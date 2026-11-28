#!/usr/bin/env python3
"""Download a model repo at a revision, laid out exactly like the judged /weights mount.

    python tools/hf_pull.py <repo> [--revision SHA|tag|branch] [--out DIR] [--writable]

<repo> is a bare name (team org), org/name, or a huggingface.co URL. The repo root becomes DIR,
folders kept; the top-level .cache/ is excluded (the runner excludes it too). Files are made
read-only by default, like the mount. Then: practice `--weights-dir DIR` or selftest `--weights DIR`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import stat
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policy.common.config import HF_ORG, HF_ORG_PLACEHOLDER  # noqa: E402


def resolve_repo_id(repo: str) -> str:
    repo = repo.strip().rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/", "hf.co/"):
        if repo.startswith(prefix):
            repo = repo[len(prefix):]
    parts = repo.split("/")
    if len(parts) >= 2:
        return "/".join(parts[:2])
    if HF_ORG == HF_ORG_PLACEHOLDER:
        raise SystemExit("hf_pull: HF_ORG is not set (policy/common/config.py); pass org/name instead")
    return f"{HF_ORG}/{repo}"


def _force_remove(func, path, _exc) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def make_read_only(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def pull(repo: str, revision: str | None = None, out_dir: str | Path | None = None,
         read_only: bool = True) -> tuple[Path, str]:
    """Download `repo` at `revision` into a fresh folder. Returns (folder, resolved commit SHA)."""
    from huggingface_hub import HfApi, snapshot_download

    repo_id = resolve_repo_id(repo)
    sha = HfApi().model_info(repo_id, revision=revision).sha
    out = Path(out_dir) if out_dir else REPO_ROOT / "weights" / f"{repo_id.replace('/', '__')}@{sha[:12]}"
    if out.exists():
        shutil.rmtree(out, onerror=_force_remove)
    out.mkdir(parents=True)
    snapshot_download(repo_id, revision=sha, local_dir=str(out), ignore_patterns=[".cache/*"])
    shutil.rmtree(out / ".cache", ignore_errors=True, onerror=None)   # hub metadata, not part of /weights
    if read_only:
        make_read_only(out)
    print(f"PULLED {repo_id}\n  revision: {sha}\n  folder:   {out}\n  RC_WEIGHTS_DIR={out}", flush=True)
    return out, sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download a model snapshot laid out like /weights.")
    parser.add_argument("repo")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--writable", action="store_true", help="leave files writable")
    args = parser.parse_args(argv)
    pull(args.repo, args.revision, args.out, read_only=not args.writable)
    return 0


if __name__ == "__main__":
    sys.exit(main())
