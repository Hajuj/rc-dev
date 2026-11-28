"""Dataset publication safeguards for B20's generated files."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tools.hf_push import PushResult, list_files

GENERATED_PREFIXES = ("b35/", "data/", "videos/", "meta/")


def remove_stale_files(api, result: PushResult, folder: Path, token: str) -> PushResult:
    files, _, _ = list_files(folder)
    remote = api.list_repo_files(result.repo_id, repo_type="dataset", revision=result.sha, token=token)
    stale = sorted(path for path in set(remote) - set(files) if path.startswith(GENERATED_PREFIXES))
    if not stale:
        return result
    commit = api.delete_files(result.repo_id, stale, repo_type="dataset", parent_commit=result.sha,
                              token=token, commit_message="Remove stale B20 dataset files")
    return replace(result, sha=commit.oid, url=f"https://huggingface.co/datasets/{result.repo_id}/tree/{commit.oid}")
