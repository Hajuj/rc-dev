"""Dataset publication safeguards for B20's generated files."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from urllib.request import Request, urlopen

from tools.hf_push import PushResult, check_write_access, ensure_repo, list_files

GENERATED_PREFIXES = ("b35/", "data/", "videos/", "meta/")


def preflight_write(api, repo_id: str, token: str) -> None:
    check_write_access(api, token, repo_id.split("/", 1)[0])
    ensure_repo(api, repo_id, "dataset", False, token)
    # LeRobot pins huggingface_hub 0.35, before auth_check(write=True) was added.
    request = Request(f"{api.endpoint}/api/datasets/{repo_id}/auth-check/write",
                      headers={"Authorization": f"Bearer {token}"})
    with urlopen(request, timeout=30):
        pass


def remove_stale_files(api, result: PushResult, folder: Path, token: str) -> PushResult:
    files, _, _ = list_files(folder)
    remote = api.list_repo_files(result.repo_id, repo_type="dataset", revision=result.sha, token=token)
    stale = sorted(path for path in set(remote) - set(files) if path.startswith(GENERATED_PREFIXES))
    if not stale:
        return result
    commit = api.delete_files(result.repo_id, stale, repo_type="dataset", parent_commit=result.sha,
                              token=token, commit_message="Remove stale B20 dataset files")
    return replace(result, sha=commit.oid, url=f"https://huggingface.co/datasets/{result.repo_id}/tree/{commit.oid}")
