"""Publish the B23 ACT demonstrations (Modal volume `rc-act`, `demos/<tag>/`) as a private dataset in the team HF org,
with the team's `tools.hf_push`, for B28 (FLUX LoRA) and B23 (ACT). Successful, stop-free episodes only; the card
records how they were made (recorder commit, controller, pack).

    MODAL_PROFILE=hajuj modal run -m tools.datagen.push_act_demos::check_token   # can the secret write to the org?
    MODAL_PROFILE=hajuj modal run -m tools.datagen.push_act_demos --tag v1 [--repo rc-act-demos] [--dry-run]
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.modal_common import HF_SECRET, base_image

ACT_VOLUME = modal.Volume.from_name("rc-act")  # written by the B23 recorder (arch/act); never created here, read-only
# Upload staging (~20 GB for v1): a volume of its own, since the container disk is small and hf's large-folder upload
# keeps its resume cache inside the folder it uploads.
STAGE_VOLUME = modal.Volume.from_name("rc-act-hf-stage", create_if_missing=True)
VOLUME_DIR = "/vol"
STAGE_ROOT = "/stage"
# Where demos/v1 came from (recorder log runs/1547-act/logs/modal-record-v1.log, Modal app ap-WN9cmBUTFa7wajXsS0pok7).
PROVENANCE_V1 = {
    "recorded": "2026-11-28 15:56-16:00 London, Modal workspace hajuj",
    "recorder": "arch/act worktree at ca400b8 plus the then-uncommitted recorder, committed at 16:11 as 2b79ac5",
    "controller": "privileged expert from sean/b09-linux-fix 1312499 (PR #19: table clearance + safety box)",
    "pack": "a4979fcf6edbb147c6e76ac9f7c1f22112e00589",
    "filter": "success == true and no protective stop (the recorder keeps only those; re-checked here)",
}

app = modal.App("rc-push-act-demos")


@app.function(image=base_image, secrets=[HF_SECRET], timeout=300)
def check_token(org: str = "JobSeekers") -> dict[str, Any]:
    from huggingface_hub import HfApi

    from tools.hf_push import PushError, check_write_access, get_token

    try:
        out: dict[str, Any] = {"ok": True, "user": check_write_access(HfApi(), get_token(), org)}
    except PushError as exc:
        out = {"ok": False, "error": str(exc)}
    print(f"[push_act_demos] write access to {org}: {out}", flush=True)
    return out


def _card(repo_id: str, tag: str, rows: list[dict[str, Any]], provenance: dict[str, str]) -> str:
    by_task = Counter(f"{r['task']} ({r['profile']})" for r in rows)
    lines = [f"# {repo_id.split('/')[-1]}", "",
             f"B23 ACT demonstrations `{tag}` for Reality Check (team JobSeekers): {len(rows)} successful, "
             "stop-free episodes of the privileged scripted expert on the judged MuJoCo engine.", "",
             "One `.npz` per episode in `episodes/` (`<task>__<profile>__<seed>.npz`, the recorder's arrays as written); "
             "`episodes.jsonl` has one row per kept episode (task, profile, seed, steps, points, quality, instruction).",
             "", "## Provenance", ""]
    lines += [f"- **{k}**: {v}" for k, v in provenance.items()]
    lines += ["", "## Episodes per task", "", "| task (profile) | episodes |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(by_task.items())]
    return "\n".join(lines) + "\n"


@app.function(image=base_image, secrets=[HF_SECRET],
              volumes={VOLUME_DIR: ACT_VOLUME.read_only(), STAGE_ROOT: STAGE_VOLUME},
              timeout=3 * 3600, cpu=4.0, memory=8192)
def publish(tag: str, repo: str, provenance: dict[str, str], dry_run: bool) -> dict[str, Any]:
    from tools.hf_push import push, resolve_repo_id

    src = Path(VOLUME_DIR) / "demos" / tag
    rows = [row for f in sorted(src.glob("summary-*.json")) for row in json.loads(f.read_text())]
    kept = [r for r in rows if r.get("success") and not r.get("protective_stop")]
    out = Path(STAGE_ROOT) / tag
    shutil.rmtree(out, ignore_errors=True)
    (out / "episodes").mkdir(parents=True)
    copied, missing = [], []
    for row in kept:
        name = f"{row['task']}__{row['profile']}__{row['seed']}.npz"
        if (src / name).is_file():
            if not dry_run:  # a dry run only counts; the real run copies ~20 GB into the staging volume
                shutil.copy2(src / name, out / "episodes" / name)
            copied.append({**row, "file": f"episodes/{name}"})
        else:
            missing.append(name)
    repo_id = resolve_repo_id(repo)
    (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in copied))
    (out / "README.md").write_text(_card(repo_id, tag, copied, provenance))
    sizes = (src / r["file"].split("/", 1)[1] for r in copied)
    stats = {"summaries": len(rows), "kept": len(kept), "copied": len(copied), "missing": missing[:20],
             "bytes": sum(f.stat().st_size for f in sizes)}
    if dry_run:
        return {**stats, "dry_run": True}
    result = push("dataset", out, repo, private=True, board=False,
                  message=f"B23 ACT demos {tag}: {len(copied)} successful stop-free episodes (pack {provenance['pack'][:8]})")
    return {**stats, "repo_id": result.repo_id, "sha": result.sha, "url": result.url, "files": result.files,
            "total_bytes": result.total_bytes}


@app.local_entrypoint()
def main(tag: str = "v1", repo: str = "rc-act-demos", dry_run: bool = False) -> None:
    from tools.hf_push import PushResult, record_on_board

    if tag != "v1":
        raise SystemExit("only demos/v1 has recorded provenance; add it to PROVENANCE_<TAG> first")
    out = publish.remote(tag, repo, PROVENANCE_V1, dry_run)
    print(json.dumps(out, indent=2), flush=True)
    if not dry_run:
        record_on_board(PushResult("dataset", out["repo_id"], out["sha"], out["url"], out["files"], out["total_bytes"]),
                        f"B23 ACT demos {tag} (private): {out['copied']} successful stop-free episodes, pack a4979fcf, "
                        "for B28/B23", person="Mohamad")
