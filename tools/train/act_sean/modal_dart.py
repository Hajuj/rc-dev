"""B43 Modal DART collection; deploy in Sean's workspace, then call collect.remote()."""
from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path

try:
    import modal
except ImportError as exc:
    raise SystemExit("DART collection requires the Modal client") from exc

from policy.common.config import HF_ORG
from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC, REPO_ROOT, gl_renderer
from tools.modal_common import HF_SECRET, base_image
from tools.run_meta import app_tags, max_gpus
from tools.train.act_sean.schedule import BOLT_TASKS, MIN_SEED, TASKS, Episode, wave

APP = "rc-b43-act-sean-dart"
app = modal.App(APP, tags=app_tags(APP))
ROOT = Path("/demos")
VOLUME = modal.Volume.from_name("rc-act-sean-dart", create_if_missing=True)
WORKERS = min(5, max_gpus(5))
TARGET = 500
BASE_DATA = f"{HF_ORG}/rc-act-demos"
BASE_REV = "4919faa2"
DATASET = "rc-act-sean"
RECORD_IMAGE = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow==13.0.0", "opencv-python-headless==4.13.0.92")
    .env({"PYTHONPATH": ENGINE_DIR, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
          "OPENBLAS_NUM_THREADS": "1", "NVIDIA_DRIVER_CAPABILITIES": "all",
          "PYTHONUNBUFFERED": "1", "RC_EMBODIMENT": "ur12e_robotiq_2f140"})
    .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine", ignore=["**/__pycache__"])
    .add_local_python_source("policy", "tools")
    .add_local_file(REPO_ROOT / "policy/kinematics_model.xml", "/root/policy/kinematics_model.xml")
    .add_local_dir(REPO_ROOT / "tools/tasks_extra", "/root/tools/tasks_extra", ignore=["**/__pycache__"])
    .add_local_file(REPO_ROOT / "tools/eval/profiles/eval.json", "/root/tools/eval/profiles/eval.json")
)


@app.function(name="record_shard_resumable", image=RECORD_IMAGE, gpu=["L4", "A10G", "L40S", "T4", "A100"],
              cpu=8, memory=16384, timeout=3600,
              max_containers=WORKERS, volumes={str(ROOT): VOLUME})
def record_shard(run: str, index: int, jobs: list[Episode], previous_runs: tuple[str, ...] = ()) -> list[dict]:
    from tools.train.act_sean.dart import capture, recover

    renderer = gl_renderer("egl")
    if not renderer or not renderer.lower().startswith(("nvidia", "tesla", "quadro", "geforce")):
        raise RuntimeError(f"expected NVIDIA EGL, got {renderer!r}")
    shard = f"shard-{index:03d}"
    path = ROOT / run / shard
    rows, pending = recover(jobs, path, [ROOT / prior / shard for prior in previous_runs])
    print(f"[dart] shard={index} episodes={len(pending)} recovered={len(rows)} renderer={renderer}", flush=True)
    if pending:
        rows.extend(capture(pending, path))
    (path / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
    VOLUME.commit()
    return rows


@app.function(image=base_image, cpu=2, memory=4096, timeout=5400, secrets=[HF_SECRET],
              volumes={str(ROOT): VOLUME}, max_containers=1)
def collect(git_sha: str, pack_revision: str, first_seed: int = MIN_SEED, bolt_demo_count: int = 0,
            previous_runs: tuple[str, ...] = ()) -> dict:
    from huggingface_hub import HfApi

    from tools.hf_push import check_write_access, get_token, push
    if not pack_revision.startswith("a4979fcf") or first_seed < MIN_SEED:
        raise ValueError("B43 requires the current venue pack and training seeds >= 5000")
    api, token = HfApi(), get_token()
    check_write_access(api, token, HF_ORG)
    base = api.dataset_info(BASE_DATA, revision=BASE_REV, token=token)
    print(f"[dart] base dataset pin resolved: {base.sha}", flush=True)
    run = f"{git_sha[:12]}-{first_seed}"
    if any(not re.fullmatch(rf"[0-9a-f]{{7,12}}-{first_seed}", prior) or prior == run
           for prior in previous_runs):
        raise ValueError("expected prior DART run IDs for the same seed range")
    root = ROOT / run
    tasks, target = (BOLT_TASKS, bolt_demo_count) if bolt_demo_count else (TASKS, TARGET)
    rows: list[tuple[int, dict]] = []
    next_index = 0
    for seed, count in ((first_seed, 48), (first_seed + 48, 16), (first_seed + 64, 16)):
        shards = [block for block in wave(tasks, seed, count, WORKERS) if block]
        indices = range(next_index, next_index + len(shards))
        for index, batch in zip(indices, record_shard.starmap(
                (run, i, block, previous_runs) for i, block in zip(indices, shards))):
            rows.extend((index, row) for row in batch)
        next_index += len(shards)
        kept = sum("file" in row for _, row in rows)
        print(f"[dart] kept={kept} attempted={len(rows)} stop={sum(bool(r['protective_stop']) for _, r in rows)}",
              flush=True)
        if kept >= target:
            break
    if kept < target:
        raise RuntimeError(f"only {kept}/{target} successes; no dataset published")
    VOLUME.reload()
    stage = root / "publication"
    (stage / "episodes").mkdir(parents=True, exist_ok=True)
    retained: list[dict] = []
    name = DATASET
    if bolt_demo_count:
        from huggingface_hub import snapshot_download

        existing = snapshot_download(f"{HF_ORG}/{name}", repo_type="dataset", token=token,
                                     allow_patterns=["episodes.jsonl", "episodes/*.npz"])
        retained.extend(json.loads(line) for line in (Path(existing) / "episodes.jsonl").read_text().splitlines())
        shutil.copytree(Path(existing) / "episodes", stage / "episodes", dirs_exist_ok=True)
    successes = sorted(((i, r) for i, r in rows if "file" in r and r["success"] and not r["protective_stop"]),
                       key=lambda item: (item[1]["seed"], item[1]["task"]))
    for index, row in successes[:target]:
        shutil.copy2(root / f"shard-{index:03d}" / row["file"], stage / row["file"])
        retained.append(row)
    if len({(r["task"], r["seed"]) for r in retained}) != len(retained):
        raise ValueError("duplicate DART task/seed")
    (stage / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in retained), encoding="utf-8")
    counts = Counter((row["task"], row["profile"]) for row in retained)
    table = "\n".join(f"| {task} | {profile} | {n} |" for (task, profile), n in sorted(counts.items()))
    (stage / "README.md").write_text(
        f"# RC ACT Sean DART\n\n{len(retained)} successful, stop-free expert episodes. "
        "Each NPZ provides the three live and three goal views, proprioception, commanded targets, "
        "executed joint deltas and clean expert targets (\x60intended\x60). Only free-space approach and transport "
        "are perturbed, with deterministic offsets derived from each task and seed.\n\n"
        f"Pack: \x60{pack_revision}\x60. Recorder/controller: \x60{git_sha}\x60. "
        f"Training also uses \x60{BASE_DATA}@{base.sha}\x60.\n\n"
        "SimReady Hardware by projectsim, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).\n\n"
        f"| Task | Variation profile | Episodes |\n|---|---|---:|\n{table}\n",
        encoding="utf-8",
    )
    VOLUME.commit()
    result = push("dataset", stage, name, board=False, message=f"B43 DART: {len(retained)} stop-free episodes")
    output = {"repo": result.repo_id, "revision": result.sha, "episodes": len(retained),
              "attempts": len(rows), "new_episodes": target, "url": result.url}
    print(json.dumps(output), flush=True)
    return output
