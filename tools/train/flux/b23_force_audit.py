"""Audit contact force by replaying recorded B23 actions against the practice engine."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from tools.train.flux.modal_lora import (
    B23, B23_COUNT, LATENT_CACHE, approved_sources, b23_cache_seeds, cache_windows_by_source,
    check_holdout_split, modal, select_b23_rows,
)

LOW_FORCE_N = 100.
JOINT_TOLERANCE_RAD = 0.001
GRIPPER_TOLERANCE = 0.005
PARTITION_SIZE = 40
HIGH_FORCE_N = 150.


def replay_episode(env, row, shard, joint_delta):
    env.render = False
    obs = env.reset(seed=row["seed"], options={"profile": row["profile"]})
    for step in range(row["steps"]):
        if (not np.allclose(obs.joint_pos, shard["joint_pos"][step], atol=JOINT_TOLERANCE_RAD, rtol=0)
                or abs(obs.gripper - shard["gripper"][step]) > GRIPPER_TOLERANCE):
            return dict(status="state_mismatch", step=step)
        action = joint_delta(tuple(map(float, shard["delta"][step])), float(shard["action_gripper"][step]))
        result = env.step(action)
        obs = result.obs
        limits = result.limits or {}
        if limits.get("protective_stop"):
            return dict(status="protective_stop", step=step + 1, protective_stop=limits["protective_stop"],
                        peak_force_n=limits["safety_peaks"]["tcp_force_n"])
        if result.done != (step == row["steps"] - 1) or (result.done and not result.success):
            return dict(status="outcome_mismatch", step=step + 1)
    peak = limits["safety_peaks"]["tcp_force_n"]
    return dict(status="replayed", peak_force_n=peak, low_force=peak < LOW_FORCE_N)


def filtered_cache(source_id, source, holdout, audit):
    files = source["b23_files"]
    labels = {row["file"]: row for row in audit["records"]}
    if (not files or len(set(files)) != len(files) or len(labels) != len(audit["records"])
            or set(labels) != set(files) or audit["revision"] != source["manifest"]["b23_revision"]
            or source.get("parent_cache_id")):
        raise ValueError("force labels must cover the complete unfiltered source cache at its pinned revision")
    check_holdout_split(source, holdout)
    excluded = {name for name, row in labels.items()
                if row["status"] in {"replayed", "protective_stop"} and row["peak_force_n"] >= HIGH_FORCE_N}
    b23, other = source["window_groups"]
    offset = 0
    partitions = []
    for part in b23:
        coverage = files[offset:offset + part["windows"]]
        partitions.append({**part, "excluded_shards": [i for i, name in enumerate(coverage) if name in excluded]})
        offset += part["windows"]
    if offset != len(files) or not excluded or len(excluded) == len(files):
        raise ValueError("expected one window per B23 file and a nonempty strict subset to exclude")
    info = {**source, "parent_cache_id": source_id, "window_groups": [partitions, other],
            "windows": source["windows"] - len(excluded),
            "b23_files": [name for name in files if name not in excluded]}
    del info["b23_seeds"]
    info["b23_seeds"] = sorted(b23_cache_seeds(info))
    check_holdout_split(info, holdout)
    cache_windows_by_source(LATENT_CACHE, source_id, info, 2)
    return info


if modal is not None:
    from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC
    from tools.run_meta import app_tags
    from tools.train.flux.modal_lora import latent_data

    ROOT = Path(__file__).resolve().parents[3]
    app = modal.App("rc-b28-b23-force-audit", tags=app_tags("rc-b28-b23-force-audit"))
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
             .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0", "huggingface_hub")
             .env({"MUJOCO_GL": "osmesa", "PYTHONPATH": "/root:/opt/engine", "RC_SAFETY_STOP": "enforce"})
             .env({"RC_EMBODIMENT": "ur12e_robotiq_2f140"})
             .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine", ignore=["**/__pycache__"])
             .add_local_python_source("tools")
             .add_local_dir(ROOT / "policy", "/root/policy")
             .add_local_dir(ROOT / "tools" / "tasks_extra", "/root/tools/tasks_extra")
             .add_local_dir(ROOT / "tools" / "eval" / "profiles", "/root/tools/eval/profiles"))

    @app.function(image=image, secrets=[modal.Secret.from_name("huggingface")], cpu=2, timeout=300, max_containers=8)
    def audit(revision: str, selection: dict, start: int, stop: int):
        from huggingface_hub import hf_hub_download
        from tools.eval.packs import build_task_packs

        try:
            from rc_engine.packs import load_packs
            from rc_engine.schema import JointDelta
            from rc_engine.tasks import builtin_catalog
        except ImportError as exc:
            raise RuntimeError("force replay requires the practice engine") from exc

        def download(name):
            return hf_hub_download(B23, name, revision=revision, repo_type="dataset", token=os.environ["HF_TOKEN"])

        rows = [json.loads(line) for line in Path(download("episodes.jsonl")).read_text().splitlines() if line]
        if len(rows) != B23_COUNT or selection["split"] != "train":
            raise ValueError("expected the complete B23 manifest and a training split")
        catalog = builtin_catalog()
        load_packs(build_task_packs("/tmp/b23-packs"), catalog)
        results = []
        for row in select_b23_rows(rows, **selection)[start:stop]:
            with np.load(download(row["file"]), allow_pickle=False) as shard:
                result = replay_episode(catalog.make(row["task"]), row, shard, JointDelta)
            results.append({"file": row["file"], **result})
        return results

    @app.local_entrypoint()
    def main(manifest: str, count: int = 12, output: str = ""):
        data = json.loads(Path(manifest).read_text())
        revision, selection = next((rev, sel) for repo, rev, sel in approved_sources(data) if repo == B23)
        if not 1 <= count <= selection["limit"]:
            raise ValueError("invalid audit sample size")
        tasks = ((revision, selection, start, min(count, start + PARTITION_SIZE))
                 for start in range(0, count, PARTITION_SIZE))
        results = [row for batch in audit.starmap(tasks) for row in batch]
        if len(results) != count or len({row["file"] for row in results}) != count:
            raise ValueError("audit returned missing or duplicate labels")
        result = {"revision": revision, "records": results}
        if output:
            with Path(output).open("x") as sink:
                json.dump(result, sink)
        print(json.dumps({"revision": revision, "records": len(results), "output": output}, indent=2))

    @app.function(image=image, volumes={"/data": latent_data}, cpu=2, timeout=120)
    def create_filtered(source_id: str, filtered_id: str, holdout_id: str, audit: dict):
        def cache(cache_id):
            return json.loads((LATENT_CACHE / cache_id / "cache.json").read_text())

        source, holdout = cache(source_id), cache(holdout_id)
        info = filtered_cache(source_id, source, holdout, audit)
        dest = LATENT_CACHE / filtered_id
        dest.mkdir(exist_ok=False)
        (dest / "cache.json").write_text(json.dumps(info))
        latent_data.commit()
        return {"cache_id": filtered_id, "windows": info["windows"],
                "excluded": source["windows"] - info["windows"], "normalization_unchanged": True}

    @app.local_entrypoint()
    def filter_main(source_id: str, filtered_id: str, holdout_id: str, labels: str):
        if not all(re.fullmatch(r"[\w-]+", item) for item in (source_id, filtered_id, holdout_id)):
            raise ValueError("invalid cache ID")
        data = json.loads(Path(labels).read_text())
        print(json.dumps(create_filtered.remote(source_id, filtered_id, holdout_id, data), indent=2))
