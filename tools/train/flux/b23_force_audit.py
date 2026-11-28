"""Audit contact force by replaying recorded B23 actions against the practice engine."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from tools.train.flux.modal_lora import B23, B23_COUNT, approved_sources, modal, select_b23_rows

LOW_FORCE_N = 100.
JOINT_TOLERANCE_RAD = 0.001
GRIPPER_TOLERANCE = 0.005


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


if modal is not None:
    from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC
    from tools.run_meta import app_tags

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

    @app.function(image=image, secrets=[modal.Secret.from_name("huggingface")], cpu=2, timeout=300)
    def audit(revision: str, selection: dict, count: int):
        from huggingface_hub import hf_hub_download
        from rc_engine.packs import load_packs
        from rc_engine.schema import JointDelta
        from rc_engine.tasks import builtin_catalog
        from tools.eval.packs import build_task_packs

        def download(name):
            return hf_hub_download(B23, name, revision=revision, repo_type="dataset", token=os.environ["HF_TOKEN"])

        rows = [json.loads(line) for line in Path(download("episodes.jsonl")).read_text().splitlines() if line]
        if len(rows) != B23_COUNT or selection["split"] != "train":
            raise ValueError("expected the complete B23 manifest and a training split")
        catalog = builtin_catalog()
        load_packs(build_task_packs("/tmp/b23-packs"), catalog)
        results = []
        for row in select_b23_rows(rows, **selection)[:count]:
            with np.load(download(row["file"]), allow_pickle=False) as shard:
                result = replay_episode(catalog.make(row["task"]), row, shard, JointDelta)
            results.append({"file": row["file"], **result})
            print(json.dumps(results[-1]), flush=True)
        return results

    @app.local_entrypoint()
    def main(manifest: str, count: int = 12):
        data = json.loads(Path(manifest).read_text())
        revision, selection = next((rev, sel) for repo, rev, sel in approved_sources(data) if repo == B23)
        if not 1 <= count <= selection["limit"]:
            raise ValueError("invalid audit sample size")
        print(json.dumps(audit.remote(revision, selection, count), indent=2))
