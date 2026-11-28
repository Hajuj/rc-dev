"""Capture rendered expert trajectories on Modal, then export and publish on CPU."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from importlib import import_module
from itertools import groupby
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

try:
    import modal
except ImportError as exc:
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from policy.common.config import HF_ORG, MAX_STEPS
from tools.datagen.metadata import dataset_card, load_catalog
from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC, GPU, REPO_ROOT, engine_image, gl_backend
from tools.modal_common import HF_SECRET, OUT_VOLUME

app = modal.App("rc-datagen", tags={"project": "b20-datagen"})
CAPTURE_CPUS = 4
CAPTURE_MEMORY_MIB = 8192
EXPORT_CPUS = 4
EXPORT_MEMORY_MIB = 8192
PACK_REVISION = ENGINE_SRC.parents[1] / "PUBLISHED_FROM"
capture_image = (
    engine_image.add_local_python_source("policy")
    .add_local_file(REPO_ROOT / "policy/kinematics_model.xml", "/root/policy/kinematics_model.xml")
    .add_local_dir(REPO_ROOT / "tools/tasks_extra", "/root/tools/tasks_extra", ignore=["**/__pycache__"])
    .add_local_file(REPO_ROOT / "tools/eval/profiles/eval.json", "/root/tools/eval/profiles/eval.json")
)
export_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.7.1+cpu", "torchvision==0.22.1+cpu", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("lerobot==0.4.3", "mujoco==4.0.1")
    .add_local_python_source("policy", "tools")
)


@app.function(image=capture_image, gpu=GPU, cpu=CAPTURE_CPUS, memory=CAPTURE_MEMORY_MIB,
              volumes={"/out": OUT_VOLUME}, timeout=3600, max_containers=4)
def capture(run: str, start: int, jobs: list[tuple[str, int, str | None]], profile: str, steps: int,
            part_catalog: dict[str, dict]) -> dict:
    started = time.perf_counter()
    gl = gl_backend()
    os.environ.update(MUJOCO_GL=gl, PYOPENGL_PLATFORM=gl)
    sys.path.insert(0, ENGINE_DIR)
    # B21's image has runtime source mounts and cannot be extended with another build layer.
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "opencv-python-headless==4.13.0.92"],
                   check=True)
    from policy.controller import Controller
    from tools.datagen.rollout import archive_episode, record_episode
    from tools.eval.packs import build_task_packs
    from tools.train.perception.record_gt import load_tasks

    catalog = import_module("rc_engine.tasks").builtin_catalog()
    controller = Controller()
    output = Path("/out") / run / "b35"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        pack = build_task_packs(root / "packs", with_profile=profile == "eval")
        import_module("rc_engine.packs").load_packs(pack, catalog)
        tasks = load_tasks(Path(ENGINE_DIR) / "rc_engine/assets/tasks") | load_tasks(pack)
        if unknown := {task for task, _, _ in jobs} - tasks.keys():
            raise ValueError(f"unknown public tabletop tasks: {sorted(unknown)}")
        indexed = sorted(enumerate(jobs, start), key=lambda job: job[1][0])
        for task, group in groupby(indexed, key=lambda job: job[1][0]):
            env = catalog.make(task)
            try:
                for index, (_, seed, room) in group:
                    directory = root / "episode"
                    meta = record_episode(env, tasks[task], seed, room, profile, steps, controller, directory,
                                          part_catalog)
                    name = f"{task}_s{seed}_{meta['room']}_{profile}"
                    archive_episode(directory, output / f"{index:06d}.tar", name)
                    shutil.rmtree(directory)
                    print(json.dumps({key: meta[key] for key in
                                      ("task", "seed", "room", "steps", "success", "quality")}), flush=True)
            finally:
                env.close()
    OUT_VOLUME.commit()
    return {"episodes": len(jobs), "seconds": round(time.perf_counter() - started, 2), "gl": gl}


@app.function(image=export_image, cpu=EXPORT_CPUS, memory=EXPORT_MEMORY_MIB,
              secrets=[HF_SECRET], volumes={"/out": OUT_VOLUME}, timeout=7200)
def publish(run: str, count: int, repo_name: str, pack: str) -> dict:
    from tools.datagen.lerobot_export import export_episode, make_writer
    from tools.datagen.verify_schema import REFERENCE, load_info, verify
    from tools.hf_push import push

    started = time.perf_counter()
    OUT_VOLUME.reload()
    source = Path("/out") / run / "b35"
    archives = sorted(source.glob("*.tar"))
    if [p.stem for p in archives] != [f"{i:06d}" for i in range(count)]:
        raise ValueError("incomplete B35 archive sequence")
    with TemporaryDirectory() as scratch:
        root = Path(scratch) / "dataset"
        writer = make_writer(f"{HF_ORG}/{repo_name}", root)
        episodes = []
        try:
            for index, path in enumerate(archives):
                with TemporaryDirectory() as episode_dir, tarfile.open(path) as archive:
                    archive.extractall(episode_dir, filter="data")
                    (directory,) = Path(episode_dir).iterdir()
                    meta = export_episode(writer, directory)
                    episodes.append({"episode_index": index, **meta})
        finally:
            writer.finalize()
        print(verify(load_info(str(root / "meta/info.json")), load_info(REFERENCE)), flush=True)
        successes = [e for e in episodes if e["success"]]
        frames = sum(e["steps"] for e in episodes)
        stats = {
            "episodes": len(episodes), "successes": len(successes), "frames": frames,
            "b35_jpegs": 3 * (frames + 2 * len(episodes)),
            "tasks": sorted({e["task"] for e in episodes}), "rooms": sorted({e["room"] for e in episodes}),
            "profiles": sorted({e["profile"] for e in episodes}), "seeds": sorted({e["seed"] for e in episodes}),
            "median_success_steps": median(e["steps"] for e in successes) if successes else None,
            "mean_success_quality": sum(e["quality"] for e in successes) / len(successes) if successes else None,
            "max_target_error_rad": max(e["max_target_error_rad"] for e in episodes),
            "clamps": {key: sum(e["clamps"].get(key, 0) for e in episodes) for key in
                       ("tcp_speed", "elbow_speed", "joint_clamp")},
        }
        (root / "episode_results.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
        (root / "README.md").write_text(dataset_card(repo_name, stats, pack))
        (root / "b35").mkdir()
        for path in archives:
            shutil.copyfile(path, root / "b35" / path.name)
        result = push("dataset", root, repo_name, message=f"Publish {count} B07 episodes", board=False)
    return {**stats, **result.as_dict(), "seconds": round(time.perf_counter() - started, 2)}


@app.local_entrypoint()
def main(task: str = "bolt_to_tray", seeds: str = "0-9", rooms: str = "all", profile: str = "public",
         repo_name: str = "datagen-smoke", episodes: int = 0, steps: int = MAX_STEPS, workers: int = 4) -> None:
    from tools.datagen.rollout import sweep

    if not 1 <= steps <= MAX_STEPS or not 1 <= workers <= 4:
        raise ValueError(f"steps must be in [1, {MAX_STEPS}] and workers in [1, 4]")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", repo_name):
        raise ValueError("provide a bare HF dataset name, not an org or a path")
    jobs = sweep(task, seeds, rooms, profile, episodes)
    batch = (len(jobs) + workers - 1) // workers
    pack = PACK_REVISION.read_text().strip()
    part_catalog = load_catalog(ENGINE_SRC / "assets/fasteners/manifest.json")
    run = f"b20-{uuid4().hex}"
    print(f"Recording {len(jobs)} episodes into rc-out:/{run} from pack {pack}", flush=True)
    started = time.perf_counter()
    captures = list(capture.starmap((run, i, jobs[i:i + batch], profile, steps, part_catalog)
                                    for i in range(0, len(jobs), batch)))
    result = publish.remote(run, len(jobs), repo_name, pack)
    print(json.dumps({**result, "capture": captures, "wall_seconds": round(time.perf_counter() - started, 2)}),
          flush=True)
