"""Capture rendered expert trajectories on Modal, then export and publish on CPU."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from importlib import import_module
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from uuid import uuid4

try:
    import modal
except ImportError as exc:
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from policy.common.config import HF_ORG, HOME_Q, MAX_STEPS
from tools.datagen.metadata import dataset_card, load_catalog, perception_card, protective_stop_counts
from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC, GPU, REPO_ROOT, EngineProcesses, engine_image, gl_renderer
from tools.modal_common import HF_SECRET, OUT_VOLUME

app = modal.App("rc-datagen", tags={"project": "b20-datagen", "run": os.environ.get("B20_BILLING_RUN", "datagen")})
CAPTURE_CPUS = 4
CAPTURE_MEMORY_MIB = 8192
EXPORT_CPUS = 4
EXPORT_MEMORY_MIB = 8192
PACK_REVISION = ENGINE_SRC.parents[1] / "PUBLISHED_FROM"
REQUIRED_PACK = "a4979fcf"
PERCEPTION_WORKERS = 20
PERCEPTION_BATCH = 16
PERCEPTION_MAX_EPISODES = 8000
PERCEPTION_VOLUME = modal.Volume.from_name("rc-data")
SCAN_STEPS = 16
SCAN_FRAME_EVERY = 4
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
            part_catalog: dict[str, dict], pack_revision: str) -> dict:
    return _capture(run, start, [(task, seed, room, profile) for task, seed, room in jobs],
                    steps, part_catalog, pack_revision)


def _capture(run: str, start: int, jobs: list[tuple[str, int, str | None, str]], steps: int,
             part_catalog: dict[str, dict], pack_revision: str, scan: bool = False,
             require_gpu_egl: bool = False) -> dict:
    started = time.perf_counter()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "opencv-python-headless==4.13.0.92"],
                   check=True)
    from policy.controller import Controller
    from policy.episode import TargetTracker
    from policy.kinematics import Kinematics
    from tools.datagen.rollout import ExpertActions, archive_episode
    from tools.eval.packs import build_task_packs
    from tools.train.perception.record_gt import load_tasks, record_episode

    kin = Kinematics()
    controller = None if scan else Controller(kin)
    tracker = TargetTracker(kin)
    clearance_fix = math.isfinite(kin.table_clearance(HOME_Q)[0])
    gl = None
    if require_gpu_egl:
        renderer = gl_renderer("egl")
        if not renderer or "nvidia" not in renderer.lower():
            raise RuntimeError(f"expected NVIDIA EGL renderer, got {renderer!r}")
        print(f"[datagen] EGL renderer: {renderer}", flush=True)
        gl = "egl"
    output = Path("/out") / run / "b35"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        root = Path(scratch)
        pack = build_task_packs(root / "packs", with_profile=any(job[3] == "eval" for job in jobs))
        tasks = load_tasks(Path(ENGINE_DIR) / "rc_engine/assets/tasks") | load_tasks(pack)
        if unknown := {task for task, _, _, _ in jobs} - tasks.keys():
            raise ValueError(f"unknown public tabletop tasks: {sorted(unknown)}")
        episodes = root / "episodes"
        episodes.mkdir()
        results = []
        task_ids = ",".join(sorted({job[0] for job in jobs}))
        with EngineProcesses(gl=gl, extra_args=("--task-packs", str(pack), "--tasks", task_ids)) as engines:
            for index, (task, seed, room, profile) in enumerate(jobs, start):
                def finish(meta, result, stats):
                    if scan and meta["room"] != room:
                        raise ValueError(f"planned room {room!r}, got {meta['room']!r} at seed {seed}")
                    meta.update(success=bool(result.get("success")), done=result["done"],
                                **{key: result.get(key) for key in ("quality", "score", "quality_limit")})
                    meta.update(stats, pack_revision=pack_revision, mjtgeom_int_clearance=clearance_fix,
                                protective_stop=result.get("info", {}).get("protective_stop"),
                                simready_parts={body: part_catalog[kit] for body, (kit, _) in meta["parts"].items()},
                                expert_notes=list(controller.state.notes) if controller else [])

                motion = {} if scan else {"action_source": ExpertActions(controller, tasks[task]),
                                          "action_uses_response": True}
                recorded = record_episode(engines.urls[0], episodes, tasks[task], seed, profile=profile,
                                          room=None if scan else room, max_steps=steps,
                                          frame_every=SCAN_FRAME_EVERY if scan else 1, tracker=tracker,
                                          finish_metadata=finish, **motion)
                directory = episodes / recorded["episode"]
                meta = json.loads((directory / "meta.json").read_text())
                archive = output / f"{index:06d}.tar"
                archive_episode(directory, archive, directory.name)
                shutil.rmtree(directory)
                summary = {key: meta[key] for key in ("task", "seed", "room", "steps", "success", "quality",
                                                      "pack_revision", "protective_stop", "mjtgeom_int_clearance")}
                if scan:
                    results.append({**summary, "profile": profile, "frame_every": meta["frame_every"],
                                    "archive": f"b35/{archive.name}", "bytes": archive.stat().st_size})
                else:
                    print(json.dumps(summary), flush=True)
    volume = PERCEPTION_VOLUME if scan else OUT_VOLUME
    volume.commit()
    return {"episodes": len(jobs), "seconds": round(time.perf_counter() - started, 2), "gl": engines.gl,
            **({"results": results} if scan else {})}


def _scan(run: str, start: int, jobs: list[tuple[str, int, str, str]], part_catalog: dict[str, dict],
          steps: int, pack_revision: str, require_gpu_egl: bool) -> dict:
    return _capture(run, start, jobs, steps, part_catalog, pack_revision, scan=True, require_gpu_egl=require_gpu_egl)


scan_cpu = app.function(name="scan_cpu", image=capture_image, cpu=CAPTURE_CPUS, memory=CAPTURE_MEMORY_MIB,
                        volumes={"/out": PERCEPTION_VOLUME}, timeout=900, max_containers=PERCEPTION_WORKERS)(_scan)
scan_l4 = app.function(name="scan_l4", image=capture_image, gpu="L4", cpu=CAPTURE_CPUS, memory=CAPTURE_MEMORY_MIB,
                       volumes={"/out": PERCEPTION_VOLUME}, timeout=900, max_containers=PERCEPTION_WORKERS)(_scan)


@app.function(image=export_image, cpu=2, memory=4096, secrets=[HF_SECRET], volumes={"/out": PERCEPTION_VOLUME},
              timeout=7200)
def publish_perception(run: str, episodes: list[dict], repo_name: str, pack: str) -> dict:
    from tools.hf_push import PushError, push

    started = time.perf_counter()
    PERCEPTION_VOLUME.reload()
    root = Path("/out") / run
    expected = [f"b35/{i:06d}.tar" for i in range(len(episodes))]
    if [e["archive"] for e in episodes] != expected or sorted(root.glob("b35/*.tar")) != [
        root / path for path in expected
    ]:
        raise ValueError("incomplete B35 archive sequence")
    stats = {
        "episodes": len(episodes),
        "b35_jpegs": 3 * sum(e["steps"] // e["frame_every"] + 2 for e in episodes),
        "tasks": sorted({e["task"] for e in episodes}),
        "rooms": sorted({e["room"] for e in episodes}),
        "profiles": sorted({e["profile"] for e in episodes}),
        "protective_stops": protective_stop_counts(episodes),
        "mjtgeom_int_clearance": all(e["mjtgeom_int_clearance"] for e in episodes),
        "splits": {split: sum(e["split"] == split for e in episodes)
                   for split in sorted({e["split"] for e in episodes})},
    }
    (root / "episode_results.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    (root / "README.md").write_text(perception_card(repo_name, stats, pack))
    PERCEPTION_VOLUME.commit()
    volume_path = f"rc-data:/{run}"
    print(f"Committed {len(episodes)} perception episodes, index and card to {volume_path}", flush=True)
    try:
        result = push("dataset", root, repo_name, message=f"Publish {len(episodes)} B35 perception episodes", board=False)
        publication = result.as_dict()
    except PushError as exc:
        status = getattr(getattr(exc.__cause__, "response", None), "status_code", None)
        if status != 403:
            raise
        publication = {"hf_http_status": status, "published": False}
    return {**stats, **publication, "volume_path": volume_path, "seconds": round(time.perf_counter() - started, 2)}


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
            "mjtgeom_int_clearance": all(e.get("mjtgeom_int_clearance", False) for e in episodes),
            "profiles": sorted({e["profile"] for e in episodes}), "seeds": sorted({e["seed"] for e in episodes}),
            "protective_stops": protective_stop_counts(episodes),
            "median_success_steps": median(e["steps"] for e in successes) if successes else None,
            "mean_success_quality": sum(e["quality"] for e in successes) / len(successes) if successes else None,
            "max_target_error_rad": max(e["max_target_error_rad"] for e in episodes),
            "clamps": {key: sum(e["clamps"].get(key, 0) for e in episodes) for key in
                       ("tcp_speed", "elbow_speed", "joint_clamp")},
        }
        stats["success_by_task"] = {
            task: {"episodes": sum(e["task"] == task for e in episodes),
                   "successes": sum(e["task"] == task for e in successes)}
            for task in stats["tasks"]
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
    if not pack.startswith(REQUIRED_PACK):
        raise ValueError(f"expert capture requires the {REQUIRED_PACK} venue pack")
    part_catalog = load_catalog(ENGINE_SRC / "assets/fasteners/manifest.json")
    run = f"b20-{uuid4().hex}"
    print(f"Recording {len(jobs)} episodes into rc-out:/{run} from pack {pack}", flush=True)
    started = time.perf_counter()
    captures = list(capture.starmap((run, i, jobs[i:i + batch], profile, steps, part_catalog, pack)
                                    for i in range(0, len(jobs), batch)))
    result = publish.remote(run, len(jobs), repo_name, pack)
    print(json.dumps({**result, "capture": captures, "wall_seconds": round(time.perf_counter() - started, 2)}),
          flush=True)


@app.local_entrypoint()
def perception(benchmark: bool = False, backend: str = "l4", episodes: int = 2000,
               repo_name: str = "b20-perception-labels", background: bool = False, steps: int = SCAN_STEPS,
               profiles: str = "public,eval", rooms: str = "all", exclude_rooms: str = "",
               holdout_rooms: str = "", task_set: str = "all") -> None:
    from tools.datagen.rollout import ROOMS, perception_sweep
    from tools.eval.packs import EVAL_PROFILE, TASKS_EXTRA
    from tools.train.perception.record_gt import load_tasks

    if backend not in ("cpu", "l4") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", repo_name):
        raise ValueError("expected cpu or l4 and a bare HF dataset name")
    if not 1 <= episodes <= PERCEPTION_MAX_EPISODES:
        raise ValueError(f"expected 1–{PERCEPTION_MAX_EPISODES} episodes")
    if not 0 <= steps <= SCAN_STEPS:
        raise ValueError(f"expected 0–{SCAN_STEPS} scan steps; 0 captures step zero only")
    selected_profiles = tuple(dict.fromkeys(profiles.split(",")))
    if not set(selected_profiles) <= {"public", "eval"}:
        raise ValueError("expected profiles public, eval, or public,eval")
    selected_rooms = ROOMS if rooms == "all" else tuple(dict.fromkeys(rooms.split(",")))
    excluded = set(exclude_rooms.split(",")) if exclude_rooms else set()
    holdout = set(holdout_rooms.split(",")) if holdout_rooms else set()
    if not set(selected_rooms) | excluded | holdout <= set(ROOMS):
        raise ValueError("expected all or comma-separated venue rooms")
    selected_rooms = tuple(room for room in selected_rooms if room not in excluded)
    if not selected_rooms or not holdout <= set(selected_rooms):
        raise ValueError("held-out rooms must be included in the sweep, not excluded")
    if task_set not in ("public", "tasks_extra", "all"):
        raise ValueError("task-set must be public, tasks_extra or all")
    pack = PACK_REVISION.read_text().strip()
    if not pack.startswith(REQUIRED_PACK):
        raise ValueError(f"perception capture requires the {REQUIRED_PACK} venue pack")
    sys.path.insert(0, str(ENGINE_SRC.parent))
    variation = import_module("rc_engine.tasks.variation")

    variation.load_eval_profile(EVAL_PROFILE.parents[1])
    public = sorted(load_tasks(ENGINE_SRC / "assets/tasks"))
    extra = sorted(load_tasks(TASKS_EXTRA))
    tasks = (public if task_set != "tasks_extra" else []) + (extra if task_set != "public" else [])
    if benchmark:
        tasks = [task for task in public + extra[::max(1, len(extra) // 2)][:2] if task in tasks]
        episodes = len(tasks) * len(selected_profiles) * len(selected_rooms) * 2
    profile_objects = {profile: variation.profile_named(profile) for profile in selected_profiles}
    jobs = perception_sweep(tasks, episodes,
                            lambda seed, profile: variation.draw_room(seed, profile_objects[profile]),
                            profiles=selected_profiles, rooms=selected_rooms)
    part_catalog = load_catalog(ENGINE_SRC / "assets/fasteners/manifest.json")
    run = f"b20-perception-{uuid4().hex}"
    print(f"Recording {len(jobs)} scans on {backend} into rc-data:/{run} from pack {pack}", flush=True)
    if benchmark:
        _scan_batches(run, jobs, part_catalog, backend, steps, pack)
    elif background:
        call = perception_pipeline.spawn(run, jobs, part_catalog, backend, repo_name, pack, steps, sorted(holdout))
        print(f"Detached perception call: {call.object_id}", flush=True)
    else:
        print(json.dumps(perception_pipeline.remote(
            run, jobs, part_catalog, backend, repo_name, pack, steps, sorted(holdout))), flush=True)


def _scan_batches(run: str, jobs: list[tuple[str, int, str, str]], part_catalog: dict[str, dict],
                  backend: str, steps: int, pack_revision: str) -> list[dict]:
    worker = scan_cpu if backend == "cpu" else scan_l4
    started = time.perf_counter()
    captures = list(worker.starmap((run, i, jobs[i:i + PERCEPTION_BATCH], part_catalog, steps, pack_revision,
                                   backend == "l4")
                                   for i in range(0, len(jobs), PERCEPTION_BATCH)))
    results = [episode for batch in captures for episode in batch["results"]]
    print(json.dumps({"capture_episodes": len(results), "backend": backend,
                      "protective_stops": protective_stop_counts(results),
                      "worker_seconds": sum(batch["seconds"] for batch in captures),
                      "bytes": sum(e["bytes"] for e in results),
                      "capture_wall_seconds": round(time.perf_counter() - started, 2)}), flush=True)
    return results


@app.function(image=export_image, cpu=1, memory=1024, timeout=10800)
def perception_pipeline(run: str, jobs: list[tuple[str, int, str, str]], part_catalog: dict[str, dict],
                        backend: str, repo_name: str, pack: str, steps: int, holdout_rooms: list[str]) -> dict:
    started = time.perf_counter()
    results = _scan_batches(run, jobs, part_catalog, backend, steps, pack)
    for episode in results:
        episode["split"] = "eval" if episode["room"] in holdout_rooms else "train"
    result = publish_perception.remote(run, results, repo_name, pack)
    summary = {**result, "wall_seconds": round(time.perf_counter() - started, 2)}
    print(json.dumps(summary), flush=True)
    return summary
