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
from tools.modal_common import HF_SECRET
from tools.run_meta import app_tags, max_gpus

app = modal.App("rc-datagen", tags={**app_tags(os.environ.get("B20_BILLING_RUN", "datagen")), "project": "b20-datagen"})
CAPTURE_CPUS = 4
CAPTURE_MEMORY_MIB = 8192
EXPORT_CPUS = 4
EXPORT_MEMORY_MIB = 8192
PACK_REVISION = ENGINE_SRC.parents[1] / "PUBLISHED_FROM"
REQUIRED_PACK = "a4979fcf"
PERCEPTION_WORKERS = max_gpus(20)  # RC_MODAL_MAX_GPUS overrides (docs/modal-mohamad.md)
CAPTURE_WORKERS = max_gpus(4)
PERCEPTION_BATCH = 16
PERCEPTION_MAX_EPISODES = 8000
DATA_VOLUME = modal.Volume.from_name("rc-data", create_if_missing=True)
VOLUME_ONLY = os.environ.get("B20_VOLUME_ONLY") == "1"
PUBLISH_SECRETS = [] if VOLUME_ONLY else [HF_SECRET]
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
    .env({"B20_VOLUME_ONLY": "1" if VOLUME_ONLY else "0"})
    .add_local_python_source("policy", "tools")
)


@app.function(image=capture_image, gpu=GPU, cpu=CAPTURE_CPUS, memory=CAPTURE_MEMORY_MIB,
              volumes={"/out": DATA_VOLUME}, timeout=3600, max_containers=CAPTURE_WORKERS)
def capture(run: str, start: int, jobs: list[tuple[str, int, str | None]], profile: str, steps: int,
            part_catalog: dict[str, dict], provenance: dict) -> dict:
    return _capture(run, start, [(task, seed, room, profile) for task, seed, room in jobs],
                    steps, part_catalog, provenance)


def _provenance() -> dict:
    revision = PACK_REVISION.read_text().strip()
    if not revision.startswith(REQUIRED_PACK):
        raise ValueError(f"capture requires the {REQUIRED_PACK} venue pack")
    git = lambda *args: subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True).strip()
    return {"pack_revision": revision, "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain"))}


def _capture(run: str, start: int, jobs: list[tuple[str, int, str | None, str]], steps: int,
             part_catalog: dict[str, dict], provenance: dict, scan: bool = False,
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
                    stop = result.get("info", {}).get("protective_stop")
                    end_reason = ("protective_stop" if stop else "done" if meta["success"] and meta["done"]
                                  else "step_zero" if steps == 0 else "max_steps")
                    meta.update(stats, **provenance, mjtgeom_int_clearance=clearance_fix,
                                protective_stop=stop, end_reason=end_reason,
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
                                                      "end_reason", "protective_stop", "mjtgeom_int_clearance")}
                summary.update(provenance)
                if scan:
                    results.append({**summary, "profile": profile, "frame_every": meta["frame_every"],
                                    "archive": f"b35/{archive.name}", "bytes": archive.stat().st_size})
                else:
                    print(json.dumps(summary), flush=True)
    DATA_VOLUME.commit()
    return {"episodes": len(jobs), "seconds": round(time.perf_counter() - started, 2), "gl": engines.gl,
            **({"results": results} if scan else {})}


def _scan(run: str, start: int, jobs: list[tuple[str, int, str, str]], part_catalog: dict[str, dict],
          steps: int, provenance: dict, require_gpu_egl: bool) -> dict:
    return _capture(run, start, jobs, steps, part_catalog, provenance, scan=True, require_gpu_egl=require_gpu_egl)


scan_cpu = app.function(name="scan_cpu", image=capture_image, cpu=CAPTURE_CPUS, memory=CAPTURE_MEMORY_MIB,
                        volumes={"/out": DATA_VOLUME}, timeout=900, max_containers=PERCEPTION_WORKERS)(_scan)
scan_l4 = app.function(name="scan_l4", image=capture_image, gpu="L4", cpu=CAPTURE_CPUS, memory=CAPTURE_MEMORY_MIB,
                       volumes={"/out": DATA_VOLUME}, timeout=900, max_containers=PERCEPTION_WORKERS)(_scan)


def _publish_dataset(root: Path, repo_name: str, message: str, volume_only: bool) -> dict:
    import urllib.error

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    from tools.datagen.hub import preflight_write, remove_stale_files
    from tools.hf_push import PushError, get_token, push

    output = {"volume_path": f"rc-data:/{root.name}", "published": False}
    if volume_only:
        return output
    try:
        api, token = HfApi(), get_token()
        preflight_write(api, f"{HF_ORG}/{repo_name}", token)
    except PushError as exc:
        if exc.code != 2:
            raise
        print(f"Skipping HF upload: {exc}", flush=True)
        return output
    except (urllib.error.HTTPError, HfHubHTTPError) as exc:
        status = exc.code if isinstance(exc, urllib.error.HTTPError) else exc.response.status_code
        if status != 403:
            raise
        return {**output, "hf_http_status": status}
    try:
        result = push("dataset", root, repo_name, message=message, board=False)
        result = remove_stale_files(api, result, root, token)
        return {**output, **result.as_dict(), "published": True}
    except (PushError, HfHubHTTPError) as exc:
        error = exc.__cause__ if isinstance(exc, PushError) else exc
        status = getattr(getattr(error, "response", None), "status_code", None)
        if status != 403:
            raise
        return {**output, "hf_http_status": status}


@app.function(image=export_image, cpu=2, memory=4096, secrets=PUBLISH_SECRETS, volumes={"/out": DATA_VOLUME},
              timeout=7200)
def publish_perception(run: str, episodes: list[dict], repo_name: str, provenance: dict,
                       volume_only: bool = False) -> dict:
    started = time.perf_counter()
    DATA_VOLUME.reload()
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
    (root / "README.md").write_text(perception_card(repo_name, stats, provenance))
    DATA_VOLUME.commit()
    volume_path = f"rc-data:/{run}"
    print(f"Committed {len(episodes)} perception episodes, index and card to {volume_path}", flush=True)
    publication = _publish_dataset(root, repo_name, f"Publish {len(episodes)} B35 perception episodes", volume_only)
    return {**stats, **publication, "seconds": round(time.perf_counter() - started, 2)}


@app.function(image=export_image, cpu=EXPORT_CPUS, memory=EXPORT_MEMORY_MIB,
              secrets=PUBLISH_SECRETS, volumes={"/out": DATA_VOLUME}, timeout=7200)
def publish(run: str, count: int, repo_name: str, provenance: dict, volume_only: bool = False,
            include_all: bool = False) -> dict:
    from tools.datagen.lerobot_export import add_episode_success, export_episode, make_writer
    from tools.datagen.verify_schema import REFERENCE, load_info, verify

    started = time.perf_counter()
    DATA_VOLUME.reload()
    destination = Path("/out") / run
    source = destination / "b35"
    archives = sorted(source.glob("*.tar"))
    if [p.stem for p in archives] != [f"{i:06d}" for i in range(count)]:
        raise ValueError("incomplete B35 archive sequence")
    with TemporaryDirectory() as scratch:
        root = Path(scratch) / "dataset"
        writer = make_writer(f"{HF_ORG}/{repo_name}", root)
        episodes = []
        exported = []
        try:
            for path in archives:
                with TemporaryDirectory() as episode_dir, tarfile.open(path) as archive:
                    archive.extractall(episode_dir, filter="data")
                    (directory,) = Path(episode_dir).iterdir()
                    meta, included = export_episode(writer, directory, include_all=include_all)
                    row = {**meta, "archive": f"b35/{path.name}", "episode_index": len(exported) if included else None}
                    episodes.append(row)
                    if included:
                        exported.append(row)
        finally:
            writer.finalize()
        if exported:
            if include_all:
                add_episode_success(root, [e["success"] for e in exported])
            print(verify(load_info(str(root / "meta/info.json")), load_info(REFERENCE)), flush=True)
        else:
            shutil.rmtree(root)
            root.mkdir()
        successes = [e for e in episodes if e["success"]]
        stats = {
            "episodes": len(episodes), "successes": len(successes),
            "lerobot_episodes": len(exported), "frames": sum(e["steps"] for e in exported),
            "include_all": include_all,
            "b35_jpegs": 3 * sum(e["steps"] + 2 for e in episodes),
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
        (root / "README.md").write_text(dataset_card(repo_name, stats, provenance))
        shutil.copytree(root, destination, dirs_exist_ok=True)
    DATA_VOLUME.commit()
    publication = _publish_dataset(destination, repo_name, f"Publish {count} B07 episodes", volume_only)
    return {**stats, **publication, "seconds": round(time.perf_counter() - started, 2)}


@app.local_entrypoint()
def main(task: str = "bolt_to_tray", seeds: str = "0-9", rooms: str = "all", profile: str = "public",
         repo_name: str = "datagen-smoke", episodes: int = 0, steps: int = MAX_STEPS, workers: int = 4,
         include_all: bool = False) -> None:
    from tools.datagen.rollout import sweep

    if not 1 <= steps <= MAX_STEPS or not 1 <= workers <= 4:
        raise ValueError(f"steps must be in [1, {MAX_STEPS}] and workers in [1, 4]")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", repo_name):
        raise ValueError("provide a bare HF dataset name, not an org or a path")
    jobs = sweep(task, seeds, rooms, profile, episodes)
    batch = (len(jobs) + workers - 1) // workers
    provenance = _provenance()
    part_catalog = load_catalog(ENGINE_SRC / "assets/fasteners/manifest.json")
    run = f"b20-{uuid4().hex}"
    print(f"Recording {len(jobs)} episodes into rc-data:/{run} from pack {provenance['pack_revision']}", flush=True)
    started = time.perf_counter()
    captures = list(capture.starmap((run, i, jobs[i:i + batch], profile, steps, part_catalog, provenance)
                                    for i in range(0, len(jobs), batch)))
    result = publish.remote(run, len(jobs), repo_name, provenance, VOLUME_ONLY, include_all)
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
    provenance = _provenance()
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
    print(f"Recording {len(jobs)} scans on {backend} into rc-data:/{run} from pack {provenance['pack_revision']}",
          flush=True)
    if benchmark:
        _scan_batches(run, jobs, part_catalog, backend, steps, provenance)
    elif background:
        call = perception_pipeline.spawn(
            run, jobs, part_catalog, backend, repo_name, provenance, steps, sorted(holdout), VOLUME_ONLY)
        print(f"Detached perception call: {call.object_id}", flush=True)
    else:
        print(json.dumps(perception_pipeline.remote(
            run, jobs, part_catalog, backend, repo_name, provenance, steps, sorted(holdout), VOLUME_ONLY)), flush=True)


def _scan_batches(run: str, jobs: list[tuple[str, int, str, str]], part_catalog: dict[str, dict],
                  backend: str, steps: int, provenance: dict) -> list[dict]:
    worker = scan_cpu if backend == "cpu" else scan_l4
    started = time.perf_counter()
    captures = list(worker.starmap((run, i, jobs[i:i + PERCEPTION_BATCH], part_catalog, steps, provenance,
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
                        backend: str, repo_name: str, provenance: dict, steps: int, holdout_rooms: list[str],
                        volume_only: bool = False) -> dict:
    started = time.perf_counter()
    results = _scan_batches(run, jobs, part_catalog, backend, steps, provenance)
    for episode in results:
        episode["split"] = "eval" if episode["room"] in holdout_rooms else "train"
    result = publish_perception.remote(run, results, repo_name, provenance, volume_only)
    summary = {**result, "wall_seconds": round(time.perf_counter() - started, 2)}
    print(json.dumps(summary), flush=True)
    return summary
