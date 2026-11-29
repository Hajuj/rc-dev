"""Modal datagen for wrist-camera in-hand bolt pose labels (a4979fcf).

    modal run tools/datagen/wrist_inhand_modal.py --mode capture --seeds 0-49 [--smoke]
    modal run tools/datagen/wrist_inhand_modal.py --mode package

`prepare_weights` is called automatically by capture. One local entrypoint selects the mode because Modal
re-imports multi-entrypoint modules and then rejects duplicate local entrypoint names.

Every capture shard writes frames and JSONL rows to the rc-wrist-inhand volume.  `package` makes parquet shards,
publishes the private HF dataset JobSeekers/rc-wrist-inhand-v1, and prints its revision for BOARD.md.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC, REPO_ROOT, EngineProcesses
from tools.eval.shards import parse_seeds, shard_jobs
from tools.modal_common import HF_SECRET
from tools.run_meta import app_tags, max_gpus

app = modal.App("rc-wrist-inhand", tags=app_tags("wrist-inhand"))
DATA_VOLUME = modal.Volume.from_name("rc-wrist-inhand", create_if_missing=True)
RUN_ROOT = "/out/wrist-inhand-v1"
WEIGHTS_REPO = "JobSeekers/rc-policy-weights"
WEIGHTS_REVISION = "c5bf1347983bb2f64cca7b5d9370902bb5440f25"
WEIGHTS_ROOT = f"{RUN_ROOT}/weights/{WEIGHTS_REPO.replace('/', '__')}@{WEIGHTS_REVISION}"
REQUIRED_PACK = "a4979fcf"
REQUIRED_PACK_REVISION = "a4979fcf6edbb147c6e76ac9f7c1f22112e00589"
TASKS = (
    "ex_bolt_m16_to_hole",
    "ex_bolt_m24_to_hole",
    "ex_bolt_m30_to_hole",
    "ex_longer_bolt_to_hole",
    "ex_two_bolts_any_order",
    "ex_bolt_through_washer",
    "bolt_and_nut_to_fixture",
)
PROFILES = ("public", "eval")
ENGINES_PER_CONTAINER = 2

from tools.datagen.wrist_inhand_package import _load_rows, write_parquet

# L4 first; L40S is a fallback when L4 capacity queues. The local entrypoint's budget check is a planning cap.
CAPTURE_GPUS = [g.strip() for g in os.environ.get("RC_WRIST_GPUS", "L4,L40S").split(",") if g.strip()]
MAX_CAPTURE_CONTAINERS = int(os.environ.get("RC_WRIST_MAX_CONTAINERS") or max_gpus(10))

capture_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .uv_pip_install(
        "mujoco==4.0.1", "numpy==2.2.6", "pillow==13.0.0", "opencv-contrib-python-headless==4.13.0.92",
        "scipy==1.18.1", "torch==2.14.1", "torchvision==0.29.1", "safetensors==0.8.0",
        "huggingface_hub>=1.0,<2",
    )
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "PYTHONUNBUFFERED": "1",
        "RC_EMBODIMENT": "ur12e_robotiq_2f140",
        "PYTHONPATH": ENGINE_DIR,
        "OPENBLAS_NUM_THREADS": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    })
    .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine", ignore=["**/__pycache__"])
    .add_local_python_source("policy", "tools")
    .add_local_dir(REPO_ROOT / "rc_sdk" / "rc_sdk", "/root/rc_sdk", ignore=["**/__pycache__"])
    .add_local_file(REPO_ROOT / "policy/kinematics_model.xml", "/root/policy/kinematics_model.xml")
    .add_local_dir(REPO_ROOT / "tools/tasks_extra", "/root/tools/tasks_extra", ignore=["**/__pycache__"])
    .add_local_file(REPO_ROOT / "tools/eval/profiles/eval.json", "/root/tools/eval/profiles/eval.json")
)

package_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("pyarrow==21.0.0", "huggingface_hub>=1.0,<2", "numpy==2.2.6")
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_python_source("policy", "tools")
)


def _check_pack() -> str:
    revision = (ENGINE_SRC.parents[1] / "PUBLISHED_FROM").read_text().strip()
    if not revision.startswith(REQUIRED_PACK):
        raise SystemExit(f"wrist-inhand datagen needs the {REQUIRED_PACK} pack, got {revision}")
    return revision


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001 - provenance fallback only
        return "unknown"


@app.function(image=package_image, cpu=1.0, memory=4096, timeout=3600, volumes={"/out": DATA_VOLUME},
              secrets=[HF_SECRET])
def prepare_weights() -> dict[str, str]:
    """Cache the exact policy weights once in this workspace's volume."""
    from huggingface_hub import HfApi, snapshot_download

    root = Path(WEIGHTS_ROOT)
    done = root.parent / (root.name + ".done")
    DATA_VOLUME.reload()
    if not done.exists():
        root.mkdir(parents=True, exist_ok=True)
        sha = HfApi().model_info(WEIGHTS_REPO, revision=WEIGHTS_REVISION).sha
        if sha != WEIGHTS_REVISION:
            raise RuntimeError(f"weights revision resolves to {sha}, expected {WEIGHTS_REVISION}")
        snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION, local_dir=str(root), ignore_patterns=[".cache/*"])
        shutil.rmtree(root / ".cache", ignore_errors=True)
        done.write_text(sha + "\n")
    DATA_VOLUME.commit()
    return {"weights": str(root), "revision": WEIGHTS_REVISION}


def _write_rows(out_root: Path, lane: int, batch: int, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    meta = out_root / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    path = meta / f"batch-{batch:04d}-lane{lane}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


@app.cls(image=capture_image, gpu=CAPTURE_GPUS, cpu=6.0, memory=32768, timeout=4 * 3600,
         max_containers=MAX_CAPTURE_CONTAINERS, volumes={"/out": DATA_VOLUME}, retries=1)
class CaptureWorker:
    @modal.enter()
    def start_engines(self) -> None:
        from tools.eval.packs import build_task_packs

        self._scratch = TemporaryDirectory()
        scratch = Path(self._scratch.name)
        packs = build_task_packs(scratch / "packs", with_profile=True)
        tasks = ",".join(TASKS)
        self._engines = EngineProcesses(ENGINES_PER_CONTAINER, extra_args=("--task-packs", str(packs), "--tasks", tasks),
                                        log_dir=scratch, health_timeout_s=600.0, restarts=1)
        self._engines.__enter__()

    @modal.exit()
    def stop_engines(self) -> None:
        self._engines.__exit__(None, None, None)
        self._scratch.cleanup()

    @modal.method()
    def run_batch(self, batch: int, jobs: list[dict[str, Any]], extra_captures: int) -> dict[str, Any]:
        from policy.kinematics import Kinematics
        from policy.learned.scene_policy import ScenePolicy
        from tools.datagen.wrist_inhand import capture_episode, install_capture_wrapper

        os.environ["RC_WEIGHTS_DIR"] = WEIGHTS_ROOT
        install_capture_wrapper()
        DATA_VOLUME.reload()
        out_root = Path(RUN_ROOT)
        started = time.perf_counter()

        def run_lane(lane: int) -> dict[str, Any]:
            policy = ScenePolicy()
            policy.load()
            kin = Kinematics()
            successes: list[dict[str, Any]] = []
            failures: list[dict[str, Any]] = []
            rows_since_commit = 0
            for pos in range(lane, len(jobs), ENGINES_PER_CONTAINER):
                job = jobs[pos]
                try:
                    result = capture_episode(self._engines.urls[lane], job["task"], job["seed"], job["profile"],
                                             policy, kin, out_root, extra_captures=extra_captures)
                    rows = result.pop("rows")
                    for row in rows:
                        row["batch"] = batch
                    _write_rows(out_root, lane, batch, rows)
                    rows_since_commit += len(rows)
                    successes.append(result)
                except Exception as exc:  # noqa: BLE001 - one failed episode must not lose the batch
                    failures.append({**job, "error": f"{type(exc).__name__}: {exc}"[:500]})
                if rows_since_commit >= 100:
                    DATA_VOLUME.commit()
                    rows_since_commit = 0
            return {"successes": successes, "failures": failures}

        with ThreadPoolExecutor(max_workers=ENGINES_PER_CONTAINER) as pool:
            lanes = list(pool.map(run_lane, range(ENGINES_PER_CONTAINER)))
        DATA_VOLUME.commit()
        successes = [item for lane in lanes for item in lane["successes"]]
        failures = [item for lane in lanes for item in lane["failures"]]
        return {
            "batch": batch,
            "episodes": len(successes),
            "frames": sum(item["frames"] for item in successes),
            "failures": failures,
            "seconds": round(time.perf_counter() - started, 1),
            "renderer": self._engines.gl,
        }


def _jobs(seeds: list[int]) -> list[tuple[str, int]]:
    # Task-major and unique: profiles are expanded at capture time rather than conflated with seeds.
    return [(task, seed) for task in TASKS for seed in seeds]


def _capture_impl(seeds: str = "0-49", smoke: bool = False, extra_captures: int = 4, shard_size: int = 70,
            budget_usd: float = 15.0) -> None:
    pack = _check_pack()
    seed_list = parse_seeds(seeds)
    base_jobs = _jobs(seed_list)
    jobs = [{"task": task, "seed": seed, "profile": profile}
            for task, seed in base_jobs for profile in PROFILES]
    if smoke:
        jobs = jobs[:4]
        shard_size = 4
    # The eval episodes stop at the first insert, so they are cheaper than full eval episodes; use the eval cost
    # ceiling anyway.  The user cap is $15 and the default seed range stays well below it.
    from tools.eval.shards import planned_cost_usd
    planned = planned_cost_usd(len(jobs))
    if planned > budget_usd:
        raise SystemExit(f"planned ${planned:.2f} for {len(jobs)} episodes is over the ${budget_usd:.2f} cap")
    print(f"[wrist-inhand] pack {pack}, {len(jobs)} episodes, planning ceiling ${planned:.2f}; "
          f"{len(TASKS)} tasks x {len(seed_list)} seeds x 2 profiles", flush=True)
    prepare_weights.remote()
    shards = [jobs[i:i + shard_size] for i in range(0, len(jobs), shard_size)]
    totals = {"episodes": 0, "frames": 0, "failures": []}
    started = time.perf_counter()
    worker = CaptureWorker().run_batch
    for result in worker.starmap(((i, shard, extra_captures) for i, shard in enumerate(shards)), order_outputs=False,
                                 return_exceptions=True):
        if isinstance(result, BaseException):
            totals["failures"].append({"error": f"shard failed: {result!r}"[:500]})
            continue
        totals["episodes"] += result["episodes"]
        totals["frames"] += result["frames"]
        totals["failures"] += result["failures"]
        print(f"[wrist-inhand] batch {result['batch']}: {result['episodes']} episodes, {result['frames']} frames, "
              f"{len(result['failures'])} failures in {result['seconds']} s; total {totals['frames']} frames",
              flush=True)
    print(json.dumps({"episodes": totals["episodes"], "frames": totals["frames"],
                      "failures": len(totals["failures"]), "first_failures": totals["failures"][:8],
                      "wall_s": round(time.perf_counter() - started, 1)}, indent=1), flush=True)


@app.function(image=package_image, cpu=1.0, memory=4096, timeout=3600, volumes={"/out": DATA_VOLUME},
              secrets=[HF_SECRET])
def prepare_weights() -> dict[str, str]:
    """Cache the exact policy weights once in this workspace's volume."""
    from huggingface_hub import HfApi, snapshot_download

    root = Path(WEIGHTS_ROOT)
    done = root.parent / (root.name + ".done")
    DATA_VOLUME.reload()
    if not done.exists():
        root.mkdir(parents=True, exist_ok=True)
        sha = HfApi().model_info(WEIGHTS_REPO, revision=WEIGHTS_REVISION).sha
        if sha != WEIGHTS_REVISION:
            raise RuntimeError(f"weights revision resolves to {sha}, expected {WEIGHTS_REVISION}")
        snapshot_download(WEIGHTS_REPO, revision=WEIGHTS_REVISION, local_dir=str(root), ignore_patterns=[".cache/*"])
        shutil.rmtree(root / ".cache", ignore_errors=True)
        done.write_text(sha + "\n")
    DATA_VOLUME.commit()
    return {"weights": str(root), "revision": WEIGHTS_REVISION}


def _write_rows(out_root: Path, lane: int, batch: int, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    meta = out_root / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    path = meta / f"batch-{batch:04d}-lane{lane}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")


@app.cls(image=capture_image, gpu=CAPTURE_GPUS, cpu=6.0, memory=32768, timeout=4 * 3600,
         max_containers=MAX_CAPTURE_CONTAINERS, volumes={"/out": DATA_VOLUME}, retries=1)
class CaptureWorker:
    @modal.enter()
    def start_engines(self) -> None:
        from tools.eval.packs import build_task_packs

        self._scratch = TemporaryDirectory()
        scratch = Path(self._scratch.name)
        packs = build_task_packs(scratch / "packs", with_profile=True)
        tasks = ",".join(TASKS)
        self._engines = EngineProcesses(ENGINES_PER_CONTAINER, extra_args=("--task-packs", str(packs), "--tasks", tasks),
                                        log_dir=scratch, health_timeout_s=600.0, restarts=1)
        self._engines.__enter__()

    @modal.exit()
    def stop_engines(self) -> None:
        self._engines.__exit__(None, None, None)
        self._scratch.cleanup()

    @modal.method()
    def run_batch(self, batch: int, jobs: list[dict[str, Any]], extra_captures: int) -> dict[str, Any]:
        from policy.kinematics import Kinematics
        from policy.learned.scene_policy import ScenePolicy
        from tools.datagen.wrist_inhand import capture_episode, install_capture_wrapper

        os.environ["RC_WEIGHTS_DIR"] = WEIGHTS_ROOT
        install_capture_wrapper()
        DATA_VOLUME.reload()
        out_root = Path(RUN_ROOT)
        started = time.perf_counter()

        def run_lane(lane: int) -> dict[str, Any]:
            policy = ScenePolicy()
            policy.load()
            kin = Kinematics()
            successes: list[dict[str, Any]] = []
            failures: list[dict[str, Any]] = []
            rows_since_commit = 0
            for pos in range(lane, len(jobs), ENGINES_PER_CONTAINER):
                job = jobs[pos]
                try:
                    result = capture_episode(self._engines.urls[lane], job["task"], job["seed"], job["profile"],
                                             policy, kin, out_root, extra_captures=extra_captures)
                    rows = result.pop("rows")
                    for row in rows:
                        row["batch"] = batch
                    _write_rows(out_root, lane, batch, rows)
                    rows_since_commit += len(rows)
                    successes.append(result)
                except Exception as exc:  # noqa: BLE001 - one failed episode must not lose the batch
                    failures.append({**job, "error": f"{type(exc).__name__}: {exc}"[:500]})
                if rows_since_commit >= 100:
                    DATA_VOLUME.commit()
                    rows_since_commit = 0
            return {"successes": successes, "failures": failures}

        with ThreadPoolExecutor(max_workers=ENGINES_PER_CONTAINER) as pool:
            lanes = list(pool.map(run_lane, range(ENGINES_PER_CONTAINER)))
        DATA_VOLUME.commit()
        successes = [item for lane in lanes for item in lane["successes"]]
        failures = [item for lane in lanes for item in lane["failures"]]
        return {
            "batch": batch,
            "episodes": len(successes),
            "frames": sum(item["frames"] for item in successes),
            "failures": failures,
            "seconds": round(time.perf_counter() - started, 1),
            "renderer": self._engines.gl,
        }


def _jobs(seeds: list[int]) -> list[tuple[str, int]]:
    # Task-major and unique: profiles are expanded at capture time rather than conflated with seeds.
    return [(task, seed) for task in TASKS for seed in seeds]


@app.local_entrypoint()
def capture(seeds: str = "0-49", smoke: bool = False, extra_captures: int = 4, shard_size: int = 70,
            budget_usd: float = 15.0) -> None:
    pack = _check_pack()
    seed_list = parse_seeds(seeds)
    base_jobs = _jobs(seed_list)
    jobs = [{"task": task, "seed": seed, "profile": profile}
            for task, seed in base_jobs for profile in PROFILES]
    if smoke:
        jobs = jobs[:4]
        shard_size = 4
    # The eval episodes stop at the first insert, so they are cheaper than full eval episodes; use the eval cost
    # ceiling anyway.  The user cap is $15 and the default seed range stays well below it.
    from tools.eval.shards import planned_cost_usd
    planned = planned_cost_usd(len(jobs))
    if planned > budget_usd:
        raise SystemExit(f"planned ${planned:.2f} for {len(jobs)} episodes is over the ${budget_usd:.2f} cap")
    print(f"[wrist-inhand] pack {pack}, {len(jobs)} episodes, planning ceiling ${planned:.2f}; "
          f"{len(TASKS)} tasks x {len(seed_list)} seeds x 2 profiles", flush=True)
    prepare_weights.remote()
    shards = [jobs[i:i + shard_size] for i in range(0, len(jobs), shard_size)]
    totals = {"episodes": 0, "frames": 0, "failures": []}
    started = time.perf_counter()
    worker = CaptureWorker().run_batch
    for result in worker.starmap(((i, shard, extra_captures) for i, shard in enumerate(shards)), order_outputs=False,
                                 return_exceptions=True):
        if isinstance(result, BaseException):
            totals["failures"].append({"error": f"shard failed: {result!r}"[:500]})
            continue
        totals["episodes"] += result["episodes"]
        totals["frames"] += result["frames"]
        totals["failures"] += result["failures"]
        print(f"[wrist-inhand] batch {result['batch']}: {result['episodes']} episodes, {result['frames']} frames, "
              f"{len(result['failures'])} failures in {result['seconds']} s; total {totals['frames']} frames",
              flush=True)
    print(json.dumps({"episodes": totals["episodes"], "frames": totals["frames"],
                      "failures": len(totals["failures"]), "first_failures": totals["failures"][:8],
                      "wall_s": round(time.perf_counter() - started, 1)}, indent=1), flush=True)


@app.function(image=package_image, cpu=2.0, memory=16384, timeout=3600, volumes={"/out": DATA_VOLUME},
              secrets=[HF_SECRET])
def package_dataset(message: str = "wrist in-hand bolt pose labels v1") -> dict[str, Any]:
    """Validate, parquet-pack and privately publish the volume contents."""
    from tools.hf_push import push

    DATA_VOLUME.reload()
    root = Path(RUN_ROOT)
    rows = _load_rows(root)
    if len(rows) < 2000:
        raise RuntimeError(f"need at least 2,000 labelled frames; volume has {len(rows)}")
    missing = [row["image_path"] for row in rows if not (root / row["image_path"]).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} frame files missing, first {missing[:3]}")
    tilted = sum(row["grasp_type"] == "tilted" for row in rows)
    top_down = len(rows) - tilted
    if not tilted or not top_down:
        raise RuntimeError(f"need both top-down and tilted grasps, got top_down={top_down}, tilted={tilted}")

    stage = Path("/tmp/rc-wrist-inhand-dataset")
    shutil.rmtree(stage, ignore_errors=True)
    (stage / "data").mkdir(parents=True)
    files = write_parquet(rows, root, stage / "data")
    provenance = {
        "pack_revision": REQUIRED_PACK_REVISION,
        "policy_commit": _git_sha(),
        "weights": f"{WEIGHTS_REPO}@{WEIGHTS_REVISION}",
        "frames": len(rows),
        "episodes": len({(row["task"], row["profile"], row["seed"]) for row in rows}),
        "top_down_frames": top_down,
        "tilted_frames": tilted,
        "tasks": sorted({row["task"] for row in rows}),
        "profiles": sorted({row["profile"] for row in rows}),
        "seed_range": [min(row["seed"] for row in rows), max(row["seed"] for row in rows)],
    }
    (stage / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    (stage / "README.md").write_text(f"""---
license: other
private: true
---

# rc-wrist-inhand-v1

Wrist-camera crops/frames of bolts held in the Robotiq gripper at ScenePolicy's first insertion plan, plus
small held-still wrist perturbations. Labels are the ground-truth bolt tip position and bolt axis in the TCP frame.

{json.dumps(provenance, indent=1)}

Each parquet row has the original wrist JPEG bytes in `image`, the full capture metadata in `metadata_json`, and
typed pose/label columns. Positions are metres in the robot base frame except `*_tcp` labels, which are metres in
the TCP frame. `gt_axis_tcp` points along the bolt body +x axis (towards the head).
""")
    # Keep the parquet in the volume as training input independent of the HF upload.
    volume_parquet = root / "parquet"
    shutil.rmtree(volume_parquet, ignore_errors=True)
    shutil.copytree(stage / "data", volume_parquet)
    shutil.copy2(stage / "provenance.json", root / "dataset-provenance.json")
    DATA_VOLUME.commit()

    result = push("dataset", stage, "rc-wrist-inhand-v1", message=message, private=True, board=False,
                  what=f"wrist in-hand bolt pose labels, {len(rows)} frames",
                  delete_patterns=["data/*.parquet"])
    return {**result.as_dict(), "frames": len(rows), "top_down_frames": top_down, "tilted_frames": tilted,
            "provenance": provenance, "parquet_files": files}


@app.local_entrypoint()
def main(mode: str = "capture", seeds: str = "0-49", smoke: bool = False, extra_captures: int = 4,
         shard_size: int = 70, budget_usd: float = 15.0,
         message: str = "wrist in-hand bolt pose labels v1") -> None:
    if mode == "capture":
        _capture_impl(seeds=seeds, smoke=smoke, extra_captures=extra_captures, shard_size=shard_size,
                      budget_usd=budget_usd)
    elif mode == "package":
        result = package_dataset.remote(message)
        print(json.dumps(result, indent=1), flush=True)
    else:
        raise SystemExit(f"mode must be capture or package, got {mode!r}")
