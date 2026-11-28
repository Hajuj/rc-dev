"""B16 learned fixture pose on Modal: record B35 step-0 episodes, train, evaluate, measure latency in v13.

    modal run -m tools.train.perception.fixture_modal::capture_all [--smoke]      # B35 tars -> rc-out:/b16-gt/
    modal run -m tools.train.perception.fixture_modal::train [--epochs 40]        # -> rc-out:/b16-runs/<run>/
    modal run -m tools.train.perception.fixture_modal::evaluate --run <run>       # learned vs B12 on held-out
    modal run -m tools.train.perception.fixture_modal::latency --run <run>        # p95 + memory in rc-policy:v13
    modal run -m tools.train.perception.fixture_modal::publish --run <run>        # hf_push to perception-fixture-v1

Episodes use the B35 recorder (`record_gt.record_episode`, 8 look steps, frames every 4) on B21 engines
(`EngineProcesses`, 4 per L4 container). Splits: `train` = seeds >= 1000 (public: 4 rooms; eval profile:
room by seed); `test` = held-out seeds 0-49 (public tasks x 4 rooms, the B12 set), tasks_extra seeds 0-4 x
4 rooms, eval profile seeds 0-19. `real_cell` training episodes are recorded but left out of training by
default (`--with-real-cell` adds them), so `real_cell` is a held-out room.
"""
from __future__ import annotations

import io
import json
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC, REPO_ROOT, EngineProcesses

app = modal.App("rc-b16-fixture", tags={"project": "b16-learned-fixture"})
DATA_VOLUME = modal.Volume.from_name("rc-data", create_if_missing=True)

GT_ROOT = "/data/b16-a4979fcf-20k/gt"
SURVEY_ROOT = "/data/b16-a4979fcf-20k/gt_survey"
RUNS_ROOT = "/data/b16-a4979fcf-20k/runs"
ENGINES_PER_CONTAINER = 3
EPISODE_STEPS = 1
FRAME_EVERY = 2
BATCH = 256
ROOMS = ("workshop", "office", "industrial_bay", "real_cell")
TRAIN_PUBLIC_SEEDS = range(1000, 1080)
TRAIN_EVAL_SEEDS = range(2000, 2360)
TEST_PUBLIC_SEEDS = range(0, 50)
TEST_EXTRA_SEEDS = range(0, 5)
TEST_EVAL_SEEDS = range(0, 20)
PUBLIC_TASKS = ("bolt_and_nut_to_fixture", "bolt_to_tray")

capture_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .uv_pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow==13.0.0", "opencv-python-headless==4.13.0.92")
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "PYTHONUNBUFFERED": "1",
        "RC_EMBODIMENT": "ur12e_robotiq_2f140",
        "PYTHONPATH": ENGINE_DIR,
        "OPENBLAS_NUM_THREADS": "1",
    })
    .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine", ignore=["**/__pycache__"])
    .add_local_python_source("policy", "tools")
    .add_local_file(REPO_ROOT / "policy/kinematics_model.xml", "/root/policy/kinematics_model.xml")
    .add_local_dir(REPO_ROOT / "tools/tasks_extra", "/root/tools/tasks_extra", ignore=["**/__pycache__"])
    .add_local_file(REPO_ROOT / "tools/eval/profiles/eval.json", "/root/tools/eval/profiles/eval.json")
)
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .uv_pip_install("torch==2.7.1", "torchvision==0.22.1", "numpy==2.2.6", "opencv-python-headless==4.13.0.92",
                    "safetensors==0.6.2", "huggingface_hub>=1.0,<2")
    .add_local_python_source("policy", "tools")
)


def _jobs() -> list[dict]:
    """Every planned episode: task, seed, room (None = drawn by seed), profile, split."""
    from tools.eval.packs import TASKS_EXTRA
    from tools.train.perception.record_gt import load_tasks

    public = sorted(load_tasks(ENGINE_SRC / "assets/tasks"))
    extra = sorted(load_tasks(TASKS_EXTRA))
    every = public + extra
    jobs = []
    for seed in TRAIN_PUBLIC_SEEDS:
        jobs += [dict(task=t, seed=seed, room=r, profile="public", split="train") for t in every for r in ROOMS]
    for seed in TRAIN_EVAL_SEEDS:
        jobs += [dict(task=t, seed=seed, room=None, profile="eval", split="train") for t in every]
    for seed in TEST_PUBLIC_SEEDS:
        jobs += [dict(task=t, seed=seed, room=r, profile="public", split="test") for t in public for r in ROOMS]
    for seed in TEST_EXTRA_SEEDS:
        jobs += [dict(task=t, seed=seed, room=r, profile="public", split="test") for t in extra for r in ROOMS]
    for seed in TEST_EVAL_SEEDS:
        jobs += [dict(task=t, seed=seed, room=None, profile="eval", split="test") for t in every]
    return jobs


def _archive(folder: Path, destination: Path) -> None:
    tmp = destination.with_suffix(".tmp")
    with tarfile.open(tmp, "w") as tar:
        tar.add(folder, arcname=folder.name)
    tmp.rename(destination)


@app.cls(image=capture_image, gpu=["L4", "A10G", "T4"], cpu=4, memory=16384, volumes={"/data": DATA_VOLUME},
         timeout=3600, max_containers=7, retries=2)
class CaptureWorker:
    @modal.enter()
    def start_engines(self) -> None:
        from tools.eval.packs import build_task_packs
        from tools.train.perception.record_gt import load_tasks

        self._scratch = TemporaryDirectory()
        self._root = Path(self._scratch.name)
        pack = build_task_packs(self._root / "packs", with_profile=True)
        self._tasks = load_tasks(Path(ENGINE_DIR) / "rc_engine/assets/tasks") | load_tasks(pack)
        self._engines = EngineProcesses(ENGINES_PER_CONTAINER, extra_args=("--task-packs", str(pack)),
                                        health_timeout_s=600.0, restarts=1)
        self._engines.__enter__()

    @modal.exit()
    def stop_engines(self) -> None:
        self._engines.__exit__(None, None, None)
        self._scratch.cleanup()

    @modal.method()
    def run_batch(self, start: int, jobs: list[dict]) -> dict:
        from policy.episode import TargetTracker
        from policy.kinematics import Kinematics
        from tools.train.perception.record_gt import record_episode

        DATA_VOLUME.reload()
        started = time.perf_counter()
        done, failed = 0, []

        def run(worker: int) -> list:
            tracker = TargetTracker(Kinematics())
            out = []
            for pos in range(worker, len(jobs), ENGINES_PER_CONTAINER):
                job = jobs[pos]
                index = job.get("index", start + pos)
                dest_dir = Path(GT_ROOT) / job["split"]
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / f"{index:06d}.tar"
                if dest.exists():
                    out.append(None)
                    continue
                work = self._root / f"w{worker}_{start}"
                work.mkdir(exist_ok=True)
                try:
                    rec = record_episode(self._engines.urls[worker], work, self._tasks[job["task"]], job["seed"],
                                         job["profile"], job["room"], EPISODE_STEPS, FRAME_EVERY, tracker)
                    folder = work / rec["episode"]
                    _archive(folder, dest)
                    shutil.rmtree(folder)
                    out.append(None)
                except Exception as exc:  # noqa: BLE001 - keep the batch going, report the failure
                    out.append({**job, "index": index, "error": f"{type(exc).__name__}: {exc}"[:300]})
            return out

        with ThreadPoolExecutor(ENGINES_PER_CONTAINER) as pool:
            for result in pool.map(run, range(ENGINES_PER_CONTAINER)):
                for item in result:
                    if item is None:
                        done += 1
                    else:
                        failed.append(item)
        DATA_VOLUME.commit()
        return {"start": start, "done": done, "failed": failed, "seconds": round(time.perf_counter() - started, 1)}


@app.local_entrypoint()
def capture_all(smoke: bool = False, backend: str = "gpu") -> None:
    pack = (ENGINE_SRC.parents[1] / "PUBLISHED_FROM").read_text().strip()
    if not pack.startswith("a4979fcf"):
        raise SystemExit(f"needs the a4979fcf pack, got {pack}")
    jobs = [{**j, "index": idx} for idx, j in enumerate(_jobs())]
    if smoke:
        jobs = [j for j in jobs if j["split"] == "test"][:8]
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j["split"]] = counts.get(j["split"], 0) + 1
    print(f"capturing {len(jobs)} episodes {counts} from pack {pack} on {backend}", flush=True)
    started = time.perf_counter()
    worker = CaptureWorker().run_batch
    failed, done = [], 0
    for result in worker.starmap((i, jobs[i:i + BATCH]) for i in range(0, len(jobs), BATCH)):
        done += result["done"]
        failed += result["failed"]
        print(json.dumps({k: v for k, v in result.items() if k != "failed"} | {"failed": len(result["failed"])}),
              flush=True)
    print(json.dumps({"done": done, "failed": len(failed), "wall_s": round(time.perf_counter() - started, 1),
                      "first_failures": failed[:5]}), flush=True)


@app.cls(image=capture_image, gpu=["L40S", "L4", "A10G"], cpu=4, memory=16384, volumes={"/data": DATA_VOLUME},
         timeout=3600, max_containers=6, retries=2)
class SurveyCaptureWorker:
    """Multi-pose wrist survey capture (steps 0, 4, 8, 12) covering HOME_Q + B24-style safe survey poses."""

    @modal.enter()
    def start_engines(self) -> None:
        from tools.eval.packs import build_task_packs
        from tools.train.perception.record_gt import load_tasks

        self._scratch = TemporaryDirectory()
        self._root = Path(self._scratch.name)
        pack = build_task_packs(self._root / "packs", with_profile=True)
        self._tasks = load_tasks(Path(ENGINE_DIR) / "rc_engine/assets/tasks") | load_tasks(pack)
        self._engines = EngineProcesses(ENGINES_PER_CONTAINER, extra_args=("--task-packs", str(pack)),
                                        health_timeout_s=600.0, restarts=1)
        self._engines.__enter__()

    @modal.exit()
    def stop_engines(self) -> None:
        self._engines.__exit__(None, None, None)
        self._scratch.cleanup()

    @modal.method()
    def run_batch(self, start: int, jobs: list[dict]) -> dict:
        from policy.episode import TargetTracker
        from policy.kinematics import Kinematics
        from policy.safety import joint_delta
        from tools.train.perception.record_gt import record_episode

        DATA_VOLUME.reload()
        started = time.perf_counter()
        done, failed = 0, []

        # Safe survey trajectory: stays well inside SafetyBox, J1/J3 limits, and <= 0.6 m/s flange speed.
        # Steps 0..3: pan J1 +0.035/step, pitch J2 +0.02/step; steps 4..7: lower slightly / pan back; steps 8..11: opposite sweep.
        def survey_action(obs: dict) -> dict:
            step = int(obs["step"])
            if step < 4:
                dq = [0.035, 0.02, -0.02, 0.015, 0.0, 0.0]
            elif step < 8:
                dq = [-0.045, 0.015, -0.015, 0.01, 0.0, 0.0]
            else:
                dq = [-0.03, -0.02, 0.02, -0.015, 0.0, 0.0]
            return joint_delta(dq, 1.0)

        def run(worker: int) -> list:
            tracker = TargetTracker(Kinematics())
            out = []
            for index in range(start + worker, start + len(jobs), ENGINES_PER_CONTAINER):
                job = jobs[index - start]
                dest_dir = Path(SURVEY_ROOT) / job["split"]
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / f"{index:06d}.tar"
                if dest.exists():
                    out.append(None)
                    continue
                work = self._root / f"sw{worker}_{start}"
                work.mkdir(exist_ok=True)
                try:
                    rec = record_episode(self._engines.urls[worker], work, self._tasks[job["task"]], job["seed"],
                                         job["profile"], job["room"], max_steps=13, frame_every=4,
                                         tracker=tracker, action_source=survey_action)
                    folder = work / rec["episode"]
                    _archive(folder, dest)
                    shutil.rmtree(folder)
                    out.append(None)
                except Exception as exc:  # noqa: BLE001
                    out.append({**job, "index": index, "error": f"{type(exc).__name__}: {exc}"[:300]})
            return out

        with ThreadPoolExecutor(ENGINES_PER_CONTAINER) as pool:
            for result in pool.map(run, range(ENGINES_PER_CONTAINER)):
                for item in result:
                    if item is None:
                        done += 1
                    else:
                        failed.append(item)
        DATA_VOLUME.commit()
        return {"start": start, "done": done, "failed": failed, "seconds": round(time.perf_counter() - started, 1)}


@app.local_entrypoint()
def capture_survey() -> None:
    """Capture 2,480 multi-pose survey episodes (x4 wrist poses = 9,920 renders) on 6 GPUs."""
    from tools.eval.packs import TASKS_EXTRA
    from tools.train.perception.record_gt import load_tasks

    pack = (ENGINE_SRC.parents[1] / "PUBLISHED_FROM").read_text().strip()
    if not pack.startswith("a4979fcf"):
        raise SystemExit(f"needs the a4979fcf pack, got {pack}")
    public = sorted(load_tasks(ENGINE_SRC / "assets/tasks"))
    extra = sorted(load_tasks(TASKS_EXTRA))
    every = public + extra
    jobs = []
    # 60 eval-profile seeds x 31 tasks = 1,860 train episodes (7,440 wrist renders across 4 rooms + ±35 deg yaw)
    for seed in range(3000, 3060):
        jobs += [dict(task=t, seed=seed, room=None, profile="eval", split="train") for t in every]
    # 5 public seeds x 31 tasks x 4 rooms = 620 train episodes (2,480 wrist renders)
    for seed in range(3100, 3105):
        jobs += [dict(task=t, seed=seed, room=r, profile="public", split="train") for t in every for r in ROOMS]
    # 200 held-out eval-profile survey test episodes (800 wrist renders)
    for seed in range(100, 120):
        jobs += [dict(task=t, seed=seed, room=None, profile="eval", split="test") for t in public]
    print(f"capturing {len(jobs)} survey episodes (x4 poses = {len(jobs) * 4} wrist renders) on 6 GPUs", flush=True)
    started = time.perf_counter()
    worker = SurveyCaptureWorker().run_batch
    failed, done = [], 0
    for result in worker.starmap((i, jobs[i:i + 128]) for i in range(0, len(jobs), 128)):
        done += result["done"]
        failed += result["failed"]
        print(json.dumps({k: v for k, v in result.items() if k != "failed"} | {"failed": len(result["failed"])}),
              flush=True)
    print(json.dumps({"done": done, "failed": len(failed), "wall_s": round(time.perf_counter() - started, 1),
                      "first_failures": failed[:5]}), flush=True)


# ------------------------------------------------------------------ training / eval


@app.function(image=train_image, gpu="H100", cpu=16, memory=65536,
              volumes={"/data": DATA_VOLUME}, timeout=6 * 3600)
def train_remote(run: str, epochs: int, with_real_cell: bool, input_w: int, input_h: int, batch: int,
                 lr: float, gt_root: str = GT_ROOT) -> dict:
    from tools.train.perception.train_fixture import TrainConfig, train

    DATA_VOLUME.reload()
    cfg = TrainConfig(gt_root=Path(gt_root), out_dir=Path(RUNS_ROOT) / run, epochs=epochs,
                      with_real_cell=with_real_cell, input_w=input_w, input_h=input_h, batch=batch, lr=lr,
                      cache_dir=Path("/tmp/b16-cache"), commit=DATA_VOLUME.commit)
    result = train(cfg)
    DATA_VOLUME.commit()
    return result


@app.local_entrypoint()
def train(run: str = "", epochs: int = 50, with_real_cell: bool = False, input_w: int = 480, input_h: int = 270,
          batch: int = 64, lr: float = 1e-3, survey: bool = False) -> None:
    run = run or time.strftime("%H%M") + ("-rc" if with_real_cell else "")
    gt_root = SURVEY_ROOT if survey else GT_ROOT
    print(f"training run {run} ({input_w}x{input_h}, {epochs} epochs, with_real_cell={with_real_cell}, gt={gt_root})",
          flush=True)
    print(json.dumps(train_remote.remote(run, epochs, with_real_cell, input_w, input_h, batch, lr, gt_root), indent=1))


@app.function(image=train_image, gpu=["L4", "A10G", "T4"], cpu=8, memory=16384,
              volumes={"/data": DATA_VOLUME}, timeout=3600)
def evaluate_remote(run: str, device: str) -> dict:
    from tools.train.perception.eval_learned_fixture import evaluate_split, latency_probe

    DATA_VOLUME.reload()
    out = Path(RUNS_ROOT) / run
    summary = evaluate_split(Path(GT_ROOT) / "test", out / "export", device=device, out_dir=out / f"eval-{device}")
    summary["latency_probe"] = latency_probe(out / "export", Path(GT_ROOT) / "test", n_iters=100)
    (out / f"eval-{device}" / "summary.json").write_text(json.dumps(summary, indent=1))
    DATA_VOLUME.commit()
    return summary


@app.local_entrypoint()
def evaluate(run: str, device: str = "cuda") -> None:
    print(json.dumps(evaluate_remote.remote(run, device), indent=1))


def _read_member(tar: tarfile.TarFile, name: str) -> bytes:
    member = tar.extractfile(name)
    if member is None:
        raise KeyError(name)
    return member.read()


def read_tar_episode(path: Path) -> tuple[dict, list[dict], dict[str, bytes]]:
    """meta, steps and every frames/wrist JPEG (by step name) from one B35 episode tar."""
    with tarfile.open(path) as tar:
        names = tar.getnames()
        root = names[0].split("/")[0]
        meta = json.loads(_read_member(tar, f"{root}/meta.json"))
        steps = [json.loads(line) for line in io.BytesIO(_read_member(tar, f"{root}/steps.jsonl"))]
        frames = {Path(n).stem: _read_member(tar, n) for n in names
                  if n.startswith(f"{root}/frames/wrist/") and n.endswith(".jpg")}
    return meta, steps, frames

