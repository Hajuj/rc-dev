"""Run B32 using bounded render-off CPU batches on Modal."""
from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

try:
    import modal
except ImportError as exc:
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

try:
    from tools.run_meta import app_tags, max_gpus, record_run
except ImportError:
    def app_tags(name: str) -> dict[str, str]:
        return {}

    def max_gpus(default: int) -> int:
        raw = os.environ.get("RC_MODAL_MAX_GPUS", "").strip()
        return int(raw) if raw else default

    def record_run(*args, **kwargs) -> None:
        pass

from tools.eval.packs import REPO_ROOT
from tools.tune.rollout import Batch, Job, pack_dir
from tools.tune.rollout import evaluate as evaluate_batch
from tools.tune.search import SearchSpec, jobs_for, tune
from policy.config import DEFAULT_PARAMS

APP = "rc-b32-tune"
TIMEOUT_S = 120
MAX_WORKERS = 64
CONTAINER_LIMIT = max_gpus(MAX_WORKERS)
MEMORY_MIB = 2048
# Rounded up from workspace rates ($0.0473 / core-hour + $0.008 / GiB-hour).
PLANNED_HOURLY_RATE = 0.10
OVERHEAD_S_PER_JOB = 60
IMAGE_ALLOWANCE_USD = 1.0

worker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0")
    .env({
        "RC_EMBODIMENT": "ur12e_robotiq_2f140",
        "PYTHONPATH": "/opt/rc-pack/engine",
        "RC_PACK_DIR": "/opt/rc-pack",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })
    .add_local_dir(pack_dir() / "engine" / "rc_engine", "/opt/rc-pack/engine/rc_engine",
                   ignore=["**/__pycache__"])
    .add_local_dir(REPO_ROOT / "policy", "/root/policy", ignore=["**/__pycache__"])
    .add_local_dir(REPO_ROOT / "tools", "/root/tools", ignore=["**/__pycache__"])
)
app = modal.App(APP, tags=app_tags(APP))


@app.function(image=worker_image, cpu=1, memory=MEMORY_MIB, max_containers=CONTAINER_LIMIT,
              scaledown_window=2, timeout=TIMEOUT_S, retries=0, include_source=False)
def evaluate(job: Job) -> Batch:
    return evaluate_batch(job)


@app.local_entrypoint()
def run(
    out: str, tasks: str = "all", train_start: int = 0, train_count: int = 2,
    held_out_start: int = 10000, held_out_count: int = 3, iterations: int = 2,
    population: int = 4, elite: int = 2, optimizer_seed: int = 32, budget_usd: float = 10,
) -> None:
    spec = SearchSpec(tasks, train_start, train_count, held_out_start, held_out_count,
                      iterations, population, elite, optimizer_seed)
    train, held_out = spec.splits()
    train_batches = len(jobs_for(DEFAULT_PARAMS, train))
    held_out_batches = 2 * len(jobs_for(DEFAULT_PARAMS, held_out))
    batches = train_batches * (1 + iterations * population) + held_out_batches
    planned_max = IMAGE_ALLOWANCE_USD + batches * (
        TIMEOUT_S + OVERHEAD_S_PER_JOB
    ) * PLANNED_HOURLY_RATE / 3600
    if not 0 < budget_usd <= 200 or planned_max >= budget_usd:
        raise ValueError(f"planned cost ceiling ${planned_max:.2f} must be below a budget in (0, $200]")
    print(f"{batches} CPU batches; conservative planning ceiling ${planned_max:.2f}", flush=True)
    started = perf_counter()
    try:
        app.set_tags({**app_tags(APP), "b32_run": app.app_id})
        tune(spec, evaluate.map, Path(out), backend="modal", app_id=app.app_id)
    finally:
        record_run(
            APP, app.app_id, gpus=min(CONTAINER_LIMIT, max(train_batches * population, held_out_batches)),
            wall_s=perf_counter() - started, est_usd=planned_max,
            extra={"resource": "CPU", "est_usd_basis": "planning ceiling"},
        )
