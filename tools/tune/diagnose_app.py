"""Reuse the B32 render-off Modal worker image for a paired expert diagnosis."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

try:
    import modal
except ImportError as exc:
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

try:
    from tools.run_meta import app_tags, max_gpus, record_run
except ImportError:
    from tools.tune.modal_app import app_tags, max_gpus, record_run

from tools.tune.diagnose import DiagnosticJob, diagnose_batch, jobs_for_diagnosis, pack_revision, write_diagnosis
from tools.tune.modal_app import (
    IMAGE_ALLOWANCE_USD, MEMORY_MIB, OVERHEAD_S_PER_JOB, PLANNED_HOURLY_RATE, TIMEOUT_S, worker_image,
)

APP = "rc-b32-diagnose"
CONTAINER_LIMIT = max_gpus(64)
app = modal.App(APP, tags=app_tags(APP))


@app.function(image=worker_image, cpu=1, memory=MEMORY_MIB, max_containers=CONTAINER_LIMIT,
              scaledown_window=2, timeout=TIMEOUT_S, retries=0, include_source=False)
def worker(job: DiagnosticJob) -> list[dict]:
    return diagnose_batch(job)


@app.local_entrypoint()
def diagnose(out: str, seed_count: int = 512, budget_usd: float = 10) -> None:
    revision = pack_revision()
    jobs = jobs_for_diagnosis(revision[:8], seed_count)
    planned_max = IMAGE_ALLOWANCE_USD + len(jobs) * (
        TIMEOUT_S + OVERHEAD_S_PER_JOB
    ) * PLANNED_HOURLY_RATE / 3600
    if not 0 < budget_usd <= 10 or planned_max >= budget_usd:
        raise ValueError(f"planned cost ceiling ${planned_max:.2f} must be below a budget in (0, $10]")
    print(f"{len(jobs)} diagnostic batches; conservative planning ceiling ${planned_max:.2f}", flush=True)
    started = perf_counter()
    try:
        app.set_tags({**app_tags(APP), "b32_run": app.app_id})
        write_diagnosis(Path(out), jobs, worker.map, revision=revision, app_id=app.app_id)
    finally:
        record_run(
            APP, app.app_id, gpus=min(CONTAINER_LIMIT, len(jobs)), wall_s=perf_counter() - started,
            est_usd=planned_max, extra={"resource": "CPU", "est_usd_basis": "planning ceiling"},
        )
