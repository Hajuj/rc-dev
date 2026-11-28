"""Run the complete B15 evaluation on Modal: modal run -m tools.train.perception.modal_refine."""
from __future__ import annotations

import itertools
import json
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

try:
    import modal
except ImportError as exc:
    raise SystemExit("This eval needs the Modal client: pip install modal") from exc

from tools.eval.modal_engine import ENGINE_DIR, ENGINE_SRC

ROOT = Path(__file__).resolve().parents[3]
GPU_TYPES = ["L4", "A10G", "L40S"]
CPU = 2.0
MEMORY_MIB = 4096

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "pillow==13.0.0", "numpy==2.2.6", "scipy==1.18.1",
                 "opencv-contrib-python-headless==4.13.0.92", "mink==1.4.0", "daqp==0.11.2")
    .env({"MUJOCO_GL": "egl", "PYTHONPATH": f"/root:{ENGINE_DIR}", "OPENBLAS_NUM_THREADS": "1",
          "NVIDIA_DRIVER_CAPABILITIES": "all", "RC_EMBODIMENT": "ur12e_robotiq_2f140"})
    .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "policy", "/root/policy", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "tools", "/root/tools", ignore=["**/__pycache__"])
)
app = modal.App("rc-b15-refine")


@app.function(image=image, gpu=GPU_TYPES, cpu=CPU, memory=MEMORY_MIB, timeout=3600, max_containers=12,
              include_source=False)
def evaluate(cases: list[tuple]) -> dict:
    from tools.eval.packs import build_task_packs
    from tools.train.perception.eval_refine import collect

    start = perf_counter()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    with tempfile.TemporaryDirectory() as directory:
        packs = build_task_packs(directory)
        rows = list(collect(packs, cases))
    elapsed = perf_counter() - start
    return {"rows": rows, "seconds": elapsed, "gpu": gpu, "episodes": len(cases)}


@app.local_entrypoint()
def main(out: str = "runs/b15-modal", shard_size: int = 10) -> None:
    from tools.eval.packs import TASKS_EXTRA
    from tools.train.perception.eval_refine import PUBLIC_TASKS, ROOMS, summarize
    from tools.train.perception.record_gt import load_tasks

    public = itertools.product(PUBLIC_TASKS, range(50), ["public"], ROOMS)
    extra = [(task, seed, "public", None) for task in load_tasks(TASKS_EXTRA) for seed in range(3)]
    eval_cases = itertools.product(PUBLIC_TASKS, range(20), ["eval"], [None])
    cases = sorted(itertools.chain(public, extra, eval_cases))
    batches = [cases[i:i + shard_size] for i in range(0, len(cases), shard_size)]
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    revision_file = ENGINE_SRC.parents[1] / "PUBLISHED_FROM"
    revision = revision_file.read_text().strip() if revision_file.is_file() else "?"
    (output / "run.json").write_text(json.dumps({"pack_revision": revision, "episodes": len(cases)}, indent=2))
    print(f"Contestant pack {revision}: {len(cases)} episodes", flush=True)
    rows, timings = [], []
    with (output / "rows.jsonl").open("w") as stream:
        for result in evaluate.map(batches, order_outputs=False):
            batch_rows = result.pop("rows")
            for row in batch_rows:
                print(json.dumps(row), file=stream)
            stream.flush()
            rows.extend(batch_rows)
            timings.append(result)
            (output / "timings.json").write_text(json.dumps(timings, indent=2))
            print(f"{sum(item['episodes'] for item in timings)}/{len(cases)} episodes, {len(rows)} looks", flush=True)
    (output / "summary.json").write_text(json.dumps(summarize(rows), indent=2))
