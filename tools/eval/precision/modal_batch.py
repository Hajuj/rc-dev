"""Run held_tip_error.py episodes in parallel on Modal, one engine per container.

    RC_EVAL_IMAGE=v13-learned modal run -m tools.eval.precision.modal_batch \
        --weights-repo rc-policy-weights-heldoff --revision <sha> --jobs ex_bolt_m16_to_hole:13,bolt_and_nut_to_fixture:13
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError as exc:
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.eval.modal_engine import EngineProcesses
from tools.eval.modal_eval import GPUS, MAX_CONTAINERS, eval_image
from tools.run_meta import app_tags

app = modal.App("rc-held-tip-precision", tags=app_tags("rc-held-tip-precision"))


def parse_jobs(spec: str) -> list[tuple[str, int]]:
    """Comma-separated `task:seed` entries."""
    out = []
    for item in spec.split(","):
        task, seed = item.strip().split(":", 1)
        out.append((task, int(seed)))
    if not out:
        raise ValueError("no jobs")
    return out


@app.function(image=eval_image, gpu=GPUS, cpu=8.0, memory=32768, timeout=3600,
              max_containers=MAX_CONTAINERS, secrets=[modal.Secret.from_name("huggingface")],
              include_source=False, retries=modal.Retries(max_retries=1, initial_delay=1.0))
def measure_one(job: tuple[str, int], weights_repo: str, revision: str | None) -> dict[str, Any]:
    from tools.eval.packs import build_task_packs
    from tools.hf_pull import pull

    started = time.perf_counter()
    task, seed = job
    weights, sha = pull(weights_repo, revision or None, out_dir="/tmp/weights")
    packs = build_task_packs("/tmp/rc-packs")
    with EngineProcesses(1, extra_args=("--task-packs", str(packs)), log_dir=Path("/tmp"),
                         health_timeout_s=90.0, restarts=2) as engines:
        env = {
            **os.environ,
            "PYTHONPATH": "/root:/root/rc_sdk",
            "RC_WEIGHTS_DIR": str(weights),
        }
        proc = subprocess.run(
            ["python", "/root/tools/eval/precision/held_tip_error.py", task, str(seed)],
            cwd="/root", env=env, text=True, capture_output=True, timeout=1800,
        )
        return {"task": task, "seed": seed, "stdout": proc.stdout, "stderr": proc.stderr[-2000:],
                "returncode": proc.returncode, "weights_sha": sha, "engine": engines.urls[0],
                "seconds": round(time.perf_counter() - started, 1)}


@app.local_entrypoint()
def main(jobs: str, weights_repo: str = "rc-policy-weights-heldoff", revision: str = "") -> None:
    parsed = parse_jobs(jobs)
    print(f"[held-tip] {len(parsed)} episodes", flush=True)
    for out in measure_one.map(parsed, kwargs={"weights_repo": weights_repo, "revision": revision or None},
                               order_outputs=False, return_exceptions=True):
        if isinstance(out, BaseException):
            print(f"ERROR {out!r}", flush=True)
            continue
        print(f"--- {out['task']} s{out['seed']} rc={out['returncode']} {out['seconds']}s ---", flush=True)
        print(out["stdout"], end="", flush=True)
        if out["returncode"] or not out["stdout"].strip():
            print(out["stderr"], flush=True)
