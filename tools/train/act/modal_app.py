"""B23 on Modal: record expert demonstrations (GPU EGL rendering) and train ACT. Everything lives on volume `rc-act`.

    modal run -m tools.train.act.modal_app::record --name v1 --seeds 1000-1069 --containers 12
    modal run -m tools.train.act.modal_app::record --name dart --seeds 1100-1169 --noise 0.01     # perturbed
    modal run --detach -m tools.train.act.modal_app::train --name v1 --demos v1 --steps 60000
    modal run --detach -m tools.train.act.modal_app::train --name v2 --demos v1,dart --init v1/ckpt/step-10000/act
    modal volume get rc-act /out/v1/act runs/<HHMM>-act/weights/act      # model.safetensors + config.json

The engine source comes from the local contestant pack (`pack/engine/rc_engine`, or `$RC_PACK_DIR`).
Demonstrations: `/vol/demos/<name>/*.npz` (tools/train/act/record.py). Held-out tasks are never loaded.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

REPO_ROOT = Path(__file__).resolve().parents[3]
ENGINE_SRC = (Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack")) / "engine" / "rc_engine").resolve()
VOLUME = modal.Volume.from_name("rc-act", create_if_missing=True)
RENDER_GPUS = ["L4", "T4", "A10G"]      # any of them renders through EGL; L4s can queue for minutes
# In order of preference; an L40S alone can queue while other team jobs hold them.
TRAIN_GPUS = os.environ.get("RC_ACT_GPUS", "L40S,A100-40GB,A10G").split(",")
IGNORE = ["**/__pycache__", "**/*.pyc"]

_code = dict(ignore=IGNORE)
record_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow==13.0.0", "opencv-python-headless==4.13.0.92")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONUNBUFFERED": "1", "RC_EMBODIMENT": "ur12e_robotiq_2f140",
          "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONPATH": "/opt/engine"})
    .add_local_dir(ENGINE_SRC, "/opt/engine/rc_engine", **_code)
    .add_local_dir(REPO_ROOT / "policy", "/root/policy", **_code)
    .add_local_dir(REPO_ROOT / "tools", "/root/tools", **_code)
)
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", "numpy==2.2.6", "opencv-python-headless==4.13.0.92",
                 "safetensors==0.8.0", "mujoco==4.0.1")
    .add_local_dir(REPO_ROOT / "policy", "/root/policy", **_code)
    .add_local_dir(REPO_ROOT / "tools", "/root/tools", **_code)
)
app = modal.App("rc-act")


@app.function(image=record_image, gpu=RENDER_GPUS, cpu=8, memory=16384, timeout=2 * 3600, volumes={"/vol": VOLUME})
def record_remote(name: str, tasks: list[str], profiles: list[str], seeds: str, part: int, parts: int,
                  workers: int, noise: float = 0.0) -> list[dict]:
    """Record shard `part` of `parts` (round-robin over the (task, profile, seed-block) jobs)."""
    from tools.train.act.record import RecordConfig, make_jobs, parse_seeds, run_jobs

    out = f"/vol/demos/{name}"
    jobs = make_jobs(tasks, profiles, parse_seeds(seeds), out, RecordConfig(noise_rad=noise))[part::parts]
    summaries = run_jobs(jobs, workers)
    Path(out, f"summary-{part:03d}.json").write_text(json.dumps(summaries))
    VOLUME.commit()
    return summaries


@app.function(image=train_image, gpu=TRAIN_GPUS, cpu=16, memory=65536, timeout=8 * 3600, volumes={"/vol": VOLUME})
def train_remote(name: str, demos: str, overrides: dict) -> dict:
    """`demos`: comma-separated demonstration sets under /vol/demos; `overrides["init"]`: a path under /vol/out."""
    from tools.train.act.train import TrainConfig, train

    def checkpoint() -> None:
        VOLUME.commit()

    if overrides.get("init"):
        overrides = {**overrides, "init": str(Path("/vol/out") / overrides["init"])}
    result = train([Path("/vol/demos") / d for d in demos.split(",")], Path("/vol/out") / name,
                   TrainConfig(**overrides), on_checkpoint=checkpoint)
    VOLUME.commit()
    return result


@app.local_entrypoint()
def record(name: str = "v1", seeds: str = "1000-1069", profiles: str = "public,eval", tasks: str = "",
           containers: int = 12, workers: int = 7, noise: float = 0.0) -> None:
    from collections import defaultdict

    task_list = tasks.split(",") if tasks else None
    if task_list is None:
        from tools.train.act.tasks import EXPERT_TASKS

        task_list = list(EXPERT_TASKS)
    args = [(name, task_list, profiles.split(","), seeds, part, containers, workers, noise)
            for part in range(containers)]
    table: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    errors = []
    for summaries in record_remote.starmap(args, order_outputs=False):
        for row in summaries:
            cell = table[f"{row['task']} ({row['profile']})"]
            cell[0] += 1
            cell[1] += int(bool(row.get("success")))
            cell[2] += int(bool(row.get("protective_stop")))
            if row.get("error"):
                errors.append(f"{row['task']} {row['profile']} {row['seed']}: {row['error']}")
    for key in sorted(table):
        attempts, kept, stops = table[key]
        print(f"{key}: kept {kept}/{attempts}, protective stops {stops}")
    print(f"TOTAL kept {sum(c[1] for c in table.values())}/{sum(c[0] for c in table.values())}; {len(errors)} errors")
    for line in errors[:20]:
        print("ERROR", line)


@app.local_entrypoint()
def train(name: str = "v1", demos: str = "v1", steps: int = 60000, batch: int = 64, lr: float = 1e-4,
          limit: int = 0, chunk: int = 32, workers: int = 14, init: str = "", warmup: int = 1000,
          checkpoint_every: int = 5000) -> None:
    overrides = {"steps": steps, "batch": batch, "lr": lr, "limit": limit or None, "chunk": chunk,
                 "workers": workers, "device": "cuda", "init": init or None, "warmup_steps": warmup,
                 "checkpoint_every": checkpoint_every}
    result = train_remote.remote(name, demos, overrides)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=1))
    for row in result.get("history", [])[-12:]:
        print(row)
