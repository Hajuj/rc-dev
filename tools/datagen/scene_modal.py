"""Scene-reader data on Modal: random legal tasks rendered through EGL into shards on the volume `rc-scene`.

    modal run -m tools.datagen.scene_modal::train_data --name v1 --containers 16 --tasks 300 --seeds-per-task 8
    modal run -m tools.datagen.scene_modal::test_data --name v1          # fixed task files, seeds 0-4, both profiles

Each sample holds three wrist views (the reset's at HOME, a high and a low top-down look) and the scene label of
`tools/datagen/scene_labels.py`. Train shards land in `/vol/data/<name>/train-*`, test shards in `test-*`.
The engine source comes from the local contestant pack (`pack/engine/rc_engine`, or `$RC_PACK_DIR`).
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_SRC = (Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack")) / "engine" / "rc_engine").resolve()
VOLUME = modal.Volume.from_name("rc-scene", create_if_missing=True)
RENDER_GPUS = ["L4", "T4", "A10G"]
KEEP = ("live_wrist",)                      # plus the two looks, which `capture` always stores with --scene
_code = dict(ignore=["**/__pycache__", "**/*.pyc"])
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow==13.0.0", "opencv-python-headless==4.13.0.92")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONUNBUFFERED": "1", "RC_EMBODIMENT": "ur12e_robotiq_2f140",
          "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONPATH": "/opt/engine"})
    .add_local_dir(ENGINE_SRC, "/opt/engine/rc_engine", **_code)
    .add_local_dir(REPO_ROOT / "policy", "/root/policy", **_code)
    .add_local_dir(REPO_ROOT / "tools", "/root/tools", **_code)
)
app = modal.App("rc-scene-data")


def _shard(args: tuple) -> int:
    from tools.datagen.goal_scenes import generate

    out, n_tasks, seeds_per_task, seed, fixed, profile = args
    return generate(Path(out), n_tasks, seeds_per_task, seed, fixed_tasks=fixed, scene=True, keep=KEEP,
                    fixed_profile=profile)


@app.function(image=image, gpu=RENDER_GPUS, cpu=8, memory=16384, timeout=2 * 3600, volumes={"/vol": VOLUME})
def generate_remote(jobs: list[tuple], workers: int) -> int:
    """Run shard jobs `(out, n_tasks, seeds_per_task, seed, fixed task docs or None, profile or None)`."""
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = sum(pool.map(_shard, jobs))
    VOLUME.commit()
    return count


@app.local_entrypoint()
def train_data(name: str = "v1", containers: int = 16, workers: int = 7, tasks: int = 300, seeds_per_task: int = 8,
               seed: int = 100) -> None:
    """`containers` × `workers` shards of `tasks` random tasks × `seeds_per_task` resets each."""
    jobs = [[(f"/vol/data/{name}/train-{c:03d}-{w}", tasks // workers, seeds_per_task, seed + c * 100 + w, None, None)
             for w in range(workers)] for c in range(containers)]
    total = sum(generate_remote.starmap([(job, workers) for job in jobs], order_outputs=False))
    print(f"train_data {name}: {total} samples")


@app.local_entrypoint()
def test_data(name: str = "v1", seeds: int = 5) -> None:
    """Fixed task files (never trained on): proxy = public + tools/tasks_extra, holdout = tools/eval/tasks_holdout."""
    import json

    sets = {"proxy": [REPO_ROOT / "tools" / "tasks_extra", ENGINE_SRC / "assets" / "tasks"],
            "holdout": [REPO_ROOT / "tools" / "eval" / "tasks_holdout"]}
    jobs = []
    for label, folders in sets.items():
        docs = [json.loads(p.read_text()) for folder in folders for p in sorted(folder.glob("*.json"))]
        docs = [doc for doc in docs if doc.get("kind") == "tabletop"]
        for profile in ("public", "eval"):
            jobs.append((f"/vol/data/{name}/test-{label}-{profile}", len(docs), seeds, 0, docs, profile))
    total = sum(generate_remote.starmap([([job], 1) for job in jobs], order_outputs=False))
    print(f"test_data {name}: {total} samples")
