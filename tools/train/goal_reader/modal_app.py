"""Goal-reader training on a Modal GPU. Data and outputs live on the `rc-goal-data` volume.

    modal volume put rc-goal-data runs/<dir>/goal-data /goal-data          # shards from tools/datagen/goal_scenes.py
    modal run --detach -m tools.train.goal_reader.modal_app::run --name v1 --epochs 12
    modal volume get rc-goal-data /out/v1 runs/<dir>/goal-reader-v1        # goal_reader.safetensors + config.json
"""
from __future__ import annotations

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

VOLUME = modal.Volume.from_name("rc-goal-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", "numpy==2.2.6", "opencv-python-headless==4.13.0.92",
                 "safetensors==0.8.0")
    .add_local_python_source("policy", "tools")
)
app = modal.App("rc-goal-reader")


@app.function(image=image, gpu="L40S", cpu=16, memory=32768, timeout=4 * 3600, volumes={"/vol": VOLUME})
def train_remote(name: str, epochs: int, batch: int, lr: float, data: str, limit: int | None) -> dict:
    from pathlib import Path

    from tools.train.goal_reader.train import train

    result = train(Path("/vol") / data, Path("/vol/out") / name, epochs, batch, lr, workers=14, limit=limit,
                   device_name="cuda")
    VOLUME.commit()
    return result


@app.local_entrypoint()
def run(name: str = "v1", epochs: int = 12, batch: int = 48, lr: float = 6e-4, data: str = "goal-data",
        limit: int = 0) -> None:
    result = train_remote.remote(name, epochs, batch, lr, data, limit or None)
    print(result["history"][-1], "best_min_exact", result["best_min_exact"])
