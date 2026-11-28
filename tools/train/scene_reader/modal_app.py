"""Scene-reader training on a Modal GPU. Data and outputs live on the `rc-scene` volume.

    modal run -m tools.datagen.scene_modal::train_data --name v1            # shards -> /vol/data/v1
    modal run --detach -m tools.train.scene_reader.modal_app::run --name v1 --data data/v1 --epochs 14
    modal volume get rc-scene /out/v1 runs/<dir>/scene-v1                   # scene_reader.safetensors + config.json
"""
from __future__ import annotations

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

VOLUME = modal.Volume.from_name("rc-scene", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", "numpy==2.2.6", "opencv-python-headless==4.13.0.92",
                 "safetensors==0.8.0", "mujoco==4.0.1")
    .add_local_python_source("policy", "tools")
)
app = modal.App("rc-scene-reader")


@app.function(image=image, gpu=["L40S", "A100-40GB", "A10G"], cpu=32, memory=49152, timeout=4 * 3600,
              volumes={"/vol": VOLUME})
def train_remote(name: str, epochs: int, batch: int, lr: float, data: str, limit: int | None, init: str = "") -> dict:
    from pathlib import Path

    from tools.train.scene_reader.train import train

    result = train(Path("/vol") / data, Path("/vol/out") / name, epochs, batch, lr, workers=30, limit=limit,
                   device_name="cuda", on_checkpoint=VOLUME.commit,
                   init=Path("/vol") / init / "scene_reader.safetensors" if init else None)
    VOLUME.commit()
    return result


@app.local_entrypoint()
def run(name: str = "v1", epochs: int = 14, batch: int = 48, lr: float = 1e-3, data: str = "data/v1",
        limit: int = 0, init: str = "") -> None:
    """`init`: an earlier run's folder on the volume (e.g. out/v2) to continue from."""
    result = train_remote.remote(name, epochs, batch, lr, data, limit or None, init)
    print(result["history"][-1], "best", result["best"])
