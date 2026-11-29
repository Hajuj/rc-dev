"""Train the wrist in-hand CNN on one Modal H100.

    modal run -m tools.train.wrist_inhand.modal_app::train_remote
    modal run -m tools.train.wrist_inhand.modal_app  # local entrypoint, after packaging

Input: rc-wrist-inhand:/wrist-inhand-v1/parquet written by the datagen packaging step. Output: metrics.json,
config.json and model.safetensors in rc-wrist-inhand:/wrist-inhand-v1/train-h100/. Nothing is submitted or merged.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.run_meta import app_tags

app = modal.App("rc-wrist-inhand-train", tags=app_tags("wrist-inhand-train"))
DATA_VOLUME = modal.Volume.from_name("rc-wrist-inhand", create_if_missing=True)
RUN_ROOT = "/out/wrist-inhand-v1"
PARQUET_ROOT = f"{RUN_ROOT}/parquet"
TRAIN_OUT = f"{RUN_ROOT}/train-h100"
# Conservative one-hour ceiling: the remote function is hard-capped at one hour, so this bound makes the
# user budget meaningful even if the fit exits sooner.
H100_HOURLY_CEILING_USD = 8.0

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.14.1", "torchvision==0.29.1", "numpy==2.2.6", "pillow==13.0.0",
                    "pyarrow==21.0.0", "safetensors==0.8.0")
    .env({"PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4"})
    .add_local_python_source("tools")
)


@app.function(image=train_image, gpu="H100", cpu=8.0, memory=65536, timeout=3600, max_containers=1,
              volumes={"/out": DATA_VOLUME}, retries=0)
def train_h100(epochs: int = 30, batch_size: int = 64, val_seed_start: int = 40) -> dict:
    import torch
    from safetensors.torch import save_file

    from tools.train.wrist_inhand.train import train

    DATA_VOLUME.reload()
    started = time.perf_counter()
    scratch = Path("/tmp/wrist-train")
    result = train(PARQUET_ROOT, scratch, epochs=epochs, batch_size=batch_size, val_seed_start=val_seed_start)
    checkpoint = torch.load(scratch / "checkpoint.pt", map_location="cpu", weights_only=True)
    out = Path(TRAIN_OUT)
    out.mkdir(parents=True, exist_ok=True)
    save_file(checkpoint["state_dict"], str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps({
        "architecture": "torchvision.resnet18",
        "weights": "scratch",
        "input": "fixed wrist crop around fingers, resized to 224x224",
        "crop_xy_side": list(checkpoint["crop"]),
        "output": ["tip_x_mm_tcp", "tip_y_mm_tcp", "tip_z_mm_tcp", "axis_x_tcp", "axis_y_tcp", "axis_z_tcp"],
        "seed_holdout": f"validation seeds >= {val_seed_start}",
    }, indent=1) + "\n")
    (out / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
    DATA_VOLUME.commit()
    result["volume_seconds"] = round(time.perf_counter() - started, 1)
    result["output"] = TRAIN_OUT
    return result


@app.local_entrypoint()
def main(epochs: int = 30, batch_size: int = 64, val_seed_start: int = 40, budget_usd: float = 10.0) -> None:
    # One hard-capped hour on one H100. Modal list prices fluctuate; the job is expected to take far less.
    if budget_usd < H100_HOURLY_CEILING_USD:
        raise SystemExit(f"budget ${budget_usd:.2f} is below the one-hour H100 ceiling ${H100_HOURLY_CEILING_USD:.2f}")
    print(f"[wrist-train] one H100, timeout 1 h, worst-case ceiling ${H100_HOURLY_CEILING_USD:.2f} within user cap "
          f"${budget_usd:.2f}; epochs={epochs}, batch={batch_size}", flush=True)
    result = train_h100.remote(epochs=epochs, batch_size=batch_size, val_seed_start=val_seed_start)
    print(json.dumps(result, indent=1), flush=True)
