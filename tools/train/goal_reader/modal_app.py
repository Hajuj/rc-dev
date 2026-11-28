"""Goal-reader training on a Modal GPU. Data and outputs live on the `rc-goal-data` volume.

    modal volume put rc-goal-data runs/<dir>/goal-data /goal-data          # shards from tools/datagen/goal_scenes.py
    modal run --detach -m tools.train.goal_reader.modal_app::run --name v1 --epochs 12
    modal volume get rc-goal-data /out/v1 runs/<dir>/goal-reader-v1        # goal_reader.safetensors + config.json
    ... ::run --name v3 --publish     # also pushes <out> as goal_reader/ to JobSeekers/rc-policy-weights (tools.hf_push)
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
                 "safetensors==0.8.0", "huggingface_hub>=1.0,<2")
    .add_local_python_source("policy", "tools")
)
app = modal.App("rc-goal-reader")


@app.function(image=image, gpu="L40S", cpu=16, memory=32768, timeout=4 * 3600, volumes={"/vol": VOLUME},
              secrets=[modal.Secret.from_name("huggingface")])
def train_remote(name: str, epochs: int, batch: int, lr: float, data: str, limit: int | None,
                 publish: bool = False) -> dict:
    import shutil
    from pathlib import Path

    from tools.train.goal_reader.train import train

    out = Path("/vol/out") / name
    result = train(Path("/vol") / data, out, epochs, batch, lr, workers=14, limit=limit, device_name="cuda")
    VOLUME.commit()
    if publish:  # opt-in: this adds a revision to the submission model repo, so only for a run meant to ship
        from tools.hf_push import push

        snapshot = Path("/tmp/snapshot")
        shutil.copytree(out, snapshot / "goal_reader", ignore=shutil.ignore_patterns("metrics.json"))
        pushed = push("model", snapshot, "rc-policy-weights", message=f"goal_reader {name}", board=False)
        result["published"] = {"repo": pushed.repo_id, "revision": pushed.sha}
        print(f"PUSHED {pushed.repo_id} @ {pushed.sha}: record it on BOARD.md Pinned", flush=True)
    return result


@app.local_entrypoint()
def run(name: str = "v1", epochs: int = 12, batch: int = 48, lr: float = 6e-4, data: str = "goal-data",
        limit: int = 0, publish: bool = False) -> None:
    result = train_remote.remote(name, epochs, batch, lr, data, limit or None, publish)
    print(result["history"][-1], "best_min_exact", result["best_min_exact"], result.get("published", ""))
