"""Deploy and run the registered B42 Cosmos3-Edge pilot in Sean's workspace."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

try:
    import modal
except ImportError as exc:
    raise SystemExit("This dev tool needs the Modal client: pip install modal") from exc

from tools.train.b42.modal_probe import COSMOS, DATASET, DATASET_SHA, IMAGE_REF, ROOT, WEIGHTS, judged, weights_volume
from tools.train.b42.offline_probe import CAMERAS

APP = "rc-b42-cosmos3-lora"
RUNS = Path("/b42")
BASE = WEIGHTS / "cosmos3-edge" / COSMOS[1]
app = modal.App(APP)
runs_volume = modal.Volume.from_name("rc-b42-cosmos3-lora", create_if_missing=True)
converter_image = (modal.Image.from_registry(IMAGE_REF, add_python=None).entrypoint([])
                   .env({"HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"})
                   .add_local_python_source("tools.train.b42"))


def _run_dir(run: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", run):
        raise ValueError("Invalid run name")
    return RUNS / run


@app.function(image=converter_image, volumes={str(RUNS): runs_volume}, timeout=3600, cpu=8, memory=12288,
              secrets=[modal.Secret.from_name("huggingface")], max_containers=1)
def stage_data(run: str, train_per_task: int) -> dict:
    from tempfile import TemporaryDirectory

    from huggingface_hub import hf_hub_download

    from tools.train.b42.cosmos3_data import convert, split_rows

    root = _run_dir(run)
    root.mkdir(exist_ok=False)
    with TemporaryDirectory() as cache:
        def download(name: str) -> Path:
            return Path(hf_hub_download(DATASET, name, repo_type="dataset", revision=DATASET_SHA, cache_dir=cache))

        rows = [json.loads(line) for line in download("episodes.jsonl").read_text().splitlines()]
        train, val = split_rows(rows, train_per_task)
        if len(rows) != 2067 or len(val) != 16:
            raise ValueError("Unexpected B42 manifest")
        dataset = root / "dataset"
        dataset.mkdir()
        summary = {}
        for split, selection in (("train", train), ("validation", val)):
            steps = convert(DATASET, dataset / split, selection, download)
            summary[split] = {"episodes": len(selection), "steps": steps}
        (dataset / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        runs_volume.commit()
    print("B42_DATA " + json.dumps(summary), flush=True)
    return summary


@app.function(image=judged, volumes={str(RUNS): runs_volume, str(WEIGHTS): weights_volume.read_only()},
              block_network=True, gpu="H100", timeout=7200, cpu=8, memory=49152, max_containers=1)
def fit(run: str, steps: int) -> str:
    from tools.train.b42.cosmos3_train import train

    if not 1 <= steps <= 400:
        raise ValueError("Pilot must have 1–400 optimizer updates")
    root = _run_dir(run)
    checkpoint = train(DATASET, root / "dataset", BASE, root / "checkpoints", steps, runs_volume.commit)
    return checkpoint.name


@app.function(image=judged, volumes={str(RUNS): runs_volume.read_only(), str(WEIGHTS): weights_volume.read_only()},
              block_network=True, gpu="H100", timeout=600, cpu=8, memory=49152, max_containers=1)
def check(run: str, checkpoint: str, images: tuple[bytes, ...]) -> dict:
    from tools.train.b42.offline_probe import run as probe

    if not re.fullmatch(r"step-[0-9]{4}", checkpoint):
        raise ValueError("Invalid checkpoint name")
    adapter = _run_dir(run) / "checkpoints" / checkpoint
    report = probe("cosmos3-edge", BASE, images, warmups=3, repeats=20, adapter=adapter)
    print("B42_CHECKPOINT " + json.dumps(report), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "stage", "fit", "check"))
    parser.add_argument("run")
    parser.add_argument("--train-per-task", type=int, default=4, help="0 selects all non-held-out episodes.")
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if not 0 <= args.train_per_task or not 1 <= args.steps <= 400:
        parser.error("Require a nonnegative train-per-task limit and 1–400 updates")
    if args.phase in ("all", "stage"):
        print(modal.Function.from_name(APP, "stage_data").remote(args.run, args.train_per_task), flush=True)
    if args.phase in ("all", "fit"):
        print(modal.Function.from_name(APP, "fit").remote(args.run, args.steps), flush=True)
    if args.phase in ("all", "check"):
        images = tuple((ROOT / "scripts/sample_obs" / f"{cam}.jpg").read_bytes() for cam in CAMERAS)
        report = modal.Function.from_name(APP, "check").remote(args.run, f"step-{args.steps:04d}", images)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
