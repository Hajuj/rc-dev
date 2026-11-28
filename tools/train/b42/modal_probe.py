"""B42 offline model feasibility, not training.

Deploy with `modal deploy -m tools.train.b42.modal_probe`. Record the deployed app ID
in the BOARD Modal registry before calling `stage`, `audit_dataset_schema`, or `benchmark`.
"""
from __future__ import annotations

import json
from collections import Counter
from io import BytesIO
from pathlib import Path

try:
    import modal
except ImportError as exc:
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

ROOT = Path(__file__).resolve().parents[3]
WEIGHTS = Path("/weights")
APP = "rc-b42-offline-probe"
DATASET = "JobSeekers/rc-act-demos"
DATASET_SHA = "4919faa268753e6f1a2c8f84499737e42c5a643e"
COSMOS = ("lerobot/Cosmos3-Edge", "35d07f7f5ebedc020125dd06e87eee47109276ed")
SMOLVLA = ("lerobot/smolvla_base", "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6")
SMOLVLM = ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad")
IMAGE_REF = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
MODELS = {"cosmos3-edge": COSMOS, "smolvla": SMOLVLA}

app = modal.App(APP)
weights_volume = modal.Volume.from_name("rc-b42-feasibility-weights", create_if_missing=True)
stager = modal.Image.debian_slim(python_version="3.12").pip_install(
    "huggingface_hub==1.33.0", "numpy==2.2.6", "pillow==13.0.0",
)
judged = (
    modal.Image.from_registry(IMAGE_REF, add_python=None)
    .entrypoint([])
    .env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HOME": "/scratch/huggingface",
          "RC_WEIGHTS_DIR": str(WEIGHTS), "XDG_CACHE_HOME": "/scratch/cache"})
    .add_local_python_source("tools.train.b42")
)


@app.function(image=stager, volumes={str(WEIGHTS): weights_volume}, timeout=1200, cpu=2, memory=4096)
def stage(name: str) -> str:
    from huggingface_hub import snapshot_download

    model, revision = MODELS[name]
    parent = WEIGHTS / name / revision
    snapshot_download(model, revision=revision, local_dir=parent, token=False,
                      allow_patterns=["*.json", "*.safetensors", "tokenizer/*", "LICENSE", "NOTICE"])
    if name == "smolvla":
        model, backbone_revision = SMOLVLM
        snapshot_download(model, revision=backbone_revision, local_dir=parent / "vlm", token=False,
                          allow_patterns=["*.json", "*.txt", "model.safetensors", "LICENSE", "NOTICE"])
    config_path = parent / "config.json"
    config = json.loads(config_path.read_text())
    if name == "smolvla":
        backbone = str(parent / "vlm")
        config["vlm_model_name"] = backbone
        processor_path = parent / "policy_preprocessor.json"
        processor = json.loads(processor_path.read_text())
        for step in processor["steps"]:
            if step["registry_name"] == "tokenizer_processor":
                step["config"]["tokenizer_name"] = backbone
        processor_path.write_text(json.dumps(processor, indent=2) + "\n")
    else:
        config["tokenizer_name"] = str(parent / "tokenizer")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    weights_volume.commit()
    print(f"B42 staged {name} at {parent}", flush=True)
    return str(parent)


@app.function(image=stager, secrets=[modal.Secret.from_name("huggingface")], timeout=300, cpu=1, memory=4096)
def audit_dataset_schema() -> dict:
    import numpy as np
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    def download(path: str) -> Path:
        return Path(hf_hub_download(DATASET, path, repo_type="dataset", revision=DATASET_SHA))

    info = HfApi().dataset_info(DATASET, revision=DATASET_SHA)
    rows = [json.loads(line) for line in download("episodes.jsonl").read_text().splitlines()]
    paths = {str(sibling.rfilename) for sibling in info.siblings or []}
    missing = {row["file"] for row in rows} - paths
    if info.sha != DATASET_SHA or len(rows) != 2067 or missing or len({row["file"] for row in rows}) != len(rows):
        raise ValueError(f"Dataset manifest does not match B42 provenance: {len(rows)} rows, {len(missing)} missing NPZs")
    if any(not row.get("success") or row.get("protective_stop") for row in rows):
        raise ValueError("B42 manifest contains a failed or stopped episode")
    ordered = sorted(rows, key=lambda row: row["steps"])
    examples = []
    for row in (ordered[0], ordered[len(ordered) // 2], ordered[-1]):
        with np.load(download(row["file"]), allow_pickle=False) as data:
            arrays = {}
            for key in data.files:
                values = data[key]
                field = {"shape": list(values.shape), "dtype": str(values.dtype)}
                if (values.ndim == 2 and 1 < values.shape[0] and values.shape[1] <= 16
                        and np.issubdtype(values.dtype, np.number)):
                    field.update(first=values[0].tolist(), second=values[1].tolist())
                arrays[key] = field
            image_sizes = {}
            for camera in ("wrist", "left", "right"):
                offsets = data[f"off_{camera}"]
                with Image.open(BytesIO(data[f"img_{camera}"][offsets[0]:offsets[1]].tobytes())) as image:
                    image_sizes[camera] = [image.width, image.height, image.mode, image.format]
            examples.append({
                "file": row["file"], "steps": row["steps"], "seconds": row["seconds"], "arrays": arrays,
                "images": image_sizes, "frame_step_strides": np.unique(np.diff(data["frame_steps"])).tolist(),
                "meta": json.loads(data["meta"].tobytes()),
                "target_delta_max_error_rad": float(
                    np.max(np.abs(np.diff(data["target"], axis=0) - data["delta"][:-1]))
                ),
            })
    report = {"revision": info.sha, "rows": len(rows), "fields": sorted({k for row in rows for k in row}),
              "tasks": dict(Counter(row["task"] for row in rows)),
              "metadata": {key: ordered[0][key] for key in ("fps", "camera_names", "action_type") if key in ordered[0]},
              "examples": examples}
    print("B42_SCHEMA " + json.dumps(report), flush=True)
    return report


@app.function(image=judged, volumes={str(WEIGHTS): weights_volume.read_only()}, gpu=["L40S", "H100"],
              block_network=True, timeout=600, max_containers=1, cpu=8, memory=49152)
def benchmark(name: str, images: tuple[bytes, ...], repeats: int = 20) -> dict:
    from tools.train.b42.offline_probe import run

    _, revision = MODELS[name]
    report = run(name, WEIGHTS / name / revision, images, warmups=3, repeats=repeats)
    print("B42_BENCH " + json.dumps(report), flush=True)
    return report


def main() -> None:
    import sys

    from tools.train.b42.offline_probe import CAMERAS

    command = sys.argv[1]
    if command == "schema":
        result = modal.Function.from_name(APP, "audit_dataset_schema").remote()
    elif command == "probe":
        name = sys.argv[2]
        images = tuple((ROOT / "scripts/sample_obs" / f"{cam}.jpg").read_bytes() for cam in CAMERAS)
        modal.Function.from_name(APP, "stage").remote(name)
        result = modal.Function.from_name(APP, "benchmark").remote(name, images)
    else:
        raise SystemExit("usage: python -m tools.train.b42.modal_probe schema|probe [cosmos3-edge|smolvla]")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
