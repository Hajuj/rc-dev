"""Shard the pinned B42 dataset and run bounded single-node Cosmos3 DDP."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

try:
    import modal
except ImportError as exc:
    raise SystemExit("This dev tool needs the Modal client: pip install modal") from exc

from tools.train.b42.modal_probe import COSMOS, DATASET, DATASET_SHA, ROOT, judged, weights_volume
from tools.train.b42.modal_train import BASE, RUNS, _run_dir, converter_image, runs_volume
from tools.train.b42.offline_probe import CAMERAS

APP = "rc-b42-cosmos3-full"
GPU_COUNT = 4
TRAIN_SECONDS = 5 * 3600
SHARDS = 8
PUBLISH_SECONDS = 2 * 3600
RELEASES = Path("/weights/releases")
app = modal.App(APP)
release_volume = modal.Volume.from_name("rc-b42-cosmos3-releases", create_if_missing=True)
publisher_image = converter_image.add_local_python_source("tools.hf_pull", "tools.hf_push", "policy")


@app.function(image=converter_image, secrets=[modal.Secret.from_name("huggingface")], timeout=300, max_containers=1)
def plan() -> list[tuple[str, list[dict]]]:
    from huggingface_hub import hf_hub_download

    from tools.train.b42.cosmos3_data import split_rows

    path = hf_hub_download(DATASET, "episodes.jsonl", repo_type="dataset", revision=DATASET_SHA)
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if len(rows) != 2067 or len({row["file"] for row in rows}) != len(rows):
        raise ValueError("B42 manifest revision/count mismatch")
    training, held_out = split_rows(rows, 0)
    descending = sorted(training, key=lambda row: row["steps"], reverse=True)
    partitions = [(f"train-{index:02d}", descending[index::SHARDS]) for index in range(SHARDS)]
    partitions.append(("validation", held_out))
    print("B42_FULL_PLAN " + json.dumps({key: len(part) for key, part in partitions}), flush=True)
    return partitions


@app.function(image=converter_image, volumes={str(RUNS): runs_volume}, timeout=7200, cpu=4, memory=6144,
              secrets=[modal.Secret.from_name("huggingface")], max_containers=SHARDS)
def convert_shard(run: str, name: str, rows: list[dict]) -> tuple[str, int, int]:
    from tempfile import TemporaryDirectory

    from huggingface_hub import hf_hub_download

    from tools.train.b42.cosmos3_data import convert

    folder = _run_dir(run) / "dataset" / name
    folder.parent.mkdir(parents=True, exist_ok=True)
    if (folder / "source_episodes.json").is_file():
        if json.loads((folder / "source_episodes.json").read_text()) != rows:
            raise ValueError(f"Existing shard does not match the pinned plan: {name}")
        return name, len(rows), sum(row["steps"] for row in rows)
    with TemporaryDirectory() as cache:
        def download(file: str) -> Path:
            return Path(hf_hub_download(DATASET, file, repo_type="dataset", revision=DATASET_SHA, cache_dir=cache))

        steps = convert(DATASET, folder, rows, download)
    runs_volume.commit()
    print(f"B42_FULL_SHARD {name} episodes={len(rows)} steps={steps}", flush=True)
    return name, len(rows), steps


@app.function(image=judged, volumes={str(RUNS): runs_volume, "/weights": weights_volume.read_only()},
              block_network=True, gpu=f"H100:{GPU_COUNT}", timeout=TRAIN_SECONDS, cpu=32, memory=98304,
              max_containers=1)
def fit(run: str, epochs: int) -> str:
    from tempfile import TemporaryDirectory

    import torch.multiprocessing as mp

    from tools.train.b42.cosmos3_full import train_rank

    folder = _run_dir(run)
    latest = folder / "checkpoints" / "latest.json"
    last_commit = None
    with TemporaryDirectory() as rendezvous:
        uri = (Path(rendezvous) / "ddp").as_uri()
        group = mp.spawn(train_rank, args=(GPU_COUNT, uri, DATASET, folder, BASE, epochs, TRAIN_SECONDS - 600),
                         nprocs=GPU_COUNT, join=False)
        while not group.join(timeout=10):
            if latest.is_file():
                checkpoint = latest.read_bytes()
                if checkpoint != last_commit:
                    runs_volume.commit()
                    last_commit = checkpoint
    runs_volume.commit()
    with (folder / "checkpoints" / "latest-good.json").open() as handle:
        return json.load(handle)["checkpoint"]


@app.function(image=converter_image, volumes={str(RUNS): runs_volume.read_only()},
              cpu=0.25, memory=512, timeout=60, max_containers=1)
def latest_good(run: str) -> dict | None:
    runs_volume.reload()
    latest = _run_dir(run) / "checkpoints" / "latest-good.json"
    return json.loads(latest.read_text()) if latest.is_file() else None


@app.function(image=publisher_image, volumes={str(RUNS): runs_volume.read_only(), "/weights": weights_volume.read_only(),
                                             "/releases": release_volume},
              secrets=[modal.Secret.from_name("huggingface")], cpu=4, memory=8192, timeout=1800, max_containers=1)
def publish(run: str, checkpoint: str) -> dict:
    from tools.train.b42.cosmos3_publish import publish_and_pull

    if not re.fullmatch(r"step-\d{4,8}", checkpoint):
        raise ValueError("Invalid checkpoint name")
    runs_volume.reload()
    saved = _run_dir(run) / "checkpoints" / checkpoint
    result = publish_and_pull(BASE, saved, COSMOS, Path("/releases"))
    release_volume.commit()
    return result


@app.function(image=judged.add_local_python_source("policy")
              .add_local_file(ROOT / "policy/kinematics_model.xml", "/root/policy/kinematics_model.xml"),
              volumes={str(RELEASES): release_volume.read_only()},
              block_network=True,
              gpu="H100", cpu=8, memory=49152, timeout=600, max_containers=1)
def verify(revision: str, images: tuple[bytes, ...]) -> dict:
    import base64
    import os

    from policy.common.config import HOME_Q, MAX_CHUNK
    from policy.learned.cosmos3_policy import Cosmos3Policy
    from policy.safety import validate_action
    from tools.train.b42.offline_probe import INSTRUCTION, latency_stats

    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Require an immutable HF revision")
    release_volume.reload()
    os.environ["RC_WEIGHTS_DIR"] = str(RELEASES / revision)
    policy = Cosmos3Policy()
    started = time.monotonic()
    policy.load()
    load_s = time.monotonic() - started
    obs = {"episode_id": "b42-probe", "instruction": INSTRUCTION,
           "images": {camera: base64.b64encode(jpeg).decode("ascii")
                      for camera, jpeg in zip(CAMERAS, images, strict=True)},
           "proprio": {"joint_pos": list(HOME_Q), "gripper": 1.0}}
    samples = []
    for index in range(23):
        started = time.monotonic()
        action = policy.act(dict(obs, step=index * MAX_CHUNK))
        elapsed = time.monotonic() - started
        if action["type"] != "action_chunk" or len(validate_action(action)) != MAX_CHUNK:
            raise ValueError("Checkpoint did not produce a legal 16-action chunk")
        if index >= 3:
            samples.append(elapsed)
    return {"load_s": load_s, **latency_stats(samples, MAX_CHUNK)}


def _release(run: str, marker: dict) -> bool:
    try:
        result = modal.Function.from_name(APP, "publish").remote(run, marker["checkpoint"])
        images = tuple((ROOT / "scripts/sample_obs" / f"{cam}.jpg").read_bytes() for cam in CAMERAS)
        probe = modal.Function.from_name(APP, "verify").remote(result["revision"], images)
        if not probe["under_50_s"] or probe["p95_s"] > 0.7:
            raise RuntimeError("Checkpoint exceeded the v13 inference gate")
    except Exception as exc:
        print(f"B42_RELEASE_FAILED {marker['checkpoint']} {type(exc).__name__}: {exc}", flush=True)
        return False
    print("B42_RELEASE_VERIFIED " + json.dumps({**result, "validation": marker["validation"], "probe": probe}), flush=True)
    return True


def _track(run: str, call) -> None:
    attempted = 0
    last_release = float("-inf")
    remote_latest = modal.Function.from_name(APP, "latest_good")
    while True:
        try:
            finished = call.get(timeout=60)
        except TimeoutError:
            finished = None
        if finished is not None or time.monotonic() - last_release >= PUBLISH_SECONDS:
            marker = remote_latest.remote(run)
            if marker and marker["step"] > attempted:
                attempted = marker["step"]
                if _release(run, marker):
                    last_release = time.monotonic()
        if finished is not None:
            print(f"B42_FULL_FINISHED {finished}", flush=True)
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "stage", "fit", "track"))
    parser.add_argument("run")
    parser.add_argument("--epochs", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--call-id", help="Existing Modal fit call ID for track mode.")
    args = parser.parse_args()
    if args.phase in ("all", "stage"):
        plan_rows = modal.Function.from_name(APP, "plan").remote()
        converter = modal.Function.from_name(APP, "convert_shard")
        shards = list(converter.starmap((args.run, name, rows) for name, rows in plan_rows))
        if sum(row[1] for row in shards) != 2067:
            raise ValueError("Full conversion did not cover every source episode")
        print("B42_FULL_DATA " + json.dumps(shards), flush=True)
    if args.phase in ("all", "fit"):
        call = modal.Function.from_name(APP, "fit").spawn(args.run, args.epochs)
        print(f"B42_FULL_FIT_CALL {call.object_id}", flush=True)
        _track(args.run, call)
    elif args.phase == "track":
        if not args.call_id:
            parser.error("track requires --call-id")
        _track(args.run, modal.FunctionCall.from_id(args.call_id))


if __name__ == "__main__":
    main()
