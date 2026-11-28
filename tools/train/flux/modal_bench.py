"""B28 Modal-only FLUX baseline. Run ::dataset_main to check inputs without a GPU or HF secret."""

from __future__ import annotations

import base64
import gc
import json
import resource
import shutil
import subprocess
import threading
from importlib.metadata import version
from io import BytesIO
from math import ceil
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

try:
    import modal
except ImportError:
    modal = None

IMAGE = "ghcr.io/lucasucal/rc-policy:v13"
FLUX_CODE_REV = "aea7863fbbbda1e282fa7bde2054e290bf09b3f8"
MODEL = "black-forest-labs/flux-3-action-droid"
MODEL_REV = "7305ef6d95de95ca4100c2e117c23ce580307335"
BASE_MODEL = "black-forest-labs/flux-3-action-base"
BASE_REV = "d540a6a8034004c43eb81758d2ca6ab645882126"
DATASET = "w3joe/reality-check-dataset"
DATASET_REV = "v3.0"
CAMERAS = ("wrist", "left", "right")
RGB_SHAPE = (3, 360, 640)
VARIANTS = {"bf16": None, "fp8r": "variants/fp8r"}
BENCH_VARIANTS = (*VARIANTS, "base")
GPUS = ("RTX-PRO-6000", "B200", "L40S", "H100")
NATIVE_CHUNK_LEN = 32
RETURNED_CHUNK_LENGTHS = (16, NATIVE_CHUNK_LEN)
REPETITION_STEPS = 1200
PACK_ACT_BUDGET_S = 90
TEAM_ACT_TARGET_S = 60
GPU_TIMEOUT_S = 1200
CPU_TIMEOUT_S = 600
STAGE_TIMEOUT_S = 1800
WEIGHTS_ROOT = Path("/cache/weights")
OFFLINE_STAGE = Path("/cache/b28-offline")
OFFLINE_MOUNT = Path("/snapshot")
OFFLINE_GPU_TIMEOUT_S = 300
CACHE_GPU_TIMEOUT_S = 600
SCRATCH = Path("/scratch")
SCRATCH_LIMIT_BYTES = 8_000_000_000
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "HF_HOME": "/scratch/hf", "RC_WEIGHTS_DIR": str(OFFLINE_MOUNT / "weights"),
    "TMPDIR": str(SCRATCH), "XDG_CACHE_HOME": "/scratch/cache", "PYTHONDONTWRITEBYTECODE": "1",
    "TORCHINDUCTOR_CACHE_DIR": "/scratch/inductor", "TRITON_CACHE_DIR": "/scratch/triton",
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
    "TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE": "0",
}
GIB = 1024**3


def _snapshot(repo: str, revision: str | None, files: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, revision=revision, allow_patterns=files))


def _package_files(variant: str) -> list[str]:
    folder = VARIANTS[variant]
    prefix = f"{folder}/" if folder else ""
    return [prefix + name for name in ("config.json", "config.native.json", "manifest.json", "model.safetensors")]


def _weight_spec(spec: str) -> tuple[str, str, str | None]:
    body, _, revision = spec.partition("@")
    repo, _, path = body.partition(":")
    if not path:
        raise ValueError(f"expected a Hub weight spec with a path, got {spec!r}")
    return repo, path, revision or None


def _link_weight(path: Path, target: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_symlink():
        path.symlink_to(target)
    elif path.readlink() != target:
        raise ValueError(f"cached link points to the wrong snapshot: {path}")


def stage_weights() -> dict[str, Any]:
    """Build a /weights-style tree of links into persistent HF cache blobs, without touching manifests."""
    started = perf_counter()
    seconds = {}
    license_snapshot = _snapshot(MODEL, MODEL_REV, ["LICENSE.md"])
    _link_weight(WEIGHTS_ROOT / "LICENSE.md", license_snapshot / "LICENSE.md")
    for variant, folder in VARIANTS.items():
        stage_started = perf_counter()
        files = _package_files(variant)
        snapshot = _snapshot(MODEL, MODEL_REV, files)
        package = snapshot / folder if folder else snapshot
        dest = WEIGHTS_ROOT / variant
        for source in package.iterdir():
            if source.is_file() and source.relative_to(snapshot).as_posix() in files:
                _link_weight(dest / "droid" / source.name, source)
        config_name = "config.native.json" if (package / "config.native.json").is_file() else "config.json"
        config = json.loads((package / config_name).read_text())
        if config.get("trunk_weights"):
            raise ValueError("released DROID package unexpectedly still refers to a separate trunk")
        for kind in ("video_vae", "text_encoder"):
            repo, relative, revision = _weight_spec(config[f"{kind}_id"])
            files = [f"{relative}/*"] if kind == "text_encoder" else [relative]
            encoder_snapshot = _snapshot(repo, revision, files)
            name = "video_vae.safetensors" if kind == "video_vae" else kind
            _link_weight(dest / name, encoder_snapshot / relative)
        seconds[variant] = round(perf_counter() - stage_started, 3)

    stage_started = perf_counter()
    files = ["config.json", "flux-3-action-base.safetensors", "video_vae.safetensors", "text_encoder/*"]
    snapshot = _snapshot(BASE_MODEL, BASE_REV, files)
    _link_weight(WEIGHTS_ROOT / "base", snapshot)
    seconds["base"] = round(perf_counter() - stage_started, 3)
    return {"stage_s_by_variant": seconds, "stage_s": round(perf_counter() - started, 3)}


def droid_observation(sample: dict[str, Any]) -> dict[str, Any]:
    state = np.asarray(sample["observation.state"], dtype=np.float32)
    if state.shape != (7,) or not np.isfinite(state).all() or not 0 <= state[-1] <= 1:
        raise ValueError("expected six finite UR12e joint angles and a gripper opening in [0, 1]")
    # Latency only: slot 7 has no UR12e counterpart; DROID's public API expects closure.
    droid_state = np.zeros((1, 8), dtype=np.float32)
    droid_state[0, :6] = state[:6]
    droid_state[0, -1] = 1 - state[-1]
    task = sample["task"]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("missing demonstration instruction")
    batch = {"state": droid_state, "task": [task]}
    for view in CAMERAS:
        rgb = np.asarray(sample[f"observation.images.{view}"], dtype=np.float32)
        if rgb.shape != RGB_SHAPE or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
            raise ValueError(f"expected float RGB in [0, 1] with shape {RGB_SHAPE} for {view}")
        batch[f"images.{view}"] = rgb[None]
    return batch


def load_real_frames(episode: int, count: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(DATASET, revision=DATASET_REV, episodes=[episode], video_backend="pyav")
    if dataset.fps != 20:
        raise ValueError(f"expected 20 Hz, got {dataset.fps}")
    indices = np.linspace(0, len(dataset) - 1, num=min(count, len(dataset)), dtype=int).tolist()
    if not indices:
        raise ValueError(f"no frames in episode {episode}")
    frames = [droid_observation(dataset[index]) for index in indices]
    return frames, {
        "dataset": DATASET,
        "dataset_revision": DATASET_REV,
        "episode": episode,
        "sample_indices": indices,
        "fps": dataset.fps,
        "shapes": {key: list(value.shape) for key, value in frames[0].items() if key != "task"},
        "instructions": sorted({frame["task"][0] for frame in frames}),
    }


def copy_offline_weights(source: Path, dest: Path) -> None:
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns(".cache"))


def stage_offline_snapshot(episode: int, frames: int) -> dict[str, Any]:
    started = perf_counter()
    for variant in VARIANTS:
        dest = OFFLINE_STAGE / "weights" / variant
        if not dest.is_dir():
            temp = dest.with_name(dest.name + ".incomplete")
            if temp.exists():
                shutil.rmtree(temp)
            copy_offline_weights(WEIGHTS_ROOT / variant, temp)
            temp.rename(dest)
    observations, info = load_real_frames(episode, frames)
    arrays = {key: np.concatenate([sample[key] for sample in observations]) for key in
              ("state", *(f"images.{camera}" for camera in CAMERAS))}
    arrays["task"] = np.asarray([sample["task"][0] for sample in observations])
    np.savez(OFFLINE_STAGE / "frames.npz", **arrays)
    (OFFLINE_STAGE / "frames.json").write_text(json.dumps(info))
    return {**info, "offline_staging_s": perf_counter() - started}


def offline_frame_info(root: Path) -> dict[str, Any]:
    return json.loads((root / "frames.json").read_text())


def load_offline_frames(root: Path, episode: int, frames: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    info = offline_frame_info(root)
    if info["episode"] != episode or len(info["sample_indices"]) != frames:
        raise ValueError("offline inputs don't match the requested episode and frame count")
    with np.load(root / "frames.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    tasks = arrays.pop("task")
    return [
        {**{key: values[i:i + 1] for key, values in arrays.items()}, "task": [str(tasks[i])]}
        for i in range(frames)
    ], info


def deny_hub_calls() -> list[str]:
    import huggingface_hub
    from huggingface_hub import file_download

    attempts = []

    def deny(name: str):
        def denied(*_args: Any, **_kwargs: Any) -> Any:
            attempts.append(name)
            raise RuntimeError(f"unexpected Hugging Face Hub call in the offline benchmark: {name}")
        return denied

    huggingface_hub.hf_hub_download = file_download.hf_hub_download = deny("hf_hub_download")
    huggingface_hub.snapshot_download = deny("snapshot_download")
    huggingface_hub.HfApi.model_info = deny("model_info")
    huggingface_hub.HfApi.dataset_info = deny("dataset_info")
    return attempts


def directory_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def copy_compile_cache(source: Path, dest: Path) -> int:
    source, dest = source / "inductor", dest / "inductor"
    files = []
    for file in source.rglob("*"):
        if file.is_file() and not file.is_symlink():
            rel = file.relative_to(source)
            if rel.parts[0] == "fxgraph" or file.suffix == ".py":
                files.append(rel)
    total = sum((source / rel).stat().st_size for rel in files)
    if not 0 < total <= SCRATCH_LIMIT_BYTES:
        raise ValueError(f"compiler cache must be nonempty and at most 8 GB; found {total} bytes")
    for rel in files:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / rel, target)
    return total


def offline_benchmark(
    variant: str, episode: int, frames: int, warmup: int, calls: int, compile_model: bool,
    memory_limit_gib: float | None, offload_text: bool,
) -> dict[str, Any]:
    attempts = deny_hub_calls()
    result = benchmark(variant, episode, frames, warmup, calls, compile_model, memory_limit_gib, offload_text, True)
    if attempts:
        raise RuntimeError(f"offline Hub calls attempted: {attempts}")
    return {**result, "hub_calls": len(attempts), "network_blocked": True}


def benchmark_staged_compile(variant: str) -> dict[str, Any]:
    info = offline_frame_info(OFFLINE_MOUNT)
    return offline_benchmark(variant, info["episode"], len(info["sample_indices"]), 4, 1, True, None, False)


def benchmark_compile_cache(variant: str, replay: bool) -> dict[str, Any]:
    from torch._dynamo.utils import counters

    source = OFFLINE_MOUNT / "weights" / variant / "compile-cache"
    started = perf_counter()
    payload_size = copy_compile_cache(source, SCRATCH) if replay else None
    copy_s = perf_counter() - started
    result = benchmark_staged_compile(variant)
    scratch_size = directory_bytes(SCRATCH)
    if scratch_size > SCRATCH_LIMIT_BYTES:
        raise ValueError(f"/scratch used {scratch_size} bytes, over the 8 GB limit")
    if not replay and result["inference_failure"] is None:
        payload_size = copy_compile_cache(SCRATCH, source)
    return {**result, "cache_replay": replay, "cache_payload_bytes": payload_size,
            "cache_copy_s": copy_s if replay else None, "scratch_bytes_after_warmup": scratch_size,
            "fx_graph_cache_hits": counters["inductor"]["fxgraph_cache_hit"],
            "fx_graph_cache_misses": counters["inductor"]["fxgraph_cache_miss"]}


def encode_jpegs(observation: dict[str, Any]) -> dict[str, bytes]:
    from PIL import Image

    encoded = {}
    for view in CAMERAS:
        rgb = observation[f"images.{view}"][0].transpose(1, 2, 0)
        with BytesIO() as output:
            Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(output, "JPEG", quality=90, subsampling=0)
            encoded[view] = base64.b64encode(output.getvalue())
    return encoded


def decode_jpegs(encoded: dict[str, bytes]) -> dict[str, np.ndarray]:
    from PIL import Image

    _, height, width = RGB_SHAPE
    cameras = {}
    for view in CAMERAS:
        with Image.open(BytesIO(base64.b64decode(encoded[view]))) as jpeg:
            rgb = jpeg.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
            cameras[f"images.{view}"] = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    return cameras


def _percentiles(times_ms: list[float]) -> dict[str, float]:
    return {f"p{q}_ms": float(np.percentile(times_ms, q)) for q in (50, 95)}


def estimate_act_seconds(
    plans: dict[int, dict[str, float]], jpeg_ms: dict[str, float]
) -> dict[int, dict[str, Any]]:
    estimates = {}
    for returned_steps, latency in plans.items():
        calls = ceil(REPETITION_STEPS / returned_steps)
        seconds = {f"p{q}_s": calls * (latency[f"p{q}_ms"] + jpeg_ms[f"p{q}_ms"]) / 1000 for q in (50, 95)}
        estimates[returned_steps] = {
            "calls_per_rep": calls,
            "runner_chunk_legal": returned_steps <= 16,
            **seconds,
            "p95_within_pack_budget": seconds["p95_s"] <= PACK_ACT_BUDGET_S,
            "p95_within_team_target": seconds["p95_s"] <= TEAM_ACT_TARGET_S,
        }
    return estimates


def _gpu_memory_gib() -> float:
    used = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return sum(float(line) for line in used.splitlines()) / 1024


class MemoryPeaks:
    def __init__(self, *, children: bool = False) -> None:
        self.gpu_gib = 0.0
        self.combined_gib = 0.0
        self.error: Exception | None = None
        self.children = children
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._sample, daemon=True)

    def _read(self) -> None:
        gpu_gib = _gpu_memory_gib()
        rss_kib = int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                           if line.startswith("VmRSS:")))
        if self.children:
            import psutil

            for child in psutil.Process().children(recursive=True):
                try:
                    rss_kib += child.memory_info().rss // 1024
                except psutil.NoSuchProcess:
                    continue
        self.gpu_gib = max(self.gpu_gib, gpu_gib)
        self.combined_gib = max(self.combined_gib, gpu_gib + rss_kib * 1024 / GIB)

    def _sample(self) -> None:
        try:
            while not self._stop.wait(1):
                self._read()
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.error = exc

    def __enter__(self) -> MemoryPeaks:
        self._read()
        self._worker.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._worker.join()


def benchmark(
    variant: str, episode: int, frames: int, warmup: int, calls: int, compile_model: bool,
    memory_limit_gib: float | None, offload_text: bool, offline: bool = False,
) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    try:
        from flux_action.models.text_encoder import load_text_encoder, text_context
        from flux_action.models.transformer import JointSingleSeq, JointSingleSeqParams
        from flux_action.models.video_vae import load_video_vae
        from flux_action.policy import FluxActionPolicy
        from flux_action.processing import packing
    except ImportError as exc:
        raise RuntimeError("the benchmark image needs the pinned standalone FLUX Action loader") from exc

    started = perf_counter()
    natten_version = version("natten")
    root = (OFFLINE_MOUNT / "weights" if offline else WEIGHTS_ROOT) / variant
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is missing; run ::stage_main first")

    def load() -> Any:
        vae = load_video_vae(str(root / "video_vae.safetensors"))
        text = load_text_encoder(str(root / "text_encoder"))
        if variant == "base":
            state = load_file(str(root / "flux-3-action-base.safetensors"), device="cuda")
            state = {key.removeprefix("dit."): value for key, value in state.items()}
            with torch.device("meta"):
                trunk = JointSingleSeq(JointSingleSeqParams())
            trunk.load_state_dict({key: state[key] for key in trunk.state_dict()}, assign=True)
            vae.module.to("cuda")
            if compile_model:
                vae.module.compile_encoder()
            return trunk.eval(), vae, text if offload_text else text.to("cuda")
        policy = FluxActionPolicy.from_pretrained(
            root / "droid", video_vae=vae, text_encoder=text, device="cuda"
        )
        if offload_text:
            policy.set_text_encoder_offload(True)
        if not policy.prepare_inference(compile=compile_model):
            raise RuntimeError("native FLUX backend could not prepare this checkpoint")
        return policy

    def timed_load() -> tuple[Any, float]:
        load_started = perf_counter()
        model = load()
        torch.cuda.synchronize()
        return model, perf_counter() - load_started

    with MemoryPeaks() as memory:
        torch.cuda.reset_peak_memory_stats()
        model, first_load_s = timed_load()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model, warm_load_s = timed_load()
        observations, dataset_info = (
            load_offline_frames(OFFLINE_MOUNT, episode, frames) if offline else load_real_frames(episode, frames)
        )
        jpegs = [encode_jpegs(obs) for obs in observations]
        batches = [{**obs, **decode_jpegs(encoded)} for obs, encoded in zip(observations, jpegs, strict=True)]
        decode_ms = []
        for index in range(calls):
            call_started = perf_counter()
            decode_jpegs(jpegs[index % len(jpegs)])
            decode_ms.append((perf_counter() - call_started) * 1000)
        jpeg_latency = _percentiles(decode_ms)

        def predict(observation: dict[str, Any], returned_steps: int) -> None:
            batch = {
                key: torch.from_numpy(value).to("cuda") if isinstance(value, np.ndarray) else value
                for key, value in observation.items()
            }
            with torch.inference_mode():
                if variant == "base":
                    trunk, vae, text = model
                    cameras = torch.stack([batch[f"images.{view}"] for view in CAMERAS])
                    canvas = packing.materialize_video(cameras, None, "cuda")
                    latent = packing.encode_single_frame(vae, canvas[:, 0], single_frame=True)
                    if offload_text:
                        text.to("cuda")
                    try:
                        text_inputs = packing.pack_text(text_context(text, observation["task"][0], "cuda"))
                    finally:
                        if offload_text:
                            text.to("cpu")
                            torch.cuda.empty_cache()
                    text_inputs["vector"] = text_inputs["vector"].to(torch.bfloat16)
                    inputs = packing.pack_video(latent.repeat(1, 1, 2, 1, 1))
                    for stream, timestep in (("x_video_cond", 0.0), ("x_video", 1.0)):
                        inputs[stream + "_timesteps"] = torch.full(inputs[stream].shape[:2], timestep, device="cuda")
                    result = trunk(**text_inputs, **{key: value.to("cuda") for key, value in inputs.items()})
                    if not torch.isfinite(result["x_video"]).all().item():
                        raise ValueError("base produced a non-finite video latent")
                    torch.cuda.synchronize()
                    return
                actions = model.predict_action_chunk(batch)
                expected_shape = (1, NATIVE_CHUNK_LEN, 8)
                if actions.shape != expected_shape:
                    raise ValueError(f"expected DROID {expected_shape} output, got {actions.shape}")
                delivered = actions[0, :returned_steps].cpu().numpy()
            if not np.isfinite(delivered).all():
                raise ValueError("DROID predicted non-finite actions")

        warmup_started = perf_counter()
        warmup_s = None
        latency = {}
        failure = None
        try:
            for index in range(max(warmup, len(batches))):
                predict(batches[index % len(batches)], NATIVE_CHUNK_LEN)
            warmup_s = perf_counter() - warmup_started
            for returned_steps in ((0,) if variant == "base" else RETURNED_CHUNK_LENGTHS):
                latencies_ms = []
                for index in range(calls):
                    call_started = perf_counter()
                    predict(batches[index % len(batches)], returned_steps)
                    latencies_ms.append((perf_counter() - call_started) * 1000)
                latency[returned_steps] = {"calls": calls, **_percentiles(latencies_ms)}
        except Exception as exc:
            failure = {"stage": "warmup" if warmup_s is None else "inference",
                       "error": f"{type(exc).__name__}: {exc}"}
    peak = memory.combined_gib

    return {
        **dataset_info,
        "variant": variant,
        "model_revision": BASE_REV if variant == "base" else MODEL_REV,
        "flux_code_revision": FLUX_CODE_REV,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": str(torch.__version__),
        "compiled": compile_model,
        "offline": offline,
        "text_encoder_offload": offload_text,
        "natten_version": natten_version,
        "natten_backend": "flex-fna",
        "model_load_first_s_including_volume_io": first_load_s,
        "model_load_warm_s": warm_load_s,
        "warmup_s": warmup_s,
        "native_chunk_len": None if variant == "base" else NATIVE_CHUNK_LEN,
        "produces_actions": False if variant == "base" else True if latency else None,
        "latency_ms_by_returned_steps": None if variant == "base" else latency,
        "base_video_forward_latency_ms": latency.get(0) if variant == "base" else None,
        "base_video_forward_scope": "VAE, text encoder, one video-only DiT step" if variant == "base" else None,
        "three_view_jpeg_preprocess_ms": jpeg_latency,
        "act_estimate_by_returned_steps": None if variant == "base" else estimate_act_seconds(latency, jpeg_latency),
        "pack_act_budget_s": PACK_ACT_BUDGET_S,
        "team_act_target_s": TEAM_ACT_TARGET_S,
        "peak_torch_cuda_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_cpu_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB,
        "peak_sampled_gpu_gib": memory.gpu_gib,
        "peak_sampled_cpu_plus_gpu_gib": peak,
        "dashboard_memory_limit_gib": memory_limit_gib,
        "sampled_peak_within_dashboard_limit": None if memory_limit_gib is None or memory.error else peak <= memory_limit_gib,
        "memory_sampling_error": str(memory.error) if memory.error else None,
        "inference_failure": failure,
        "benchmark_seconds": perf_counter() - started,
    }


if modal is not None:
    app = modal.App("rc-b28-flux-bench")
    dataset_app = modal.App("rc-b28-flux-dataset")
    stage_app = modal.App("rc-b28-flux-stage")
    cache = modal.Volume.from_name("rc-b28-flux-cache", create_if_missing=True)
    base_image = modal.Image.from_registry(
        IMAGE, setup_dockerfile_commands=["ENTRYPOINT []"]
    ).env({
        "HF_HOME": "/cache/hf",
        "HF_HUB_OFFLINE": "0",
        "HF_DATASETS_OFFLINE": "0",
        "TRANSFORMERS_OFFLINE": "0",
        "F3_NATTEN_BACKEND": "flex-fna",
    })
    # No dependency resolution: use the v13 packages, adding only the standalone loader.
    flux_image = base_image.pip_install(
        f"flux-action @ https://github.com/black-forest-labs/flux-action/archive/{FLUX_CODE_REV}.tar.gz",
        extra_options="--no-deps",
    )

    @dataset_app.function(image=base_image, volumes={"/cache": cache}, cpu=2, memory=8192, timeout=CPU_TIMEOUT_S)
    def check_dataset(episode: int, frames: int) -> dict[str, Any]:
        started = perf_counter()
        _, info = load_real_frames(episode, frames)
        return {**info, "dataset_check_s": round(perf_counter() - started, 3)}

    @dataset_app.local_entrypoint()
    def dataset_main(episode: int = 0, frames: int = 4) -> None:
        if episode < 0 or frames < 1:
            raise ValueError("episode must be nonnegative and frames positive")
        print(json.dumps(check_dataset.remote(episode, frames), indent=2))

    @stage_app.function(
        image=base_image,
        volumes={"/cache": cache},
        secrets=[modal.Secret.from_name("huggingface")],
        cpu=4,
        memory=8192,
        timeout=STAGE_TIMEOUT_S,
    )
    def download_weights() -> dict[str, Any]:
        info = stage_weights()
        cache.commit()
        return info

    @stage_app.local_entrypoint()
    def stage_main() -> None:
        print(json.dumps(download_weights.remote(), indent=2))

    @stage_app.function(image=base_image, volumes={"/cache": cache}, cpu=2, memory=8192, timeout=CPU_TIMEOUT_S)
    def prepare_offline(episode: int, frames: int) -> dict[str, Any]:
        info = stage_offline_snapshot(episode, frames)
        cache.commit()
        return info

    @stage_app.local_entrypoint()
    def offline_stage_main(episode: int = 0, frames: int = 4) -> None:
        print(json.dumps(prepare_offline.remote(episode, frames), indent=2))

    @app.function(
        image=flux_image,
        volumes={"/cache": cache},
        gpu=GPUS[0],
        cpu=8,
        memory=65536,
        timeout=GPU_TIMEOUT_S,
        single_use_containers=True,
    )
    def check_gpu(
        variant: str, episode: int, frames: int, warmup: int, calls: int, compile_model: bool,
        memory_limit_gib: float | None, offload_text: bool,
    ) -> dict[str, Any]:
        return benchmark(variant, episode, frames, warmup, calls, compile_model, memory_limit_gib, offload_text)

    @app.function(
        image=flux_image,
        env=OFFLINE_ENV,
        volumes={OFFLINE_MOUNT: cache.with_mount_options(read_only=True, sub_path="/b28-offline")},
        gpu=GPUS[0], cpu=8, memory=65536, timeout=OFFLINE_GPU_TIMEOUT_S,
        single_use_containers=True, block_network=True,
    )
    def check_offline_gpu(
        variant: str, episode: int, frames: int, warmup: int, calls: int, compile_model: bool,
        memory_limit_gib: float | None, offload_text: bool,
    ) -> dict[str, Any]:
        return offline_benchmark(variant, episode, frames, warmup, calls, compile_model, memory_limit_gib, offload_text)

    @app.function(
        image=flux_image, env=OFFLINE_ENV,
        volumes={OFFLINE_MOUNT: cache.with_mount_options(sub_path="/b28-offline")},
        gpu=GPUS[0], cpu=8, memory=65536, timeout=CACHE_GPU_TIMEOUT_S,
        single_use_containers=True, block_network=True,
    )
    def prime_cache(variant: str) -> dict[str, Any]:
        result = benchmark_compile_cache(variant, replay=False)
        cache.commit()
        return result

    @app.function(
        image=flux_image, env=OFFLINE_ENV,
        volumes={OFFLINE_MOUNT: cache.with_mount_options(read_only=True, sub_path="/b28-offline")},
        gpu=GPUS[0], cpu=8, memory=65536, timeout=CACHE_GPU_TIMEOUT_S,
        single_use_containers=True, block_network=True,
    )
    def replay_cache(variant: str) -> dict[str, Any]:
        return benchmark_compile_cache(variant, replay=True)

    @app.local_entrypoint()
    def cache_main(variant: str, eager_p95_ms: float):
        if variant not in VARIANTS or not np.isfinite(eager_p95_ms) or eager_p95_ms <= 1000:
            raise ValueError("cache trial requires a DROID variant with measured eager p95 above 1000 ms")
        for worker in (prime_cache, replay_cache):
            result = worker.remote(variant)
            print(json.dumps(result, indent=2), flush=True)
            if result["inference_failure"]:
                raise RuntimeError(f"compiled caching trial failed for {variant}")

    @app.local_entrypoint()
    def main(
        gpu: str = GPUS[0],
        variant: str = "both",
        episode: int = 0,
        frames: int = 4,
        warmup: int = 4,
        calls: int = 20,
        compile_model: bool = False,
        memory_limit_gib: float = 0.0,
        offload_text: bool = False,
        offline: bool = False,
    ) -> None:
        if episode < 0 or min(frames, warmup, calls) < 1:
            raise ValueError("episode must be nonnegative and frames, warmup, calls positive")
        if not np.isfinite(memory_limit_gib) or memory_limit_gib < 0:
            raise ValueError("memory limit must be positive or zero (unknown)")
        if gpu not in GPUS or variant not in {"all", "both", *BENCH_VARIANTS}:
            raise ValueError(f"choose GPU from {GPUS} and variant from {(*BENCH_VARIANTS, 'both', 'all')}")
        selected = BENCH_VARIANTS if variant == "all" else tuple(VARIANTS) if variant == "both" else (variant,)
        if offline and ("base" in selected or compile_model):
            raise ValueError("offline snapshot is staged for eager DROID variants only")
        worker = (check_offline_gpu if offline else check_gpu).with_options(gpu=gpu)
        pending = {
            name: worker.spawn(name, episode, frames, warmup, calls, compile_model,
                               memory_limit_gib or None, offload_text)
            for name in selected
        }
        failed = []
        for name, call in pending.items():
            try:
                result = call.get()
            except Exception as exc:
                failed.append(name)
                print(json.dumps({"gpu_requested": gpu, "variant": name, "error": str(exc)}), flush=True)
            else:
                print(json.dumps(result, indent=2), flush=True)
                if result["inference_failure"]:
                    failed.append(name)
        if failed:
            raise RuntimeError(f"benchmark failed on {gpu} for {', '.join(failed)}")
