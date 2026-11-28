"""B28 Modal-only FLUX baseline. Run ::dataset_main to check inputs without a GPU or HF secret."""

from __future__ import annotations

import json
import resource
import subprocess
import threading
from importlib.metadata import version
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
DATASET = "w3joe/reality-check-dataset"
DATASET_REV = "v3.0"
CAMERAS = ("wrist", "left", "right")
RGB_SHAPE = (3, 360, 640)
VARIANTS = {"bf16": None, "fp8r": "variants/fp8r"}
NATIVE_CHUNK_LEN = 32
RETURNED_CHUNK_LENGTHS = (16, NATIVE_CHUNK_LEN)
GPU_TIMEOUT_S = 1800
CPU_TIMEOUT_S = 600
GIB = 1024**3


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


def _gpu_memory_gib() -> float:
    used = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=5,
    )
    return sum(float(line) for line in used.splitlines()) / 1024


class MemoryPeaks:
    def __init__(self) -> None:
        self.gpu_gib = 0.0
        self.combined_gib = 0.0
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._sample, daemon=True)

    def _read(self) -> None:
        gpu_gib = _gpu_memory_gib()
        rss_kib = int(next(line.split()[1] for line in Path("/proc/self/status").read_text().splitlines()
                           if line.startswith("VmRSS:")))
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
    variant: str, episode: int, frames: int, warmup: int, calls: int, compile_model: bool
) -> dict[str, Any]:
    import torch

    try:
        from flux_action.policy import FluxActionPolicy
    except ImportError as exc:
        raise RuntimeError("the benchmark image needs the pinned standalone FLUX Action loader") from exc

    natten_version = version("natten")
    with MemoryPeaks() as memory:
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        policy = FluxActionPolicy.from_pretrained(
            MODEL, revision=MODEL_REV, subfolder=VARIANTS[variant], device="cuda"
        )
        if not policy.prepare_inference(compile=compile_model):
            raise RuntimeError("native FLUX backend could not prepare this checkpoint")
        torch.cuda.synchronize()
        loaded = perf_counter()
        observations, dataset_info = load_real_frames(episode, frames)

        def predict(observation: dict[str, Any], returned_steps: int) -> None:
            batch = {
                key: torch.from_numpy(value).to("cuda") if isinstance(value, np.ndarray) else value
                for key, value in observation.items()
            }
            with torch.inference_mode():
                actions = policy.predict_action_chunk(batch)
                expected_shape = (1, NATIVE_CHUNK_LEN, 8)
                if actions.shape != expected_shape:
                    raise ValueError(f"expected DROID {expected_shape} output, got {actions.shape}")
                delivered = actions[0, :returned_steps].cpu().numpy()
            if not np.isfinite(delivered).all():
                raise ValueError("DROID predicted non-finite actions")

        warmup_started = perf_counter()
        for index in range(max(warmup, len(observations))):
            predict(observations[index % len(observations)], NATIVE_CHUNK_LEN)
        warmup_s = perf_counter() - warmup_started
        latency = {}
        for returned_steps in RETURNED_CHUNK_LENGTHS:
            latencies_ms = []
            for index in range(calls):
                call_started = perf_counter()
                predict(observations[index % len(observations)], returned_steps)
                latencies_ms.append((perf_counter() - call_started) * 1000)
            latency[returned_steps] = {
                "calls": calls,
                "p50_ms": float(np.percentile(latencies_ms, 50)),
                "p95_ms": float(np.percentile(latencies_ms, 95)),
            }

    return {
        **dataset_info,
        "variant": variant,
        "model_revision": MODEL_REV,
        "flux_code_revision": FLUX_CODE_REV,
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "torch": torch.__version__,
        "compiled": compile_model,
        "natten_version": natten_version,
        "natten_backend": "flex-fna",
        "model_load_s_including_hub_cache_io": loaded - started,
        "warmup_s": warmup_s,
        "native_chunk_len": NATIVE_CHUNK_LEN,
        "latency_ms_by_returned_steps": latency,
        "peak_torch_cuda_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "peak_cpu_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB,
        "peak_sampled_gpu_gib": memory.gpu_gib,
        "peak_sampled_cpu_plus_gpu_gib": memory.combined_gib,
        "memory_sampling_error": str(memory.error) if memory.error else None,
    }


if modal is not None:
    app = modal.App("rc-b28-flux-bench")
    dataset_app = modal.App("rc-b28-flux-dataset")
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

    @app.function(
        image=flux_image,
        volumes={"/cache": cache},
        secrets=[modal.Secret.from_name("huggingface")],
        gpu="L40S",
        cpu=8,
        memory=65536,
        timeout=GPU_TIMEOUT_S,
        single_use_containers=True,
    )
    def check_gpu(
        variant: str, episode: int, frames: int, warmup: int, calls: int, compile_model: bool
    ) -> dict[str, Any]:
        return benchmark(variant, episode, frames, warmup, calls, compile_model)

    @app.local_entrypoint()
    def main(
        gpu: str = "L40S",
        variant: str = "both",
        episode: int = 0,
        frames: int = 4,
        warmup: int = 4,
        calls: int = 20,
        compile_model: bool = False,
    ) -> None:
        if episode < 0 or min(frames, warmup, calls) < 1:
            raise ValueError("episode must be nonnegative and frames, warmup, calls positive")
        if gpu not in {"L40S", "H100"} or variant not in {"both", *VARIANTS}:
            raise ValueError("choose L40S or H100 and bf16, fp8r, or both")
        selected = tuple(VARIANTS) if variant == "both" else (variant,)
        worker = check_gpu.with_options(gpu=gpu)
        for name in selected:
            print(json.dumps(worker.remote(name, episode, frames, warmup, calls, compile_model), indent=2))
