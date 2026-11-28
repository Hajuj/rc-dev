"""Benchmark the LeRobot observation-to-chunk path without issuing robot actions."""
from __future__ import annotations

import io
import math
import os
import statistics
import threading
import time
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Callable

CAMERAS = ("wrist", "left", "right")
WIDTH, HEIGHT = 640, 360
STEPS_PER_REP = 1200
MAX_REPLY_ACTIONS = 16
TARGET_SECONDS = 50.0
STATE = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307, 1.0)
INSTRUCTION = "Pick up the bolt and place it in the tray."


def latency_stats(samples: list[float], chunk: int) -> dict:
    if not 1 <= chunk <= MAX_REPLY_ACTIONS:
        raise ValueError(f"Illegal execution chunk: {chunk}")
    p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
    calls = math.ceil(STEPS_PER_REP / chunk)
    return {
        "p50_s": statistics.median(samples), "p95_s": p95, "max_s": max(samples),
        "actions_per_reply": chunk, "calls_per_rep": calls, "projected_p95_s_per_rep": p95 * calls,
        "under_50_s": p95 * calls <= TARGET_SECONDS,
    }


class PeakMemory:
    def __init__(self, read_bytes: Callable[[], tuple[int, int]]) -> None:
        self.read_bytes = read_bytes
        self.peak = [0, 0, 0]
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while True:
            cpu, gpu = self.read_bytes()
            self.peak = [max(previous, now) for previous, now in zip(self.peak, (cpu, gpu, cpu + gpu))]
            if self.stop.wait(0.02):
                return

    def __enter__(self) -> PeakMemory:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()


def _load_model(name: str, weights: Path, adapter: Path | None):
    import torch
    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig

    if name == "cosmos3-edge":
        from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3EdgePolicy
        from lerobot.policies.cosmos3.processor_cosmos3 import make_cosmos3_pre_post_processors

        keys = [f"observation.images.{cam}" for cam in CAMERAS]
        config = PreTrainedConfig.from_pretrained(adapter or weights, local_files_only=True)
        config.device = "cuda"
        config.dtype = torch.bfloat16
        if adapter is None:
            config.fps = 20.0
            config.view_size = (HEIGHT, WIDTH)
            config.action_feature_names = [*(f"joint_{i}" for i in range(6)), "gripper_0"]
            config.input_features = {
                "observation.state": PolicyFeature(FeatureType.STATE, (len(STATE),)),
                **{key: PolicyFeature(FeatureType.VISUAL, (3, HEIGHT, WIDTH)) for key in keys},
            }
            config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (len(STATE),))}
        config.tokenizer_name = str(weights / "tokenizer")
        model = Cosmos3EdgePolicy.from_pretrained(weights, config=config, local_files_only=True)
        if adapter is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("The adapter probe requires PEFT from the v13 image") from exc
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload()
        pre, post = make_cosmos3_pre_post_processors(config)
    elif name == "smolvla":
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        keys = [f"observation.images.camera{i}" for i in range(1, len(CAMERAS) + 1)]
        config = PreTrainedConfig.from_pretrained(weights, local_files_only=True)
        config.device = "cuda"
        config.vlm_model_name = str(weights / "vlm")
        config.load_vlm_weights = True
        model = SmolVLAPolicy.from_pretrained(weights, config=config, local_files_only=True)
        pre, post = make_pre_post_processors(
            config, pretrained_path=str(weights),
            preprocessor_overrides={"tokenizer_processor": {"tokenizer_name": config.vlm_model_name}},
        )
    else:
        raise ValueError(f"Unknown benchmark model: {name}")
    return model, pre, post, keys, len(STATE) if name == "cosmos3-edge" else config.input_features["observation.state"].shape[0]


def run(name: str, weights: Path, images: tuple[bytes, ...], warmups: int, repeats: int,
        adapter: Path | None = None) -> dict:
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not weights.is_dir():
        raise ValueError("Run with HF_HUB_OFFLINE=1 and a local weights directory")
    if len(images) != len(CAMERAS) or warmups < 1 or repeats < 1:
        raise ValueError("Require three JPEGs and positive warmup and measurement counts")
    if adapter is not None and (name != "cosmos3-edge" or not adapter.is_dir()):
        raise ValueError("Require a local Cosmos3-Edge adapter directory")

    import numpy as np
    import psutil
    import torch
    from PIL import Image

    pynvml = import_module("pynvml")
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    process = psutil.Process()
    gpu_baseline = int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)

    def memory() -> tuple[int, int]:
        gpu = int(pynvml.nvmlDeviceGetMemoryInfo(handle).used) - gpu_baseline
        return process.memory_info().rss, max(0, gpu)

    try:
        with PeakMemory(memory) as peak:
            start = time.perf_counter()
            torch.manual_seed(42)
            torch.cuda.init()
            model, pre, post, keys, state_dim = _load_model(name, weights, adapter)
            torch.cuda.synchronize()
            load_s = time.perf_counter() - start
            print(f"{name}: loaded in {load_s:.3f}s on {torch.cuda.get_device_name()}", flush=True)

            def act() -> tuple[int, int]:
                obs = {"task": INSTRUCTION, "observation.state": torch.tensor(STATE[:state_dim])}
                for key, jpeg in zip(keys, images):
                    with Image.open(io.BytesIO(jpeg)) as image:
                        if image.size != (WIDTH, HEIGHT):
                            raise ValueError(f"Unexpected JPEG size: {image.size}")
                        pixels = np.array(image.convert("RGB"))
                    obs[key] = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)
                with torch.inference_mode():
                    chunk = model.predict_action_chunk(pre(obs))
                    action = post(chunk[:, :MAX_REPLY_ACTIONS])
                expected_steps = MAX_REPLY_ACTIONS if adapter else min(chunk.shape[1], MAX_REPLY_ACTIONS)
                if action.shape != (1, expected_steps, state_dim) or not torch.isfinite(action).all().item():
                    raise ValueError(f"Invalid prediction: shape {tuple(action.shape)}")
                torch.cuda.synchronize()
                return chunk.shape[1], action.shape[1]

            for _ in range(warmups):
                predicted, executed = act()
            samples = []
            for i in range(repeats):
                start = time.perf_counter()
                _, executed = act()
                samples.append(time.perf_counter() - start)
                print(f"{name}: sample {i + 1}/{repeats} {samples[-1]:.3f}s", flush=True)
                if sum(samples) > TARGET_SECONDS:
                    break
    finally:
        pynvml.nvmlShutdown()

    gib = 1024**3
    return {
        "model": name, "gpu": torch.cuda.get_device_name(), "load_s": load_s,
        "adapter": str(adapter) if adapter else None,
        "camera_size": [WIDTH, HEIGHT], "cameras": list(CAMERAS), "predicted_chunk": predicted,
        "pinned_versions": {pkg: version(pkg) for pkg in ("lerobot", "torch", "transformers", "diffusers")},
        "peak_cpu_gib": peak.peak[0] / gib, "peak_gpu_gib": peak.peak[1] / gib,
        "peak_combined_gib": peak.peak[2] / gib, "samples": len(samples),
        **latency_stats(samples, executed),
    }
