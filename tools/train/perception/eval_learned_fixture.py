"""B16 evaluation: compare LearnedFixtureEstimator vs B12 estimate_fixture on held-out B35 test tars.

    python -m tools.train.perception.eval_learned_fixture --test-dir runs/b16-gt/test --weights runs/b16/export
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from policy.perception.fixture import estimate_fixture
from policy.perception.learned_fixture import LearnedFixtureEstimator
from tools.train.perception.fixture_data import Sample, read_samples
from tools.train.perception.train_fixture import score_row, summarise

PUBLIC_TASKS = {"bolt_and_nut_to_fixture", "bolt_to_tray"}


def _group_metrics(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = {
        "all": rows,
        "public_all": [r for r in rows if r["profile"] == "public" and r["task"] in PUBLIC_TASKS],
        "public_real_cell": [r for r in rows if r["profile"] == "public" and r["room"] == "real_cell"],
        "real_cell_all": [r for r in rows if r["room"] == "real_cell"],
        "eval_profile": [r for r in rows if r["profile"] == "eval"],
        "tasks_extra_public": [r for r in rows if r["profile"] == "public" and r["task"] not in PUBLIC_TASKS],
    }
    for room in ("workshop", "office", "industrial_bay", "real_cell"):
        groups[f"room_{room}"] = [r for r in rows if r["room"] == room]
    return {k: summarise(v) for k, v in groups.items() if v}


def evaluate_split(test_dir: Path, weights_dir: Path, device: str = "cuda",
                   out_dir: Path | None = None) -> dict:
    """Run both LearnedFixtureEstimator and B12 estimate_fixture on every step-0 frame in test_dir."""
    est_learned = LearnedFixtureEstimator(device=device)
    est_learned.load(weights_dir)

    paths = sorted(test_dir.glob("*.tar"))
    if not paths:
        raise ValueError(f"no test tars in {test_dir}")

    rows_learned, rows_b12 = [], []
    times_ms = []
    for p in paths:
        for s in read_samples(p):
            if s.step != 0:
                continue
            bgr = cv2.imdecode(np.frombuffer(s.jpeg, np.uint8), cv2.IMREAD_COLOR)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_l = est_learned.estimate(bgr, s.camera)
            if device == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_b = estimate_fixture(bgr, s.camera)

            rl = {"task": s.task, "seed": s.seed, **score_row(pred_l, s)}
            rb = {"task": s.task, "seed": s.seed, **score_row(pred_b, s)}
            rows_learned.append(rl)
            rows_b12.append(rb)

    times = np.array(times_ms)
    summary = {
        "n_episodes": len(rows_learned),
        "device": device,
        "latency_ms": {
            "p50": float(np.percentile(times, 50)),
            "p95": float(np.percentile(times, 95)),
            "max": float(times.max()),
        },
        "learned": _group_metrics(rows_learned),
        "b12": _group_metrics(rows_b12),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def latency_probe(weights_dir: Path, test_dir: Path, n_iters: int = 100) -> dict:
    """Measure load time, p50/p95 inference latency (including JPEG decode), and peak memory on CPU & GPU."""
    sample_tars = sorted(test_dir.glob("*.tar"))[:10]
    samples: list[Sample] = []
    for p in sample_tars:
        samples.extend(s for s in read_samples(p) if s.step == 0)
    if not samples:
        raise ValueError(f"no test samples in {test_dir}")

    results: dict[str, dict] = {}
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t_load0 = time.perf_counter()
        est = LearnedFixtureEstimator(device=dev)
        est.load(weights_dir)
        load_s = time.perf_counter() - t_load0

        # Warmup
        for s in samples[:5]:
            bgr = cv2.imdecode(np.frombuffer(s.jpeg, np.uint8), cv2.IMREAD_COLOR)
            est.estimate(bgr, s.camera)

        ts = []
        for i in range(n_iters):
            s = samples[i % len(samples)]
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            bgr = cv2.imdecode(np.frombuffer(s.jpeg, np.uint8), cv2.IMREAD_COLOR)
            est.estimate(bgr, s.camera)
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        gpu_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if dev == "cuda" else 0.0
        results[dev] = {
            "load_s": round(load_s, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "max_ms": round(float(arr.max()), 2),
            "rss_mb": round(rss_mb, 1),
            "gpu_mb": round(gpu_mb, 1),
        }
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    print(json.dumps(evaluate_split(args.test_dir, args.weights, args.device, args.out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
