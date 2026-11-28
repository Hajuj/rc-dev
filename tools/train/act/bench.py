"""B23: ActPolicy load time, act() latency and peak memory on this machine, with real-size JPEGs.

    RC_WEIGHTS_DIR=runs/<HHMM>-act/weights PYTHONPATH=rc_sdk:. python -m tools.train.act.bench [--queries 100]
    RC_ACT_DEVICE=cpu ... python -m tools.train.act.bench       # the CPU fallback

Each query is a new step of one episode with `joint_pos` following the commanded target, so every call runs the
network (a repeated step would be served from the cache). Peak memory is the process's peak resident set.
"""
from __future__ import annotations

import argparse
import base64
import json
import resource
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_DIR = REPO_ROOT / "scripts" / "sample_obs"
VIEWS = ("wrist", "left", "right")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queries", type=int, default=100)
    args = ap.parse_args()
    started = time.perf_counter()
    from policy.common.config import HOME_Q
    from policy.learned.act_policy import ActPolicy
    from policy.safety import validate_action

    policy = ActPolicy()
    policy.load()
    ready_s = time.perf_counter() - started
    images = {v: base64.b64encode((SAMPLE_DIR / f"{v}.jpg").read_bytes()).decode() for v in VIEWS}
    goal = {v: base64.b64encode((SAMPLE_DIR / f"goal-{v}.jpg").read_bytes()).decode() for v in VIEWS}
    q, step, times = list(HOME_Q), 0, []
    for _ in range(args.queries):
        obs = {"episode_id": "bench", "step": step, "images": images, "goal": goal,
               "proprio": {"joint_pos": q, "gripper": 1.0}}
        t0 = time.perf_counter()
        action = policy.act(obs)
        times.append(1000 * (time.perf_counter() - t0))
        for values, _ in validate_action(action):
            q = [a + b for a, b in zip(q, values)]
            step += 1
    times.sort()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 1024 / (1024 if sys.platform == "darwin" else 1)   # bytes on macOS, kilobytes on Linux
    print(json.dumps({
        "device": str(policy.device), "model_ready": policy.net is not None,
        "import_load_warmup_s": round(ready_s, 2), "load_s": round(policy.load_s, 2),
        "act_p50_ms": round(times[len(times) // 2], 1), "act_p95_ms": round(times[int(len(times) * 0.95)], 1),
        "act_max_ms": round(times[-1], 1), "queries": len(times), "steps": step,
        "act_s_per_1200_steps": round(sum(times) / 1000 * 1200 / max(step, 1), 1),
        "peak_rss_mb": round(peak_mb)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
