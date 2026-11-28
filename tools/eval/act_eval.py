"""B23: score ActPolicy with the pack's runner on several local engine + policy-server pairs in parallel.

Start one engine per lane first (the engine serves one episode at a time), e.g. three:

    cd pack/engine && MUJOCO_GL=cgl .venv/bin/python -m rc_engine --port 8231 --task-packs <packs dir> --tasks a,b,c
    python -m tools.eval.act_eval --weights runs/<HHMM>-act/weights --engines 8231,8232,8233 \
        --tasks a,b,c --seeds 0-4 --profile public --out runs/<HHMM>-act/eval-public

One ActPolicy server (`python -m rc_sdk --policy policy.learned.act_policy:ActPolicy`) is started per engine. The
table adds what tools/eval/run_eval.py's lacks for a learned policy: protective stops and the TCP force peak (the real arm stops at 150 N).
Peak memory is each policy server's largest sampled RSS (not the judged image's accounting).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tools.eval.run_eval import REPO_ROOT, EvalConfig, _percentile, _pack_revision, run_episodes

POLICY_CLASS = "policy.learned.act_policy:ActPolicy"
READY_TIMEOUT_S = 300.0


def start_policy(weights: Path, port: int, python: str, log: Path) -> tuple[subprocess.Popen, float]:
    """An ActPolicy server; returns it with the seconds from launch to /readyz (import + load + warm-up)."""
    env = {**os.environ, "RC_WEIGHTS_DIR": str(weights),
           "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "rc_sdk"), str(REPO_ROOT)])}
    started = time.monotonic()
    proc = subprocess.Popen([python, "-m", "rc_sdk", "--policy", POLICY_CLASS, "--port", str(port)],
                            cwd=REPO_ROOT, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT)
    while time.monotonic() - started < READY_TIMEOUT_S:
        if proc.poll() is not None:
            raise RuntimeError(f"policy server on {port} exited with {proc.returncode}; see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=2) as resp:
                if json.loads(resp.read()).get("ready"):
                    return proc, time.monotonic() - started
        except OSError:
            pass
        time.sleep(0.25)
    proc.kill()
    raise TimeoutError(f"policy server on {port} not ready; see {log}")


def rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return round(int(out) / 1024, 1) if out.isdigit() else 0.0


def watch_rss(pids: list[int], peaks: list[float], stop: threading.Event, period_s: float = 2.0) -> None:
    """Keep the largest resident set seen for each policy server until `stop` is set."""
    while not stop.wait(period_s):
        for i, pid in enumerate(pids):
            peaks[i] = max(peaks[i], rss_mb(pid))


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if r["success"]]
    act_ms = [ms for r in rows for ms in r.get("act_ms", [])]
    limits = Counter(r["quality_limit"] for r in done if r.get("quality_limit"))
    stops = [r for r in rows if r.get("end_reason") == "protective_stop"]
    force = [float((r.get("safety_peaks") or {}).get("tcp_force_n", 0.0)) for r in rows]
    return {
        "n": len(rows), "completed": len(done),
        "mean_points": statistics.fmean(r["score"] or 0.0 for r in rows) if rows else 0.0,
        "mean_q": statistics.fmean(r["quality"] or 0.0 for r in done) if done else None,
        "limits": ", ".join(f"{k} ×{v}" for k, v in limits.most_common(2)) or "–",
        "median_steps": statistics.median(r["steps"] for r in done) if done else None,
        "protective_stops": len(stops),
        "max_force_n": max(force) if force else None,
        "act_p95_ms": _percentile(act_ms, 95),
        "act_s_max_rep": max((r.get("policy_seconds", 0.0) for r in rows), default=0.0),
        "end_reasons": ", ".join(f"{k} ×{v}" for k, v in Counter(str(r.get("end_reason")) for r in rows).most_common()),
    }


def table(rows: list[dict[str, Any]]) -> str:
    def fmt(value: Any, spec: str) -> str:
        return "–" if value is None else format(value, spec)
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["task"], []).append(row)
    groups["ALL"] = rows
    lines = ["| task | completed/N | mean pts | mean Q | limited by | median steps | protective stops | max TCP force N | "
             "/act p95 ms | max /act s per rep | end reasons |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for task, reps in groups.items():
        s = summarise(reps)
        lines.append(f"| {task} | {s['completed']}/{s['n']} | {s['mean_points']:.1f} | {fmt(s['mean_q'], '.2f')} | "
                     f"{s['limits']} | {fmt(s['median_steps'], '.0f')} | {s['protective_stops']} | "
                     f"{fmt(s['max_force_n'], '.0f')} | {fmt(s['act_p95_ms'], '.0f')} | {s['act_s_max_rep']:.1f} | "
                     f"{s['end_reasons']} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", type=Path, required=True, help="directory holding act/ (the /weights layout)")
    ap.add_argument("--engines", required=True, help="comma-separated local engine ports, one lane each")
    ap.add_argument("--policy-base-port", type=int, default=8261)
    ap.add_argument("--policy-python", default=sys.executable)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--profile", choices=("public", "eval"), default="public")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ports = [int(p) for p in args.engines.split(",")]
    tasks = [t for t in args.tasks.split(",") if t]
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    servers = [start_policy(args.weights, args.policy_base_port + i, args.policy_python, args.out / f"policy-{i}.log")
               for i in range(len(ports))]
    load_s = [round(seconds, 2) for _, seconds in servers]
    lanes = [tasks[i::len(ports)] for i in range(len(ports))]

    def run_lane(i: int) -> list[dict[str, Any]]:
        if not lanes[i]:
            return []
        config = EvalConfig(tasks=lanes[i], seeds=seeds, profile=args.profile, max_steps=args.max_steps)
        return run_episodes(f"http://127.0.0.1:{ports[i]}", f"http://127.0.0.1:{args.policy_base_port + i}", config)

    rss, stop = [0.0] * len(servers), threading.Event()
    watcher = threading.Thread(target=watch_rss, args=([proc.pid for proc, _ in servers], rss, stop), daemon=True)
    watcher.start()
    try:
        with ThreadPoolExecutor(len(ports)) as pool:
            rows = [row for lane in pool.map(run_lane, range(len(ports))) for row in lane]
    finally:
        stop.set()
        for proc, _ in servers:
            proc.terminate()
    order = {task: i for i, task in enumerate(tasks)}
    rows.sort(key=lambda r: (order.get(r["task"], 0), r["seed"]))
    head = (f"ActPolicy · weights {args.weights} · pack {_pack_revision()} · profile {args.profile} · seeds "
            f"{args.seeds} · policy ready in {load_s} s · policy peak RSS {rss} MB")
    text = head + "\n\n" + table(rows)
    print(text)
    (args.out / "episodes.json").write_text(json.dumps({"head": head, "load_s": load_s, "rss_mb": rss,
                                                        "episodes": rows}))
    (args.out / "report.md").write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
