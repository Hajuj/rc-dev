"""On-demand TeamPolicy MP4s from the contestant pack's in-process engine.

Run with MUJOCO_GL=egl python -m tools.eval.render_video --weights weights/<snapshot>
--out ~/videos. Requires ffmpeg with libx264. Never called by the eval suites.
"""
from __future__ import annotations

import argparse
import base64
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ("wrist", "left", "right")
WIDTH, HEIGHT = 400, 225
FOOTER = 50


def _caption(frame: np.ndarray, value: str, position: tuple[int, int]) -> None:
    cv2.putText(frame, value, position, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, value, position, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)


def _phase(policy: Any) -> str:
    controller = getattr(policy.episode, "controller", None)
    phase = getattr(getattr(controller, "state", None), "phase", None)
    return getattr(phase, "value", "n/a")


def _frame(env: Any, packet: dict, policy: Any, title: str, outcome: str) -> np.ndarray:
    grid = np.zeros((2 * HEIGHT + FOOTER, 2 * WIDTH, 3), np.uint8)
    images = packet["observation"]["images"]
    for index, name in enumerate((*VIEWS, "overview")):
        if name == "overview":
            rgb = env._grab(env.data, "orbit", (WIDTH, HEIGHT))
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            encoded = np.frombuffer(base64.b64decode(images[name]), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        y, x = divmod(index, 2)
        tile = grid[y * HEIGHT:(y + 1) * HEIGHT, x * WIDTH:(x + 1) * WIDTH]
        tile[:] = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        _caption(tile, name, (10, 22))
    _caption(grid, title, (10, 2 * HEIGHT + 18))
    _caption(grid, (f"step {packet['step']} | phase {_phase(policy)} | flange {env._box.speed(env.data):.3f} m/s"
                    f" | {outcome}"), (10, 2 * HEIGHT + 40))
    return grid


def render_episode(env: Any, manager: Any, policy: Any, task: str, seed: int, max_steps: int,
                   title: str, output: Path, ffmpeg: str) -> dict:
    env.set_orbit(135, 38)
    packet = manager.reset({"task_id": task, "seed": seed, "max_steps": max_steps})
    previous = _frame(env, packet, policy, title, "running")
    act_seconds = 0.0
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{2 * WIDTH}x{2 * HEIGHT + FOOTER}", "-r", "20", "-i", "-", "-an", "-c:v", "libx264",
           "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
        assert writer.stdin is not None
        while not packet["done"] and act_seconds < 60:
            start = time.perf_counter()
            action = policy.act(dict(packet["observation"], episode_id=packet["episode_id"]))
            act_seconds += time.perf_counter() - start
            next_packet = manager.step({"step": packet["step"], "episode_id": packet["episode_id"],
                                        "action": action})
            for _ in range(next_packet["step"] - packet["step"]):
                writer.stdin.write(previous.tobytes())
            packet = next_packet
            if not packet["done"] and act_seconds < 60:
                previous = _frame(env, packet, policy, title, "running")
        stop = packet.get("info", {}).get("protective_stop")
        if stop:
            reason = "protective_stop"
            outcome = f"{reason}: {stop['limit']} ({stop['value']:.3f})"
        else:
            reason = ("success" if packet.get("success") else "step_budget" if packet["done"] else "act_budget")
            outcome = reason
        final = _frame(env, packet, policy, title, outcome).tobytes()
        for _ in range(40):
            writer.stdin.write(final)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError(f"ffmpeg could not write {output}")
    return {"path": str(output), "task": task, "seed": seed, "steps": packet["step"],
            "success": bool(packet.get("success")), "quality": packet.get("quality"),
            "end_reason": reason, "protective_stop": stop, "act_seconds": round(act_seconds, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=ROOT / "pack")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", help="Public task IDs; defaults to all public tasks")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-steps", type=int, choices=range(1, 1201), metavar="1..1200", default=1200)
    parser.add_argument("--label", default="TeamPolicy")
    args = parser.parse_args()
    pack = args.pack.resolve()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not (pack / "engine").is_dir() or not args.weights.is_dir():
        parser.error("ffmpeg, an unpacked contestant pack and a local weights snapshot are required")
    sys.path[:0] = [str(pack / "engine"), str(ROOT / "rc_sdk")]
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    manager_cls = importlib.import_module("rc_engine.episode").EpisodeManager
    make_env = importlib.import_module("rc_engine.tasks").make_env
    public = importlib.import_module("rc_engine.tasks.tabletop").PUBLIC_IDS
    policy_cls = importlib.import_module("policy.entry").TeamPolicy
    tasks = args.tasks or public
    if set(tasks) - set(public):
        parser.error("only public contestant-pack tasks are supported")
    revision = (pack / "PUBLISHED_FROM").read_text().strip()[:8]
    args.out.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        for seed in args.seeds:
            output = args.out / f"{task}-s{seed}.mp4"
            if output.exists():
                raise FileExistsError(output)
            env = make_env(task)
            try:
                policy = policy_cls()
                policy.load()
                title = f"{task} / seed {seed} / {args.label} / {revision}"
                result = render_episode(env, manager_cls({task: env}, 90), policy, task, seed,
                                        args.max_steps, title, output, ffmpeg)
                print(json.dumps(result), flush=True)
            finally:
                env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
