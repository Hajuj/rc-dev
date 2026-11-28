"""Watch one Reality Check episode: an MP4 of the three policy cameras (plus the goal and two
45-degree overview cameras), or the interactive MuJoCo 3D viewer.

Runs the public engine in-process (no HTTP engine needed) with the engine's own Python env:

    # video of a held arm (no policy), seed 0
    pack/engine/.venv/bin/python tools/watch.py --task bolt_to_tray --seed 0

    # video of our policy driving the arm (policy server running on :8080)
    pack/engine/.venv/bin/python tools/watch.py --task bolt_and_nut_to_fixture --seed 3 \
        --policy http://127.0.0.1:8080 --steps 1200

    # interactive 3D viewer of the episode's start scene (drag to orbit, double-click to select)
    pack/engine/.venv/bin/python tools/watch.py --task bolt_to_tray --seed 1 --viewer

On macOS set MUJOCO_GL=cgl; on Linux with an NVIDIA GPU, MUJOCO_GL=egl.
For MP4 output, install the engine's demo group once: (cd pack/engine && uv sync --group demo).
Without it, PNG frames are written instead.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
import uuid
from pathlib import Path

import numpy as np

HOLD = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
TILE_W, TILE_H = 480, 270  # every tile is 480x270 (640x360 scaled by 0.75)


def _engine_dir(arg: str | None) -> Path:
    candidates = [Path(arg)] if arg else [Path("pack/engine"), Path("../reality-check-contestants/engine")]
    for c in candidates:
        if (c / "rc_engine").is_dir():
            return c.resolve()
    sys.exit(f"rc_engine not found in {[str(c) for c in candidates]}; pass --engine-dir")


def _tile(img: np.ndarray, label: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    pil = Image.fromarray(img).resize((TILE_W, TILE_H))
    ImageDraw.Draw(pil).text((6, 4), label, fill=(255, 255, 0))
    return np.asarray(pil)


def _grid(views: dict[str, np.ndarray], goal: np.ndarray, audience: dict[str, np.ndarray], header: str) -> np.ndarray:
    from PIL import Image, ImageDraw

    top = [_tile(views[k], k) for k in ("wrist", "left", "right")]
    bottom = [_tile(goal, "goal (wrist)")] + [_tile(v, k) for k, v in list(audience.items())[:2]]
    while len(bottom) < 3:
        bottom.append(np.zeros_like(top[0]))
    frame = np.vstack([np.hstack(top), np.hstack(bottom)])
    pil = Image.fromarray(frame)
    ImageDraw.Draw(pil).text((6, frame.shape[0] // 2 + 4 + 14), header, fill=(0, 255, 255))
    return np.asarray(pil)


def _post_act(url: str, packet: dict) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/act", data=json.dumps(packet).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())["action"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--room", default=None, help="workshop | office | industrial_bay | real_cell")
    ap.add_argument("--policy", default=None, help="policy server URL, e.g. http://127.0.0.1:8080 (default: hold still)")
    ap.add_argument("--steps", type=int, default=200, help="max control steps (judged: 1200)")
    ap.add_argument("--every", type=int, default=2, help="record every Nth step")
    ap.add_argument("--out", default=None, help="output folder (default runs/watch-<task>-<seed>)")
    ap.add_argument("--engine-dir", default=None, help="folder containing rc_engine/ (default pack/engine)")
    ap.add_argument("--viewer", action="store_true", help="open the interactive MuJoCo viewer on the start scene")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
    os.environ["RC_AUDIENCE_CAMERAS"] = "1"  # two extra 45-degree views, for watching only
    sys.path.insert(0, str(_engine_dir(args.engine_dir)))
    from rc_engine.schema import encode_obs, parse_action
    from rc_engine.tasks import make_env

    env = make_env(args.task)
    if hasattr(env, "configure_episode"):
        env.configure_episode("three_view", None, None)
    options = {"profile": "public", **({"room": args.room} if args.room else {})}
    raw = env.reset(args.seed, options=options)
    print(f"task={args.task} seed={args.seed} instruction={env.spec.sentence()!r}", flush=True)

    if args.viewer:
        import mujoco.viewer

        mujoco.viewer.launch(env.model, env.data)  # blocks until the window is closed
        return

    out = Path(args.out or f"runs/watch-{args.task}-{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    obs = encode_obs(env.spec, 0, raw, 90)
    goal = np.asarray(Image.open(__import__("io").BytesIO(
        __import__("base64").b64decode(obs["goal"]["wrist"]))).convert("RGB"))
    episode_id = uuid.uuid4().hex

    try:
        import imageio_ffmpeg

        writer = imageio_ffmpeg.write_frames(str(out / "episode.mp4"), (3 * TILE_W, 2 * TILE_H),
                                             fps=max(1, 20 // max(1, args.every)), macro_block_size=1)
        writer.send(None)  # start the ffmpeg process
    except Exception:  # noqa: BLE001 - imageio-ffmpeg missing: fall back to PNG frames
        writer = None
        print("imageio-ffmpeg not installed: writing PNG frames (cd pack/engine && uv sync --group demo)", flush=True)

    def record(step: int, raw_obs, note: str) -> None:
        if step % args.every:
            return
        frame = _grid(raw_obs.images, goal, getattr(env, "audience_images", {}) or {}, f"step {step} {note}")
        if writer is not None:
            writer.send(np.ascontiguousarray(frame, dtype=np.uint8))
        else:
            Image.fromarray(frame).save(out / f"frame_{step:04d}.png")

    step, result = 0, None
    record(0, raw, "start")
    while step < args.steps:
        action = HOLD
        if args.policy:
            packet = {"episode_id": episode_id, **{k: v for k, v in obs.items() if k != "success"}}
            action = _post_act(args.policy, packet)
        for delta in parse_action(action):
            result = env.step(delta)
            step = env.step_count
            record(step, result.obs, "")
            if result.done or step >= args.steps:
                break
        if result is not None and result.done:
            break
        obs = encode_obs(env.spec, step, result.obs, 90)

    if writer is not None:
        writer.close()
    if result is not None:
        print(f"steps={step} done={result.done} success={result.success} score={result.score:.2f} "
              f"Q={result.quality} limit={result.quality_limit}", flush=True)
    print(f"saved to {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
