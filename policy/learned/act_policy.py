"""ActPolicy: the end-to-end ACT ablation and fallback (B23). `load()` warms up; `act()` never raises.

Every query: decode the three live views, run the network on them, the cached goal-view tokens and the proprio
state, turn the predicted target offsets into per-step joint increments, pass them through the safety governor
(policy/learned/act_governor.py) and return the first few as an action chunk. The commanded target is tracked by
`EpisodeState` exactly as in the scripted entry point. Missing weights, a bad frame or any error degrade to a
hold: zero increments with the last gripper target.

    RC_WEIGHTS_DIR=<dir with act/> PYTHONPATH=rc_sdk:. python -m rc_sdk --policy policy.learned.act_policy:ActPolicy
"""
from __future__ import annotations

import base64
import binascii
import collections
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from rc_sdk.policy import Policy

from policy.common.config import HOME_Q, JOINT_LIMIT_RAD, MAX_CHUNK, MAX_JOINT_STEP_RAD, MAX_STEPS
from policy.learned.act_config import (
    CONFIG_FILE, SUBDIR, VIEWS, WEIGHTS_FILE, ActConfig, ActRuntime, resize_bgr, state_vector)
from policy.safety import hold

N_JOINTS = 6
WARMUP_IMAGE_HW = (360, 640)
WARMUP_QUERIES = 3
TIMING_WINDOW = 5000
BYTE_SCALE = 1.0 / 255.0

Action = dict[str, Any]


def _log(message: str) -> None:
    print(f"[act] {message}", flush=True)


def weights_dir() -> Path:
    """The runner exports RC_WEIGHTS_DIR=/weights."""
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def decode_view(payload: Any, width: int, height: int) -> Any:
    """Base64 JPEG -> RGB uint8 (3, height, width) at the network's input size, or None."""
    import cv2
    import numpy as np

    if not isinstance(payload, str) or not payload:
        return None
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError):
        return None
    if not raw:
        return None
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        return None
    return np.ascontiguousarray(resize_bgr(image, width, height)[:, :, ::-1].transpose(2, 0, 1))


def _views(obs: Mapping[str, Any], group: str, width: int, height: int) -> Any:
    """(3, 3, H, W) uint8 for wrist, left, right, or None when any view is missing or undecodable."""
    import numpy as np

    views = obs.get(group)
    if not isinstance(views, Mapping):
        return None
    frames = [decode_view(views.get(name), width, height) for name in VIEWS]
    if any(frame is None for frame in frames):
        return None
    return np.stack(frames)


def _proprio(obs: Mapping[str, Any]) -> tuple[list[float], float] | None:
    proprio = obs.get("proprio")
    if not isinstance(proprio, Mapping):
        return None
    q, gripper = proprio.get("joint_pos"), proprio.get("gripper")
    if not (isinstance(q, (list, tuple)) and len(q) == N_JOINTS
            and all(_finite(v) and abs(v) <= JOINT_LIMIT_RAD for v in q)):
        return None
    if not _finite(gripper) or not 0.0 <= gripper <= 1.0:
        return None
    return [float(v) for v in q], float(gripper)


def blend_plans(plans: Any, step: int, count: int, decay: float) -> tuple[Any, Any]:
    """Temporal ensembling. `plans`: (query step, absolute targets (chunk, 6), gripper (chunk,)), oldest first, the
    newest made at `step`. Returns the weighted mean target and gripper value for steps step .. step+count-1; each
    older plan weighs `decay` times the next newer one and only counts where it still covers the step."""
    import numpy as np

    targets, grippers = [], []
    for i in range(count):
        total, target, gripper = 0.0, np.zeros(N_JOINTS), 0.0
        for age, (made_at, absolute, grip) in enumerate(reversed(plans)):
            index = step + i - made_at
            if 0 <= index < len(absolute):
                weight = decay ** age
                total, target, gripper = total + weight, target + weight * absolute[index], gripper + weight * grip[index]
        targets.append(target / total)
        grippers.append(gripper / total)
    return np.asarray(targets), np.asarray(grippers)


def pick_device() -> str:
    """CUDA, else Apple MPS, else CPU; RC_ACT_DEVICE overrides (benchmarks, or a GPU-memory emergency)."""
    import torch

    forced = os.environ.get("RC_ACT_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ActPolicy(Policy):
    def __init__(self) -> None:
        self.runtime = ActRuntime()
        self.cfg = ActConfig()
        self.kin: Any = None
        self.state: Any = None                  # policy.episode.EpisodeState: commanded target, retries
        self.net: Any = None
        self.device: Any = None
        self.goal_episode: str | None = None
        self.goal_tokens: Any = None
        self.plans: collections.deque[tuple[int, Any, Any]] = collections.deque()   # this episode's recent chunks
        self.last_increments: tuple[float, ...] = (0.0,) * N_JOINTS   # the last step of the chunk returned before
        self.slow_queries = 0                   # queries left at reduced speed after the arm was found blocked
        self.load_s = 0.0
        self.call_s: collections.deque[float] = collections.deque(maxlen=TIMING_WINDOW)

    # ------------------------------------------------------------------ load

    def load(self) -> None:
        """Never raises: without weights the policy answers every request with a hold."""
        t0 = time.perf_counter()
        try:
            from policy.episode import EpisodeState
            from policy.kinematics import Kinematics

            self.kin = Kinematics()
            self.state = EpisodeState(self.kin)
        except Exception as exc:  # noqa: BLE001
            _log(f"kinematics unavailable ({exc!r}); every action will be a hold")
        try:
            self._load_net(weights_dir() / SUBDIR)
            self._warmup()
        except Exception as exc:  # noqa: BLE001 - a missing or broken model must not stop the server
            self.net = None
            _log(f"model not loaded ({exc!r}); every action will be a hold")
        self.load_s = time.perf_counter() - t0
        _log(f"loaded in {self.load_s:.2f} s on {self.device}; model {'ready' if self.net is not None else 'absent'}")

    def _load_net(self, folder: Path) -> None:
        import torch
        from safetensors.torch import load_file

        from policy.learned.act_model import ActNet

        config = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
        self.cfg = ActConfig.from_json(config.get("model", {}))
        self.runtime = ActRuntime.from_json(config.get("runtime", {}))
        net = ActNet(self.cfg)
        net.load_state_dict(load_file(str(folder / config.get("weights", WEIGHTS_FILE))))
        self.device = torch.device(pick_device())
        self.net = net.to(self.device).eval()

    def _warmup(self) -> None:
        """Run the whole request path a few times on a blank frame so the first real query is fast."""
        import cv2
        import numpy as np

        ok, jpeg = cv2.imencode(".jpg", np.zeros((*WARMUP_IMAGE_HW, 3), np.uint8))
        payload = base64.b64encode(jpeg.tobytes()).decode() if ok else ""
        frames = {view: payload for view in VIEWS}
        for i in range(WARMUP_QUERIES):     # a new episode each time: goal encoding and a full query from HOME
            self.act({"episode_id": f"__warmup__{i}", "step": 0, "images": frames, "goal": frames,
                      "proprio": {"joint_pos": list(HOME_Q), "gripper": self.runtime.gripper_open}})
        if self.state is not None:
            self.state = type(self.state)(self.kin)
        self.goal_episode, self.goal_tokens = None, None
        self.plans.clear()
        self.last_increments, self.slow_queries = (0.0,) * N_JOINTS, 0
        self.call_s.clear()

    # ------------------------------------------------------------------- act

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            action = self._act(obs)
        except Exception as exc:  # noqa: BLE001 - act() must never raise
            _log(f"act failed, holding: {exc!r}")
            action = hold(self._last_gripper())
        self.call_s.append(time.perf_counter() - t0)
        return action

    def _last_gripper(self) -> float:
        return self.state.gripper if self.state is not None else self.runtime.gripper_open

    def _act(self, obs: Mapping[str, Any]) -> Action:
        state = self.state
        if state is None or not isinstance(obs, Mapping):
            return hold(self._last_gripper())
        step = obs.get("step")
        if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step <= MAX_STEPS:
            return hold(state.gripper)
        episode_id = str(obs.get("episode_id"))
        cached = state.begin_step(episode_id, step)
        if cached is not None:
            return cached
        try:
            steps = self._query(obs, episode_id, step)
        except Exception as exc:  # noqa: BLE001 - cache the fail-safe reply as well
            _log(f"query failed, holding: {exc!r}")
            steps = []
        self.last_increments = steps[-1][0] if steps else (0.0,) * N_JOINTS
        if not steps:
            raw: Any = hold(state.gripper)
        else:
            actions = [{"type": "joint_delta", "values": list(values), "gripper": gripper} for values, gripper in steps]
            raw = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
        return state.commit(episode_id, step, raw)   # sanitized: a malformed chunk becomes a hold

    def _query(self, obs: Mapping[str, Any], episode_id: str, step: int) -> list[tuple[tuple[float, ...], float]]:
        """One network query -> governed (increments, gripper) steps; empty when the inputs are unusable."""
        import numpy as np
        import torch

        from policy.learned.act_governor import govern, tracking_gap, unwind

        if self.net is None:
            return []
        proprio = _proprio(obs)
        live = _views(obs, "images", self.cfg.image_width, self.cfg.image_height)
        if proprio is None or live is None:
            return []
        if self.goal_episode != episode_id:     # a new episode: nothing carries over
            self.goal_episode, self.goal_tokens = episode_id, None
            self.plans.clear()
            self.last_increments, self.slow_queries = (0.0,) * N_JOINTS, 0
        runtime = self.runtime
        count = max(1, min(MAX_CHUNK, int(runtime.execute_steps), self.cfg.chunk))
        if tracking_gap(self.kin, self.state.target, proprio[0], self.last_increments, runtime) > runtime.blocked_gap_m:
            # Blocked: back off instead of pressing harder, then go slowly for a while.
            self.slow_queries = int(runtime.blocked_slow_queries)
            self.plans.clear()
            return govern(self.kin, self.state.target, unwind(self.kin, self.state.target, proprio[0], count, runtime),
                          [self.state.gripper] * count, runtime, previous=self.last_increments,
                          gripper=self.state.gripper)
        if self.slow_queries > 0:
            self.slow_queries -= 1
            runtime = replace(runtime, flange_step_m=min(runtime.flange_step_m, runtime.blocked_flange_step_m))
        with torch.inference_mode():
            if self.goal_tokens is None:
                goal = _views(obs, "goal", self.cfg.image_width, self.cfg.image_height)
                if goal is None:
                    return []
                self.goal_tokens = self.net.goal_tokens(self._images(goal))
            vector = state_vector(proprio[0], proprio[1], self.state.target, self.state.gripper)
            state = torch.tensor([vector], dtype=torch.float32, device=self.device)
            offsets, gripper = self.net.predict(self._images(live), self.goal_tokens, state)
        offsets = offsets[0].float().cpu().numpy().astype(np.float64)
        gripper = gripper[0].float().cpu().numpy()
        if not (np.isfinite(offsets).all() and np.isfinite(gripper).all()):
            return []
        target = np.asarray(self.state.target, dtype=np.float64)
        self.plans.append((step, target + offsets, gripper))
        while len(self.plans) > max(1, int(runtime.ensemble_chunks)):
            self.plans.popleft()
        path, gripper = blend_plans(self.plans, step, count, runtime.ensemble_decay)
        deltas = np.clip(np.diff(np.vstack([target, path]), axis=0), -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
        commands = [1.0 if g >= runtime.gripper_threshold else 0.0 for g in gripper]
        return govern(self.kin, target, deltas, commands, runtime, previous=self.last_increments,
                      gripper=self.state.gripper)

    def _images(self, frames: Any) -> Any:
        import torch

        return torch.from_numpy(frames).to(self.device).float().mul_(BYTE_SCALE).unsqueeze(0)
