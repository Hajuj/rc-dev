"""Offline, goal-conditioned LeRobot ACT for B43."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from policy.common.config import ELBOW_INDEX, HOME_Q, JOINT_LIMIT_RAD, MAX_CHUNK, MAX_JOINT_STEP_RAD, MAX_STEPS
from policy.safety import J1_RANGE, J3_RANGE, SAFETY_BOX_MARGIN_M, SAFETY_JOINT_MARGIN_RAD, chunk, hold
from rc_sdk.policy import Policy

CAMERAS = ("wrist", "left", "right")
IMAGE_KEYS = tuple(f"observation.images.{source}_{cam}" for source in ("live", "goal") for cam in CAMERAS)
IMAGE_HW = (96, 160)
STATE = "observation.state"
ACTION = "action"
STATE_DIM, ACTION_DIM = 14, 7
CHUNK = MAX_CHUNK
FLANGE_LIMIT_MPS = 0.45
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
VIEW_MARKER_PX = 6


def state_vector(joints: Any, opening: float, target: Any, gripper: float) -> np.ndarray:
    q = np.asarray(joints, dtype=np.float32)
    if q.shape != (6,):
        raise ValueError("expected six observed joints")
    state = np.concatenate((q, [opening], target, [gripper]), dtype=np.float32)
    if not np.isfinite(state).all():
        raise ValueError("nonfinite proprioception")
    return state


def image_input(jpeg: bytes) -> np.ndarray:
    import cv2

    bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("invalid JPEG")
    return cv2.resize(bgr, IMAGE_HW[::-1], interpolation=cv2.INTER_AREA)[..., ::-1].transpose(2, 0, 1).copy()


def normalize_images(tensor: Any, view: int) -> Any:
    rgb = tensor.float().div(255.0)
    # Stock ACT shares spatial positions across camera streams; mark camera and live/goal identity.
    rgb[:, :, :VIEW_MARKER_PX, :] = 0.0 if view < len(CAMERAS) else 0.5
    rgb[:, view % len(CAMERAS), :VIEW_MARKER_PX, :] = 1.0
    return (rgb - rgb.new_tensor(IMAGE_MEAN)[None, :, None, None]) / rgb.new_tensor(IMAGE_STD)[None, :, None, None]


def safe_chunk(kin: Any, anchor: np.ndarray, observed: np.ndarray, gripper: float, prediction: np.ndarray) -> dict:
    from policy.controller.motion import limit_flange_speed
    from policy.kinematics import joints_in_safety_ranges

    if prediction.shape != (CHUNK, ACTION_DIM) or not np.isfinite(prediction).all():
        raise ValueError("invalid ACT chunk")
    if not joints_in_safety_ranges(observed) or kin.safety_box_margin(observed) < 0:
        return hold(gripper)

    def safe(q: np.ndarray) -> bool:
        return (joints_in_safety_ranges(q) and kin.safety_box_margin(q) >= SAFETY_BOX_MARGIN_M
                and kin.table_clearance(q)[0] >= 0.0)

    actions = []
    previous = anchor.copy()
    for row in prediction:
        target = np.clip(anchor + row[:6], -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD)
        target[0] = np.clip(target[0], J1_RANGE[0] + SAFETY_JOINT_MARGIN_RAD, J1_RANGE[1] - SAFETY_JOINT_MARGIN_RAD)
        target[ELBOW_INDEX] = np.clip(target[ELBOW_INDEX], J3_RANGE[0] + SAFETY_JOINT_MARGIN_RAD,
                                     J3_RANGE[1] - SAFETY_JOINT_MARGIN_RAD)
        limited = previous + np.clip(target - previous, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
        path = limit_flange_speed(kin, previous, [limited], FLANGE_LIMIT_MPS)
        next_q = path[0]
        if not all(safe(previous + fraction * (next_q - previous)) for fraction in (0.25, 0.5, 0.75, 1.0)):
            break
        if len(path) == 1 and np.allclose(target, limited, rtol=0, atol=1e-7):
            gripper = float(np.clip(row[6], 0.0, 1.0))
        actions.append((tuple(float(v) for v in next_q - previous), gripper))
        previous = next_q
    return chunk(actions) if actions else hold(gripper)


class SeanACTPolicy(Policy):
    def __init__(self) -> None:
        self.episode = None
        self.fallback_count = 0
        self._goal = None
        self._goal_episode = None

    def load(self) -> None:
        import torch
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        from policy.episode import EpisodeState
        from policy.kinematics import Kinematics

        root = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        stats = json.loads((root / "normalization.json").read_text())
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        config = ACTConfig.from_pretrained(root, local_files_only=True)
        if (config.pretrained_backbone_weights is not None or config.chunk_size != CHUNK
                or set(config.image_features) != set(IMAGE_KEYS)):
            raise ValueError("checkpoint is not an offline B43 ACT model")
        config.device = self.device
        self.model = ACTPolicy.from_pretrained(root, config=config, local_files_only=True, strict=True)
        self.state_mean = self._normalizer(stats, "state_mean", STATE_DIM)
        self.state_std = self._normalizer(stats, "state_std", STATE_DIM)
        self.action_mean = self._normalizer(stats, "action_mean", ACTION_DIM)
        self.action_std = self._normalizer(stats, "action_std", ACTION_DIM)
        if np.any(self.state_std <= 0) or np.any(self.action_std <= 0):
            raise ValueError("nonpositive normalization scale")
        self.episode = EpisodeState(Kinematics())
        images = {key: np.zeros((3, *IMAGE_HW), dtype=np.uint8) for key in IMAGE_KEYS}
        warm = self._predict(state_vector(HOME_Q, 1.0, HOME_Q, 1.0), images)
        if warm.shape != (CHUNK, ACTION_DIM) or not np.isfinite(warm).all():
            raise ValueError("invalid ACT warmup")

    @staticmethod
    def _normalizer(stats: dict, key: str, size: int) -> np.ndarray:
        arr = np.asarray(stats[key], dtype=np.float32)
        if arr.shape != (size,) or not np.isfinite(arr).all():
            raise ValueError(f"invalid normalization: {key}")
        return arr

    def _predict(self, state: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        import torch

        batch = {STATE: torch.as_tensor((state - self.state_mean) / self.state_std, device=self.device)[None]}
        pixels = torch.as_tensor(np.stack([images[key] for key in IMAGE_KEYS]), device=self.device)
        batch.update({key: normalize_images(pixels[i:i + 1], i) for i, key in enumerate(IMAGE_KEYS)})
        with torch.inference_mode():
            action = self.model.predict_action_chunk(batch)[0].float().cpu().numpy()
        return action * self.action_std + self.action_mean

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        state = self.episode
        if state is None:
            self.fallback_count += 1
            return hold(1.0)
        try:
            ep_id, step = observation["episode_id"], observation["step"]
            if not isinstance(ep_id, str) or type(step) is not int or not 0 <= step < MAX_STEPS:
                raise ValueError("invalid ACT episode identity")
            cached = state.begin_step(ep_id, step)
            if cached is not None:
                return cached
            try:
                action = self._act(observation, ep_id)
            except Exception as exc:
                self.fallback_count += 1
                print(f"[act_sean] {exc!r}", flush=True)
                action = hold(state.gripper)
            return state.commit(ep_id, step, action)
        except Exception as exc:
            self.fallback_count += 1
            print(f"[act_sean] {exc!r}", flush=True)
            return hold(state.gripper)

    def _act(self, observation: dict[str, Any], ep_id: str) -> dict:
        state = self.episode
        proprio = observation["proprio"]
        features = state_vector(proprio["joint_pos"], proprio["gripper"], state.target, state.gripper)
        if ep_id != self._goal_episode:
            self._goal = {f"observation.images.goal_{cam}": image_input(base64.b64decode(
                observation["goal"][cam], validate=True)) for cam in CAMERAS}
            self._goal_episode = ep_id
        live = {f"observation.images.live_{cam}": image_input(base64.b64decode(
            observation["images"][cam], validate=True)) for cam in CAMERAS}
        prediction = self._predict(features, {**live, **self._goal})
        return safe_chunk(state.kinematics, state.target, features[:6], state.gripper, prediction)
