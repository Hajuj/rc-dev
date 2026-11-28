"""Offline Cosmos3-Edge UR12e policy for 16-step joint-delta chunks."""
from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rc_sdk.policy import Policy

from policy.common.config import ELBOW_INDEX, HOME_Q, MAX_CHUNK, MAX_STEPS
from policy.config import (
    COSMOS3_FLANGE_LEAD_M, COSMOS3_JOINT_LEAD_RAD, COSMOS3_LEAD_SHRINK_TRIES, COSMOS3_MAX_AXIS_DELTA_RAD,
    COSMOS3_SELF_COLLISION_MARGIN_M,
    FLANGE_SPEED_PLAN_MPS, J1_RANGE, J3_RANGE, SAFETY_BOX_MARGIN_M, SAFETY_JOINT_MARGIN_RAD,
)
from policy.controller.motion import limit_flange_speed
from policy.episode import DT, INITIAL_GRIPPER, EpisodeState, TargetTracker
from policy.kinematics import Kinematics
from policy.safety import chunk, hold

CAMERAS = ("wrist", "left", "right")
VIEW_SIZE = (320, 180)
WARMUP_INSTRUCTION = "Pick up the bolt and place it in the tray."
ACTION_WIDTH = len(HOME_Q) + 1


def _model(weights: Path):
    import torch
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.cosmos3.modeling_cosmos3 import Cosmos3EdgePolicy
    from lerobot.policies.cosmos3.processor_cosmos3 import make_cosmos3_pre_post_processors
    from peft import PeftModel

    base, adapter = weights / "base", weights / "adapter"
    if not (base / "model.safetensors").is_file() or not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Incomplete Cosmos3 base/adapter snapshot at {weights}")
    if not torch.cuda.is_available():
        raise RuntimeError("Cosmos3-Edge requires CUDA")
    config = PreTrainedConfig.from_pretrained(adapter, local_files_only=True)
    config.device = "cuda"
    config.dtype = torch.bfloat16
    config.gradient_checkpointing = False
    config.tokenizer_name = str(base / "tokenizer")
    if (config.view_size != VIEW_SIZE[::-1] or config.chunk_size != MAX_CHUNK
            or config.n_action_steps != MAX_CHUNK or config.original_action_dim != ACTION_WIDTH
            or not config.use_state or not (base / "tokenizer").is_dir()):
        raise ValueError("Checkpoint does not have the B42 UR12e observation/action layout")
    model = Cosmos3EdgePolicy.from_pretrained(base, config=config, local_files_only=True, strict=True)
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload().eval()
    pre, post = make_cosmos3_pre_post_processors(config)
    return model, pre, post


def _decode(encoded: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)), formats=["JPEG"]) as image:
        return np.array(image.convert("RGB").resize(VIEW_SIZE, Image.Resampling.BILINEAR))


def _guarded_delta(plan: TargetTracker, values: np.ndarray, lead: _TrackingLead | None = None) -> np.ndarray:
    start = plan.target
    if lead is not None:
        peak = float(np.max(np.abs(values)))
        if peak > COSMOS3_MAX_AXIS_DELTA_RAD:
            values = values * (COSMOS3_MAX_AXIS_DELTA_RAD / peak)
    target = start + plan.applied_delta(values)
    target = limit_flange_speed(plan.kin, start, [target], FLANGE_SPEED_PLAN_MPS)[0]
    if lead is not None:
        target = lead.shrink(plan, target)
    delta = plan.applied_delta(target - start)
    target = start + delta
    margin = SAFETY_JOINT_MARGIN_RAD
    if (J1_RANGE[0] + margin <= target[0] <= J1_RANGE[1] - margin
            and J3_RANGE[0] + margin <= target[ELBOW_INDEX] <= J3_RANGE[1] - margin
            and plan.kin.safety_box_margin(target) >= SAFETY_BOX_MARGIN_M
            and plan.kin.has_self_clearance(target, COSMOS3_SELF_COLLISION_MARGIN_M)):
        plan.target = target
        return delta
    return np.zeros_like(start)


class _TrackingLead:
    """Use the last measured pose for the entire chunk; the arm may not follow a commanded step."""

    def __init__(self, kin: Kinematics, measured: tuple[float, ...]) -> None:
        self.measured = np.asarray(measured)
        self.flange = kin.flange_position(measured)

    def shrink(self, plan: TargetTracker, target: np.ndarray) -> np.ndarray:
        start = plan.target
        joint_before = np.abs(start - self.measured)
        joint_limit = np.maximum(joint_before, COSMOS3_JOINT_LEAD_RAD)
        start_flange = plan.kin.flange_position(start)
        flange_before = float(np.linalg.norm(start_flange - self.flange))
        flange_limit = max(flange_before, COSMOS3_FLANGE_LEAD_M)
        delta = target - start
        for _ in range(COSMOS3_LEAD_SHRINK_TRIES):
            candidate = start + plan.applied_delta(delta)
            if np.all(np.abs(candidate - self.measured) <= joint_limit):
                flange = plan.kin.flange_position(candidate)
                if (np.linalg.norm(flange - self.flange) <= flange_limit
                        and np.linalg.norm(flange - start_flange) <= FLANGE_SPEED_PLAN_MPS * DT):
                    return candidate
            delta *= 0.5
        return start


class Cosmos3Policy(Policy):
    def __init__(self) -> None:
        self._state: EpisodeState | None = None
        self._pipeline: tuple[Any, Any, Any] | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        os.environ.setdefault("HF_HOME", "/scratch/huggingface")
        self._pipeline = _model(Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")).resolve())
        blank = np.zeros((VIEW_SIZE[1], VIEW_SIZE[0], 3), dtype=np.uint8)
        self._predict(WARMUP_INSTRUCTION, (*HOME_Q, INITIAL_GRIPPER), (blank,) * len(CAMERAS))
        self._state = EpisodeState(Kinematics())

    def _predict(self, instruction: str, proprio: tuple[float, ...], images: tuple[np.ndarray, ...]) -> np.ndarray:
        import torch

        if self._pipeline is None:
            raise RuntimeError("Cosmos3 checkpoint is not loaded")
        model, pre, post = self._pipeline
        obs = {"task": instruction, "observation.state": torch.tensor(proprio, dtype=torch.float32)}
        obs.update({f"observation.images.{view}": torch.from_numpy(img).permute(2, 0, 1).float().div_(255)
                    for view, img in zip(CAMERAS, images, strict=True)})
        with torch.inference_mode():
            actions = post(model.predict_action_chunk(pre(obs)))
        prediction = actions.float().cpu().numpy()
        if prediction.shape != (1, MAX_CHUNK, ACTION_WIDTH) or not np.isfinite(prediction).all():
            raise ValueError("Invalid Cosmos3 prediction")
        return prediction[0]

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            state = self._state
            if state is None:
                return hold(INITIAL_GRIPPER)
            synced = False
            try:
                episode_id, step = obs["episode_id"], obs["step"]
                if not isinstance(episode_id, str) or type(step) is not int or not 0 <= step <= MAX_STEPS:
                    raise ValueError("Invalid episode or step")
                cached = state.begin_step(episode_id, step)
                if cached is not None:
                    return cached
                synced = True
                instruction = obs["instruction"]
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("Missing instruction")
                proprio = obs["proprio"]
                joint = tuple(float(value) for value in proprio["joint_pos"])
                gripper = float(proprio["gripper"])
                if len(joint) != len(HOME_Q) or not np.isfinite(joint).all() or not 0.0 <= gripper <= 1.0:
                    raise ValueError("Invalid proprioception")
                images = tuple(_decode(obs["images"][view]) for view in CAMERAS)
                prediction = self._predict(instruction, (*joint, gripper), images)
                if prediction.shape != (MAX_CHUNK, ACTION_WIDTH) or not np.isfinite(prediction).all():
                    raise ValueError("Invalid Cosmos3 prediction")
                plan = TargetTracker(state.kinematics, state.target)
                lead = _TrackingLead(plan.kin, joint)
                steps = []
                for row in prediction:
                    delta = tuple(_guarded_delta(plan, row[:-1], lead).tolist())
                    steps.append((delta, float(row[-1])))
                return state.commit(episode_id, step, chunk(steps))
            except Exception as exc:
                fallback = hold(state.gripper)
                try:
                    print(f"Cosmos3 act failed, holding: {exc!r}", flush=True)
                    if synced:
                        return state.commit(episode_id, step, fallback)
                except Exception:
                    pass
                return fallback
