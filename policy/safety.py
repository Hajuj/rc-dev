"""Action validation and construction (B06): every action leaving the policy is well-formed.

`validate_action` mirrors the runner's parser (pack engine/rc_engine/schema.py `parse_action`): it raises
ValueError where the runner would hold the step. `sanitize` never raises: it returns the action rebuilt
with clamped finite numbers, or a hold when the action cannot be repaired.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from policy.common.config import MAX_CHUNK, MAX_JOINT_STEP_RAD

NUM_JOINTS = 6
JointStep = tuple[tuple[float, ...], float]  # (six clamped increments, gripper target in [0, 1])


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number, got {type(value).__name__}")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{where}={value!r} is not finite")
    return x


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, x))


def _parse_joint_delta(raw: Any, where: str) -> JointStep:
    if not isinstance(raw, dict) or raw.get("type") != "joint_delta":
        raise ValueError(f"{where} must be a joint_delta object")
    unknown = set(raw) - {"type", "values", "gripper"}
    if unknown:
        raise ValueError(f"{where} has unknown keys {sorted(unknown)}")
    values = raw.get("values")
    if not isinstance(values, list) or len(values) != NUM_JOINTS:
        raise ValueError(f"{where}.values must be a list of {NUM_JOINTS} numbers")
    clamped = tuple(_clamp(_finite(v, f"{where}.values[{i}]"), -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
                    for i, v in enumerate(values))
    if "gripper" not in raw:
        raise ValueError(f"{where}.gripper is required")
    return clamped, _clamp(_finite(raw["gripper"], f"{where}.gripper"), 0.0, 1.0)


def validate_action(raw: Any) -> list[JointStep]:
    """The steps the runner would apply, in order, with its clamps; ValueError if it would hold instead."""
    if isinstance(raw, dict) and raw.get("type") == "action_chunk":
        if "values" in raw or "gripper" in raw:
            raise ValueError("action_chunk mixes joint_delta fields")
        unknown = set(raw) - {"type", "actions", "chunk_len"}
        if unknown:
            raise ValueError(f"action_chunk has unknown keys {sorted(unknown)}")
        actions = raw.get("actions")
        if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_CHUNK:
            raise ValueError(f"action_chunk.actions must hold 1..{MAX_CHUNK} joint_delta")
        chunk_len = raw.get("chunk_len", len(actions))
        if type(chunk_len) is not int or chunk_len != len(actions):
            raise ValueError("action_chunk.chunk_len does not match its actions")
        return [_parse_joint_delta(a, f"actions[{i}]") for i, a in enumerate(actions)]
    return [_parse_joint_delta(raw, "action")]


def joint_delta(values: Sequence[float], gripper: float) -> dict[str, Any]:
    """A well-formed joint_delta: increments clamped to ±0.05 rad, non-finite numbers replaced by 0 / hold."""
    vals = [float(v) if isinstance(v, (int, float)) and math.isfinite(v) else 0.0 for v in values]
    vals = (vals + [0.0] * NUM_JOINTS)[:NUM_JOINTS]
    g = float(gripper) if isinstance(gripper, (int, float)) and math.isfinite(gripper) else 1.0
    return {"type": "joint_delta",
            "values": [_clamp(v, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD) for v in vals],
            "gripper": _clamp(g, 0.0, 1.0)}


def hold(gripper: float) -> dict[str, Any]:
    """Zero increments, keep the gripper target."""
    return joint_delta([0.0] * NUM_JOINTS, gripper)


def chunk(steps: Sequence[JointStep]) -> dict[str, Any]:
    """A joint_delta for one step, an action_chunk for 2..16; longer plans are cut to 16."""
    actions = [joint_delta(v, g) for v, g in list(steps)[:MAX_CHUNK]]
    if not actions:
        raise ValueError("chunk needs at least one step")
    if len(actions) == 1:
        return actions[0]
    return {"type": "action_chunk", "actions": actions}


def sanitize(raw: Any, last_gripper: float) -> dict[str, Any]:
    """The action rebuilt from what the runner would apply, or a hold if the runner would reject it."""
    try:
        return chunk(validate_action(raw))
    except (ValueError, TypeError, OverflowError):
        return hold(last_gripper)


# ---------------------------------------------------------------- safety box (pack a4979fcf, always on)
# A violation is a protective stop: the repetition ends unsuccessfully (pack contestants/SAFETY.md).
import math as _math  # noqa: E402

from policy.common.config import HOME_Q  # noqa: E402

# Joint origins from the shoulder through tool0 (not the gripper) must stay inside this box (base frame).
SAFETY_BOX_MIN: tuple[float, float, float] = (-0.50, -0.60, -0.20)
SAFETY_BOX_MAX: tuple[float, float, float] = (0.95, 0.45, _math.inf)
SAFETY_BOX_BODIES: tuple[str, ...] = (
    "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "flange", "tool0")
# J1 within HOME ± 90°, J3 (elbow) within [-160°, -30°].
J1_RANGE: tuple[float, float] = (HOME_Q[0] - _math.pi / 2, HOME_Q[0] + _math.pi / 2)
J3_RANGE: tuple[float, float] = (_math.radians(-160.0), _math.radians(-30.0))
# Instantaneous flange speed limit (a stop, not a scaling) and the speed we plan to.
FLANGE_SPEED_LIMIT_MPS = 0.6
FLANGE_SPEED_PLAN_MPS = 0.45
# Margins we keep inside the box and the joint ranges.
SAFETY_BOX_MARGIN_M = 0.02
SAFETY_JOINT_MARGIN_RAD = math.radians(2.0)
