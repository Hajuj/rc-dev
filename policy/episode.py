"""Per-episode state and exact commanded-target tracking (B06).

The arm follows a commanded joint target the observation does not report (api.md "How actions move the
arm"). `TargetTracker` replays the runner's rule on each applied step: clamp every increment to ±0.05 rad,
clamp the sum to the joint limits, then scale the whole step down if the TCP or elbow would exceed 1.5 m/s
(Jacobians at the new target). Plan deltas against `target`, never against `joint_pos`.

`EpisodeState` turns the observation's `step` counter into applied steps: between two calls the runner
applied the first `step - last_step` elements of the action we returned (a chunk can be clipped at the end
of the step budget), so the tracker only advances by what was really applied.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from policy.common.config import (
    CONTROL_HZ, ELBOW_INDEX, ELBOW_LIMIT_RAD, HOME_Q, JOINT_LIMIT_RAD, MAX_JOINT_STEP_RAD, MAX_TCP_SPEED_MPS)
from policy.kinematics import Kinematics
from policy.safety import JointStep, sanitize, validate_action

DT = 1.0 / CONTROL_HZ
INITIAL_GRIPPER = 1.0  # open, as the engine resets it

_LOWER = np.full(6, -JOINT_LIMIT_RAD)
_UPPER = np.full(6, JOINT_LIMIT_RAD)
_LOWER[ELBOW_INDEX], _UPPER[ELBOW_INDEX] = -ELBOW_LIMIT_RAD, ELBOW_LIMIT_RAD


class TargetTracker:
    """The commanded joint target, advanced exactly as the runner applies `joint_delta` values."""

    def __init__(self, kinematics: Kinematics, start: Sequence[float] = HOME_Q) -> None:
        self.kin = kinematics
        self.target = np.array(start, dtype=float)

    def reset(self, start: Sequence[float] = HOME_Q) -> None:
        self.target = np.array(start, dtype=float)

    def applied_delta(self, values: Sequence[float]) -> np.ndarray:
        """The change one step with these increments makes to the target (without applying it)."""
        start = self.target
        step = np.clip(np.asarray(values, dtype=float), -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
        end = np.clip(start + step, _LOWER, _UPPER)
        dq = end - start
        tcp, elbow = self.kin.step_speeds(end, dq, DT)
        fastest = max(tcp, elbow) / MAX_TCP_SPEED_MPS  # one 1.5 m/s limit for both
        if fastest > 1.0:
            dq = dq / fastest
        return dq

    def apply(self, values: Sequence[float]) -> np.ndarray:
        dq = self.applied_delta(values)
        self.target = self.target + dq
        return dq


@dataclass
class EpisodeState:
    """Everything the policy remembers within one episode, keyed by `episode_id`."""

    kinematics: Kinematics
    episode_id: str | None = None
    last_step: int = -1
    gripper: float = INITIAL_GRIPPER
    tracker: TargetTracker = field(init=False)
    _pending: list[JointStep] = field(default_factory=list)
    _cache: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tracker = TargetTracker(self.kinematics)

    @property
    def target(self) -> np.ndarray:
        return self.tracker.target

    def begin_step(self, episode_id: str, step: int) -> dict[str, Any] | None:
        """Sync with the observation. Returns the cached action for a repeated (episode_id, step), else None."""
        if episode_id != self.episode_id:
            self._reset(episode_id)
        cached = self._cache.get((episode_id, step))
        if cached is not None:
            return cached
        elapsed = step - self.last_step if self.last_step >= 0 else step
        for i in range(max(0, elapsed)):
            if i < len(self._pending):
                values, self.gripper = self._pending[i]
            else:
                values = (0.0,) * 6  # held step: zero increments, previous gripper target
            self.tracker.apply(values)
        self._pending = []
        self.last_step = step
        return None

    def commit(self, episode_id: str, step: int, action: Any) -> dict[str, Any]:
        """Sanitize the action we are about to return, remember what it will apply, cache it for retries."""
        safe = sanitize(action, self.gripper)
        self._pending = validate_action(safe)
        self._cache[(episode_id, step)] = safe
        return safe

    def _reset(self, episode_id: str) -> None:
        self.episode_id = episode_id
        self.last_step = -1
        self.gripper = INITIAL_GRIPPER
        self.tracker.reset()
        self._pending = []
        self._cache.clear()
