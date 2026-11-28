"""Last-stage commanded-target guard for TeamPolicy's joint deltas."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from policy.common.config import HOME_Q
from policy.config import (
    SAFETY_BOX_BODIES, SAFETY_BOX_MARGIN_M, SAFETY_BOX_PLANES, SAFETY_FLANGE_SPEED_MPS,
    SAFETY_J1_RADIUS_RAD, SAFETY_J3_RANGE_RAD, SAFETY_SPEED_SCALE_MARGIN, SAFETY_SUBSTEPS,
)
from policy.episode import DT, TargetTracker
from policy.kinematics import Kinematics
from policy.safety import JointStep, chunk, validate_action


class SafetyGovernor:
    def __init__(self, kin: Kinematics) -> None:
        self.kin = kin
        self.body_ids = np.array([kin.model.body(name).id for name in SAFETY_BOX_BODIES])
        self.base_id = kin.model.body("base_link").id
        self.flange_index = SAFETY_BOX_BODIES.index("tool0")

    def _path(self, start: np.ndarray, delta: np.ndarray) -> tuple[float, bool]:
        previous = self.kin.body_origins(start, self.body_ids, self.base_id)[self.flange_index]
        fastest = 0.0
        inside = True
        for index in range(1, SAFETY_SUBSTEPS + 1):
            points = self.kin.body_origins(start + delta * (index / SAFETY_SUBSTEPS), self.body_ids, self.base_id)
            if not np.isfinite(points).all() or not np.isfinite(previous).all():
                raise ValueError("nonfinite arm geometry")
            inside &= all(np.all(sign * (points[:, axis] - bound) >= SAFETY_BOX_MARGIN_M)
                          for axis, bound, sign in SAFETY_BOX_PLANES)
            flange = points[self.flange_index]
            fastest = max(fastest, float(np.linalg.norm(flange - previous)) * SAFETY_SUBSTEPS / DT)
            previous = flange
        return fastest, inside

    def _step(self, tracker: TargetTracker, values: Sequence[float]) -> tuple[np.ndarray, np.ndarray] | None:
        start = tracker.target
        candidate = np.array(values, dtype=float)
        if not np.any(candidate):
            return candidate, candidate
        end = start + candidate
        end[0] = np.clip(end[0], HOME_Q[0] - SAFETY_J1_RADIUS_RAD, HOME_Q[0] + SAFETY_J1_RADIUS_RAD)
        end[2] = np.clip(end[2], *SAFETY_J3_RANGE_RAD)
        candidate = end - start
        applied = tracker.applied_delta(candidate)
        speed, inside = self._path(start, applied)
        if speed > SAFETY_FLANGE_SPEED_MPS:
            candidate *= SAFETY_SPEED_SCALE_MARGIN * SAFETY_FLANGE_SPEED_MPS / speed
            applied = tracker.applied_delta(candidate)
            speed, inside = self._path(start, applied)
        if inside and speed <= SAFETY_FLANGE_SPEED_MPS:
            return candidate, applied
        return None

    def apply(self, raw: Any, start: Sequence[float], gripper: float) -> dict[str, Any]:
        steps = validate_action(raw)
        tracker = TargetTracker(self.kin, start)
        result: list[JointStep] = []
        blocked = False
        for values, target_gripper in steps:
            accepted = None if blocked else self._step(tracker, values)
            if accepted is None:
                blocked = True
                result.append(((0.0,) * len(values), gripper))
            else:
                delta, applied = accepted
                tracker.target = tracker.target + applied
                gripper = target_gripper
                result.append((tuple(float(value) for value in delta), gripper))
        return chunk(result)
