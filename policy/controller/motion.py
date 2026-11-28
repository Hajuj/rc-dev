"""Joint-space trajectories: one commanded joint target per 50 ms step (B07).

Every consecutive pair of targets differs by at most `max_step` rad per joint, so the deltas pass the runner's
0.05 rad clamp unchanged. Straight Cartesian lines (descend, lift, lower) are sampled densely and solved with
local IK so the arm stays on one branch.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from policy.kinematics import Kinematics, Pose

DT = 0.05


class PlanningError(RuntimeError):
    """No IK solution (or no clear one) along the requested motion."""


def joint_move(start: Sequence[float], goal: Sequence[float], max_step: float) -> list[np.ndarray]:
    """Targets from `start` (exclusive) to `goal` (inclusive), linear in joint space."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    n = max(1, math.ceil(float(np.max(np.abs(goal - start))) / max_step))
    return [start + (goal - start) * (i / n) for i in range(1, n + 1)]


def cartesian_line(kin: Kinematics, start_q: Sequence[float], end: Pose, speed: float,
                   max_step: float) -> list[np.ndarray]:
    """Targets moving the TCP in a straight line from its pose at `start_q` to `end` (same orientation)."""
    start_q = np.asarray(start_q, float)
    begin = kin.tcp(start_q)
    distance = float(np.linalg.norm(end.position - begin.position))
    n = max(1, math.ceil(distance / (speed * DT)))
    path: list[np.ndarray] = []
    q = start_q
    for i in range(1, n + 1):
        position = begin.position + (end.position - begin.position) * (i / n)
        result = kin.solve_ik(Pose(position, end.rotation), q, local=True, preserve_wrist_branch=True)
        if not result.ok:
            raise PlanningError(f"line waypoint {i}/{n} unreachable (clearance {result.clearance_m:.3f} m, "
                                f"pos err {result.pos_err_m:.4f} m)")
        # Respect the per-step joint limit even where IK jumps (near singularities).
        path.extend(joint_move(q, result.q, max_step))
        q = result.q
    return path


def limit_flange_speed(kin: Kinematics, start: Sequence[float], path: list[np.ndarray],
                       speed_mps: float) -> list[np.ndarray]:
    """Subdivide steps whose flange displacement would exceed `speed_mps` (pack safety box: a flange faster
    than 0.6 m/s is a protective stop, not a scaling). Joint-space linear between the original targets."""
    out: list[np.ndarray] = []
    previous = np.asarray(start, float)
    flange_prev = kin.flange_position(previous)
    limit = speed_mps * DT
    for q in path:
        q = np.asarray(q, float)
        flange = kin.flange_position(q)
        n = max(1, math.ceil(float(np.linalg.norm(flange - flange_prev)) / limit))
        if n > 1:
            # Rotation makes the flange path curve: check the midpoints too and refine if needed.
            while True:
                pts = [previous + (q - previous) * (i / n) for i in range(1, n + 1)]
                flanges = [flange_prev] + [kin.flange_position(x) for x in pts]
                worst = max(float(np.linalg.norm(b - a)) for a, b in zip(flanges, flanges[1:]))
                if worst <= limit or n > 200:
                    break
                n = math.ceil(n * worst / limit) + 1
            out.extend(pts)
        else:
            out.append(q)
        previous, flange_prev = q, flange
    return out


def hold_for(q: Sequence[float], steps: int) -> list[np.ndarray]:
    return [np.asarray(q, float).copy() for _ in range(steps)]
