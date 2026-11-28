"""Safety governor for learned action chunks (B23): no step may trip a protective stop (pack SAFETY.md).

A learned policy has no notion of the real arm's limits, so every chunk is replayed on the commanded target
with forward kinematics before it is returned:

- speed: a step that would move the flange (tool0 origin) more than `flange_step_m` is scaled down as a whole
  (0.45 m/s against the 0.6 m/s stop; slower still when it lowers the TCP near the table, where contact
  happens), and so is one the runner itself would scale (TCP or elbow over 1.5 m/s), so the commanded-target
  tracking stays exact;
- acceleration: the flange's displacement may change only so much from one step to the next (the step before
  the chunk included), because the arm's servo overshoots when the commanded velocity jumps;
- box and joint ranges: a step that would leave the safety box (minus a margin) or the J1/J3 ranges is replaced
  by a hold, unless the arm is already outside the margin and the step moves it back in;
- table: the same rule keeps the TCP above the height at which the finger pads would press on the tabletop
  (not a simulated stop, but a force stop on the real arm);
- gripper: an open gripper is not closed high above the table, where there is nothing to close on.

Anti-windup (`tracking_gap`, `unwind`): the limits above act on the commanded target, which a blocked arm does
not follow. When the measured joints fall further behind the target than motion lag explains, the policy
replaces its chunk by one that walks the target back to the measured pose instead of pressing harder.

Uses the commanded target, `joint_pos` and FK only, never `ee_pos`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from policy.common.config import (
    CONTROL_HZ, ELBOW_INDEX, ELBOW_LIMIT_RAD, JOINT_LIMIT_RAD, MAX_JOINT_STEP_RAD, MAX_TCP_SPEED_MPS, TABLE_Z_M)
from policy.kinematics import Kinematics
from policy.learned.act_config import ActRuntime
from policy.safety import J1_RANGE, J3_RANGE, JointStep

DT = 1.0 / CONTROL_HZ
SPEED_BACKOFF = 0.98        # a scaled step lands just under the limit, not on it
RUNNER_SPEED_FRACTION = 0.9  # stay clear of the runner's own 1.5 m/s scaling
PATH_EPS_RAD = 1e-9         # a planned step shorter than this is a wait: it always counts as done

_LOWER = np.full(6, -JOINT_LIMIT_RAD)
_UPPER = np.full(6, JOINT_LIMIT_RAD)
_LOWER[ELBOW_INDEX], _UPPER[ELBOW_INDEX] = -ELBOW_LIMIT_RAD, ELBOW_LIMIT_RAD


def safety_margin(kin: Kinematics, q: Sequence[float], runtime: ActRuntime) -> float:
    """How far `q` is inside every limit, as one number; negative when a limit (with its margin) is violated.

    Box distances are in metres and joint-range distances in radians: the units differ, but only the sign and
    the direction of change are used.
    """
    box = kin.safety_box_margin(q) - runtime.box_margin_m
    j1 = min(q[0] - J1_RANGE[0], J1_RANGE[1] - q[0]) - runtime.joint_margin_rad
    j3 = min(q[ELBOW_INDEX] - J3_RANGE[0], J3_RANGE[1] - q[ELBOW_INDEX]) - runtime.joint_margin_rad
    table = float(kin.tcp(q).position[2]) - (TABLE_Z_M + runtime.min_tcp_height_m)
    return float(min(box, j1, j3, table))


def tracking_gap(kin: Kinematics, target: Sequence[float], joint_pos: Sequence[float],
                 previous: Sequence[float], runtime: ActRuntime) -> float:
    """Metres between the TCP at the commanded target and at the measured joints, beyond what the lag of the
    last commanded step explains. Large and positive: something is in the arm's way."""
    target = np.asarray(target, dtype=float)
    gap = float(np.linalg.norm(kin.tcp(target).position - kin.tcp(joint_pos).position))
    last = np.asarray(previous, dtype=float)
    travel = float(np.linalg.norm(kin.flange_position(target) - kin.flange_position(target - last)))
    return gap - runtime.lag_steps * travel


def unwind(kin: Kinematics, target: Sequence[float], joint_pos: Sequence[float], count: int,
           runtime: ActRuntime) -> list[np.ndarray]:
    """`count` equal increments taking the commanded target back to `release_gap_m` from the measured pose."""
    target, measured = np.asarray(target, dtype=float), np.asarray(joint_pos, dtype=float)
    gap = float(np.linalg.norm(kin.tcp(target).position - kin.tcp(measured).position))
    if gap <= runtime.release_gap_m:
        return [np.zeros(6)] * count
    total = (measured - target) * (1.0 - runtime.release_gap_m / gap)
    return [total / count] * count


def limit_speed(kin: Kinematics, start: np.ndarray, dq: np.ndarray, previous: np.ndarray,
                runtime: ActRuntime) -> np.ndarray:
    """`dq` scaled so the flange moves at most `flange_step_m` (less when descending near the table) and the
    runner's speed scaling never engages. A lower limit is ramped into at the acceleration limit, not jumped to."""
    here = kin.flange_position(start)
    tcp = kin.tcp(start).position[2]
    descending = kin.tcp(start + dq).position[2] < tcp and tcp - TABLE_Z_M < runtime.contact_zone_height_m
    limit = min(runtime.flange_step_m, runtime.contact_flange_step_m) if descending else runtime.flange_step_m
    last_travel = float(np.linalg.norm(here - kin.flange_position(start - previous)))
    limit = min(runtime.flange_step_m, max(limit, last_travel - runtime.flange_accel_step_m))
    for _ in range(3):  # the flange path is not linear in the scale; a few passes settle it
        end = start + dq
        travel = float(np.linalg.norm(kin.flange_position(end) - here))
        runner = max(kin.step_speeds(end, dq, DT)) / (MAX_TCP_SPEED_MPS * RUNNER_SPEED_FRACTION)
        over = max(travel / limit, runner)
        if over <= 1.0:
            break
        dq = dq * (SPEED_BACKOFF / over)
    return dq


def limit_acceleration(kin: Kinematics, start: np.ndarray, dq: np.ndarray, previous: np.ndarray,
                       runtime: ActRuntime) -> np.ndarray:
    """`dq` moved towards the previous step's increments until the flange displacement changes by at most
    `flange_accel_step_m` between the two steps (the flange path is close to linear in the blend)."""
    here = kin.flange_position(start)
    last = here - kin.flange_position(start - previous)
    change = float(np.linalg.norm(kin.flange_position(start + dq) - here - last))
    if change <= runtime.flange_accel_step_m:
        return dq
    return previous + (dq - previous) * (runtime.flange_accel_step_m / change)


def _point(path: np.ndarray, progress: float) -> np.ndarray:
    """The planned target at a fractional step along `path` (path[0] is the start, path[k] the target after k steps)."""
    progress = min(max(progress, 0.0), len(path) - 1.0)
    low = int(progress)
    high = min(low + 1, len(path) - 1)
    return path[low] + (path[high] - path[low]) * (progress - low)


def govern(kin: Kinematics, target: Sequence[float], deltas: Sequence[Sequence[float]],
           grippers: Sequence[float], runtime: ActRuntime,
           previous: Sequence[float] | None = None, gripper: float | None = None) -> list[JointStep]:
    """The chunk as (increments, gripper) steps that are safe to apply in order from `target`.
    `previous`: the increments of the step applied just before the chunk (None: the arm was at rest);
    `gripper`: the gripper command in force before the chunk (None: open).

    The chunk is a path with a gripper schedule. When a step has to be shortened, progress along the path slows
    with it, so the gripper still closes where the plan closes it rather than when; a step that must be held
    stops the progress."""
    q = np.asarray(target, dtype=float).copy()
    last = np.zeros(6) if previous is None else np.asarray(previous, dtype=float)
    planned = [np.asarray(d, dtype=float) for d in deltas]
    planned = [np.clip(d, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD) if d.shape == (6,) and np.isfinite(d).all()
               else np.zeros(6) for d in planned]
    path = np.vstack([q, q + np.cumsum(planned, axis=0)]) if planned else q[None]
    progress = 0.0
    held = runtime.gripper_open if gripper is None else float(gripper)
    steps: list[JointStep] = []
    for _ in planned:
        gripper = grippers[min(int(progress), len(planned) - 1)]
        wanted = _point(path, progress + 1.0) - q
        dq = np.clip(wanted, -MAX_JOINT_STEP_RAD, MAX_JOINT_STEP_RAD)
        dq = limit_acceleration(kin, q, dq, last, runtime)
        dq = np.clip(q + dq, _LOWER, _UPPER) - q
        dq = limit_speed(kin, q, dq, last, runtime)
        before, after = safety_margin(kin, q, runtime), safety_margin(kin, q + dq, runtime)
        if after < 0.0 and after <= before:
            dq = np.zeros(6)                      # hold: the step would leave (or go further out of) the limits
        distance = float(np.linalg.norm(wanted))
        left = float(np.linalg.norm(wanted - dq))
        progress += 1.0 if distance < PATH_EPS_RAD else min(1.0, max(0.0, 1.0 - left / distance))
        grip = min(1.0, max(0.0, float(gripper))) if np.isfinite(gripper) else runtime.gripper_open
        if grip < held and held >= runtime.gripper_threshold and (
                float(kin.tcp(q).position[2]) - TABLE_Z_M > runtime.close_max_height_m):
            grip = held                           # too high above the table to be closing on a part
        q, last, held = q + dq, dq, grip
        steps.append((tuple(float(v) for v in dq), grip))
    return steps
