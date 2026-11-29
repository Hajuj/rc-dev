"""Capture wrist-camera in-hand bolt poses at ScenePolicy's first insertion plan.

The episode driver is deliberately close to tools/eval/precision/held_tip_error.py: the controller's
``_insert_bolt`` is monkey-patched, the returned insertion motion is discarded, and a zero-delta step with
``render_pose`` freezes the visual/physical state used for the label.  The extra captures then perturb the wrist
slightly while the gripper stays closed; every frame is labelled from the engine's ground truth after the move.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from policy.common.kit import KIT
from policy.controller.grasp import bolt_axis_points, quat_to_matrix
from policy.controller.motion import joint_move, limit_flange_speed
from policy.kinematics import Kinematics, Pose

DT = 0.05
CLOSED = 0.0
MAX_JOINT_STEP_RAD = 0.025
MOVE_TCP_SPEED_MPS = 0.30
MOVE_FLANGE_SPEED_MPS = 0.45
SETTLE_STEPS = 5
CAPTURE_TIMEOUT_S = 300.0


def post_json(url: str, body: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:  # pragma: no cover - exercised only against a live engine
        raise RuntimeError(f"{url} -> HTTP {exc.code}: {exc.read()[:500]!r}") from None


def install_capture_wrapper() -> None:
    """Wrap Controller._insert_bolt once, storing its inputs on the controller instance.

    This is the same interception point as held_tip_error.py: the controller has finished alignment and is about
    to plan the insertion, but none of the insertion path has reached the engine yet.
    """
    import policy.controller.state_machine as state_machine

    cls = next(obj for name in dir(state_machine)
               if isinstance((obj := getattr(state_machine, name)), type) and hasattr(obj, "_insert_bolt"))
    if getattr(cls._insert_bolt, "_wrist_inhand_wrapper", False):
        return
    original = cls._insert_bolt

    def wrapped(self, scene, placement, target):
        if getattr(self, "_wrist_inhand_capture", None) is None:
            part = scene.part(placement.part_track_id)
            tcp = self.kin.tcp(target)
            estimated_position, estimated_axis = self._held_bolt(scene, part, tcp)
            grasp_tcp = self.state.bolt_grasp_tcp
            self._wrist_inhand_capture = {
                "part_track_id": part.track_id,
                "part_id": part.part_id,
                "start_state": part.start_state.value if part.start_state else "",
                "seat": placement.seat,
                "target_q": np.asarray(target, dtype=float).copy(),
                "estimated_bolt_position": np.asarray(estimated_position, dtype=float).copy(),
                "estimated_bolt_axis": np.asarray(estimated_axis, dtype=float).copy(),
                "scene_bolt_position": np.asarray(part.position, dtype=float).copy(),
                "scene_bolt_axis": quat_to_matrix(part.orientation)[:, 0].copy(),
                "grasp_tcp_position": grasp_tcp.position.copy() if grasp_tcp is not None else None,
                "grasp_tcp_rotation": grasp_tcp.rotation.copy() if grasp_tcp is not None else None,
                "held_offset_y_m": float(self.params.bolt_held_offset_y_m),
                "held_offset_z_m": float(self.params.bolt_held_offset_z_m),
                "grasp_z_zz": float(grasp_tcp.rotation[2, 2]) if grasp_tcp is not None else None,
                "near_head_pick": bool(self.state.near_head_pick),
            }
        return original(self, scene, placement, target)

    wrapped._wrist_inhand_wrapper = True  # type: ignore[attr-defined]
    cls._insert_bolt = wrapped


def _actions(raw: dict[str, Any]) -> Iterable[dict[str, Any]]:
    return raw["actions"] if raw.get("type") == "action_chunk" else [raw]


def _zero_step(url: str, episode_id: str, step: int, gripper: float = CLOSED) -> dict[str, Any]:
    return post_json(f"{url}/step", {
        "episode_id": episode_id,
        "step": step,
        "render_pose": True,
        "action": {"type": "joint_delta", "values": [0.0] * 6, "gripper": gripper},
    }, timeout=CAPTURE_TIMEOUT_S)


def _apply_targets(url: str, episode_id: str, step: int, target: np.ndarray, path: Sequence[np.ndarray],
                   gripper: float = CLOSED) -> tuple[dict[str, Any], np.ndarray, int]:
    response: dict[str, Any] | None = None
    current = np.asarray(target, dtype=float)
    for goal in path:
        delta = (np.asarray(goal, dtype=float) - current).tolist()
        response = post_json(f"{url}/step", {
            "episode_id": episode_id,
            "step": step,
            "action": {"type": "joint_delta", "values": delta, "gripper": gripper},
        }, timeout=CAPTURE_TIMEOUT_S)
        current = np.asarray(goal, dtype=float)
        step += 1
    if response is None:
        raise ValueError("empty joint path")
    return response, current, step


def _hold(url: str, episode_id: str, step: int, steps: int, gripper: float = CLOSED) -> tuple[dict[str, Any], int]:
    response: dict[str, Any] | None = None
    for _ in range(steps):
        response = _zero_step(url, episode_id, step, gripper)
        step += 1
    if response is None:
        raise ValueError("zero hold steps")
    return response, step


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def speed_limited_joint_move(kin: Kinematics, start: Sequence[float], goal: Sequence[float],
                             max_step: float = MAX_JOINT_STEP_RAD,
                             tcp_speed: float = MOVE_TCP_SPEED_MPS) -> list[np.ndarray]:
    """Linear joint path subdivided until the engine's measured TCP/elbow speed rule is below `tcp_speed`."""
    start_arr, goal_arr = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    joints = max(1, math.ceil(float(np.max(np.abs(goal_arr - start_arr))) / max_step))
    distance = float(np.linalg.norm(kin.tcp(goal_arr).position - kin.tcp(start_arr).position))
    steps = max(joints, math.ceil(distance / (tcp_speed * DT)))
    while True:
        path = [start_arr + (goal_arr - start_arr) * (i / steps) for i in range(1, steps + 1)]
        previous = start_arr
        worst = 0.0
        for q in path:
            dq = q - previous
            tcp_rate, elbow_rate = kin.step_speeds(q, dq, DT)
            worst = max(worst, tcp_rate / tcp_speed, elbow_rate / tcp_speed,
                        float(np.max(np.abs(dq))) / max_step)
            previous = q
        if worst <= 1.0 or steps > 400:
            return limit_flange_speed(kin, start_arr, path, MOVE_FLANGE_SPEED_MPS)
        steps = math.ceil(steps * worst) + 1


def perturbation_path(kin: Kinematics, target_q: Sequence[float], translation: Sequence[float], yaw: float,
                      preserve_wrist_branch: bool = True) -> list[np.ndarray]:
    """IK path to a small translated/yawed TCP pose. Raises when the pose is not reachable."""
    target_q = np.asarray(target_q, dtype=float)
    tcp = kin.tcp(target_q)
    pose = Pose(tcp.position + np.asarray(translation, dtype=float), yaw_rotation(yaw) @ tcp.rotation)
    result = kin.solve_ik(pose, target_q, local=True, preserve_wrist_branch=preserve_wrist_branch)
    if not result.ok:
        raise ValueError(f"perturbed wrist pose unreachable (pos {result.pos_err_m:.4f} m, "
                         f"rot {result.rot_err_rad:.4f} rad, clearance {result.clearance_m:.3f} m)")
    return speed_limited_joint_move(kin, target_q, result.q)


def _body_pose(render_pose: dict[str, Any], part_id: str) -> tuple[str, dict[str, Any]]:
    matches = [name for name, (kit_id, _) in render_pose["parts"].items() if kit_id == part_id]
    if len(matches) != 1:
        raise ValueError(f"expected one body for {part_id}, got {matches}")
    name = matches[0]
    return name, render_pose["bodies"][name]


def _image_bytes(observation: dict[str, Any]) -> bytes:
    payload = observation.get("images", {}).get("wrist", "")
    if not isinstance(payload, str) or not payload:
        raise ValueError("capture response has no wrist JPEG")
    return base64.b64decode(payload)


def capture_frame(response: dict[str, Any], capture: dict[str, Any], kin: Kinematics, *, task: str, seed: int,
                  profile: str, capture_index: int, frame_id: str, move: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build one metadata row from a zero-delta render_pose response."""
    observation = response["observation"]
    render_pose = response.get("render_pose")
    if not render_pose:
        raise ValueError("capture response has no render_pose")
    q = np.asarray(observation["proprio"]["joint_pos"], dtype=float)
    base = np.asarray(render_pose["bodies"]["base_link"][:3], dtype=float)
    body_name, body = _body_pose(render_pose, capture["part_id"])
    position = np.asarray(body[:3], dtype=float) - base
    orientation = np.asarray(body[3:7], dtype=float)
    rotation = quat_to_matrix(orientation)
    axis = rotation[:, 0]
    kit = KIT[capture["part_id"]]
    gt_tip = position + axis * bolt_axis_points(kit)["tip"]

    tcp = kin.tcp(q)
    wrist_camera = kin.wrist_camera(q)
    tip_tcp = tcp.rotation.T @ (gt_tip - tcp.position)
    axis_tcp = tcp.rotation.T @ axis
    if capture.get("grasp_tcp_position") is not None:
        grasp_rotation = np.asarray(capture["grasp_tcp_rotation"], dtype=float)
        rotation = tcp.rotation @ grasp_rotation.T
        estimated_position = tcp.position + rotation @ (
            np.asarray(capture["scene_bolt_position"], dtype=float)
            - np.asarray(capture["grasp_tcp_position"], dtype=float))
        if grasp_rotation[2, 2] < -0.996 and capture["near_head_pick"]:
            estimated_position = estimated_position + tcp.rotation @ np.array(
                [0.0, capture["held_offset_y_m"], capture["held_offset_z_m"]])
        estimated_axis = rotation @ np.asarray(capture["scene_bolt_axis"], dtype=float)
    else:
        estimated_position = np.asarray(capture["estimated_bolt_position"], dtype=float)
        estimated_axis = np.asarray(capture["estimated_bolt_axis"], dtype=float)
    est_tip = estimated_position + estimated_axis * bolt_axis_points(kit)["tip"]
    est_tip_tcp = tcp.rotation.T @ (est_tip - tcp.position)
    est_axis_tcp = tcp.rotation.T @ estimated_axis

    return {
        "frame_id": frame_id,
        "image_path": f"frames/{frame_id}.jpg",
        "image_jpeg_b64": observation["images"]["wrist"],
        "task": task,
        "seed": int(seed),
        "profile": profile,
        "engine_step": int(response["step"]),
        "capture_index": int(capture_index),
        "capture_kind": "insert" if capture_index == 0 else "wrist_move",
        "move": move or {},
        "joint_pos": q.tolist(),
        "gripper": float(observation["proprio"].get("gripper", CLOSED)),
        "wrist_camera_position": wrist_camera.position.tolist(),
        "wrist_camera_rotation": wrist_camera.rotation.reshape(-1).tolist(),
        "tcp_position": tcp.position.tolist(),
        "tcp_rotation": tcp.rotation.reshape(-1).tolist(),
        "gt_bolt_position": position.tolist(),
        "gt_bolt_axis": axis.tolist(),
        "gt_bolt_quat_wxyz": orientation.tolist(),
        "gt_tip_tcp": tip_tcp.tolist(),
        "gt_axis_tcp": axis_tcp.tolist(),
        "estimated_bolt_position": estimated_position.tolist(),
        "estimated_bolt_axis": estimated_axis.tolist(),
        "estimated_tip_tcp": est_tip_tcp.tolist(),
        "estimated_axis_tcp": est_axis_tcp.tolist(),
        "part_track_id": capture["part_track_id"],
        "part_body": body_name,
        "part_id": capture["part_id"],
        "bolt_kit": {**asdict(kit), "kind": kit.kind.value},
        "start_state": capture["start_state"],
        "seat": capture["seat"],
        "grasp_z_zz": capture["grasp_z_zz"],
        "grasp_type": "top_down" if (capture["grasp_z_zz"] or 0.0) < -0.9 else "tilted",
        "near_head_pick": capture["near_head_pick"],
    }


def save_capture(out_dir: Path, row: dict[str, Any], image: bytes) -> None:
    path = out_dir / row["image_path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(image)
    row.pop("image_jpeg_b64", None)  # the JPEG lives as a file; duplicating it in JSONL triples the volume data


def run_until_insert(url: str, task: str, seed: int, profile: str, policy: Any) -> tuple[dict[str, Any], str, int, dict[str, Any], int]:
    """Drive ScenePolicy to the first _insert_bolt plan. Returns (capture, episode, step, observation, steps_run)."""
    reset = post_json(f"{url}/reset", {
        "task_id": task,
        "seed": seed,
        "render_pose": True,
        "options": {"profile": profile},
    }, timeout=CAPTURE_TIMEOUT_S)
    episode_id, observation, step = reset["episode_id"], reset["observation"], 0
    done = False
    while step < 1200 and not done:
        with contextlib.redirect_stdout(io.StringIO()):
            action = policy.act({**observation, "episode_id": episode_id, "step": step})
        ep = policy.episode
        controller = getattr(ep, "controller", None)
        capture = getattr(controller, "_wrist_inhand_capture", None)
        if capture is not None:
            return capture, episode_id, step, observation, step
        for item in _actions(action):
            response = post_json(f"{url}/step", {
                "episode_id": episode_id,
                "step": step,
                "action": {"type": "joint_delta", "values": item["values"], "gripper": item["gripper"]},
            }, timeout=CAPTURE_TIMEOUT_S)
            observation, step, done = response["observation"], int(response["step"]), bool(response["done"])
            if done:
                break
    raise RuntimeError(f"no insertion capture before done={done} at step {step}")


def capture_episode(url: str, task: str, seed: int, profile: str, policy: Any, kin: Kinematics, out_dir: Path,
                    extra_captures: int = 4, max_steps: int = 1000) -> dict[str, Any]:
    """Capture one episode; returns rows plus episode-level statistics. Failed episodes raise."""
    started = time.perf_counter()
    capture, episode_id, step, _observation, _steps_run = run_until_insert(url, task, seed, profile, policy)
    rows: list[dict[str, Any]] = []
    response = _zero_step(url, episode_id, step)
    step += 1
    stem = f"{task}-{profile}-s{seed:03d}"
    row = capture_frame(response, capture, kin, task=task, seed=seed, profile=profile,
                        capture_index=0, frame_id=f"{stem}-c0")
    save_capture(out_dir, row, _image_bytes(response["observation"]))
    rows.append(row)

    target = np.asarray(capture["target_q"], dtype=float)
    rng = np.random.default_rng((seed + 1) * 100003 + sum(ord(c) for c in task) + (profile == "eval"))
    for capture_index in range(1, extra_captures + 1):
        if step >= max_steps - SETTLE_STEPS - 2:
            break
        translation = rng.uniform([-0.02, -0.02, -0.012], [0.02, 0.02, 0.02])
        yaw = math.radians(float(rng.uniform(-10.0, 10.0)))
        move = {"translation": [float(x) for x in translation], "yaw_rad": float(yaw)}
        try:
            path = perturbation_path(kin, target, translation, yaw)
        except ValueError as exc:
            rows[-1].setdefault("skipped_moves", []).append({**move, "error": str(exc)[:160]})
            continue
        response, target, step = _apply_targets(url, episode_id, step, target, path)
        response, step = _hold(url, episode_id, step, SETTLE_STEPS)
        response = _zero_step(url, episode_id, step)
        step += 1
        row = capture_frame(response, capture, kin, task=task, seed=seed, profile=profile,
                            capture_index=capture_index, frame_id=f"{stem}-c{capture_index}", move=move)
        save_capture(out_dir, row, _image_bytes(response["observation"]))
        rows.append(row)

    errors = []
    for row in rows:
        finite = all(math.isfinite(v) for key in ("gt_tip_tcp", "gt_axis_tcp", "joint_pos")
                     for v in row[key])
        if not finite:
            errors.append(f"non-finite label in {row['frame_id']}")
    if errors:
        raise RuntimeError("; ".join(errors))
    return {
        "task": task,
        "seed": seed,
        "profile": profile,
        "episode_id": episode_id,
        "rows": rows,
        "frames": len(rows),
        "grasp_z_zz": capture["grasp_z_zz"],
        "part_id": capture["part_id"],
        "seconds": round(time.perf_counter() - started, 2),
        "engine_steps": step,
    }
