"""In-process validation of the wrist in-hand reader at the first bolt insertion.

Drives ScenePolicy against the HTTP engine, intercepts Controller._insert_bolt exactly like the datagen capture,
freezes that state with one zero-delta render_pose step, records controller-estimate minus ground truth in the TCP
frame, then lets the same episode run to completion for score/Q.
"""
from __future__ import annotations

import base64
import contextlib
from collections import deque
import io
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

import numpy as np

CLOSED = 0.0
TIMEOUT_S = 300.0


def post_json(url: str, body: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{url} -> HTTP {exc.code}: {exc.read()[:500]!r}") from None


def install_capture_wrapper() -> None:
    import policy.controller.state_machine as state_machine

    cls = next(obj for name in dir(state_machine)
               if isinstance((obj := getattr(state_machine, name)), type) and hasattr(obj, "_insert_bolt"))
    if getattr(cls._insert_bolt, "_inhand_eval_wrapper", False):
        return
    original = cls._insert_bolt

    def wrapped(self, scene, placement, target):
        if getattr(self, "_inhand_eval_capture", None) is None:
            part = scene.part(placement.part_track_id)
            tcp = self.kin.tcp(target)
            position, axis = self._held_bolt(scene, part, tcp)
            grasp_tcp = self.state.bolt_grasp_tcp
            self._inhand_eval_capture = {
                "part_track_id": part.track_id,
                "part_id": part.part_id,
                "seat": placement.seat,
                "target_q": np.asarray(target, dtype=float).copy(),
                "estimated_bolt_position": np.asarray(position, dtype=float).copy(),
                "estimated_bolt_axis": np.asarray(axis, dtype=float).copy(),
                "grasp_z_zz": float(grasp_tcp.rotation[2, 2]) if grasp_tcp is not None else None,
                "near_head_pick": bool(self.state.near_head_pick),
                "inhand_applied": self.state.inhand_tip_tcp is not None,
                "inhand_reader_done": bool(self.state.inhand_reader_done),
            }
        return original(self, scene, placement, target)

    wrapped._inhand_eval_wrapper = True  # type: ignore[attr-defined]
    cls._insert_bolt = wrapped


def _actions(raw: dict[str, Any]) -> Iterable[dict[str, Any]]:
    return raw["actions"] if raw.get("type") == "action_chunk" else [raw]


def _step(url: str, episode_id: str, step: int, values: list[float], gripper: float,
          render_pose: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = {"episode_id": episode_id, "step": step,
                            "action": {"type": "joint_delta", "values": values, "gripper": gripper}}
    if render_pose:
        body["render_pose"] = True
    return post_json(f"{url}/step", body, timeout=TIMEOUT_S)


def _body_pose(render_pose: dict[str, Any], part_id: str) -> tuple[str, dict[str, Any]]:
    matches = [name for name, (kit_id, _) in render_pose["parts"].items() if kit_id == part_id]
    if len(matches) != 1:
        raise ValueError(f"expected one body for {part_id}, got {matches}")
    name = matches[0]
    return name, render_pose["bodies"][name]


def insert_error(response: dict[str, Any], capture: dict[str, Any], kin: Any) -> dict[str, Any]:
    from policy.common.kit import KIT
    from policy.controller.grasp import bolt_axis_points, quat_to_matrix

    q = np.asarray(response["observation"]["proprio"]["joint_pos"], dtype=float)
    render_pose = response.get("render_pose")
    if not render_pose:
        raise ValueError("no render_pose in capture response")
    base = np.asarray(render_pose["bodies"]["base_link"][:3], dtype=float)
    body_name, body = _body_pose(render_pose, capture["part_id"])
    position = np.asarray(body[:3], dtype=float) - base
    axis = quat_to_matrix(np.asarray(body[3:7], dtype=float))[:, 0]
    kit = KIT[capture["part_id"]]
    gt_tip = position + axis * bolt_axis_points(kit)["tip"]
    est_tip = np.asarray(capture["estimated_bolt_position"]) + np.asarray(capture["estimated_bolt_axis"]) * \
        bolt_axis_points(kit)["tip"]
    tcp = kin.tcp(q)
    err_tcp = tcp.rotation.T @ (est_tip - gt_tip)
    dot = float(np.clip(np.asarray(capture["estimated_bolt_axis"]) @ axis, -1.0, 1.0))
    return {
        "part_id": capture["part_id"], "seat": capture["seat"], "part_body": body_name,
        "grasp_z_zz": capture["grasp_z_zz"],
        "grasp_type": "top_down" if (capture["grasp_z_zz"] or 0.0) < -0.99 else "tilted",
        "near_head_pick": capture["near_head_pick"],
        "inhand_applied": capture["inhand_applied"], "inhand_reader_done": capture["inhand_reader_done"],
        "insert_err_tcp_mm": (err_tcp * 1000.0).tolist(),
        "insert_err_norm_mm": float(np.linalg.norm(err_tcp) * 1000.0),
        "axis_err_deg": math.degrees(math.acos(dot)),
        "engine_step": int(response["step"]),
    }


def run_episode(url: str, task: str, seed: int, profile: str, room: str | None, policy: Any,
                kin: Any) -> dict[str, Any]:
    """One episode. Raises if the first insertion is never reached or no render_pose label is available."""
    options: dict[str, Any] = {"profile": profile}
    if room:
        options["room"] = room
    reset = post_json(f"{url}/reset", {"task_id": task, "seed": seed, "render_pose": True, "options": options},
                      timeout=TIMEOUT_S)
    episode_id, observation, step = reset["episode_id"], reset["observation"], 0
    response: dict[str, Any] | None = None
    capture_row: dict[str, Any] | None = None
    act_s = 0.0
    done = bool(reset.get("done", False))
    outgoing: deque[dict[str, Any]] = deque()
    capture_now = False
    while step < 1200 and not done:
        if not outgoing:
            started = time.perf_counter()
            with contextlib.redirect_stdout(io.StringIO()):
                action = policy.act({**observation, "episode_id": episode_id, "step": step})
            act_s += time.perf_counter() - started
            outgoing.extend(_actions(action))
            ep = policy.episode
            controller = getattr(ep, "controller", None)
            capture_now = (capture_row is None
                           and getattr(controller, "_inhand_eval_capture", None) is not None)
        item = outgoing.popleft()
        if capture_now:
            # Freeze the pre-insert state for labelling, but keep the unexecuted insertion command. The extra
            # zero step is also inserted into the policy's pending runner model, so its target tracker does not
            # credit the first insertion delta to a step that never happened.
            outgoing.appendleft(item)
            if policy.state._pending:  # noqa: SLF001 - this harness is explicitly replaying runner semantics
                zero = policy.state._pending[0]  # noqa: SLF001
                policy.state._pending.insert(0, ((0.0,) * 6, zero[1]))  # noqa: SLF001
            response = _step(url, episode_id, step, [0.0] * 6, CLOSED, render_pose=True)
            capture = getattr(getattr(policy.episode, "controller", None), "_inhand_eval_capture", None)
            capture_row = insert_error(response, capture, kin)
            capture_now = False
        else:
            response = _step(url, episode_id, step, item["values"], item["gripper"])
        observation, step, done = response["observation"], int(response["step"]), bool(response["done"])
    if response is None:
        raise RuntimeError("episode made no engine steps")
    if capture_row is None:
        raise RuntimeError(f"no insertion capture before done={done} at step {step}")
    return {"task": task, "seed": seed, "profile": profile, "episode_id": episode_id, **capture_row,
            "success": bool(response.get("success")), "score": float(response.get("score") or 0.0),
            "quality": float(response.get("quality") or 0.0), "quality_limit": response.get("quality_limit"),
            "steps": int(step), "done": bool(done), "act_s": round(act_s, 3)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str, subset: list[dict[str, Any]]) -> float | None:
        vals = [float(r[key]) for r in subset if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None
    out = {}
    for task in sorted({r["task"] for r in rows}):
        subset = [r for r in rows if r["task"] == task]
        arr = np.array([r["insert_err_tcp_mm"] for r in subset], dtype=float)
        out[task] = {
            "n": len(subset), "completed": sum(bool(r["success"]) for r in subset),
            "mean_score": mean("score", subset), "mean_q": mean("quality", [r for r in subset if r["success"]]),
            "mae_tcp_mm": np.mean(np.abs(arr), axis=0).tolist() if len(arr) else [],
            "p95_norm_mm": float(np.percentile([r["insert_err_norm_mm"] for r in subset], 95)) if subset else None,
            "mean_axis_err_deg": mean("axis_err_deg", subset),
            "inhand_applied": sum(bool(r["inhand_applied"]) for r in subset),
        }
    return out


def write_report(rows: list[dict[str, Any]], out_dir: Path) -> str:
    summary = summarize(rows)
    lines = ["| task | N | completed | mean score | mean Q | insert MAE x/y/z mm | p95 norm mm | mean axis deg | reader applied |",
             "|---|---|---|---|---|---|---|---|---|"]
    for task, s in summary.items():
        mae = "/".join(f"{v:.2f}" for v in s["mae_tcp_mm"])
        lines.append(f"| {task} | {s['n']} | {s['completed']} | {s['mean_score']:.2f} | "
                     f"{'–' if s['mean_q'] is None else format(s['mean_q'], '.2f')} | {mae} | "
                     f"{s['p95_norm_mm']:.2f} | {s['mean_axis_err_deg']:.2f} | {s['inhand_applied']}/{s['n']} |")
    text = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "episodes.json").write_text(json.dumps(rows, indent=1) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out_dir / "report.md").write_text(text + "\n")
    return text
