"""Seconds-long check that the contact probe attaches to the engine in pack/ (no rendering, no HTTP, no policy).

    python -m tools.eval.contact_selfcheck [--task bolt_to_tray] [--seed 0]      # RC_PACK_DIR as in the other eval tools

1. Holds the task's bolt between the open pads and closes the gripper on its head: `pad_head_force_n` must read the
   grip while the engine's own `tcp_force_n` stays far below it (the squeeze cancels in the TCP sum).
2. Lifts the bolt out of the way and lowers the closed gripper onto the table where it lay: `finger_table_force_n`
   and `finger_table_penetration_mm` must read.

Exit 0 when both read, 1 otherwise. Run it after every pack update, before paying for a Modal sweep: the probe finds
its geoms by name (`gripper/` bodies, `*pad*` geoms, `hexhead_*` meshes, geom `table`), and a renamed geom reads 0.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any

from tools.eval import contact_probe as probe

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack"))
MIN_READING_N = 10.0  # a real grip or press is tens of newtons; below this the probe is not seeing the contact
TCP_SPEED_M = 0.004  # per 50 ms control step: 8 cm/s, far under the 0.6 m/s flange stop
PARK_HEIGHT_M = 1.5  # the bolt is held here, above the arm, while the gripper goes down on the table
GRIP_STEPS, MOVE_STEPS = 80, 400
PRESS_STOP_N = 60.0


def _engine() -> tuple[Any, Any, Any, Any]:
    """The pack's engine modules, by name: rc_engine is not in the judged image (tests/test_repo_imports.py)."""
    if str(PACK_DIR / "engine") not in sys.path:
        sys.path.insert(0, str(PACK_DIR / "engine"))
    return (importlib.import_module("rc_engine.arm_limits"), importlib.import_module("rc_engine.tasks.tabletop"),
            importlib.import_module("rc_engine.tasks"), importlib.import_module("rc_engine.schema"))


def _bolt(env: Any) -> tuple[int, int, str]:
    """(head geom id, body id, part name) of the first bolt in the scene."""
    roles = env._safety.contact_roles
    head = next((g for g, role in enumerate(roles) if role is probe.Role.BOLT_HEAD), None)
    if head is None:
        raise SystemExit("[contact_selfcheck] no `hexhead_*` collider in this task: pick a task with a bolt")
    body = int(env.model.geom_bodyid[head])
    return head, body, next(name for name, b in env.part_body.items() if b == body)


def grip_on_head(env: Any, schema: Any, seed: int) -> dict[str, float]:
    env.reset(seed)
    model, data = env.model, env.data
    head, body, name = _bolt(env)
    pads = [g for g in range(model.ngeom) if env._safety.contact_roles[g] is probe.Role.PAD and model.geom_contype[g]]
    middle = data.geom_xpos[pads].mean(axis=0)
    pos, quat = middle - (data.geom_xpos[head] - data.xpos[body]), data.xquat[body].copy()
    peaks: dict[str, float] = {}
    for _ in range(GRIP_STEPS):
        if peaks.get(probe.PAD_HEAD_FORCE, 0.0) + peaks.get(probe.PAD_PART_FORCE, 0.0) < 1.0:
            env._set_part(data, name, pos, quat)  # held in place until the pads reach it
        peaks = env.step(schema.JointDelta(values=(0.0,) * 6, gripper=0.0)).limits["safety_peaks"]
    return peaks


def press_on_table(env: Any, schema: Any, seed: int) -> dict[str, float]:
    import mujoco
    import numpy as np

    env.reset(seed)
    model, data = env.model, env.data
    head, body, name = _bolt(env)
    site = model.site("gripperframe").id
    table = model.geom("table").id
    table_top = float(data.geom_xpos[table][2] + model.geom_size[table][2])
    spot, quat = data.geom_xpos[head].copy(), data.xquat[body].copy()
    parked = np.array([spot[0], spot[1], table_top + PARK_HEIGHT_M])
    jac = np.zeros((3, model.nv))
    peaks: dict[str, float] = {}
    for target in ([spot[0], spot[1], float(data.site_xpos[site][2])], [spot[0], spot[1], table_top - 0.05]):
        for _ in range(MOVE_STEPS):
            env._set_part(data, name, parked, quat)
            mujoco.mj_jacSite(model, data, jac, None, site)
            error = np.asarray(target) - data.site_xpos[site]
            move = error * min(1.0, TCP_SPEED_M / max(float(np.linalg.norm(error)), 1e-9))
            delta = np.clip(np.linalg.pinv(jac[:, :6]) @ move, -0.05, 0.05)
            result = env.step(schema.JointDelta(values=tuple(delta.tolist()), gripper=0.0))
            peaks = result.limits["safety_peaks"]
            if result.done or peaks[probe.FINGER_TABLE_FORCE] > PRESS_STOP_N or np.linalg.norm(error) < 1e-3:
                break
    return peaks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.eval.contact_selfcheck", description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", default="bolt_to_tray")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    arm_limits, tabletop, tasks, schema = _engine()
    probe.install(arm_limits, tabletop)
    env = tasks.builtin_catalog().make(args.task)
    env.render = False  # physics only: no GL context needed
    grip = grip_on_head(env, schema, args.seed)
    press = press_on_table(env, schema, args.seed)
    fmt = lambda peaks: ", ".join(f"{k} {v:.2f}" for k, v in peaks.items())  # noqa: E731
    print(f"[contact_selfcheck] gripper closed on the bolt head: {fmt(grip)}")
    print(f"[contact_selfcheck] closed gripper lowered onto the table: {fmt(press)}")
    checks = {
        "pad on head read": grip.get(probe.PAD_HEAD_FORCE, 0.0) > MIN_READING_N,
        "head grip hidden from tcp_force_n": (
            "tcp_force_n" in grip and grip["tcp_force_n"] < 0.5 * grip.get(probe.PAD_HEAD_FORCE, 0.0)),
        "gripper on table read": press.get(probe.FINGER_TABLE_FORCE, 0.0) > MIN_READING_N,
        "table depth read": press.get(probe.FINGER_TABLE_PENETRATION, 0.0) > 0.0,
    }
    for label, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {label}")
    print(f"CONTACT SELFCHECK: {'ALL PASS' if all(checks.values()) else 'FAIL'}", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
