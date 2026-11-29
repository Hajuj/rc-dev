"""Engine-side contact probe: the grip and table loads that the engine's TCP-force peak cannot show.

The engine's `SafetyMeter` sums every contact force on the gripper into one net TCP force, so a squeeze between the two
pads cancels and the 150 N check stays quiet while a pad presses on a bolt head or a fingertip is driven into the table
(docs/REAL_ARM_READINESS.md R3: 88 N pad on the M16 head, 84-144 N fingertip on the table). This launcher starts the
unmodified engine (`pack/` is never edited) with two wrappers that read MuJoCo's contact list on every physics substep:

    cd pack/engine && python <repo>/tools/eval/contact_probe.py --port 8090 --task-packs <dir>   # same args as rc_engine

`tools.eval.modal_engine.EngineProcesses` starts engines this way when RC_CONTACT_PROBE=1.

Per repetition it adds these keys to `/step` `info.safety_peaks` (the only dict the engine forwards), with the engine's
own averaging: sampled every substep, averaged over the 50 ms control step, peak = the largest control-step mean.

- `pad_head_force_n`: force between one gripper geom (pad or finger link) and one bolt head (the hex-prism collider).
- `pad_part_force_n`: force between one gripper pad and any other part collider (the normal grip; reported, no limit).
- `finger_part_force_n`: force between one finger link (not a pad) and a part collider other than a bolt head, for
  example a closed fingertip pressing a lying bolt onto the table (reported, no limit).
- `finger_table_force_n`: force between one gripper geom (pad or finger link) and the table top.
- `finger_table_penetration_mm`: depth of the deepest gripper-table contact (MuJoCo `contact.dist` below zero). Contacts
  are soft, so this is the simulated depth, smaller than the interference the policy commanded.

A force is the norm of the vector sum of the contact forces of one geom pair. `tools/eval/run_eval.py` keeps the keys per
episode as `contact_peaks`; `tools/eval/contact_gate.py` holds the limits and the gate check. This file must run as a
plain script next to the engine, so it imports nothing from `tools`.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
from dataclasses import dataclass
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Any, Iterable, Sequence

PAD_HEAD_FORCE = "pad_head_force_n"
PAD_PART_FORCE = "pad_part_force_n"
FINGER_PART_FORCE = "finger_part_force_n"
FINGER_TABLE_FORCE = "finger_table_force_n"
FINGER_TABLE_PENETRATION = "finger_table_penetration_mm"
CONTACT_KEYS = (PAD_HEAD_FORCE, PAD_PART_FORCE, FINGER_PART_FORCE, FINGER_TABLE_FORCE, FINGER_TABLE_PENETRATION)
PROBE_ENV = "RC_CONTACT_PROBE"
PROBE_DROPPED = "probe_dropped"  # set by run_eval in a rep's contact_peaks when the probe stopped part-way through

GRIPPER_PREFIX = "gripper/"  # rc_engine.embodiment.GRIPPER_PREFIX: every gripper body sits under it
PAD_TOKEN = "pad"  # 2f140.xml: pad collision boxes `left_pad1` / `right_pad1`, pad bodies `left_pad` / `right_pad`
HEX_HEAD_MESH_PREFIX = "hexhead_"  # tabletop._add_part: a bolt head's collider is a hex prism mesh with this name
TABLE_GEOMS = frozenset({"table"})  # tabletop: the table top box
M_TO_MM = 1000.0
DECIMALS = 3


class Role(str, Enum):
    PAD = "pad"
    FINGER = "finger"  # every other gripper geom
    BOLT_HEAD = "bolt_head"
    PART = "part"
    TABLE = "table"
    OTHER = "other"


@dataclass(frozen=True)
class GeomInfo:
    name: str
    body: str
    mesh: str = ""


@dataclass(frozen=True)
class Contact:
    """One active MuJoCo contact: geom ids, world-frame force on geom2 from geom1 (N), distance (m, < 0 = overlap)."""

    geom1: int
    geom2: int
    force: tuple[float, float, float]
    dist: float


def geom_role(info: GeomInfo, part_bodies: frozenset[str]) -> Role:
    if info.body.startswith(GRIPPER_PREFIX):
        leaf = info.name.rsplit("/", 1)[-1], info.body.rsplit("/", 1)[-1]
        return Role.PAD if any(PAD_TOKEN in name for name in leaf) else Role.FINGER
    if info.mesh.startswith(HEX_HEAD_MESH_PREFIX):
        return Role.BOLT_HEAD
    if info.body in part_bodies:
        return Role.PART
    return Role.TABLE if info.name in TABLE_GEOMS else Role.OTHER


# A finger link on a bolt head loads the head like a pad does, so it counts toward the same key.
_PAIR_KEYS = {(Role.PAD, Role.BOLT_HEAD): PAD_HEAD_FORCE, (Role.FINGER, Role.BOLT_HEAD): PAD_HEAD_FORCE,
              (Role.PAD, Role.PART): PAD_PART_FORCE, (Role.FINGER, Role.PART): FINGER_PART_FORCE,
              (Role.PAD, Role.TABLE): FINGER_TABLE_FORCE, (Role.FINGER, Role.TABLE): FINGER_TABLE_FORCE}


def pair_key(a: Role, b: Role) -> str | None:
    """The force key a contact between these two roles counts toward (either order), or None."""
    return _PAIR_KEYS.get((a, b)) or _PAIR_KEYS.get((b, a))


def sample_loads(contacts: Iterable[Contact], roles: Sequence[Role]) -> dict[str, float]:
    """The loads of one physics sample: per key the largest geom-pair force, and the deepest gripper-table overlap."""
    pair_force: dict[tuple[str, int, int], list[float]] = {}
    depth_m = 0.0
    for c in contacts:
        key = pair_key(roles[c.geom1], roles[c.geom2])
        if key is None:
            continue
        total = pair_force.setdefault((key, min(c.geom1, c.geom2), max(c.geom1, c.geom2)), [0.0, 0.0, 0.0])
        sign = 1.0 if c.geom1 < c.geom2 else -1.0  # always the force on the higher geom id: MuJoCo lists either order
        for axis in range(3):
            total[axis] += sign * c.force[axis]
        if key == FINGER_TABLE_FORCE:
            depth_m = max(depth_m, -c.dist)
    loads = dict.fromkeys(CONTACT_KEYS, 0.0)
    for (key, _, _), total in pair_force.items():
        loads[key] = max(loads[key], math.sqrt(sum(v * v for v in total)))
    loads[FINGER_TABLE_PENETRATION] = depth_m * M_TO_MM
    return loads


class ContactAccumulator:
    """Substep samples -> control-step means -> the repetition's peaks (the engine's averaging for safety peaks)."""

    def __init__(self) -> None:
        self.peaks = dict.fromkeys(CONTACT_KEYS, 0.0)
        self._sums = dict.fromkeys(CONTACT_KEYS, 0.0)
        self._samples = 0

    def add(self, loads: dict[str, float]) -> None:
        for key in CONTACT_KEYS:
            self._sums[key] += float(loads.get(key, 0.0))
        self._samples += 1

    def end_control_step(self) -> dict[str, float]:
        """Close the control step: its means, folded into the peaks. No samples (a dry step) changes nothing."""
        if not self._samples:
            return dict.fromkeys(CONTACT_KEYS, 0.0)
        means = {key: self._sums[key] / self._samples for key in CONTACT_KEYS}
        for key, value in means.items():
            self.peaks[key] = max(self.peaks[key], value)
        self._sums = dict.fromkeys(CONTACT_KEYS, 0.0)
        self._samples = 0
        return means

    def reset(self) -> None:
        self.__init__()

    def rounded_peaks(self) -> dict[str, float]:
        return {key: round(value, DECIMALS) for key, value in self.peaks.items()}


# ---------------------------------------------------------------- MuJoCo side (imported lazily: dev tool)

def geom_infos(model: Any) -> list[GeomInfo]:
    import mujoco

    def name(kind: Any, index: int) -> str:
        return mujoco.mj_id2name(model, kind, int(index)) or ""

    infos = []
    for g in range(model.ngeom):
        is_mesh = int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH) and int(model.geom_dataid[g]) >= 0
        infos.append(GeomInfo(name(mujoco.mjtObj.mjOBJ_GEOM, g), name(mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]),
                              name(mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[g]) if is_mesh else ""))
    return infos


def model_roles(model: Any, part_body_ids: Iterable[int]) -> list[Role]:
    import mujoco

    parts = frozenset(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "" for b in part_body_ids)
    return [geom_role(info, parts) for info in geom_infos(model)]


def read_contacts(model: Any, data: Any, roles: Sequence[Role]) -> list[Contact]:
    """The contacts of the current sample that count toward a key, with their world-frame forces."""
    import mujoco
    import numpy as np

    out: list[Contact] = []
    wrench = np.zeros(6)
    for i in range(int(data.ncon)):
        contact = data.contact[i]
        g1, g2 = int(contact.geom[0]), int(contact.geom[1])
        if pair_key(roles[g1], roles[g2]) is None:
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        world = np.asarray(contact.frame).reshape(3, 3).T @ wrench[:3]  # on geom2, from geom1
        out.append(Contact(g1, g2, (float(world[0]), float(world[1]), float(world[2])), float(contact.dist)))
    return out


def install(arm_limits: Any, tabletop: Any) -> None:
    """Wrap the engine's SafetyMeter (one sample per substep) and TabletopEnv (close the control step, publish the
    peaks). A probe error is logged once and switches the probe off for that env: it must never end an episode."""
    meter, env = arm_limits.SafetyMeter, tabletop.TabletopEnv
    meter_init, meter_measure, env_step, env_reset = meter.__init__, meter.measure, env.step, env.reset

    def disable(self: Any, exc: Exception) -> None:
        self.contact_acc = None
        print(f"[contact_probe] disabled after an error: {exc!r}", file=sys.stderr, flush=True)

    def init(self: Any, model: Any, part_bodies: dict[str, int]) -> None:
        meter_init(self, model, part_bodies)
        try:
            self.contact_roles = model_roles(model, part_bodies.values())
            self.contact_acc: ContactAccumulator | None = ContactAccumulator()
        except Exception as exc:  # noqa: BLE001 - measuring only
            disable(self, exc)

    def measure(self: Any, data: Any) -> tuple[float, float, float]:
        sample = meter_measure(self, data)
        if getattr(self, "contact_acc", None) is not None:
            try:
                self.contact_acc.add(sample_loads(read_contacts(self.model, data, self.contact_roles),
                                                  self.contact_roles))
            except Exception as exc:  # noqa: BLE001
                disable(self, exc)
        return sample

    def step(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = env_step(self, *args, **kwargs)
        acc = getattr(getattr(self, "_safety", None), "contact_acc", None)
        peaks = (getattr(result, "limits", None) or {}).get("safety_peaks")
        if acc is not None and isinstance(peaks, dict):
            acc.end_control_step()
            peaks.update(acc.rounded_peaks())
        return result

    @wraps(env_reset)
    def reset(self: Any, *args: Any, **kwargs: Any) -> Any:
        obs = env_reset(self, *args, **kwargs)
        acc = getattr(getattr(self, "_safety", None), "contact_acc", None)
        if acc is not None:
            acc.reset()  # settling during reset is not part of the repetition
        return obs

    meter.__init__, meter.measure, env.step, env.reset = init, measure, step, reset


def main(argv: list[str] | None = None) -> None:
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != here]  # tools/eval/*.py must not shadow imports
    sys.path.insert(0, os.getcwd())  # like `python -m rc_engine` from the engine directory
    # By name: rc_engine lives in pack/, not in the judged image (tests/test_repo_imports.py).
    engine_main = importlib.import_module("rc_engine.__main__").main
    install(importlib.import_module("rc_engine.arm_limits"), importlib.import_module("rc_engine.tasks.tabletop"))
    print(f"[contact_probe] on: info.safety_peaks also carries {', '.join(CONTACT_KEYS)}", flush=True)
    engine_main(argv)


if __name__ == "__main__":
    main()
