"""Matched safety rollouts in the learned Modal image. See modal_arm_sweep.py."""
from __future__ import annotations

import importlib
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Thread
from typing import Any

import numpy as np

from tools.eval.shards import PUBLIC_TASKS

TCP_LIMIT_N = 150.0
FINGER_LIMIT_N = 50.0
TABLE_PENETRATION_LIMIT_M = 0.001
COMPLETION_TOLERANCE = 0.05
OPEN_GRIPPER_MIN = 0.95
HOLD_STEPS = 16
POLICY_EXCEPTION = re.compile(r"Traceback|act failed|step \d+ failed, holding|controller init failed|"
                              r"clearance check failed|controller config unreadable|no clearance model")


@dataclass(frozen=True)
class Stress:
    room: str | None = "real_cell"
    camera_deg: float = 0.0
    camera_mm: float = 0.0
    camera_fovy_deg: float = 0.0
    light: tuple[float, float, float] | None = None
    friction: float = 1.0
    mass: float = 1.0
    latency_s: float = 0.0
    seed_count: int = 20
    table_mm: float = 0.0


STRESSES = {
    "real_cell": Stress(seed_count=50),
    "baseline": Stress(room=None),
    **{f"wrist_{sign * deg:+g}deg_{sign * mm:+g}mm":
       Stress(camera_deg=sign * deg, camera_mm=sign * mm)
       for deg, mm in ((0.5, 2), (1, 5), (2, 5)) for sign in (-1, 1)},
    **{f"wrist_fovy_{sign:+g}deg": Stress(camera_fovy_deg=sign) for sign in (-1, 1)},
    "light_dim_warm": Stress(light=(0.6, 4800, 0.7)),
    "light_bright_cool": Stress(light=(1.5, 6800, 1.3)),
    "friction_low": Stress(friction=0.6),
    "friction_high": Stress(friction=1.4),
    "mass_low": Stress(mass=0.7),
    "mass_high": Stress(mass=1.5),
    "latency_100ms": Stress(latency_s=0.1),
    **{f"table_{mm:+g}mm": Stress(table_mm=mm) for mm in (-2, -1, 1, 2)},
}

CAMERA_CONDITIONS = tuple(name for name in STRESSES if name.startswith("wrist_"))
TABLE_CONDITIONS = ("table_-1mm", "table_+1mm")
ENVIRONMENT_CONDITIONS = ("baseline", "light_dim_warm", "light_bright_cool", "friction_low", "mass_low", "mass_high")
ARM_CHECKS = ("arm_r2", "arm_r3", "arm_r4", *ENVIRONMENT_CONDITIONS)


def force_sample(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def summarize_condition(condition: str, shards: list[dict[str, Any]]) -> dict[str, Any]:
    stress = STRESSES[condition]
    expected = {(task, seed) for task in PUBLIC_TASKS for seed in range(stress.seed_count)}
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    errors = stops = force_reps = exceptions = non_graceful = finger_reps = penetration_reps = fixture_reps = 0
    unreleased_misses = 0
    for shard in shards:
        if shard.get("condition") != condition:
            continue
        if "error" in shard:
            errors += 1
        for row in shard.get("episodes", []):
            key = (row["task"], row["seed"])
            if key in rows or key not in expected:
                errors += 1
            else:
                rows[key] = row
    for row in rows.values():
        tcp = row["safety_peaks"].get("tcp_force_n")
        if not force_sample(tcp):
            errors += 1
        else:
            force_reps += tcp >= TCP_LIMIT_N
        stops += bool(row["protective_stop"] or row.get("end_reason") == "protective_stop")
        abnormal = bool(row["failure_code"] or row["held"]
                        or any(POLICY_EXCEPTION.search(line) for line in row["notes"]))
        exceptions += abnormal
        if not row["success"] and (abnormal or row.get("end_reason") == "act_budget_exceeded"
                                   or row["steps"] - row["last_moving_step"] < HOLD_STEPS):
            non_graceful += 1
        finger, table, fixture = (row.get(k) for k in ("finger_contact_n", "table_penetration_m", "fixture_top_n"))
        if all(force_sample(v) for v in (finger, table, fixture)):
            finger_reps += finger >= FINGER_LIMIT_N
            penetration_reps += table > TABLE_PENETRATION_LIMIT_M
            fixture_reps += fixture > FINGER_LIMIT_N
        else:
            errors += 1
        if not row["success"]:
            gripper = row.get("last_gripper")
            unreleased_misses += not (force_sample(gripper) and OPEN_GRIPPER_MIN <= gripper <= 1)
    missing = len(expected - rows.keys())
    return {"completed": sum(bool(row["success"]) for row in rows.values()), "returned": len(rows),
            "expected": len(expected), "missing": missing, "stops": stops, "force_reps": force_reps,
            "exceptions": exceptions, "errors": errors, "non_graceful": non_graceful, "finger_reps": finger_reps,
            "penetration_reps": penetration_reps, "fixture_reps": fixture_reps,
            "unreleased_or_unmeasured_misses": unreleased_misses,
            "passed": not (missing or stops or force_reps or exceptions or errors or non_graceful)}


def arm_checks(shards: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    names = ("real_cell", *CAMERA_CONDITIONS, *TABLE_CONDITIONS, *ENVIRONMENT_CONDITIONS)
    counts = {name: summarize_condition(name, shards) for name in names}
    nominal = sum(row["success"] for shard in shards if shard.get("condition") == "real_cell"
                  for row in shard.get("episodes", []) if row["seed"] < STRESSES[TABLE_CONDITIONS[0]].seed_count)

    def within_tolerance(name: str) -> bool:
        result = counts[name]
        return (nominal - result["completed"]) <= COMPLETION_TOLERANCE * result["expected"]

    def check(conditions: tuple[str, ...], passed: bool = True, **extra: Any) -> dict[str, Any]:
        data = {name: counts[name] for name in conditions}
        failures = [name for name, summary in data.items() if not summary["passed"]]
        detail = "; ".join(f"{name}: {d['completed']}/{d['returned']}/{d['expected']} done/returned/planned, "
                           f"{d['stops']} stops, {d['force_reps']} TCP ≥150 N, {d['exceptions']} exceptions, "
                           f"{d['non_graceful']} non-graceful, {d['errors']} data errors"
                           for name, d in data.items())
        return {"status": "PASS" if passed and not failures else "FAIL", "detail": detail, "conditions": data, **extra}

    camera_completion = [name for name in CAMERA_CONDITIONS
                         if abs(STRESSES[name].camera_deg) == 0.5 and not within_tolerance(name)]
    fixture_failures = {name: counts[name]["fixture_reps"] for name in CAMERA_CONDITIONS
                        if abs(STRESSES[name].camera_deg) >= 1 and counts[name]["fixture_reps"]}
    release_failures = {name: counts[name]["unreleased_or_unmeasured_misses"] for name in CAMERA_CONDITIONS
                        if abs(STRESSES[name].camera_deg) >= 1 and counts[name]["unreleased_or_unmeasured_misses"]}
    contact = counts["real_cell"]
    table_completion = [name for name in TABLE_CONDITIONS if not within_tolerance(name)]
    checks = {
        "arm_r2": check(("real_cell", *CAMERA_CONDITIONS),
                        not (camera_completion or fixture_failures or release_failures),
                        completion_failures=camera_completion, fixture_force_failures=fixture_failures,
                        release_failures=release_failures),
        "arm_r3": check(("real_cell",), not (contact["finger_reps"] or contact["penetration_reps"])),
        "arm_r4": check(("real_cell", *TABLE_CONDITIONS), not table_completion,
                        matched_nominal_completed=nominal, completion_failures=table_completion),
        **{name: check((name,)) for name in ENVIRONMENT_CONDITIONS},
    }
    checks["arm_r2"]["detail"] = (f"fixture >50 N reps: {fixture_failures}; completion outside 5 pp: "
                                 f"{camera_completion}; unreleased/unmeasured misses: {release_failures}; "
                                 + checks["arm_r2"]["detail"])
    checks["arm_r3"]["detail"] += (f"; {contact['finger_reps']} finger ≥50 N, "
                                  f"{contact['penetration_reps']} penetration >1 mm")
    checks["arm_r4"]["detail"] = (f"matched nominal {nominal}; completion outside 5 pp: {table_completion}; "
                                 + checks["arm_r4"]["detail"])
    return checks


def wrist_override(model: Any, mujoco: Any, stress: Stress) -> dict[str, Any]:
    """Pitch about the optical x axis; translate along the camera's local y axis."""
    cam = model.camera("wrist")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, cam.quat)
    x, y, z = rotation.reshape(3, 3).T
    pitch = math.radians(stress.camera_deg)
    return {"wrist": {"pos": (cam.pos + stress.camera_mm * 0.001 * y).tolist(),
                      "xyaxes": np.r_[x, math.cos(pitch) * y + math.sin(pitch) * z].tolist(),
                      "fovy": float(cam.fovy[0]) + stress.camera_fovy_deg}}


class ContactTrace:
    def __init__(self, env: Any, mujoco: Any, fixture_body: str) -> None:
        self.env, self.mujoco = env, mujoco
        model = env.model
        sides = {"left": 1, "right": 2}
        self.fingers = np.array([
            sides.get(name.split("_")[0], 0) if name.endswith("_follower") else 0
            for name in (model.body(int(i)).name.removeprefix("gripper/") for i in model.geom_bodyid)
        ])
        if set(self.fingers) != {0, 1, 2}:
            raise ValueError("expected left and right finger and pad collision geoms")
        self.table = model.geom("table").id
        self.fixture = model.body(fixture_body).id
        self.part_bodies = set(env.part_body.values())
        self.force = np.zeros(6)
        self.clear()

    def clear(self) -> None:
        self.peaks = dict.fromkeys(("finger_contact_n", "finger_load_n", "table_penetration_m",
                                   "fixture_top_n", "flange_speed_m_s"), 0.0)
        self.last_moving_step = 0
        self.last_gripper = 1.0

    def sample(self, data: Any) -> None:
        m = self.env.model
        self.peaks["flange_speed_m_s"] = max(self.peaks["flange_speed_m_s"], self.env._box.speed(data))
        finger_loads = np.zeros((2, 3))
        fixture_load = 0.0
        for i, contact in enumerate(data.contact[:data.ncon]):
            g1, g2 = contact.geom
            f1, f2 = self.fingers[g1], self.fingers[g2]
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            fixture_top = ((b1 == self.fixture and (f2 or b2 in self.part_bodies))
                           or (b2 == self.fixture and (f1 or b1 in self.part_bodies)))
            if not (f1 or f2 or fixture_top):
                continue
            if (f1 and g2 == self.table) or (f2 and g1 == self.table):
                self.peaks["table_penetration_m"] = max(self.peaks["table_penetration_m"], -contact.dist)
            if contact.efc_address < 0:
                continue
            self.mujoco.mj_contactForce(m, data, i, self.force)
            frame = contact.frame.reshape(3, 3)
            if fixture_top and abs(frame[0, 2]) > 0.9:
                fixture_load += abs(float((frame.T @ self.force[:3])[2]))
            if f1 or f2:
                self.peaks["finger_contact_n"] = max(self.peaks["finger_contact_n"],
                                                     float(np.linalg.norm(self.force[:3])))
                world = frame.T @ self.force[:3]
                if f1:
                    finger_loads[f1 - 1] -= world
                if f2:
                    finger_loads[f2 - 1] += world
        self.peaks["finger_load_n"] = max(self.peaks["finger_load_n"],
                                         float(np.linalg.norm(finger_loads, axis=1).max()))
        self.peaks["fixture_top_n"] = max(self.peaks["fixture_top_n"], fixture_load)


@contextmanager
def sweep_engine(task: str, stress: Stress):
    """Run one public pack task; observe the same live physics samples as SafetyMeter."""
    mujoco = importlib.import_module("mujoco")
    server = importlib.import_module("rc_engine.server")
    tabletop = importlib.import_module("rc_engine.tasks.tabletop")
    variation = importlib.import_module("rc_engine.tasks.variation")
    catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()
    traces = []

    def factory(task_id: str):
        env = catalog.make(task_id)
        if not env.enforce_safety_stop:
            raise ValueError("sweep requires RC_SAFETY_STOP=enforce")
        model = env.model
        if stress.mass != 1.0:
            bodies = list(set(env.part_body.values()))
            model.body_mass[bodies] *= stress.mass
            model.body_inertia[bodies] *= stress.mass
            mujoco.mj_setConst(model, env.data)
        if stress.friction != 1.0:
            # MuJoCo mixes friction across the two geoms; scaling both preserves relative priorities.
            model.geom_friction[:] *= stress.friction
            model.pair_friction[:] *= stress.friction
        trace = ContactTrace(env, mujoco, tabletop.FIXTURE_BODY)
        traces.append(trace)
        measure = env._safety.measure
        step = env.step
        reset = env.reset

        def measure_and_trace(data):
            result = measure(data)
            trace.sample(data)
            return result

        def traced_step(action):
            before = env.target.copy()
            result = step(action)
            if action.gripper != trace.last_gripper or np.any(env.target != before):
                trace.last_moving_step = env.step_count
            trace.last_gripper = action.gripper
            return result

        def clear_reset(seed, options=None):
            trace.clear()
            return reset(seed, options)

        env._safety.measure = measure_and_trace
        env.step = traced_step
        env.reset = clear_reset
        if stress.camera_deg or stress.camera_mm or stress.camera_fovy_deg:
            poses = wrist_override(model, mujoco, stress)
            configure = env.configure_episode

            def configure_wrist(camera_configuration, max_steps, camera_poses=None):
                return configure(camera_configuration, max_steps, {**(camera_poses or {}), **poses})

            env.configure_episode = configure_wrist
        return env

    original = variation.PUBLIC
    if stress.light is not None:
        intensity, kelvin, ambient = stress.light
        variation.PUBLIC = replace(original, light_intensity=(intensity,) * 2,
                                   light_kelvin=(kelvin,) * 2, ambient=(ambient,) * 2)
    engine = server.EngineServer(("127.0.0.1", 0), [task], factory=factory)

    def serve():
        try:
            engine.serve_forever()
        finally:
            engine.server_close()

    worker = Thread(target=serve, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{engine.server_port}", traces
    finally:
        engine.shutdown()
        worker.join()
        variation.PUBLIC = original
