"""Trace B07 failures without changing the controller or engine physics."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from tools.eval.packs import TASKS_EXTRA
from tools.tune.rollout import BATCH_SIZE, VENUE_REVISION, _catalog, pack_dir, summarize_protective_stops

OLD_REVISION = "d2d6c871"
DIAGNOSIS_REVISIONS = (VENUE_REVISION, "f864e36a", OLD_REVISION)
PROFILES = ("public", "eval")
FAILURE_PHASES = {
    "pregrasp": "approach", "align": "approach", "descend": "approach",
    "grasp": "grasp", "lift": "grasp", "over_seat": "transport",
    "reorient": "transport", "insert": "place", "release": "place",
    "retreat": "verify", "done": "verify",
}


def supported_tasks() -> list[str]:
    tasks = ["bolt_to_tray"]
    for path in sorted(TASKS_EXTRA.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        if all(goal.get("seat") == "tray" and not goal.get("on") and not goal.get("pose")
               for variant in task.get("variants", [task]) for goal in variant["goals"]):
            tasks.append(task["task_id"])
    return tasks


@dataclass(frozen=True)
class DiagnosticJob:
    task: str
    profile: str
    seeds: tuple[int, ...]
    revision: str


def jobs_for_diagnosis(revision: str, seed_count: int) -> list[DiagnosticJob]:
    if revision not in DIAGNOSIS_REVISIONS:
        raise ValueError(f"unsupported pack revision: {revision}")
    if seed_count < 2 or seed_count % 2:
        raise ValueError("diagnosis seed count must be positive and even")
    half = seed_count // 2
    return [DiagnosticJob(task, profile, tuple(range(start, min(start + BATCH_SIZE, stop))), revision)
            for task in supported_tasks()
            for profile, first, stop in zip(PROFILES, (0, half), (half, seed_count), strict=True)
            for start in range(first, stop, BATCH_SIZE)]


def pack_revision() -> str:
    stamp = pack_dir() / "PUBLISHED_FROM"
    revision = stamp.read_text(encoding="utf-8").strip()
    if not revision.startswith(DIAGNOSIS_REVISIONS):
        raise ValueError(f"unsupported pack revision in {stamp}: {revision}")
    return revision


def yaw_deg(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0])))


def yaw_delta_deg(commanded: float, actual: float) -> float:
    return (commanded - actual + 180.0) % 360.0 - 180.0


@cache
def _old_model_xml() -> str:
    from tools.expert.export_kinematics import stripped_robot_spec

    return stripped_robot_spec().to_xml()


def _kinematics(revision: str):
    from policy.kinematics import Kinematics

    if revision != OLD_REVISION:
        return Kinematics()
    with TemporaryDirectory(prefix="rc-diagnose-fk-") as tmp:
        xml = Path(tmp) / "model.xml"
        xml.write_text(_old_model_xml(), encoding="utf-8")
        return Kinematics(xml)


class DiagnosticTrace:
    def __init__(self, kin, env) -> None:
        super().__init__(kin)
        self.env = env
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.event = None
        self.preclose = None
        self._before_retry = None
        self._closed_empty = False
        self._last = None

    def _snapshot(self, phase: str, step: int, target, grip) -> dict:
        from tools.expert.expert import BASE_Z

        command = self.kin.tcp(target)
        d, tip = self.env.data, self.env.tip
        actual = d.site_xpos[tip] - [0, 0, BASE_Z]
        cy, ay = yaw_deg(command.rotation), yaw_deg(d.site_xmat[tip].reshape(3, 3))
        return {
            "phase": phase, "controller_phase": self.state.phase.value,
            "step": step, "observed_gripper": grip,
            "commanded_tcp_m": command.position.tolist(), "actual_tcp_m": actual.tolist(),
            "tcp_error_m": float(np.linalg.norm(command.position - actual)),
            "commanded_yaw_deg": cy, "actual_yaw_deg": ay, "yaw_error_deg": yaw_delta_deg(cy, ay),
            "commanded_joints_rad": target.tolist(), "actual_joints_rad": d.qpos[:6].tolist(),
            "joint_error_rad": float(np.linalg.norm(target - d.qpos[:6])),
        }

    def _advance(self, scene, spec, target, gripper, observed_gripper) -> None:
        phase = self.state.phase.value
        bucket = FAILURE_PHASES[phase]
        if self.state.placement_index < len(spec.placements):
            goal = spec.placements[self.state.placement_index]
            part = scene.part(goal.part_track_id)
            if part is None or part.kit is None:
                bucket = "perceive"
            elif goal.seat != "tray":
                bucket = "place"
        if phase == "lift":
            self._closed_empty = observed_gripper is not None and observed_gripper <= self.params.empty_grip_reading
        if phase == "over_seat" and self._closed_empty:
            bucket = "grasp"
        self._before_retry = (bucket, scene.step, target, observed_gripper)
        if phase != "done":
            self._last = bucket
        if phase == "grasp":
            self.preclose = self._snapshot(*self._before_retry)
        super()._advance(scene, spec, target, gripper, observed_gripper)

    def _retry(self, target) -> None:
        self.event = self._snapshot(*self._before_retry)
        super()._retry(target)

    def unsuccessful_pose(self, protective_stop: bool) -> dict:
        if protective_stop:
            return self._snapshot(self._last, self.env.step_count, self.env.target, None)
        if self.event is not None:
            return self.event
        phase = "verify" if self.done and self._last != "perceive" else self._last
        return self._snapshot(phase, self.env.step_count, self.env.target, None)


def diagnose_batch(job: DiagnosticJob) -> list[dict]:
    from policy.controller import Controller
    from tools.expert.expert import run_episode

    class DiagnosticController(DiagnosticTrace, Controller):
        pass

    env = _catalog().make(job.task)
    env.profile = job.profile
    try:
        controller = DiagnosticController(_kinematics(job.revision), env)
        rows = []
        for seed in job.seeds:
            result = run_episode(job.task, seed, controller, env_factory=lambda _: env)
            rows.append({
                "task": job.task, "profile": job.profile, "room": env.episode.room,
                "failure": None if result.success else controller.unsuccessful_pose(result.protective_stop is not None),
                "preclose": None if result.success else controller.preclose,
                **asdict(result),
            })
        return rows
    finally:
        env.close()


def write_diagnosis(out: Path, jobs, dispatch, *, revision: str, app_id: str) -> None:
    out.mkdir(parents=True)
    started = perf_counter()
    count = 0
    with (out / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for job, rows in zip(jobs, dispatch(jobs), strict=True):
            if [row["seed"] for row in rows] != list(job.seeds):
                raise ValueError("worker returned the wrong seeds")
            for row in rows:
                stream.write(json.dumps(row) + "\n")
                count += 1
            stream.flush()
    seconds = perf_counter() - started
    with (out / "episodes.jsonl").open(encoding="utf-8") as stream:
        protective_stops = summarize_protective_stops(json.loads(line) for line in stream)
    report = {"episodes": count, "seconds": seconds, "episodes_per_second": count / seconds,
              "pack_revision": revision, "modal_app_id": app_id, "protective_stops": protective_stops}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
