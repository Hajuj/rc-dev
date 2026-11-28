"""The policy suite and its privileged ceiling on Modal, with an optional per-step trace of the goal parts.

Same episodes, reports and `episodes.json` as `tools/eval/policy_suite_modal.py`; `--trace` adds `traces.json`
(one row per control step: controller phase, gripper command and reading, TCP and fingertip height above the
table, and for every goal part its position, tilt, speed, what it touches and the engine's hold quality), which is
what shows where a part leaves the gripper or how it comes to rest after a release.

    modal run -m tools.eval.trace_suite_modal::run --weights weights/base --scene out/v3/last --profile public \
        --tasks ex_washer_to_tray,ex_washer_and_nut_to_tray --seeds 0-9 --trace --out runs/<dir>/washer-public
    modal run -m tools.eval.trace_suite_modal::ceiling --profile public --tasks ex_washer_to_tray --seeds 0-9 \
        --trace --out runs/<dir>/washer-ceiling-public

`--params '{"washer_cart_speed_mps": 0.2}'` overrides controller parameters for the run (the JSON object that
`/weights/config.json` would carry), for the camera policy and the ceiling alike.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.eval.policy_suite_modal import VOLUME, image

app = modal.App("rc-trace-suite")
PAD_GEOMS = ("gripper/left_pad1", "gripper/right_pad1")
TCP_SITE = "gripperframe"


class _TracingCatalog:
    """Stands in for the engine catalog: every env it makes appends one row per step to `rows`."""

    def __init__(self, catalog: Any, rows: list, controller: Any) -> None:
        self._catalog, self._rows, self._controller = catalog, rows, controller

    def __getattr__(self, name: str) -> Any:
        return getattr(self._catalog, name)

    def make(self, task_id: str) -> Any:
        env = self._catalog.make(task_id)
        step, rows, controller = env.step, self._rows, self._controller

        def traced_step(action: Any) -> Any:
            result = step(action)
            try:
                rows.append(_row(env, action, result, controller()))
            except Exception as exc:  # noqa: BLE001 - a trace must never break the episode
                rows.append({"error": repr(exc)})
            return result

        env.step = traced_step
        return env


def _row(env: Any, action: Any, result: Any, controller: Any) -> dict:
    import math

    import mujoco
    import numpy as np

    model, data = env.model, env.data
    state = getattr(controller, "state", None)
    pads = [model.geom(name).id for name in PAD_GEOMS]
    corners = [data.geom_xpos[g][2] - float(np.sum(np.abs(data.geom_xmat[g].reshape(3, 3)[2]) * model.geom_size[g]))
               for g in pads]
    site = model.site(TCP_SITE).id
    tcp, tcp_rot = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    # Pad face normal (the box's thin axis) in the TCP frame: its z component is the pad's lean off the approach axis.
    lean = [round(float((tcp_rot.T @ data.geom_xmat[g].reshape(3, 3)[:, 2])[2]), 4) for g in pads]
    touching: dict[str, set[str]] = {}
    head_force: dict[str, float] = {}       # summed normal force between the gripper and a bolt's head collider
    wrench = np.zeros(6)
    for index, contact in enumerate(data.contact[:data.ncon]):
        for a, b in ((int(contact.geom1), int(contact.geom2)), (int(contact.geom2), int(contact.geom1))):
            part = env._geom_part.get(a)  # noqa: SLF001 - no public contact table
            if part is not None:
                other = model.body(model.geom_bodyid[b]).name
                touching.setdefault(part, set()).add(other.replace("gripper/", "g/"))
                # A bolt's head is its only mesh collider (hex prism); the shank is a cylinder.
                if other.startswith("gripper/") and int(model.geom_type[a]) == int(mujoco.mjtGeom.mjGEOM_MESH) \
                        and int(model.geom_contype[a]):
                    mujoco.mj_contactForce(model, data, index, wrench)
                    head_force[part] = head_force.get(part, 0.0) + abs(float(wrench[0]))
    evaluation = getattr(env, "last_eval", None)
    goals = {g.goal.part: g for g in evaluation.goals} if evaluation is not None else {}
    parts = {}
    for name in goals:
        pos, rot = env.part_pose(name)
        goal = goals[name]
        parts[name] = {
            "pos": [round(float(v), 5) for v in pos], "up_z": round(float(rot[2, 2]), 4),
            "rot": [round(float(v), 5) for v in rot.flatten()],
            "up_tcp": [round(float(v), 4) for v in tcp_rot.T @ rot[:, 2]],
            "speed": round(float(np.linalg.norm(data.cvel[env.part_body[name]][3:])), 4),
            "touch": sorted(touching.get(name, ())), "head_force": round(head_force.get(name, 0.0), 1),
            "ok": [int(goal.pose_ok), int(goal.released), int(goal.at_rest)],
            "q": round(float(goal.quality), 3), "limit": goal.quality_limit}
    return {
        "step": int(env.step_count),
        "phase": state.phase.value if state is not None else "", "placement": getattr(state, "placement_index", -1),
        "retries": getattr(state, "retries", -1),
        "grip_cmd": round(float(action.gripper), 3), "grip_obs": round(float(result.obs.gripper), 4),
        "tcp": [round(float(v), 5) for v in tcp], "pad_low_z": [round(float(v), 5) for v in corners],
        "pad_lean": lean,
        "pad_gap": round(float(np.linalg.norm(data.geom_xpos[pads[0]] - data.geom_xpos[pads[1]])), 5),
        "lag": round(float(np.max(np.abs(np.asarray(env.target) - data.qpos[:len(env.target)]))), 4),
        "q": [round(float(v), 6) for v in env.target],
        "fixture": [round(float(v), 5) for v in (*data.xpos[model.body("fixture").id][:2],
                                                 math.atan2(data.xmat[model.body("fixture").id][3],
                                                            data.xmat[model.body("fixture").id][0]))],
        "peak_force": round(float(((result.limits or {}).get("safety_peaks") or {}).get("tcp_force_n", 0.0)), 1),
        "hold": int(env.hold), "parts": parts}


def _traced(module: Any, controller: Any, job: tuple) -> tuple[dict, list]:
    from dataclasses import asdict

    rows: list = []
    catalog = module._catalog  # noqa: SLF001 - the suites keep their catalog per process
    module._catalog = _TracingCatalog(catalog, rows, controller)  # noqa: SLF001
    try:
        episode = module._run(job)  # noqa: SLF001
    finally:
        module._catalog = catalog  # noqa: SLF001
    return asdict(episode), rows


def _policy_job(job: tuple) -> tuple[dict, list]:
    from tools.eval import policy_suite

    def controller() -> Any:
        return getattr(getattr(policy_suite._policy, "episode", None), "controller", None)  # noqa: SLF001

    return _traced(policy_suite, controller, job)


def _ceiling_job(job: tuple) -> tuple[dict, list]:
    from tools.eval import expert_suite

    return _traced(expert_suite, lambda: expert_suite._controller, job)  # noqa: SLF001


def _pool(jobs: list, workers: int, initializer: Any, initargs: tuple, traced: Any, plain: Any, trace: bool) -> list:
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import asdict

    with ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=initargs) as pool:
        if trace:
            return list(pool.map(traced, jobs, chunksize=1))
        return [(asdict(row), []) for row in pool.map(plain, jobs, chunksize=1)]


@app.function(image=image, gpu=["L4", "T4", "A10G"], cpu=8, memory=24576, timeout=3600, volumes={"/vol": VOLUME})
def suite_remote(jobs: list[tuple[str, int, str]], weights: str, scene: str, policy: str, workers: int,
                 trace: bool, params: str = "") -> list[tuple[dict, list]]:
    import shutil
    import tempfile

    from tools.eval import policy_suite
    from tools.eval.packs import build_task_packs

    snapshot = Path(tempfile.mkdtemp(prefix="weights-")) / "snapshot"
    shutil.copytree(Path("/vol") / weights, snapshot)
    if scene:
        shutil.rmtree(snapshot / "scene_reader", ignore_errors=True)
        (snapshot / "scene_reader").mkdir()
        for name in ("scene_reader.safetensors", "config.json"):
            shutil.copy2(Path("/vol") / scene / name, snapshot / "scene_reader" / name)
    if params:                                # controller overrides, as /weights/config.json would carry them
        (snapshot / "config.json").write_text(params)
    os.environ["RC_WEIGHTS_DIR"] = str(snapshot)
    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=True, with_holdout=True)
        return _pool(jobs, workers, policy_suite._init_worker, (packs_dir, policy, 1),  # noqa: SLF001
                     _policy_job, policy_suite._run, trace)  # noqa: SLF001


@app.function(image=image, cpu=8, memory=16384, timeout=3600)
def ceiling_remote(jobs: list[tuple[str, int, str, str | None]], workers: int, trace: bool,
                   params: str = "") -> list[tuple[dict, list]]:
    import tempfile

    from tools.eval import expert_suite
    from tools.eval.packs import build_task_packs

    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=True, with_holdout=True)
        params_path = None
        if params:
            params_path = str(Path(packs_dir).parent / f"{Path(packs_dir).name}-params.json")
            Path(params_path).write_text(params)
        return _pool(jobs, workers, expert_suite._init_worker, (packs_dir, params_path),  # noqa: SLF001
                     _ceiling_job, expert_suite._run, trace)  # noqa: SLF001


def _write_traces(out: str, results: list[tuple[dict, list]]) -> None:
    import json

    if out and any(rows for _, rows in results):
        traces = {f"{episode['task']}/{episode['seed']}": rows for episode, rows in results}
        (Path(out) / "traces.json").write_text(json.dumps(traces))


@app.local_entrypoint()
def ceiling(profile: str = "public", seeds: str = "0-4", suite: str = "all", tasks: str = "", containers: int = 4,
            workers: int = 8, out: str = "", label: str = "privileged controller", trace: bool = False,
            params: str = "") -> None:
    import json
    import time

    from tools.eval.expert_suite import Episode, parse_seeds, report
    from tools.eval.policy_suite import suite_jobs

    started = time.perf_counter()
    jobs = [(task, seed, prof, None) for task, seed, prof in
            suite_jobs(tasks.split(",") if tasks else None, parse_seeds(seeds), profile, suite)]
    parts = [jobs[i::containers] for i in range(containers) if jobs[i::containers]]
    results = [item for chunk in ceiling_remote.starmap([(part, workers, trace, params) for part in parts]) for item in chunk]
    results.sort(key=lambda item: (item[0]["task"], item[0]["seed"]))
    rows = [Episode(**episode) for episode, _ in results]
    text = report(rows, f"{label} · suite {suite} · profile {profile} · seeds {seeds} · {len(rows)} episodes · "
                        f"{time.perf_counter() - started:.0f} s on Modal")
    print(text)
    for row in rows:
        if row.error:
            print(f"ERROR {row.task} seed {row.seed}: {row.error}")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "episodes.json").write_text(json.dumps([row.__dict__ for row in rows], indent=1))
        (Path(out) / "report.md").write_text(text + "\n")
        _write_traces(out, results)


@app.local_entrypoint()
def run(weights: str = "weights/base", scene: str = "", profile: str = "public", seeds: str = "0-4",
        suite: str = "all", tasks: str = "", containers: int = 10, workers: int = 7, out: str = "",
        label: str = "ScenePolicy (camera)", policy: str = "policy.learned.scene_policy:ScenePolicy",
        trace: bool = False, params: str = "") -> None:
    import time

    from tools.eval.expert_suite import parse_seeds
    from tools.eval.policy_suite import PolicyEpisode, suite_jobs, write_report

    started = time.perf_counter()
    jobs = suite_jobs(tasks.split(",") if tasks else None, parse_seeds(seeds), profile, suite)
    parts = [jobs[i::containers] for i in range(containers) if jobs[i::containers]]
    results = [item for chunk in suite_remote.starmap(
        [(part, weights, scene, policy, workers, trace, params) for part in parts]) for item in chunk]
    results.sort(key=lambda item: (item[0]["task"], item[0]["seed"]))
    rows = [PolicyEpisode(**episode) for episode, _ in results]
    header = (f"{label} · suite {suite} · profile {profile} · seeds {seeds} · {len(rows)} episodes · "
              f"{time.perf_counter() - started:.0f} s on Modal ({weights}{' + ' + scene if scene else ''})")
    write_report(rows, header, Path(out) if out else None)
    _write_traces(out, results)
