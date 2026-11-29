"""Run the pack's public episodes with enforced stops, one perturbation at a time.

Set RC_EVAL_IMAGE=v13-learned, RC_EVAL_COMMIT to the full policy SHA and RC_EVAL_MAX_CONTAINERS
to the approved GPU cap, then run: modal run -m tools.eval.modal_arm_sweep --revision SHA --out FILE
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

try:
    import modal
except ImportError as exc:
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.eval.arm_sweep import STRESSES, sweep_engine
from tools.eval.modal_engine import ENGINE_DIR, gl_renderer
from tools.eval.modal_eval import GPUS, LEARNED, MAX_CONTAINERS, SOURCE_COMMIT, WARMUP_ACTS, eval_image
from tools.eval.shards import PUBLIC_TASKS, planned_cost_usd
from tools.run_meta import app_tags

app = modal.App("rc-real-arm-sweep", tags=app_tags("rc-real-arm-sweep"))


@app.function(image=eval_image,
              gpu=GPUS, cpu=8.0, memory=32768, timeout=3600, max_containers=MAX_CONTAINERS,
              secrets=[modal.Secret.from_name("huggingface")], include_source=False)
def sweep_shard(condition: str, task: str, seeds: list[int], weights_repo: str, revision: str) -> dict:
    from tools.eval.run_eval import ACT_BUDGET_S, PolicyServer, _runner, record_protective_stops
    from tools.hf_pull import pull

    started = time.monotonic()
    os.environ.update(RC_SAFETY_STOP="enforce", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
    sys.path.insert(0, ENGINE_DIR)
    stress = STRESSES[condition]
    renderer = gl_renderer("egl")
    if not renderer or "NVIDIA" not in renderer:
        raise RuntimeError(f"required NVIDIA EGL renderer; got {renderer!r}")
    weights, resolved = pull(weights_repo, revision, out_dir="/tmp/arm-sweep-weights")
    if resolved != revision:
        raise ValueError(f"weights resolved to {resolved}, expected {revision}")
    practice, episode, engine_client, policy_client = _runner()
    rows = []
    log_path = Path("/tmp/arm-sweep-policy.log")
    module_args = (("tools.eval.arm_sweep_policy", str(stress.table_mm))
                   if stress.table_mm else ("rc_sdk",))
    with sweep_engine(task, stress) as (url, traces), PolicyServer(
        weights, log_path=log_path, module_args=module_args
    ) as server:
        engine = engine_client.EngineClient(url)
        policy = policy_client.PolicyClient(server.url, act_timeout=10, connect_timeout=5, retries=0)
        stops = record_protective_stops(engine)
        try:
            practice.wait_for_engine(engine, 120, url)
            practice.startup_and_warmup(engine, policy, task_id=task, acts=WARMUP_ACTS, ready_timeout=120,
                                        out=io.StringIO())
            if stress.latency_s:
                def delay(response):
                    if response.request.url.path == "/act":
                        time.sleep(stress.latency_s)

                policy._http.event_hooks["response"].append(delay)
            schema, tasks = engine.tasks()
            settings = episode.EpisodeSettings(episode_timeout=ACT_BUDGET_S, judged=True)
            options = {"room": stress.room} if stress.room else None
            with log_path.open(errors="replace") as log:
                for i, seed in enumerate(seeds):
                    log.read()
                    result = episode.run_episode(engine=engine, policy=policy, task=tasks[0], label=task, seed=seed,
                                                 ordinal=i, settings=settings, schema_version=schema,
                                                 episode_options=options)
                    row, = practice.episode_rows([result])
                    notes = [line for line in log.read().splitlines()
                             if "[scene_policy]" in line or "Traceback" in line]
                    trace, = traces
                    row.update(protective_stop=stops.get(result.episode_id), **trace.peaks,
                               last_moving_step=trace.last_moving_step, last_gripper=trace.last_gripper, notes=notes)
                    rows.append(row)
        finally:
            engine.close()
            policy.close()
    return {"condition": condition, "task": task, "seeds": seeds, "episodes": rows,
            "renderer": renderer, "seconds": round(time.monotonic() - started, 1)}


@app.local_entrypoint()
def main(revision: str, out: str, weights_repo: str = "JobSeekers/rc-policy-weights",
         conditions: str = "all", shard_size: int = 10, smoke: bool = False,
         budget_usd: float = 12.0) -> None:
    from tools.eval.run_eval import _pack_revision

    if not LEARNED or not SOURCE_COMMIT or not GPUS:
        raise SystemExit("set RC_EVAL_IMAGE=v13-learned and RC_EVAL_COMMIT to the pinned policy commit")
    if len(revision) != 40 or shard_size < 1:
        raise SystemExit("provide the full weights SHA and a positive shard size")
    names = list(STRESSES) if conditions == "all" else conditions.split(",")
    jobs = [(name, task, list(range(i, min(i + shard_size, n))), weights_repo, revision)
            for name in names for n in [1 if smoke else STRESSES[name].seed_count]
            for task in PUBLIC_TASKS for i in range(0, n, shard_size)]
    planned = planned_cost_usd(sum(len(job[2]) for job in jobs))
    if planned > budget_usd:
        raise SystemExit(f"planned USD {planned:.2f} exceeds cap {budget_usd:.2f}")
    print(f"{len(jobs)} jobs; up to {MAX_CONTAINERS} GPUs; planning estimate USD {planned:.2f}", flush=True)
    meta = {"commit": SOURCE_COMMIT, "weights_repo": weights_repo, "revision": revision, "image": "v13-learned",
            "pack": _pack_revision(), "conditions": names, "smoke": smoke}
    with Path(out).open("x") as stream:
        print(json.dumps(meta), file=stream, flush=True)
        results = sweep_shard.starmap(jobs, order_outputs=True, return_exceptions=True)
        failed = 0
        for job, result in zip(jobs, results, strict=True):
            if isinstance(result, BaseException):
                failed += 1
                result = {"condition": job[0], "task": job[1], "seeds": job[2], "error": repr(result)}
            print(json.dumps(result), file=stream, flush=True)
            summary = result.get("error") or f"{len(result['episodes'])} episodes in {result['seconds']} s"
            print(f"{job[0]} {job[1]} {job[2][0]}-{job[2][-1]}: {summary}", flush=True)
    if failed:
        raise SystemExit(f"{failed} sweep shards failed; see {out}")
