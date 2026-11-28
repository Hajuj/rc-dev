"""B22 on Modal: score the policy in this working tree over public + tasks_extra seeds, many episodes in parallel.

    MODAL_PROFILE=<you> modal run -m tools.eval.modal_eval --revision <model sha> \
        [--tasks default|public|extra|a,b] [--seeds 0-3] [--profile public|eval] [--room real_cell] \
        [--pairs 4] [--shard-size 8] [--label nightly] [--record] [--note "..."] [--budget-usd 5]

Each (task, seed) shard runs in one GPU container (L4, EGL; `RC_ENGINE_GPU` as in modal_engine.py) holding `--pairs`
engine + policy-server pairs: the engine serves one episode at a time and the policy keeps one episode's state, so
every pair is independent. Episodes go through the pack's runner in judged mode (tools/eval/run_eval.py: 60 s /act
budget, 1,200 steps), and the results come back here for the same report table, runs/<HHMM>-<label>/ output and
optional docs/results.md row as a local run.

The policy is this working tree (policy/, rc_sdk/, manifest.json; uncommitted policy/ changes mark the commit
`+dirty`) on the judged image's package versions (pins read from pack/runtime/locks/requirements.amd64.txt), with
weights pulled from Hugging Face exactly like the judged /weights mount (default repo: <HF_ORG>/rc-policy-weights,
`--revision` empty = main). `RC_EVAL_COMMIT=<sha>` scores that commit's policy instead (the pre-submit gate compares
the candidate with the last submission). Peak memory is not measured here: use `practice run --judged` (B25).
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.eval.modal_engine import GPU, EngineProcesses, gl_renderer
from tools.run_meta import app_tags, max_gpus, record_run
from tools.eval.shards import (Job, by_task, judged_pins, lanes, parse_seeds, planned_cost_usd, resolve_tasks,
                               shard_jobs)

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack"))
LOCK = PACK_DIR / "runtime" / "locks" / "requirements.amd64.txt"
REMOTE_PACK = "/opt/pack"  # rc_runner + rc_checks inside the container (run_eval reads RC_PACK_DIR)
REMOTE_ENGINE = "/opt/engine"  # modal_engine.ENGINE_DIR: the engine processes run from here
EXTRA_TASKS = os.environ.get("RC_EVAL_TASK_PACK_DIR")
REMOTE_EXTRA_TASKS = Path("/opt/extra-eval-tasks")
POLICY_BASE_PORT = 8080
WARMUP_ACTS = 3
ENGINE_READY_S = 90.0  # engines are ready in seconds, but ~1 start in 4 hangs in warm-up: restart it in place
ENGINE_RESTARTS = 2
SHARD_RETRIES = 2  # infra errors only: a shard that raises (engine never ready, container lost) runs again
# RC_EVAL_MAX_CONTAINERS (set per arm by gate/arena) wins; else the workspace-wide RC_MODAL_MAX_GPUS; else 10.
MAX_CONTAINERS = int(os.environ.get("RC_EVAL_MAX_CONTAINERS") or max_gpus(10))
EVAL_IMAGE = os.environ.get("RC_EVAL_IMAGE", "scripted")
V13_IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
LEARNED = EVAL_IMAGE == "v13-learned"
# GPU fallbacks in order: L4s alone queued 10-13 min, and any NVIDIA GPU renders through EGL. RC_ENGINE_GPU=none: CPU.
GPUS: list[str] | None = None if GPU is None else [
    g.strip() for g in os.environ.get("RC_EVAL_GPUS", f"{GPU},A10G,L40S").split(",") if g.strip()]
# Score a committed policy (e.g. the last submission, for the pre-submit gate) instead of the working tree.
SOURCE_COMMIT = os.environ.get("RC_EVAL_COMMIT", "")
POLICY_PATHS = ("policy", "rc_sdk", "manifest.json")
# What policy/ and the runner import, at the judged image's versions (the rest of the lock is not needed here).
POLICY_PACKAGES = ("numpy", "scipy", "mujoco", "opencv-contrib-python-headless", "pillow", "torch", "safetensors",
                   "mink", "daqp", "qpsolvers", "httpx", "huggingface-hub")
SKIP = ["**/__pycache__", "**/.pytest_cache"]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, check=True).stdout


def policy_source() -> Path:
    """Where policy/, rc_sdk/ and manifest.json come from: the working tree, or RC_EVAL_COMMIT extracted to a tmp dir."""
    if not SOURCE_COMMIT or not modal.is_local():
        return REPO_ROOT
    out = Path(tempfile.mkdtemp(prefix=f"rc-eval-{SOURCE_COMMIT[:8]}-"))
    with tarfile.open(fileobj=io.BytesIO(_git("archive", SOURCE_COMMIT, *POLICY_PATHS))) as archive:
        archive.extractall(out, filter="data")
    return out


SOURCE = policy_source()

base_image = (modal.Image.from_registry(V13_IMAGE, add_python=None).entrypoint([]).dockerfile_commands("USER root")
              if LEARNED else modal.Image.debian_slim(python_version="3.12"))
base_image = base_image.apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
if LEARNED:
    base_image = base_image.env({"HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"})
else:
    base_image = base_image.pip_install(*(judged_pins(LOCK, POLICY_PACKAGES) if modal.is_local() else []))

eval_image = (
    base_image
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "PYTHONUNBUFFERED": "1",
        "RC_EMBODIMENT": "ur12e_robotiq_2f140",
        "RC_PACK_DIR": REMOTE_PACK,
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    })
    .add_local_dir(PACK_DIR / "engine" / "rc_engine", f"{REMOTE_ENGINE}/rc_engine", ignore=SKIP)
    .add_local_dir(PACK_DIR / "runner" / "rc_runner", f"{REMOTE_PACK}/runner/rc_runner", ignore=SKIP)
    .add_local_dir(PACK_DIR / "checks" / "rc_checks", f"{REMOTE_PACK}/checks/rc_checks", ignore=SKIP)
    .add_local_dir(SOURCE / "policy", "/root/policy", ignore=SKIP)
    .add_local_dir(SOURCE / "rc_sdk", "/root/rc_sdk", ignore=SKIP)
    .add_local_file(SOURCE / "manifest.json", "/root/manifest.json")
    .add_local_dir(REPO_ROOT / "tools", "/root/tools", ignore=SKIP)  # the harness itself: always this checkout
)
if EXTRA_TASKS:
    eval_image = eval_image.add_local_dir(EXTRA_TASKS, str(REMOTE_EXTRA_TASKS), ignore=["_matrix/**"])

app = modal.App("rc-eval", tags=app_tags("rc-eval"))


def _run_lane(engine_url: str, policy_url: str, jobs: list[Job], settings: dict[str, Any]) -> tuple[list, list]:
    """One engine + policy pair: its jobs task by task; an infra error loses that task's seeds, not the lane."""
    from tools.eval.run_eval import EvalConfig, run_episodes

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for i, (task, seeds) in enumerate(by_task(jobs)):
        config = EvalConfig([task], seeds, settings["profile"], settings["room"], settings["act_budget_s"],
                            settings["max_steps"])
        try:
            rows += run_episodes(engine_url, policy_url, config, warmup_acts=WARMUP_ACTS if i == 0 else 0,
                                 include_episode_id=settings["scene_trace"])
        except BaseException as exc:  # noqa: BLE001 - SystemExit from the runner too; reported, never silent
            errors.append(f"{task} seeds {seeds}: {exc!r}"[:600])
    return rows, errors


@app.function(image=eval_image, gpu=GPUS, cpu=8.0, memory=32768, timeout=3 * 3600, max_containers=MAX_CONTAINERS,
              secrets=[modal.Secret.from_name("huggingface")], include_source=False,
              retries=modal.Retries(max_retries=SHARD_RETRIES, initial_delay=1.0))
def eval_shard(jobs: list[Job], weights_repo: str, revision: str | None, settings: dict[str, Any]) -> dict[str, Any]:
    from tools.eval.packs import build_task_packs
    from tools.eval.run_eval import PolicyServer
    from tools.hf_pull import pull

    started = time.perf_counter()
    weights, sha = pull(weights_repo, revision or None, out_dir="/tmp/weights")
    packs = build_task_packs("/tmp/rc-packs")
    if settings.get("extra_task_pack"):
        for task_file in REMOTE_EXTRA_TASKS.glob("*.json"):
            target = packs / task_file.name
            if target.exists():
                raise ValueError(f"extra eval task shadows a built-in extra: {task_file.name}")
            shutil.copy2(task_file, target)
    if settings["privileged"]:
        sys.path.insert(0, REMOTE_ENGINE)
        from tools.eval.matrix_oracle import oracle_episodes

        rows, errors = oracle_episodes(packs, jobs, weights, settings["profile"], settings["max_steps"])
        seconds = max(1e-6, time.perf_counter() - started)
        return {"rows": rows, "errors": errors, "policy_logs": {}, "weights_sha": sha,
                "renderer": "CPU", "mujoco_gl": "render-off", "seconds": round(seconds, 1),
                "steps_per_s": round(sum(row["steps"] for row in rows) / seconds, 1)}
    engine_args = ("--task-packs", str(packs))
    if settings.get("extra_task_pack"):
        # The engine constructs and renders each served task before /readyz.
        engine_args += ("--tasks", ",".join(dict.fromkeys(task for task, _ in jobs)))
    work = lanes([tuple(job) for job in jobs], settings["pairs"])
    with EngineProcesses(len(work), extra_args=engine_args, log_dir=Path("/tmp"),
                         health_timeout_s=ENGINE_READY_S, restarts=ENGINE_RESTARTS) as engines, ExitStack() as stack:
        entry = "tools.eval.scene_trace:TracedScenePolicy" if settings["scene_trace"] else None
        servers = [stack.enter_context(PolicyServer(weights, port=POLICY_BASE_PORT + i, entry_point=entry,
                                                    log_path=Path(f"/tmp/policy-{i}.log"))) for i in range(len(work))]
        with ThreadPoolExecutor(max_workers=len(work)) as pool:
            results = list(pool.map(lambda i: _run_lane(engines.urls[i], servers[i].url, work[i], settings),
                                    range(len(work))))
        gl = engines.gl
    return {"rows": [row for rows, _ in results for row in rows], "errors": [e for _, errs in results for e in errs],
            "policy_logs": {", ".join(f"{t}/{s}" for t, s in work[i]):
                            server.log_tail(None if settings["scene_trace"] else 40)
                            for i, server in enumerate(servers)},
            "weights_sha": sha, "renderer": gl_renderer(gl), "mujoco_gl": gl,
            "seconds": round(time.perf_counter() - started, 1),
            "steps_per_s": round(sum(int(r.get("steps") or 0) for rows, _ in results for r in rows)
                                 / max(1e-6, time.perf_counter() - started), 1)}


def _gpu_name(renderer: str | None) -> str:
    """'NVIDIA L4/PCIe/SSE2' -> 'L4'; the software renderer or no context is reported as such."""
    return (renderer or "no GL").split("/")[0].removeprefix("NVIDIA ").strip()


def _local_meta(weights_repo: str, sha: str) -> dict[str, str]:
    from tools.eval.run_eval import _git_commit, _pack_revision

    commit = _git("rev-parse", "--short", SOURCE_COMMIT).decode().strip() if SOURCE_COMMIT else _git_commit()
    return {"commit": commit, "pack": _pack_revision(), "weights": f"{weights_repo}@{sha[:7]}"}


@app.local_entrypoint()
def main(revision: str = "", weights_repo: str = "rc-policy-weights", tasks: str = "default", seeds: str = "0-3",
         profile: str = "public", room: str = "", pairs: int = 4, shard_size: int = 8, act_budget: float = 60.0,
         max_steps: int = 0, label: str = "modal-eval", record: bool = False, note: str = "",
         budget_usd: float = 5.0, scene_trace: bool = False, privileged: bool = False) -> None:
    from tools.eval.run_eval import EvalConfig, save_run
    from tools.hf_pull import resolve_repo_id
    from tools.tasks_extra.skill_matrix import load_matrix_identity

    if room and profile == "eval":
        raise SystemExit("the engine refuses options.room with the eval profile")
    if profile not in ("public", "eval"):
        raise SystemExit(f"--profile must be public or eval, got {profile!r}")
    if EVAL_IMAGE not in ("scripted", "v13-learned"):
        raise SystemExit(f"unknown RC_EVAL_IMAGE: {EVAL_IMAGE!r}")
    if LEARNED and not privileged and (pairs != 1 or not GPUS):
        raise SystemExit("v13-learned requires one policy per GPU (--pairs 1) and a CUDA GPU")
    if scene_trace:
        entry = json.loads((SOURCE / "manifest.json").read_text())["entry_point"]
        if entry != "policy.learned.scene_policy:ScenePolicy":
            raise SystemExit("--scene-trace requires the ScenePolicy entry point")
    identity = load_matrix_identity(Path(EXTRA_TASKS)) if EXTRA_TASKS else None
    if privileged and (GPUS or not identity or scene_trace or room):
        raise SystemExit("--privileged requires RC_ENGINE_GPU=none and a matrix task pack, without --room or --scene-trace")
    repo = resolve_repo_id(weights_repo)
    config = EvalConfig(resolve_tasks(tasks), parse_seeds(seeds), profile, room or None, act_budget, max_steps or None)
    shards = shard_jobs(config.tasks, config.seeds, shard_size)
    episodes = sum(map(len, shards))
    planned = planned_cost_usd(episodes)
    if planned > budget_usd:
        raise SystemExit(f"planned ${planned:.2f} for {episodes} episodes is over --budget-usd {budget_usd:.2f}; "
                         "cut tasks/seeds or raise the budget (and register it on BOARD)")
    settings = {"profile": config.profile, "room": config.room, "act_budget_s": config.act_budget_s,
                "max_steps": config.max_steps, "pairs": pairs, "extra_task_pack": bool(EXTRA_TASKS),
                "scene_trace": scene_trace, "privileged": privileged}
    print(f"[modal_eval] {len(config.tasks)} tasks x {len(config.seeds)} seeds = "
          f"{episodes} episodes (planned <= ${planned:.2f}) in {len(shards)} containers ({pairs} pairs each, "
          f"GPU {' > '.join(GPUS) if GPUS else 'none'})", flush=True)

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    policy_logs: dict[str, str] = {}
    shas: set[str] = set()
    gpus: set[str] = set()
    renderers: set[str] = set()
    started = time.perf_counter()
    for out in eval_shard.map(shards, kwargs={"weights_repo": repo, "revision": revision, "settings": settings},
                              order_outputs=False, return_exceptions=True):
        if isinstance(out, BaseException):
            errors.append(f"shard failed: {out!r}"[:600])
            continue
        rows += out["rows"]
        errors += out["errors"]
        policy_logs.update(out["policy_logs"])
        shas.add(out["weights_sha"])
        gpus.add(_gpu_name(out["renderer"]))
        renderers.add(f"{out['renderer']} (MUJOCO_GL={out.get('mujoco_gl')})")
        print(f"[modal_eval] shard done: {len(out['rows'])} episodes in {out['seconds']} s "
              f"({out['renderer']}, MUJOCO_GL={out.get('mujoco_gl')}, {out.get('steps_per_s')} steps/s); "
              f"{len(rows)} so far", flush=True)
    if EXTRA_TASKS:
        record_run(label, app.app_id, gpus=min(MAX_CONTAINERS, len(shards)) if GPUS else 0,
                   wall_s=time.perf_counter() - started, est_usd=planned,
                   extra={"estimate": "planning", "profile": profile, "image": EVAL_IMAGE,
                          "mode": "privileged" if privileged else "camera"})
    if len(shas) > 1:
        errors.append(f"containers pulled different weight revisions: {sorted(shas)} (pass --revision)")
    if not rows:
        raise SystemExit("no episodes came back:\n" + "\n".join(errors))

    missing = sum(map(len, shards)) - len(rows)
    meta = _local_meta(repo, min(shas) if shas else "?")
    note_text = note or label
    if missing:
        note_text += f"; {missing} episodes lost to infra errors"
    save_run(rows, config, meta, label, record=record, note=note_text,
             source=f"eval (modal {'+'.join(sorted(gpus))})",
             extra={"errors": errors, "wall_seconds": round(time.perf_counter() - started, 1),
                    "modal_app_id": app.app_id, "eval_image": EVAL_IMAGE, "matrix_identity": identity,
                    "evaluation_mode": "privileged" if privileged else "camera",
                    "weights_sha": sorted(shas), "policy_logs": policy_logs, "renderers": sorted(renderers)})
    software = [r for r in renderers if any(s in r.lower() for s in ("llvmpipe", "softpipe", "osmesa", "none"))]
    if software:
        print(f"\nWARNING: software GL renderer in some containers: {software} (EGL fell back; numbers are slow)",
              flush=True)
    noisy = [lane for lane, text in policy_logs.items() if "Traceback" in text or "error" in text.lower()]
    if noisy:
        print(f"\npolicy logged errors in {len(noisy)} lane(s) (episodes.json 'policy_logs'): {noisy[:3]}", flush=True)
    if errors:
        print(f"\n{len(errors)} infra errors ({missing} episodes missing):\n" + "\n".join(errors), flush=True)
