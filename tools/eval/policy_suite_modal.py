"""`tools/eval/policy_suite.py` on Modal: the camera policy on the whole suite in a few minutes.

    modal volume put rc-scene runs/<dir>/weights/goal_reader /weights/<name>/goal_reader      # once per snapshot
    modal run -m tools.eval.policy_suite_modal::run --weights weights/<name> --profile public --seeds 0-4 \
        --out runs/<dir>/suite-public
    modal run -m tools.eval.policy_suite_modal::ceiling --profile public --seeds 0-4 --out runs/<dir>/ceiling-public

`--weights` is a folder on the volume `rc-scene` laid out like `/weights` (`scene_reader/`, `goal_reader/`);
`--scene out/v2` overlays a training run's `scene_reader` output without copying it. Episodes run in-process in
GPU containers (EGL rendering); the report and episodes.json are written locally to `--out`.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_SRC = (Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack")) / "engine" / "rc_engine").resolve()
VOLUME = modal.Volume.from_name("rc-scene", create_if_missing=True)
_code = dict(ignore=["**/__pycache__", "**/*.pyc"])
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("torch==2.14.1", "torchvision==0.29.1", "numpy==2.2.6", "opencv-python-headless==4.13.0.92",
                 "safetensors==0.8.0", "mujoco==4.0.1", "pillow==13.0.0")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "PYTHONUNBUFFERED": "1", "RC_EMBODIMENT": "ur12e_robotiq_2f140",
          "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "PYTHONPATH": "/opt/engine:/root/rc_sdk"})
    .add_local_dir(ENGINE_SRC, "/opt/engine/rc_engine", **_code)
    .add_local_dir(REPO_ROOT / "policy", "/root/policy", **_code)
    .add_local_dir(REPO_ROOT / "tools", "/root/tools", **_code)
    .add_local_dir(REPO_ROOT / "rc_sdk", "/root/rc_sdk", **_code)
)
app = modal.App("rc-scene-suite")


@app.function(image=image, gpu=["L4", "T4", "A10G"], cpu=8, memory=24576, timeout=3600, volumes={"/vol": VOLUME})
def suite_remote(jobs: list[tuple[str, int, str]], weights: str, scene: str, policy: str, workers: int) -> list[dict]:
    import shutil
    import tempfile
    from dataclasses import asdict

    from tools.eval.policy_suite import run_jobs

    snapshot = Path(tempfile.mkdtemp(prefix="weights-")) / "snapshot"     # a warm container may run several inputs
    shutil.copytree(Path("/vol") / weights, snapshot)
    if scene:
        shutil.rmtree(snapshot / "scene_reader", ignore_errors=True)
        (snapshot / "scene_reader").mkdir()
        for name in ("scene_reader.safetensors", "config.json"):
            shutil.copy2(Path("/vol") / scene / name, snapshot / "scene_reader" / name)
    os.environ["RC_WEIGHTS_DIR"] = str(snapshot)
    return [asdict(row) for row in run_jobs(jobs, policy, workers, threads=1)]


@app.function(image=image, cpu=8, memory=16384, timeout=3600)
def ceiling_remote(jobs: list[tuple[str, int, str, str | None]], workers: int) -> list[dict]:
    """The privileged controller (`tools/eval/expert_suite.py`: engine ground truth, rendering off) on `jobs`."""
    import tempfile
    from concurrent.futures import ProcessPoolExecutor
    from dataclasses import asdict

    from tools.eval import expert_suite
    from tools.eval.packs import build_task_packs

    with tempfile.TemporaryDirectory(prefix="rc-packs-") as packs_dir:
        build_task_packs(packs_dir, with_tasks=True, with_holdout=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=expert_suite._init_worker,  # noqa: SLF001
                                 initargs=(packs_dir, None)) as pool:
            return [asdict(row) for row in pool.map(expert_suite._run, jobs, chunksize=1)]  # noqa: SLF001


@app.local_entrypoint()
def ceiling(profile: str = "public", seeds: str = "0-4", suite: str = "all", tasks: str = "", containers: int = 4,
            workers: int = 8, out: str = "", label: str = "privileged controller") -> None:
    """The privileged ceiling of this tree's controller, with the same tasks and table as `run`."""
    import json
    import time

    from tools.eval.expert_suite import Episode, parse_seeds, report
    from tools.eval.policy_suite import suite_jobs

    started = time.perf_counter()
    jobs = [(task, seed, prof, None) for task, seed, prof in
            suite_jobs(tasks.split(",") if tasks else None, parse_seeds(seeds), profile, suite)]
    parts = [jobs[i::containers] for i in range(containers) if jobs[i::containers]]
    rows = [Episode(**row) for chunk in ceiling_remote.starmap([(part, workers) for part in parts]) for row in chunk]
    rows.sort(key=lambda r: (r.task, r.seed))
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


@app.local_entrypoint()
def run(weights: str = "weights/v1", scene: str = "", profile: str = "public", seeds: str = "0-4", suite: str = "all",
        tasks: str = "", containers: int = 10, workers: int = 7, out: str = "", label: str = "ScenePolicy (camera)",
        policy: str = "policy.learned.scene_policy:ScenePolicy") -> None:
    import time

    from tools.eval.expert_suite import parse_seeds
    from tools.eval.policy_suite import PolicyEpisode, suite_jobs, write_report

    started = time.perf_counter()
    jobs = suite_jobs(tasks.split(",") if tasks else None, parse_seeds(seeds), profile, suite)
    parts = [jobs[i::containers] for i in range(containers) if jobs[i::containers]]
    rows = [PolicyEpisode(**row) for chunk in suite_remote.starmap(
        [(part, weights, scene, policy, workers) for part in parts]) for row in chunk]
    rows.sort(key=lambda r: (r.task, r.seed))
    header = (f"{label} · suite {suite} · profile {profile} · seeds {seeds} · {len(rows)} episodes · "
              f"{time.perf_counter() - started:.0f} s on Modal ({weights}{' + ' + scene if scene else ''})")
    write_report(rows, header, Path(out) if out else None)
