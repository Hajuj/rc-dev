"""B21: the public rc_engine on Modal GPUs (EGL rendering), as a reusable image plus functions.

    modal run -m tools.eval.modal_engine::bench                   # 1,200-step reps, prints steps/s and the GL backend
    modal run -m tools.eval.modal_engine::bench --engines 4       # 4 engine processes in one container, in parallel
    modal run -m tools.eval.modal_engine::serve --hours 3         # engine(s) behind tunnel URLs for a remote driver
    modal run -m tools.eval.modal_engine::fanout --containers 8   # 8 GPU containers at once (capped by RC_MODAL_MAX_GPUS)

Run from the repo root with your own Modal profile (`MODAL_PROFILE=<workspace>` if it is not the active one).
The engine source comes from the local contestant pack (`pack/engine`, git-ignored; `bash tools/get_pack.sh <zip>`),
or from `$RC_PACK_DIR/engine`.

Other Modal apps (eval, datagen, expert rollouts) reuse `engine_image` and `EngineProcesses`: the engine server runs
one episode at a time, so parallel rollouts use one engine process per port inside one GPU container.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from tools.run_meta import app_tags, max_gpus, modal_workspace, record_run

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTACT_PROBE = Path(__file__).with_name("contact_probe.py")
ENGINE_SRC = Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack")) / "engine" / "rc_engine"
ENGINE_DIR = "/opt/engine"  # holds the rc_engine package inside the container
BASE_PORT = 8090
# `RC_ENGINE_GPU=none` runs everything on CPU (OSMesa, ~3 steps/s): a plumbing check, not a speed number.
GPU: str | None = None if os.environ.get("RC_ENGINE_GPU", "L4") == "none" else os.environ.get("RC_ENGINE_GPU", "L4")
# Fallback order for bench containers, e.g. RC_ENGINE_GPUS=L4,A10G,L40S when L4s queue (unset: GPU alone).
BENCH_GPUS: list[str] | None = None if GPU is None else [
    g.strip() for g in os.environ.get("RC_ENGINE_GPUS", GPU).split(",") if g.strip()]
REP_STEPS = 1200
HEALTH_TIMEOUT_S = 300.0
HOLD = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
# Cost estimate per container-second (Modal list prices, GPU + 8 CPU cores); the invoice is `modal billing report`.
GPU_USD_PER_S = {"L4": 0.000222, "A10": 0.000306, "L40S": 0.000542}  # matched by substring of nvidia-smi's name
CPU_CORE_USD_PER_S = 0.0000131
BENCH_CPUS = 8

engine_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
    .pip_install("mujoco==4.0.1", "numpy==2.4.6", "pillow==13.0.0")
    .env({
        "NVIDIA_DRIVER_CAPABILITIES": "all",
        "PYTHONUNBUFFERED": "1",
        "RC_EMBODIMENT": "ur12e_robotiq_2f140",
    })
    .add_local_dir(ENGINE_SRC, f"{ENGINE_DIR}/rc_engine", ignore=["**/__pycache__"])
    .add_local_python_source("tools")
)

app = modal.App("rc-engine", tags=app_tags("rc-engine"))


_RENDERER_PROBE = (
    "import mujoco; from OpenGL import GL; ctx = mujoco.GLContext(64, 48); ctx.make_current(); "
    "print(GL.glGetString(GL.GL_RENDERER).decode()); ctx.free()"
)


def gl_renderer(backend: str) -> str | None:
    """The OpenGL renderer string under MUJOCO_GL=backend, or None if no context can be made.
    Mesa's EGL also works without a GPU ("llvmpipe"), so check this to know rendering is on the GPU."""
    env = {**os.environ, "MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend}
    out = subprocess.run(["python", "-c", _RENDERER_PROBE], env=env, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        print(f"[modal_engine] {backend} probe failed: {out.stderr.strip()[-400:]}", flush=True)
        return None
    return out.stdout.strip().splitlines()[-1]


def gl_backend() -> str:
    """EGL when an offscreen context works here (GPU, or Mesa software without one), else OSMesa."""
    renderer = gl_renderer("egl")
    print(f"[modal_engine] EGL renderer: {renderer}", flush=True)
    return "egl" if renderer else "osmesa"


def _get_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def post_json(url: str, body: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:  # re-raise as a plain error: HTTPError does not pickle back through Modal
        raise RuntimeError(f"{url} -> HTTP {exc.code}: {exc.read()[:500]!r}") from None


class EngineProcesses:
    """Start `count` engine servers on consecutive ports and stop them on exit.

    With `log_dir`, each engine writes to `<log_dir>/engine-<port>.log` (not the container's stdout), and a start-up
    failure carries that log's tail, so a sharded eval can say why one container's engine never came up.
    """

    def __init__(self, count: int = 1, host: str = "127.0.0.1", base_port: int = BASE_PORT,
                 gl: str | None = None, extra_args: tuple[str, ...] = (), log_dir: Path | None = None,
                 health_timeout_s: float = HEALTH_TIMEOUT_S, restarts: int = 0) -> None:
        self.count, self.host, self.base_port = count, host, base_port
        self.gl = gl or gl_backend()
        self.extra_args = extra_args
        self.log_dir, self.health_timeout_s, self.restarts = log_dir, health_timeout_s, restarts
        self.procs: list[subprocess.Popen[bytes]] = []
        self._logs: list[Any] = []

    @property
    def urls(self) -> list[str]:
        return [f"http://127.0.0.1:{self.base_port + i}" for i in range(self.count)]

    def log_tail(self, index: int, lines: int = 20) -> str:
        if self.log_dir is None:
            return "(engine output went to stdout)"
        path = self.log_dir / f"engine-{self.base_port + index}.log"
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:]) if path.is_file() else "(no log)"

    def _start(self, i: int) -> subprocess.Popen[bytes]:
        # RC_CONTACT_PROBE=1: the same engine, started through the contact probe (grip and table loads per rep).
        entry = [str(CONTACT_PROBE)] if os.environ.get("RC_CONTACT_PROBE") == "1" else ["-m", "rc_engine"]
        cmd = ["python", *entry, "--host", self.host, "--port", str(self.base_port + i), *self.extra_args]
        log = (self.log_dir / f"engine-{self.base_port + i}.log").open("ab") if self.log_dir else None
        self._logs.append(log)
        return subprocess.Popen(cmd, cwd=ENGINE_DIR, env={**os.environ, "MUJOCO_GL": self.gl}, stdout=log,
                                stderr=subprocess.STDOUT if log else None)

    def __enter__(self) -> EngineProcesses:
        started = time.monotonic()
        self.procs = [self._start(i) for i in range(self.count)]
        try:
            for i in range(self.count):
                self._wait_ready(i)
        except BaseException:
            self.__exit__(None, None, None)  # __exit__ does not run when __enter__ raises
            raise
        print(f"[modal_engine] {self.count} engine(s) up in {time.monotonic() - started:.0f} s, MUJOCO_GL={self.gl}: "
              f"{', '.join(self.urls)}", flush=True)
        return self

    def _wait_ready(self, i: int) -> None:
        """Wait for engine i; one that never answers /readyz (its warm-up can hang) is restarted up to `restarts`
        times before giving up, which is cheaper than losing the container."""
        url = self.urls[i]
        for attempt in range(1 + self.restarts):
            deadline, ready = time.monotonic() + self.health_timeout_s, {}
            while time.monotonic() < deadline:
                if self.procs[i].poll() is not None:
                    raise RuntimeError(f"engine on {url} exited with {self.procs[i].returncode}:\n{self.log_tail(i)}")
                try:
                    ready = _get_json(f"{url}/readyz")
                except (urllib.error.URLError, ConnectionError, TimeoutError):
                    ready = {}
                if ready.get("error"):
                    raise RuntimeError(f"engine on {url} failed to load: {ready['error']}")
                if ready.get("ready"):
                    return
                time.sleep(0.5)
            if attempt < self.restarts:
                print(f"[modal_engine] engine on {url} not ready after {self.health_timeout_s:.0f} s; restarting",
                      flush=True)
                self.procs[i].kill()
                self.procs[i].wait(timeout=10)
                self.procs[i] = self._start(i)
        raise TimeoutError(f"engine on {url} not ready after {1 + self.restarts} x {self.health_timeout_s:.0f} s "
                           f"(GPU {_nvidia_name()}, MUJOCO_GL={self.gl}, last /readyz {ready}):\n{self.log_tail(i)}")

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        for proc in self.procs:
            proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        for log in self._logs:
            if log is not None:
                log.close()


@dataclass
class RepTiming:
    url: str
    task: str
    seed: int
    steps: int
    seconds: float
    steps_per_s: float
    done: bool
    score: float


def hold_rep(url: str, task: str, seed: int, steps: int = REP_STEPS) -> RepTiming:
    """One repetition of held actions, one action per /step like the judged runner."""
    reset = post_json(f"{url}/reset", {"task_id": task, "seed": seed, "max_steps": steps})
    episode, step, done, score = reset["episode_id"], 0, False, 0.0
    start = time.perf_counter()
    while not done and step < steps:
        out = post_json(f"{url}/step", {"episode_id": episode, "step": step, "action": HOLD})
        step, done, score = out["step"], out["done"], out.get("score", 0.0)
    seconds = time.perf_counter() - start
    return RepTiming(url, task, seed, step, round(seconds, 2), round(step / seconds, 1), done, round(score, 2))


def _nvidia_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or out.stderr.strip()
    except FileNotFoundError:
        return "no nvidia-smi"


@app.function(image=engine_image, gpu=BENCH_GPUS, timeout=3600, cpu=BENCH_CPUS, max_containers=max_gpus(40))
def bench_remote(engines: int = 1, task: str = "bolt_to_tray", steps: int = REP_STEPS) -> dict:
    started = time.perf_counter()
    with EngineProcesses(engines) as eng:
        with ThreadPoolExecutor(max_workers=engines) as pool:
            reps = list(pool.map(lambda iu: hold_rep(iu[1], task, iu[0], steps), enumerate(eng.urls)))
        gl = eng.gl
    total = sum(r.steps for r in reps) / max(r.seconds for r in reps)
    return {"gpu": _nvidia_name(), "gl": gl, "renderer": gl_renderer(gl), "engines": engines,
            "aggregate_steps_per_s": round(total, 1), "container_s": round(time.perf_counter() - started, 1),
            "container": os.environ.get("MODAL_TASK_ID", "?"),
            "reps": [asdict(r) for r in reps]}


def estimate_usd(container_seconds: float, gpu_name: str = "L4") -> float:
    gpu_rate = max((rate for key, rate in GPU_USD_PER_S.items() if key in gpu_name), default=GPU_USD_PER_S["L40S"])
    return round(container_seconds * (gpu_rate + BENCH_CPUS * CPU_CORE_USD_PER_S), 4)


@app.function(image=engine_image, gpu=GPU, timeout=24 * 3600, cpu=8)
def serve_remote(hours: float = 3.0, engines: int = 1) -> None:
    with EngineProcesses(engines, host="0.0.0.0") as eng, ExitStack() as stack:
        for i in range(engines):
            tunnel = stack.enter_context(modal.forward(BASE_PORT + i))
            print(f"[modal_engine] engine {i} (MUJOCO_GL={eng.gl}): {tunnel.url}", flush=True)
        time.sleep(hours * 3600)


@app.local_entrypoint()
def bench(engines: int = 1, task: str = "bolt_to_tray", steps: int = REP_STEPS) -> None:
    started = time.perf_counter()
    out = bench_remote.remote(engines, task, steps)
    wall = time.perf_counter() - started
    usd = estimate_usd(out["container_s"], out["gpu"])
    run_dir = record_run("engine-bench", "rc-engine", 1, wall, usd,
                         {"gl": out["gl"], "renderer": out["renderer"], "steps_per_s": out["aggregate_steps_per_s"]})
    print(json.dumps({**out, "workspace": modal_workspace(), "wall_s": round(wall, 1), "est_usd": usd,
                      "run_dir": str(run_dir)}, indent=2))


@app.local_entrypoint()
def fanout(containers: int = 8, task: str = "bolt_to_tray", steps: int = REP_STEPS) -> None:
    """`containers` single-engine benches at once: proves the workspace hands out that many GPUs in parallel."""
    started = time.perf_counter()
    outs = list(bench_remote.map([1] * containers, kwargs={"task": task, "steps": steps}, order_outputs=False))
    wall = time.perf_counter() - started
    container_s = sum(o["container_s"] for o in outs)
    usd = round(sum(estimate_usd(o["container_s"], o["gpu"]) for o in outs), 4)
    summary = {"workspace": modal_workspace(), "containers": containers, "max_containers": max_gpus(40),
               "distinct_containers": len({o.get("container") for o in outs}),
               "gl": sorted({o["gl"] for o in outs}), "gpus": sorted(o["gpu"] for o in outs),
               "steps_per_s": [o["aggregate_steps_per_s"] for o in outs], "container_s_total": round(container_s, 1),
               "wall_s": round(wall, 1), "est_usd": usd}
    summary["run_dir"] = str(record_run(f"engine-fanout{containers}", "rc-engine", containers, wall, usd, summary))
    print(json.dumps(summary, indent=2))


@app.local_entrypoint()
def serve(hours: float = 3.0, engines: int = 1) -> None:
    serve_remote.remote(hours, engines)
