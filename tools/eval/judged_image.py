"""Pre-submit gate: start one candidate inside the judged policy image on Modal; report load time, /act latency
and peak memory.

    MODAL_PROFILE=<you> modal run -m tools.eval.judged_image --commit <git sha> \
        --weights-repo JobSeekers/rc-policy-weights --revision <model sha> [--restarts 6] [--acts 50]

What it replicates from the pack's judged runner (pack/runner/rc_runner/launch.py `policy_run_args`):
- the image `ghcr.io/lucasucal/rc-policy@<manifest digest>` from pack/runtime/release.json, run with its own
  entrypoint `python -I -m rc_runtime`, cwd `/` (the image WORKDIR), as uid:gid 10001:10001;
- the environment: the image config's Env (fetched from the registry, checked against release.json's amd64 config
  digest) plus the runner's POLICY_ENV (offline switches, RC_WEIGHTS_DIR=/weights, ...), no Modal variables;
- /submission = the whole repo at `--commit` (git archive), finalized like the runner does (team rc_sdk/ and
  bytecode stripped, a+rX); /weights = the model snapshot, read-only files; a fresh /scratch per start;
- no network (`block_network=True`): the weights are downloaded first, anonymously (no token, so a private or
  gated repo fails here exactly as it would for the judge), by a separate function into a Modal volume.

Per start: load_s = process start -> /readyz `ready` (as the dashboard's `load_seconds`), then 3 untimed warmup
/act calls and `--acts` timed /act calls (steps 0..acts-1, scripts/sample_obs, runner headers). Memory is sampled
every 50 ms: CPU = RSS of the policy process tree; GPU = max(per-PID NVML usage, device used minus the pre-start
baseline); total = their per-sample sum (the judge limits combined CPU + GPU). Not replicated: the cgroup memory
ceiling, read-only rootfs, tmpfs /scratch (its size is reported separately: in judging it counts as memory), the
RTX PRO 6000 itself (Modal gives L4/A10G/L40S, so load and latency are indicative only).

Prints `JUDGED_IMAGE {...}` and writes runs/<HHMM>-judged-image/result.json; exits 1 when the check failed.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py (KSI-019)
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack"))
RELEASE_JSON = PACK_DIR / "runtime" / "release.json"
LOCK = PACK_DIR / "runtime" / "locks" / "requirements.amd64.txt"
PLATFORM = "linux/amd64"
GPUS = ["L4", "A10G", "L40S"]
POLICY_COMMAND = ["python", "-I", "-m", "rc_runtime"]  # the image ENTRYPOINT; the runner passes no command
POLICY_USER = 10001  # launch.SUBMISSION_UID_GID
POLICY_CWD = "/"  # image WORKDIR; the runner sets no -w
POLICY_URL = "http://127.0.0.1:8080"  # launch.POLICY_PORT
SAMPLE_INTERVAL_S = 0.05
READY_POLL_S = 0.05
WARMUP_ACTS = 3  # RULES.md limits: 3 untimed warmup /act calls per start
ACT_TIMEOUT_S = 60.0
STOP_GRACE_S = 10.0
GIB = 1024 ** 3
WEIGHTS_VOLUME = "rc-judged-image-weights"
VOLUME_DIR = "/vol"
# Set by Modal or the sandbox, not by the image or the runner: never passed to the policy.
MODAL_ONLY_ENV = ("PYTHONPATH", "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "BLIS_NUM_THREADS", "ORT_INTER_OP_NUM_THREADS", "ORT_INTRA_OP_NUM_THREADS", "PIP_DEFAULT_TIMEOUT",
                  "PIP_ROOT_USER_ACTION", "UV_BREAK_SYSTEM_PACKAGES", "SOURCE_DATE_EPOCH", "SSL_CERT_DIR", "TERM",
                  "LC_CTYPE")
# Modal exposes the GPU by UUID; the image's `all` would not select it here.
HOST_ENV = ("NVIDIA_VISIBLE_DEVICES",)


# ---------------------------------------------------------------- pure helpers (tests/test_judged_image.py)
def image_ref(release: Mapping[str, Any], platform: str = PLATFORM) -> dict[str, str]:
    """release.json -> {"ref": repo@manifest digest, "manifest_digest", "platform_digest", "config_digest", ...}."""
    image = release["image"]
    out = {"repository": image["repository"], "tag": image.get("tag", ""), "release_id": release.get("release_id", ""),
           "manifest_digest": image["manifest_digest"], "platform_digest": image["platform_digests"][platform],
           "config_digest": image["config_digests"][platform]}
    for key in ("manifest_digest", "platform_digest", "config_digest"):
        digest = out[key]
        if not (digest.startswith("sha256:") and len(digest) == 71 and all(c in "0123456789abcdef" for c in digest[7:])):
            raise ValueError(f"release.json {key} is not a sha256 digest: {digest!r}")
    out["ref"] = f"{out['repository']}@{out['manifest_digest']}"
    return out


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default), q in [0, 100]."""
    if not values:
        raise ValueError("percentile of no values")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100.0
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def latency_summary(ms: Sequence[float]) -> dict[str, float | int | None]:
    if not ms:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    return {"n": len(ms), "p50_ms": round(percentile(ms, 50), 2), "p95_ms": round(percentile(ms, 95), 2),
            "max_ms": round(max(ms), 2)}


def readyz_state(status_code: int, payload: Any) -> str:
    """Same classification as pack/runner/rc_runner/launch.py `readyz_state` (the image has no rc_runner)."""
    body = payload if isinstance(payload, dict) else {}
    if body.get("error_code") == "policy_schema_incompatible":
        return "contract_mismatch"
    if body.get("error"):
        return "load_error"
    if status_code == 200 and body.get("ready") is True:
        version = body.get("schema_version")
        return "ready" if body.get("contract") == "v0" and type(version) is int and version == 3 else "contract_mismatch"
    return "not_ready"


def policy_env(image_env: Sequence[str], runner_env: Iterable[Sequence[str]], host: Mapping[str, str]) -> dict[str, str]:
    """Image config Env ("K=V" list) overlaid with the runner's POLICY_ENV pairs, plus the host GPU selection."""
    env = dict(item.split("=", 1) for item in image_env if "=" in item)
    env.update({key: value for key, value in runner_env})
    env.update({key: host[key] for key in HOST_ENV if key in host})
    return env


def fallback_image_env(environ: Mapping[str, str]) -> list[str]:
    """The image Env when the registry is unreachable: this container's env minus Modal's additions."""
    return [f"{k}={v}" for k, v in environ.items() if not k.startswith("MODAL_") and k not in MODAL_ONLY_ENV]


def policy_output(log: str) -> str:
    """The policy log without the runtime's own successful request lines (the dashboard drops them too)."""
    keep = [line for line in log.splitlines()
            if not (line.startswith(("[rc_runtime] ", "[rc_sdk] ")) and line.rstrip().endswith('" 200 -'))]
    return "\n".join(keep)


def weights_key(repo_id: str, sha: str) -> str:
    return f"{repo_id.replace('/', '__')}@{sha}"


def gib(n: float) -> float:
    return round(n / GIB, 3)


def summarize(starts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-start records -> the headline numbers of the JUDGED_IMAGE line."""
    loads = [s["load_s"] for s in starts if s.get("load_s") is not None]
    acts = [ms for s in starts for ms in s.get("act_ms", [])]
    return {
        "load_s": loads, "load_s_max": round(max(loads), 2) if loads else None,
        "load_s_sum": round(sum(loads), 2) if loads else None,
        "act": latency_summary(acts),
        "peak_cpu_gib": max((s["peak_cpu_gib"] for s in starts), default=None),
        "peak_gpu_gib": max((s["peak_gpu_gib"] for s in starts), default=None),
        "peak_total_gib": max((s["peak_total_gib"] for s in starts), default=None),
        "peak_scratch_gib": max((s.get("scratch_gib", 0.0) for s in starts), default=None),
    }


# ---------------------------------------------------------------- images, volume, app
def _load_release() -> dict[str, Any] | None:
    try:
        return json.loads(RELEASE_JSON.read_text())
    except (OSError, ValueError):
        return None


RELEASE = _load_release() if modal.is_local() else None
IMAGE = image_ref(RELEASE) if RELEASE else None

judged_image = (
    modal.Image.from_registry(IMAGE["ref"], add_python=None) if IMAGE else modal.Image.debian_slim(python_version="3.12")
).entrypoint([])  # Modal starts its own process; the policy is started below with the image's entrypoint


def _hub_pin() -> list[str]:
    if not modal.is_local():
        return []
    from tools.eval.shards import judged_pins

    return judged_pins(LOCK, ("huggingface-hub",)) if LOCK.exists() else ["huggingface-hub"]


weights_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*_hub_pin())
    .env({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_file(REPO_ROOT / "tools" / "__init__.py", "/root/tools/__init__.py")
    .add_local_file(REPO_ROOT / "tools" / "hf_pull.py", "/root/tools/hf_pull.py")
    .add_local_file(REPO_ROOT / "tools" / "eval" / "judged_image.py", "/root/tools/eval/judged_image.py")
    .add_local_file(REPO_ROOT / "tools" / "eval" / "shards.py", "/root/tools/eval/shards.py")
    .add_local_file(REPO_ROOT / "policy" / "__init__.py", "/root/policy/__init__.py")
    .add_local_dir(REPO_ROOT / "policy" / "common", "/root/policy/common", ignore=["**/__pycache__"])
)


def _with_probe_source(image: modal.Image) -> modal.Image:
    return image.add_local_file(REPO_ROOT / "tools" / "__init__.py", "/root/tools/__init__.py").add_local_file(
        REPO_ROOT / "tools" / "eval" / "judged_image.py", "/root/tools/eval/judged_image.py")


latency_image = _with_probe_source(judged_image.pip_install("pytest"))
judged_image = _with_probe_source(judged_image)

weights_volume = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)
# Tags only matter where the app is created (locally); the container image carries just this file, not run_meta.
if modal.is_local():
    from tools.run_meta import app_tags

    app = modal.App("rc-judged-image", tags=app_tags("rc-judged-image"))
else:
    app = modal.App("rc-judged-image")


@app.function(image=weights_image, cpu=4.0, memory=8192, timeout=3600, volumes={VOLUME_DIR: weights_volume},
              include_source=False)
def fetch_weights(repo_id: str, revision: str) -> dict[str, Any]:
    """Anonymous download (no secret attached, implicit token disabled) into the volume, laid out by hf_pull."""
    os.environ.pop("HF_TOKEN", None)
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    from tools.hf_pull import pull

    started = time.perf_counter()
    try:
        info = HfApi().model_info(repo_id, revision=revision or None, token=False)
        key = weights_key(repo_id, info.sha)
        done = Path(VOLUME_DIR) / f"{key}.done"
        if info.private or info.gated:
            return {"ok": False, "sha": info.sha, "error": f"{repo_id} is private={info.private} gated={info.gated}: "
                                                            "the judge downloads anonymously"}
        cached = done.exists()
        if not cached:
            _, sha = pull(repo_id, info.sha, out_dir=Path(VOLUME_DIR) / key, read_only=True)
            done.write_text(sha)
            weights_volume.commit()
    except GatedRepoError as exc:
        return {"ok": False, "error": f"gated repo, anonymous download refused: {exc}"[:600]}
    except RepositoryNotFoundError as exc:
        return {"ok": False, "error": f"repo or revision not visible anonymously (private or missing): {exc}"[:600]}
    except HfHubHTTPError as exc:
        return {"ok": False, "error": f"anonymous download failed: {exc}"[:600]}
    folder = Path(VOLUME_DIR) / key
    files = [p for p in folder.rglob("*") if p.is_file()]
    return {"ok": True, "sha": info.sha, "key": key, "cached": cached, "files": len(files),
            "bytes": sum(p.stat().st_size for p in files), "seconds": round(time.perf_counter() - started, 1)}


# ---------------------------------------------------------------- inside the judged image
class _Sampler:
    """Polls the policy process tree's RSS and its GPU memory every SAMPLE_INTERVAL_S."""

    def __init__(self, pid: int, nvml_handle: Any, gpu_baseline: int) -> None:
        import threading

        self.pid, self.handle, self.baseline = pid, nvml_handle, gpu_baseline
        self.peak_cpu = self.peak_gpu = self.peak_total = self.peak_gpu_pid = self.peak_gpu_device = 0
        self.samples = 0
        self.pid_matched = False
        self.errors: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _tree(self) -> list[Any]:
        import psutil

        try:
            root = psutil.Process(self.pid)
            return [root, *root.children(recursive=True)]
        except psutil.Error:
            return []

    def _cpu(self, procs: list[Any]) -> int:
        import psutil

        total = 0
        for proc in procs:
            try:
                total += proc.memory_info().rss
            except psutil.Error:
                pass
        return total

    def _gpu(self, pids: set[int]) -> tuple[int, int]:
        pynvml = importlib.import_module("pynvml")  # nvidia-ml-py; by name: import scans map dist names

        per_pid = 0
        for getter in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
            for proc in getter(self.handle):
                if proc.pid in pids and proc.usedGpuMemory:
                    per_pid += proc.usedGpuMemory
                    self.pid_matched = True
        device = max(pynvml.nvmlDeviceGetMemoryInfo(self.handle).used - self.baseline, 0)
        return per_pid, device

    def sample(self) -> None:
        procs = self._tree()
        cpu = self._cpu(procs)
        try:
            per_pid, device = self._gpu({p.pid for p in procs})
        except Exception as exc:  # noqa: BLE001 - reported, never silent
            if len(self.errors) < 3:
                self.errors.append(f"nvml: {exc!r}")
            per_pid = device = 0
        gpu = max(per_pid, device)
        self.samples += 1
        self.peak_cpu, self.peak_gpu = max(self.peak_cpu, cpu), max(self.peak_gpu, gpu)
        self.peak_gpu_pid, self.peak_gpu_device = max(self.peak_gpu_pid, per_pid), max(self.peak_gpu_device, device)
        self.peak_total = max(self.peak_total, cpu + gpu)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(SAMPLE_INTERVAL_S)

    def __enter__(self) -> "_Sampler":
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.sample()


def _world_readable(tree: Path) -> None:
    """a+rX, like launch.make_world_readable: uid 10001 does not own the mounted trees."""
    for path in [tree, *tree.rglob("*")]:
        if path.is_symlink():
            continue
        mode = path.stat().st_mode & 0o7777
        path.chmod(mode | 0o444 | (0o111 if path.is_dir() or mode & 0o111 else 0))


def _prepare_mounts(tree_tar: bytes, key: str) -> None:
    for target in (Path("/submission"), Path("/weights")):
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(mode=0o755)
    with tarfile.open(fileobj=io.BytesIO(tree_tar)) as archive:
        archive.extractall("/submission", filter="data")
    _world_readable(Path("/submission"))
    shutil.copytree(Path(VOLUME_DIR) / key, "/weights", dirs_exist_ok=True)
    for path in Path("/weights").rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)  # read-only, like the `readonly` bind mount


def _fresh_scratch() -> None:
    """A new empty /scratch per start (the judge's tmpfs is per container)."""
    scratch = Path("/scratch")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir()
    scratch.chmod(0o1777)


def _dir_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())


def _wait_ready(client: Any, proc: subprocess.Popen, started: float, timeout_s: float) -> tuple[str, float | None, Any]:
    import httpx

    last: Any = None
    while time.perf_counter() - started < timeout_s:
        if proc.poll() is not None:
            return f"exited ({proc.returncode})", None, last
        try:
            response = client.get("/readyz", timeout=2.0)
            last = response.json()
            state = readyz_state(response.status_code, last)
        except (httpx.HTTPError, ValueError):
            state = "not_ready"
        if state == "ready":
            return state, time.perf_counter() - started, last
        if state in ("load_error", "contract_mismatch"):
            return state, None, last
        time.sleep(READY_POLL_S)
    return "timeout", None, last


def _act(client: Any, obs: dict[str, Any], episode_id: str, step: int) -> tuple[float, str | None]:
    """One /act like the runner's PolicyClient: body + headers; returns (ms, problem or None)."""
    body = json.dumps({**obs, "episode_id": episode_id, "step": step}).encode()
    headers = {"Content-Type": "application/json", "X-RC-Episode-Id": episode_id, "X-RC-Step": str(step),
               "X-RC-Episode-Token": hashlib.sha256(episode_id.encode()).hexdigest()[:32]}
    start = time.perf_counter()
    response = client.post("/act", content=body, headers=headers, timeout=ACT_TIMEOUT_S)
    ms = (time.perf_counter() - start) * 1000
    if response.status_code != 200:
        return ms, f"HTTP {response.status_code}: {response.text[:200]}"
    try:
        data = response.json()
    except ValueError:
        return ms, "response is not JSON"
    if data.get("episode_id") != episode_id or data.get("step") != step:
        return ms, f"echo mismatch: {data.get('episode_id')!r} step {data.get('step')!r}"
    if response.headers.get("X-RC-Episode-Id") != episode_id or response.headers.get("X-RC-Step") != str(step):
        return ms, "X-RC-Episode-Id / X-RC-Step headers not echoed"
    if (data.get("action") or {}).get("type") not in ("joint_delta", "action_chunk"):
        return ms, f"bad action: {str(data.get('action'))[:200]}"
    return ms, None


def _stop(proc: subprocess.Popen) -> None:
    import signal

    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=STOP_GRACE_S)


def _one_start(index: int, env: dict[str, str], obs: dict[str, Any], acts: int, ready_timeout_s: float,
               handle: Any) -> dict[str, Any]:
    import httpx
    pynvml = importlib.import_module("pynvml")  # nvidia-ml-py; by name: import scans map dist names

    _fresh_scratch()
    log_path = Path(f"/tmp/policy-{index}.log")
    baseline = pynvml.nvmlDeviceGetMemoryInfo(handle).used
    record: dict[str, Any] = {"start": index, "load_s": None, "act_ms": [], "errors": []}
    with open(log_path, "wb") as log, httpx.Client(base_url=POLICY_URL) as client:
        started = time.perf_counter()
        proc = subprocess.Popen(POLICY_COMMAND, env=env, cwd=POLICY_CWD, user=POLICY_USER, group=POLICY_USER,
                                extra_groups=[], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        sampler = _Sampler(proc.pid, handle, baseline)
        try:
            with sampler:
                state, load_s, readyz = _wait_ready(client, proc, started, ready_timeout_s)
                record["readyz"] = readyz
                if load_s is None:
                    record["errors"].append(f"start {index}: not ready: {state}; /readyz {str(readyz)[:300]}")
                else:
                    record["load_s"] = round(load_s, 3)
                    for step in range(WARMUP_ACTS):
                        _, problem = _act(client, obs, f"warmup-{index}", step)
                        if problem:
                            record["errors"].append(f"start {index} warmup step {step}: {problem}")
                    for step in range(acts):
                        ms, problem = _act(client, obs, f"judged-image-{index}", step)
                        record["act_ms"].append(round(ms, 2))
                        if problem and len(record["errors"]) < 5:
                            record["errors"].append(f"start {index} step {step}: {problem}")
                record["scratch_gib"] = gib(_dir_bytes(Path("/scratch")))
        except (httpx.HTTPError, OSError) as exc:
            record["errors"].append(f"start {index}: {exc!r}"[:600])
        finally:
            _stop(proc)
    record.update(peak_cpu_gib=gib(sampler.peak_cpu), peak_gpu_gib=gib(sampler.peak_gpu),
                  peak_total_gib=gib(sampler.peak_total), peak_gpu_pid_gib=gib(sampler.peak_gpu_pid),
                  peak_gpu_device_delta_gib=gib(sampler.peak_gpu_device), gpu_pid_matched=sampler.pid_matched,
                  samples=sampler.samples, exit_code=proc.returncode)
    record["errors"] += sampler.errors
    text = log_path.read_text(errors="replace")
    record["log_tail"] = policy_output(text)[-4000:]
    if "Traceback" in text:
        record["errors"].append(f"start {index}: Traceback in the policy log:\n" + text[text.rfind("Traceback"):][:1500])
    return record


@app.function(image=judged_image, gpu=GPUS, cpu=8.0, memory=32768, timeout=3 * 3600, block_network=True,
              volumes={VOLUME_DIR: weights_volume.read_only()}, include_source=False)
def judged_run(tree_tar: bytes, key: str, obs: dict[str, Any], image_env: list[str] | None,
               runner_env: list[list[str]], restarts: int, acts: int, ready_timeout_s: float) -> dict[str, Any]:
    pynvml = importlib.import_module("pynvml")  # nvidia-ml-py; by name: import scans map dist names

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_name = pynvml.nvmlDeviceGetName(handle)
    _prepare_mounts(tree_tar, key)
    env = policy_env(image_env or fallback_image_env(os.environ), runner_env, os.environ)
    starts = [_one_start(i, env, obs, acts, ready_timeout_s, handle) for i in range(restarts)]
    return {"gpu": gpu_name if isinstance(gpu_name, str) else gpu_name.decode(),
            "driver": pynvml.nvmlSystemGetDriverVersion(), "python": sys.executable,
            "env_source": "registry" if image_env else "container env minus Modal keys",
            "policy_env_keys": sorted(env), "starts": starts,
            "weights_bytes": _dir_bytes(Path("/weights"))}


@app.function(image=latency_image, gpu=GPUS, cpu=8.0, memory=32768, timeout=900,
              block_network=True, volumes={VOLUME_DIR: weights_volume.read_only()}, include_source=False)
def judged_latency(tree_tar: bytes, key: str) -> dict[str, Any]:
    _prepare_mounts(tree_tar, key)
    _fresh_scratch()
    env = {**os.environ, "RC_WEIGHTS_DIR": "/weights", "TMPDIR": "/scratch", "HOME": "/scratch",
           "XDG_CACHE_HOME": "/scratch/.cache", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "RC_LATENCY_ENTRY_POINT": "policy.learned.act_sean:SeanACTPolicy",
           "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-m", "pytest", "-s", "-q", "-p", "no:cacheprovider",
                             "tests/test_latency.py", "-k", "SeanACTPolicy"],
                            cwd="/submission", env=env, capture_output=True, text=True, timeout=600)
    test_output = (result.stdout + result.stderr)[-5000:]
    print(test_output, flush=True)
    return {"returncode": result.returncode, "output": test_output}


# ---------------------------------------------------------------- local side
def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, check=True).stdout


def _runner_launch() -> Any:
    """The pack's own launch module (POLICY_ENV, finalize_submission_tree); rc_checks is stdlib-only."""
    for path in (PACK_DIR / "runner", PACK_DIR / "checks" / "rc_checks"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return importlib.import_module("rc_runner.launch")  # dev-only pack module, never in the judged image


def submission_tar(commit: str, launch: Any) -> bytes:
    """The repo at `commit`, finalized for /submission the runner's way, as tar bytes."""
    with tempfile.TemporaryDirectory(prefix="rc-judged-") as tmp:
        tree = Path(tmp) / "submission"
        tree.mkdir()
        with tarfile.open(fileobj=io.BytesIO(_git("archive", commit))) as archive:
            archive.extractall(tree, filter="data")
        launch.finalize_submission_tree(tree)
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as out:
            out.add(tree, arcname=".")
        return buffer.getvalue()


def registry_image_env(image: Mapping[str, str]) -> list[str] | None:
    """The image config's Env, fetched anonymously from ghcr.io and checked against the pinned config digest."""
    repo = image["repository"].removeprefix("ghcr.io/")
    try:
        with urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{repo}:pull", timeout=20) as r:
            token = json.load(r)["token"]
        request = urllib.request.Request(f"https://ghcr.io/v2/{repo}/blobs/{image['config_digest']}",
                                         headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(request, timeout=30) as r:
            blob = r.read()
    except (OSError, ValueError, KeyError) as exc:
        print(f"[judged_image] image config not fetched ({exc!r}); using the container env minus Modal's", flush=True)
        return None
    if "sha256:" + hashlib.sha256(blob).hexdigest() != image["config_digest"]:
        print("[judged_image] image config digest mismatch; using the container env minus Modal's", flush=True)
        return None
    return list(json.loads(blob)["config"]["Env"])


def _sample_obs() -> dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import selftest

    return selftest.sample_observation(0, "judged-image")


def _london_hhmm() -> str:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Europe/London")).strftime("%H%M")
    except Exception:  # noqa: BLE001 - no tz database: local time is close enough for a folder name
        return datetime.now().strftime("%H%M")


@app.local_entrypoint()
def main(commit: str = "HEAD", weights_repo: str = "rc-policy-weights", revision: str = "", restarts: int = 6,
         acts: int = 50, ready_timeout: float = 1800.0, act_latency_test: bool = False) -> None:
    from tools.hf_pull import resolve_repo_id

    if IMAGE is None:
        raise SystemExit(f"cannot read the judged image digest from {RELEASE_JSON} (unzip the pack: tools/get_pack.sh)")
    launch = _runner_launch()
    sha = _git("rev-parse", "--short=12", commit).decode().strip()
    repo_id = resolve_repo_id(weights_repo)
    started = time.perf_counter()
    result: dict[str, Any] = {"commit": sha, "weights": repo_id, "image": IMAGE["ref"],
                              "image_platform_digest": IMAGE["platform_digest"], "restarts": restarts, "acts": acts,
                              "errors": []}
    print(f"[judged_image] {sha} + {repo_id}@{revision or 'main'} in {IMAGE['ref']}", flush=True)

    fetched = fetch_weights.remote(repo_id, revision)
    result["anonymous_download_ok"] = fetched["ok"]
    result["weights_revision"] = fetched.get("sha")
    if fetched["ok"]:
        result["weights_files"], result["weights_gib"] = fetched["files"], gib(fetched["bytes"])
        print(f"[judged_image] weights {fetched['key']} ({fetched['files']} files, {gib(fetched['bytes'])} GiB, "
              f"{'cached' if fetched['cached'] else 'downloaded'} in {fetched['seconds']} s)", flush=True)
        tree_tar = submission_tar(commit, launch)
        run = judged_run.remote(tree_tar, fetched["key"], _sample_obs(),
                                registry_image_env(IMAGE), [list(pair) for pair in launch.POLICY_ENV],
                                restarts, acts, ready_timeout)
        result.update(gpu=run["gpu"], driver=run["driver"], env_source=run["env_source"], **summarize(run["starts"]))
        result["offline_ok"] = all(s["load_s"] is not None for s in run["starts"])
        result["errors"] += [e for s in run["starts"] for e in s["errors"]]
        result["starts"] = [{k: v for k, v in s.items() if k not in ("act_ms", "log_tail")} for s in run["starts"]]
        result["policy_log_tail"] = run["starts"][-1]["log_tail"][-1500:] if run["starts"] else ""
        if act_latency_test:
            replay = judged_latency.remote(tree_tar, fetched["key"])
            result["act_latency_pytest"] = replay
            if replay["returncode"]:
                result["errors"].append(f"ACT latency pytest exited with code {replay['returncode']}")
    else:
        result["offline_ok"] = None
        result["errors"].append(fetched["error"])
    result["wall_s"] = round(time.perf_counter() - started, 1)
    result["ok"] = bool(result["anonymous_download_ok"] and result["offline_ok"] and not result["errors"])

    out_dir = REPO_ROOT / "runs" / f"{_london_hhmm()}-judged-image"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    headline = {k: v for k, v in result.items() if k not in ("starts", "policy_log_tail")}
    print("JUDGED_IMAGE " + json.dumps(headline), flush=True)
    print(f"[judged_image] wrote {out_dir / 'result.json'}", flush=True)
    if not result["ok"]:
        raise SystemExit(1)
