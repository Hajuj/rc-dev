"""B22: score a policy on public + tasks_extra seeds with the pack's own runner (`rc_runner.practice`), print the
AGENTS.md report table, save the per-episode JSON under runs/, and optionally append a row to docs/results.md.

Needs a running engine (native macOS: `cd pack/engine && MUJOCO_GL=cgl .venv/bin/python -m rc_engine --task-packs
<dir from python -m tools.eval.packs>`; or Modal, tools/eval/modal_engine.py) and the runner's deps (httpx):

    uv run --no-project --with httpx==0.28.1 python -m tools.eval.run_eval \
        --engine http://127.0.0.1:8090 --start-policy --weights /path/to/weights \
        --tasks bolt_to_tray,ex_nut_m24_to_pocket --seeds 0-3 [--profile eval | --room real_cell] [--record]

`--policy URL` uses a policy server you started yourself instead of `--start-policy`. This harness skips the judged
image, mounts and checks (the pack's `practice run --judged` does those) and cannot measure peak memory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PACK_DIR = Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack"))
RESULTS_MD = REPO_ROOT / "docs" / "results.md"
ACT_BUDGET_S = 60.0  # per-repetition /act budget on the dashboard (Run rules v7); the pack still says 90
POLICY_PORT = 8080
READY_TIMEOUT_S = 600.0
ACCESS_LINE = re.compile(r'"(GET|POST) /\w+ HTTP/1\.[01]" \d{3}')


def _runner() -> tuple[Any, Any, Any, Any]:
    """The pack's runner modules, imported by name: rc_runner is not in the judged image (tests/test_repo_imports.py)."""
    for path in (PACK_DIR / "runner", PACK_DIR / "checks" / "rc_checks"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    practice = importlib.import_module("rc_runner.practice")
    episode = importlib.import_module("rc_runner.episode")
    engine_client = importlib.import_module("rc_runner.engine_client")
    policy_client = importlib.import_module("rc_runner.policy_client")
    return practice, episode, engine_client, policy_client


@dataclass(frozen=True)
class EvalConfig:
    tasks: list[str]
    seeds: list[int]
    profile: str = "public"
    room: str | None = None
    act_budget_s: float = ACT_BUDGET_S
    max_steps: int | None = None

    def episode_options(self) -> dict[str, Any] | None:
        options: dict[str, Any] = {}
        if self.profile != "public":
            options["profile"] = self.profile
        if self.room:
            options["room"] = self.room
        return options or None


def run_episodes(engine_url: str, policy_url: str, config: EvalConfig, warmup_acts: int = 3, *,
                 engine_identity: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every (task, seed) through rc_runner.practice in judged mode; one row per episode (runner fields + raw act_ms)."""
    practice, episode, engine_client, policy_client = _runner()
    engine = engine_client.EngineClient(engine_url)
    stops = record_protective_stops(engine)
    policy = policy_client.PolicyClient(policy_url, act_timeout=10.0, connect_timeout=5.0, retries=0)
    settings = episode.EpisodeSettings(episode_timeout=config.act_budget_s, judged=True, max_steps=config.max_steps)
    try:
        practice.wait_for_engine(engine, READY_TIMEOUT_S, engine_url)
        if engine_identity is not None:
            readiness = engine.readyz()
            if not readiness.get("ready") or not readiness.get("build"):
                raise RuntimeError("engine /readyz does not report a ready runtime build")
            engine_identity.update({key: readiness[key] for key in ("build", "schema_version", "scorer")})
        practice._wait("policy", practice._policy_ready(policy), READY_TIMEOUT_S)
        if warmup_acts > 0:
            practice.startup_and_warmup(engine, policy, task_id=config.tasks[0], acts=warmup_acts,
                                        ready_timeout=READY_TIMEOUT_S)
        _, results, _ = practice.practice(engine, policy, tasks_filter=config.tasks, seeds=config.seeds,
                                          journal_dir=None, settings=settings,
                                          episode_options=config.episode_options())
    finally:
        engine.close()
        policy.close()
    rows = practice.episode_rows(results)
    for row, result in zip(rows, results):
        row["act_ms"] = [round(float(x), 2) for x in result.act_ms]
        row["policy_seconds"] = round(float(result.policy_seconds), 3)
        row["protective_stop"] = stops.get(result.episode_id)  # {limit, value, step} or None
    return rows


def record_protective_stops(engine: Any) -> dict[str, dict[str, Any]]:
    """Wrap the engine client's /step so the engine's `info.protective_stop` ({limit, value, step}; pack a4979fcf+)
    is kept per episode id; the runner only keeps the end reason."""
    stops: dict[str, dict[str, Any]] = {}
    step = engine.step

    def recording_step(episode_id: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        data = step(episode_id, *args, **kwargs)
        stop = (data.get("info") or {}).get("protective_stop")
        if isinstance(stop, dict):
            stops[episode_id] = dict(stop)
        return data

    engine.step = recording_step
    return stops


def _end_label(row: dict[str, Any]) -> str | None:
    """`protective_stop:<limit>` when the engine said which limit, else the runner's end reason."""
    reason = row.get("end_reason")
    stop = row.get("protective_stop")
    if reason == "protective_stop" and isinstance(stop, dict) and stop.get("limit"):
        return f"protective_stop:{stop['limit']}"
    return reason


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered) + 0.5) - 1))
    return ordered[rank]


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per task and overall: N, completed, completion rate, mean points, mean Q, median steps, limits, clamps, /act."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    by_task["ALL"] = list(rows)
    out: dict[str, dict[str, Any]] = {}
    for task, reps in by_task.items():
        done = [r for r in reps if r["success"]]
        quality = [r["quality"] for r in done if r.get("quality") is not None]  # Q is on completed reps only
        scores = [r["score"] for r in reps if r.get("score") is not None]
        act_ms = [ms for r in reps for ms in r.get("act_ms", [])]
        limits = Counter(r["quality_limit"] for r in reps if r.get("quality_limit"))
        out[task] = {
            "n": len(reps), "completed": len(done), "completion": len(done) / len(reps) if reps else 0.0,
            "mean_points": statistics.fmean(scores) if scores else None,
            "mean_q": statistics.fmean(quality) if quality else None,
            "median_steps": statistics.median(r["steps"] for r in done) if done else None,
            "limits": ", ".join(f"{k} ×{v}" for k, v in limits.most_common(2)) or "–",
            "clamped_reps": sum(1 for r in reps if r.get("clamps")),
            "act_p95_ms": _percentile(act_ms, 95),
            "act_s_max_rep": max((r.get("policy_seconds", 0.0) for r in reps), default=0.0),
            "failures": ", ".join(sorted({r["failure_code"] for r in reps if r.get("failure_code")})) or "–",
            # protective_stop (pack a4979fcf+: safety box, 0.6 m/s flange), act_budget_exceeded, step_limit, ...
            "ended_by": ", ".join(f"{k} ×{v}" for k, v in Counter(
                _end_label(r) for r in reps if r.get("end_reason") not in (None, "done")).most_common(2)) or "–",
        }
    return out


def _fmt(value: Any, spec: str) -> str:
    return "–" if value is None else format(value, spec)


def report_table(summary: dict[str, dict[str, Any]], config: EvalConfig, meta: dict[str, str]) -> str:
    head = (f"profile {config.profile}{' · room ' + config.room if config.room else ''} · seeds "
            f"{_seed_spec(config.seeds)} · /act budget {config.act_budget_s:.0f} s · commit {meta['commit']} · "
            f"weights {meta['weights']} · pack {meta['pack']} · peak memory: n/a (use `practice run --judged`)")
    lines = [head, "",
             "| task | N | completed | mean pts | mean Q | median steps | limited by | clamped reps | /act p95 ms | "
             "max /act s per rep | ended by | failures |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for task, s in summary.items():
        lines.append(
            f"| {task} | {s['n']} | {s['completed']} ({s['completion']:.0%}) | {_fmt(s['mean_points'], '.2f')} | "
            f"{_fmt(s['mean_q'], '.2f')} | {_fmt(s['median_steps'], '.0f')} | {s['limits']} | {s['clamped_reps']} | "
            f"{_fmt(s['act_p95_ms'], '.1f')} | {s['act_s_max_rep']:.1f} | {s['ended_by']} | {s['failures']} |")
    return "\n".join(lines)


def _seed_spec(seeds: list[int]) -> str:
    return f"{seeds[0]}-{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1] + 1)) else ",".join(map(str, seeds))


def results_row(summary: dict[str, dict[str, Any]], config: EvalConfig, meta: dict[str, str], note: str,
                source: str = "eval (local)") -> str:
    """One docs/results.md ledger row (its column order)."""
    s = summary["ALL"]
    tasks = (f"{len(config.tasks)} tasks ({config.profile}{', ' + config.room if config.room else ''}); "
             f"pack {meta['pack']}")
    return (f"| {time.strftime('%a %H:%M')} | {meta['commit']} | {source} | {meta['weights']} | {tasks} | "
            f"{_seed_spec(config.seeds)} | {s['completed']}/{s['n']} | {_fmt(s['mean_q'], '.2f')} | "
            f"{_fmt(s['median_steps'], '.0f')} | {_fmt(s['act_p95_ms'], '.0f')} | n/a | – | {note} |")


def save_run(rows: list[dict[str, Any]], config: EvalConfig, meta: dict[str, str], label: str, *,
             record: bool = False, note: str = "", source: str = "eval (local)",
             extra: dict[str, Any] | None = None) -> Path:
    """Print the report table, save runs/<HHMM>-<label>/{episodes.json,report.md}, optionally append the ledger row."""
    summary = summarize(rows)
    table = report_table(summary, config, meta)
    out_dir = REPO_ROOT / "runs" / f"{time.strftime('%H%M')}-{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"config": config.__dict__, "meta": meta, **(extra or {}), "episodes": rows}
    (out_dir / "episodes.json").write_text(json.dumps(payload))
    (out_dir / "report.md").write_text(table + "\n")
    print(table)
    print(f"\nsaved {out_dir.relative_to(REPO_ROOT)}/episodes.json and report.md")
    if record:
        with RESULTS_MD.open("a") as fh:
            fh.write(results_row(summary, config, meta, note or label, source) + "\n")
        print(f"appended a row to {RESULTS_MD.relative_to(REPO_ROOT)}")
    return out_dir


def _git_commit(*, full: bool = False) -> str:
    flags = [] if full else ["--short"]
    out = subprocess.run(["git", "rev-parse", *flags, "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "policy", "rc_sdk", "manifest.json"],
                           cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return out.stdout.strip() + ("+dirty" if dirty else "")


def _pack_revision() -> str:
    path = PACK_DIR / "PUBLISHED_FROM"
    return path.read_text().strip()[:8] if path.is_file() else "?"


class PolicyServer:
    """Our policy through the SDK server (`python -m rc_sdk`), like the class entry point is served."""

    def __init__(self, weights: Path, python: str = sys.executable, port: int = POLICY_PORT,
                 log_path: Path | None = None, *, source: Path | None = None) -> None:
        # One server per engine: the policy keeps one episode's state at a time (policy/episode.py).
        self.weights, self.python, self.port, self.log_path = weights, python, port, log_path
        self.source = REPO_ROOT if source is None else source
        self.port_file = None if source is None else source / ".policy-port"
        self.proc: subprocess.Popen[bytes] | None = None
        self._log: Any = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> PolicyServer:
        env = {**os.environ, "RC_WEIGHTS_DIR": str(self.weights),
               "PYTHONPATH": os.pathsep.join([str(self.source / "rc_sdk"), str(self.source)])}
        command = [self.python, "-m", "rc_sdk", "--port", str(self.port)]
        if self.port_file is not None:
            command = [self.python, "-c", PINNED_POLICY_SERVER, "--port", "0"]
        if self.log_path is not None:  # many servers in one container: keep their per-request lines out of stdout
            self._log = self.log_path.open("wb")
        try:
            self.proc = subprocess.Popen(command, cwd=self.source, env=env, stdout=self._log,
                                         stderr=subprocess.STDOUT if self._log else None)
            deadline = time.monotonic() + READY_TIMEOUT_S
            while time.monotonic() < deadline:
                self.require_running()
                try:
                    if self.port_file is not None:
                        self.port = int(self.port_file.read_text())
                    with urllib.request.urlopen(f"{self.url}/healthz", timeout=2):
                        self.require_running()
                        return self
                except OSError:
                    time.sleep(0.5)
            raise TimeoutError("policy server not listening")
        except BaseException:
            self.__exit__()
            raise

    def require_running(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError(f"policy server exited with {self.proc.returncode if self.proc else 'no process'}")

    def __exit__(self, *exc: object) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self._log is not None:
            self._log.close()

    def log_tail(self, lines: int = 40) -> str:
        """The server's own output (policy logs, tracebacks) without the per-request access lines."""
        if self.log_path is None or not self.log_path.is_file():
            return ""
        text = self.log_path.read_text(errors="replace").splitlines()
        return "\n".join([line for line in text if not ACCESS_LINE.search(line)][-lines:])


PINNED_POLICY_SERVER = """
from pathlib import Path
from rc_sdk import server

class LocalPolicyServer(server.PolicyServer):
    def server_bind(self):
        self.server_address = ("127.0.0.1", 0)
        super().server_bind()
        port = Path(".policy-port.tmp")
        port.write_text(str(self.server_address[1]))
        port.replace(".policy-port")

server.PolicyServer = LocalPolicyServer
server.main()
"""


def _weights_ref(value: str) -> tuple[str, str]:
    if not re.fullmatch(r"[^/@\s]+/[^/@\s]+@[0-9a-f]{40}", value):
        raise argparse.ArgumentTypeError("use OWNER/REPO@<full 40-character Hugging Face revision>")
    repo, revision = value.split("@")
    return repo, revision


def _local_runtime(engine: dict[str, Any]) -> dict[str, Any]:
    return {
        "engine": engine,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": sorted((dist.metadata["Name"], dist.version) for dist in importlib.metadata.distributions()
                           if dist.metadata["Name"]),
    }


def _snapshot_policy(commit: str, source: Path) -> None:
    command = ["git", "archive", commit, "policy", "rc_sdk", "manifest.json"]
    data = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(source, filter="data")


def _run_pinned_local(engine_url: str, config: EvalConfig, ref: tuple[str, str]
                      ) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    from tools.hf_pull import pull

    commit, pack = _git_commit(full=True), _pack_revision()
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or pack == "?":
        raise SystemExit("--weights-ref requires a clean policy/SDK/manifest and a known contestant pack")
    repo, revision = ref
    engine_identity: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="rc-eval-local-") as directory:
        source = Path(directory) / "source"
        _snapshot_policy(commit, source)
        weights, resolved = pull(repo, revision, out_dir=Path(directory) / "weights")
        if resolved != revision:
            raise RuntimeError(f"expected weights revision {revision}, resolved {resolved}")
        with PolicyServer(weights, source=source) as server:
            rows = run_episodes(engine_url, server.url, config, engine_identity=engine_identity)
            server.require_running()
    runtime = _local_runtime(engine_identity)
    fingerprint = hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest()
    meta = {"commit": commit, "pack": pack, "weights": f"{repo}@{revision}", "image": f"local:{fingerprint}"}
    return rows, meta, {"local_runtime": runtime}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.eval.run_eval", description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", default="http://127.0.0.1:8090")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--policy", default=None, help="a policy server you started (default http://127.0.0.1:8080)")
    src.add_argument("--start-policy", action="store_true", help="start `python -m rc_sdk` locally")
    weights = ap.add_mutually_exclusive_group()
    weights.add_argument("--weights", type=Path, help="weights dir for --start-policy (the /weights layout)")
    weights.add_argument("--weights-ref", type=_weights_ref,
                         help="pull OWNER/REPO@FULL_SHA with --start-policy and record comparable provenance")
    ap.add_argument("--policy-python", default=sys.executable)
    ap.add_argument("--tasks", required=True, help="comma-separated task ids")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--profile", choices=("public", "eval"), default="public")
    ap.add_argument("--room", default=None, help="e.g. real_cell (not with --profile eval)")
    ap.add_argument("--act-budget", type=float, default=ACT_BUDGET_S)
    ap.add_argument("--max-steps", type=int, default=None, help="short runs only (judged: 1,200)")
    ap.add_argument("--label", default="eval")
    ap.add_argument("--record", action="store_true", help="append a row to docs/results.md")
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)
    if args.room and args.profile == "eval":
        ap.error("the engine refuses options.room with the eval profile")
    if args.start_policy and args.weights is None and args.weights_ref is None:
        ap.error("--start-policy needs --weights or --weights-ref")
    if args.weights_ref and (not args.start_policy or args.policy_python != sys.executable):
        ap.error("--weights-ref requires --start-policy using this interpreter (omit --policy-python)")

    practice = _runner()[0]
    config = EvalConfig(tasks=[t for t in args.tasks.split(",") if t], seeds=practice.parse_seeds(args.seeds),
                        profile=args.profile, room=args.room, act_budget_s=args.act_budget, max_steps=args.max_steps)
    meta = {"commit": _git_commit(), "pack": _pack_revision(),
            "weights": args.weights.name if args.weights else (args.policy or "running server")}
    extra = None
    if args.weights_ref:
        rows, meta, extra = _run_pinned_local(args.engine, config, args.weights_ref)
    elif args.start_policy:
        with PolicyServer(args.weights, args.policy_python) as server:
            rows = run_episodes(args.engine, server.url, config)
    else:
        rows = run_episodes(args.engine, args.policy or f"http://127.0.0.1:{POLICY_PORT}", config)

    save_run(rows, config, meta, args.label, record=args.record, note=args.note, extra=extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
