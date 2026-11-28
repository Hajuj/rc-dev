"""Policy-only latency with the starter's six recorded 640x360 JPEGs.

Run RC_LATENCY_FULL=1 pytest -q -s tests/test_latency.py for a 1,200-step
replay. This repeats a fixed observation, not a simulator rollout, and
excludes request transport and JPEG fixture I/O.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import statistics
from pathlib import Path
from time import perf_counter

import pytest

from scripts.selftest import EXAMPLE_ENTRY, local_check_action, sample_observation, write_example_weights

ROOT = Path(__file__).resolve().parents[1]
TEAM_ENTRY = "policy.entry:TeamPolicy"
REPETITION_STEPS = 1_200
ACT_BUDGET_S = 60.0  # EngineExchange “Run rules · v7”, per repetition.
# Allow an occasional expensive planning call up to 1% of the budget. The
# projected total below enforces the cumulative limit even with these spikes.
MAX_ACT_P95_S = ACT_BUDGET_S / 100
# Internal startup guard (not the judge's load deadline): allow one repetition's
# act budget per load, bounding the cost of the six judged starts to six minutes.
MAX_LOAD_S = ACT_BUDGET_S
SMOKE_STEPS = 64
SMOKE_STARTS = 3
FULL_STARTS = 10


def _entry_points() -> tuple[str, ...]:
    requested = os.environ.get("RC_LATENCY_ENTRY_POINT")
    if requested:
        return (requested,)
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    submitted = manifest["entry_point"]
    entries = [submitted]
    if submitted == EXAMPLE_ENTRY and importlib.util.find_spec("policy.entry") is not None:
        if hasattr(importlib.import_module("policy.entry"), "TeamPolicy"):
            entries.insert(0, TEAM_ENTRY)
    return tuple(dict.fromkeys([*entries, EXAMPLE_ENTRY]))


def test_explicit_latency_entry_overrides_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = "policy.learned.act_sean:SeanACTPolicy"
    monkeypatch.setenv("RC_LATENCY_ENTRY_POINT", entry)
    assert _entry_points() == (entry,)


def _p95(samples: list[float]) -> float:
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1]


def _report(label: str, samples: list[float]) -> None:
    print(f"{label} N={len(samples)}: p50={statistics.median(samples) * 1e3:.3f} ms "
          f"p95={_p95(samples) * 1e3:.3f} ms max={max(samples) * 1e3:.3f} ms")


@pytest.mark.parametrize("entry", _entry_points(), ids=str)
def test_policy_latency(entry: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module, name = entry.split(":")
    if module == "policy.learned.act_sean":
        pytest.importorskip("torch")
    if entry == EXAMPLE_ENTRY:
        for dependency in ("torch", "safetensors"):
            if importlib.util.find_spec(dependency) is None:
                pytest.skip(f"starter baseline needs {dependency}")
        write_example_weights(tmp_path)
        monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    elif "RC_WEIGHTS_DIR" not in os.environ:
        monkeypatch.setenv("RC_WEIGHTS_DIR", str(tmp_path))
    policy = getattr(importlib.import_module(module), name)()
    obs = sample_observation()
    full = os.environ.get("RC_LATENCY_FULL") == "1"
    step_limit = REPETITION_STEPS if full else SMOKE_STEPS
    starts = FULL_STARTS if full else SMOKE_STARTS

    start = perf_counter()
    policy.load()
    load_s = perf_counter() - start

    def call(episode_id: str, step: int) -> tuple[float, int]:
        request = dict(obs, episode_id=episode_id, step=step)
        before = perf_counter()
        action = policy.act(request)
        elapsed = perf_counter() - before
        assert not local_check_action(action)
        count = len(action["actions"]) if action["type"] == "action_chunk" else 1
        return elapsed, count

    first_s = [call(f"latency-start-{i}", 0)[0] for i in range(starts - 1)]
    episode_id = "latency-replay"
    elapsed, step = call(episode_id, 0)
    first_s.append(elapsed)
    first_steps = step
    steady_s = []
    while step < step_limit:
        elapsed, count = call(episode_id, step)
        steady_s.append(elapsed)
        step = min(step + count, step_limit)

    # Extrapolate steady time per control step, counting each chunk once and
    # charging one step-0 call at its p95. Also report the actual replay time.
    projected_s = _p95(first_s) + (REPETITION_STEPS - first_steps) * sum(steady_s) / (step - first_steps)
    print(f"\n{entry}: load+warmup={load_s:.3f} s, replay={first_s[-1] + sum(steady_s):.3f} s "
          f"over {step_limit} steps, projected {REPETITION_STEPS}-step act={projected_s:.3f} s")
    _report("step 0 act", first_s)
    _report("steady act", steady_s)
    _report("all replay act", [first_s[-1], *steady_s])

    assert load_s < MAX_LOAD_S, f"load+warmup {load_s:.3f} s exceeds {MAX_LOAD_S:.1f} s"
    assert _p95(steady_s) < MAX_ACT_P95_S, f"steady act p95 exceeds {MAX_ACT_P95_S * 1e3:.1f} ms"
    assert projected_s < ACT_BUDGET_S, f"projected act {projected_s:.3f} s exceeds {ACT_BUDGET_S:.1f} s"
