"""Worker adapter for the render-off privileged expert."""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from policy.config import ControllerParams
from tools.eval.packs import REPO_ROOT, build_task_packs
from tools.tune.cem import Scenario

if TYPE_CHECKING:
    from tools.expert.expert import EpisodeResult


BATCH_SIZE = 8
PROFILE = "eval"
VENUE_REVISION = "f864e36a"


@dataclass(frozen=True)
class Job:
    params: ControllerParams
    scenarios: tuple[Scenario, ...]


@dataclass(frozen=True)
class Batch:
    rows: list[EpisodeResult]
    seconds: float


def pack_dir() -> Path:
    return Path(os.environ.get("RC_PACK_DIR", REPO_ROOT / "pack"))


def venue_revision() -> str:
    stamp = pack_dir() / "PUBLISHED_FROM"
    revision = stamp.read_text(encoding="utf-8").strip() if stamp.is_file() else ""
    if not revision.startswith(VENUE_REVISION):
        raise ValueError(f"{stamp} must identify the venue pack ({VENUE_REVISION}...), got {revision!r}")
    return revision


@cache
def _catalog():
    load_packs = importlib.import_module("rc_engine.packs").load_packs
    catalog = importlib.import_module("rc_engine.tasks").builtin_catalog()
    with TemporaryDirectory(prefix="rc-tune-packs-") as tmp:
        load_packs(build_task_packs(tmp), catalog)
    return catalog


def evaluate(job: Job) -> Batch:
    started = perf_counter()
    from policy.controller import Controller
    from tools.expert.expert import run_episode

    controller = Controller(params=job.params)
    task = job.scenarios[0].task
    env = _catalog().make(task)
    env.profile = PROFILE
    try:
        rows = [run_episode(task, case.seed, controller, env_factory=lambda _: env)
                for case in job.scenarios]
    finally:
        env.close()
    return Batch(rows, perf_counter() - started)
