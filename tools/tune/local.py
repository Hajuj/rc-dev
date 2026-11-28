"""Run B32 on a team PC using one process per CPU worker."""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from multiprocessing import get_context
from pathlib import Path

from tools.tune.rollout import evaluate
from tools.tune.search import SearchSpec, tune


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = SearchSpec()
    for f in fields(defaults):
        value = getattr(defaults, f.name)
        parser.add_argument("--" + f.name.replace("_", "-"), type=type(value), default=value)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = SearchSpec(**{f.name: getattr(args, f.name) for f in fields(defaults)})
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONUTF8"] = "1"  # spawned workers read UTF-8 pack files on Windows locales
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        tune(spec, lambda jobs: pool.map(evaluate, jobs), args.out, backend="local")


if __name__ == "__main__":
    main()
