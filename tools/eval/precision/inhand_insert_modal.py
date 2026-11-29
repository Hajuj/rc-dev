"""Modal runner for `inhand_insert_eval` on the same engine/policy stack as tools.eval.modal_eval.

    modal run -m tools.eval.precision.inhand_insert_modal --revision <sha> \
        --weights-repo rc-policy-weights-inhand --tasks ex_bolt_m16_to_hole,... --seeds 0-4 --profile eval
"""
from __future__ import annotations

import time
from pathlib import Path

try:
    import modal
except ImportError as exc:  # dev-only: Modal is not in the judged image, which scans every .py
    raise SystemExit("this dev tool needs the Modal client: pip install modal") from exc

from tools.eval.modal_eval import GPUS, MAX_CONTAINERS, eval_image
from tools.run_meta import app_tags

app = modal.App("rc-inhand-insert-eval", tags=app_tags("rc-inhand-insert-eval"))


@app.function(image=eval_image, gpu=GPUS, cpu=8.0, memory=32768, timeout=3600,
              max_containers=MAX_CONTAINERS, secrets=[modal.Secret.from_name("huggingface")], include_source=False)
def run_shard(jobs: list[tuple[str, int]], weights_repo: str, revision: str, profile: str, room: str) -> dict:
    import os

    from tools.eval.modal_engine import EngineProcesses
    from tools.eval.packs import build_task_packs
    from tools.eval.precision.inhand_insert_eval import install_capture_wrapper, run_episode
    from tools.hf_pull import pull

    weights, sha = pull(weights_repo, revision, out_dir="/tmp/weights-inhand-eval")
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    install_capture_wrapper()
    import sys

    sys.path.insert(0, "/root/rc_sdk")  # modal_eval mounts the rc_sdk project directory, not its inner package
    from policy.learned.scene_policy import ScenePolicy

    policy = ScenePolicy()
    policy.load()
    packs = build_task_packs("/tmp/rc-inhand-packs")
    rows, errors = [], []
    with EngineProcesses(1, extra_args=("--task-packs", str(packs)), log_dir=Path("/tmp"),
                         restarts=1) as engines:
        url = engines.urls[0]
        for task, seed in jobs:
            try:
                rows.append(run_episode(url, task, seed, profile, room or None, policy, policy.kin))
            except BaseException as exc:  # noqa: BLE001
                errors.append(f"{task} s{seed}: {exc!r}"[:500])
    return {"rows": rows, "errors": errors, "weights_sha": sha}


@app.local_entrypoint()
def main(revision: str, weights_repo: str = "rc-policy-weights-inhand", tasks: str = "ex_bolt_m16_to_hole",
         seeds: str = "0-4", profile: str = "eval", room: str = "", shard_size: int = 4,
         out: str = "runs/inhand-insert") -> None:
    import json

    from tools.eval.precision.inhand_insert_eval import write_report
    from tools.eval.shards import parse_seeds
    from tools.hf_pull import resolve_repo_id

    started = time.perf_counter()
    seed_list = parse_seeds(seeds)
    all_jobs = [(task, seed) for task in tasks.split(",") for seed in seed_list]
    shards = [all_jobs[i:i + shard_size] for i in range(0, len(all_jobs), shard_size)]
    repo = resolve_repo_id(weights_repo)
    results = list(run_shard.starmap([(part, repo, revision, profile, room) for part in shards]))
    rows = [row for result in results for row in result["rows"]]
    rows.sort(key=lambda r: (r["task"], r["seed"]))
    errors = [err for result in results for err in result["errors"]]
    print(f"{len(rows)}/{len(all_jobs)} captured in {time.perf_counter() - started:.0f} s", flush=True)
    for err in errors:
        print("ERROR", err, flush=True)
    text = write_report(rows, Path(out))
    print(text, flush=True)
    (Path(out) / "errors.json").write_text(json.dumps(errors, indent=1) + "\n")
