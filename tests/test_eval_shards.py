"""B22: task lists, seed specs, shards and judged-image pins for the Modal eval (tools/eval/shards.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

from tools.eval.shards import (PUBLIC_TASKS, by_task, default_tasks, judged_pins, lanes, parse_seeds, resolve_tasks,
                               shard_jobs, validate_rollout_device)


def test_default_tasks_are_public_then_every_extra_task() -> None:
    tasks = default_tasks()
    assert tuple(tasks[:2]) == PUBLIC_TASKS
    extra = sorted(p.stem for p in (Path(__file__).resolve().parents[1] / "tools" / "tasks_extra").glob("*.json"))
    assert tasks[2:] == extra and len(extra) >= 20
    assert resolve_tasks("default") == tasks
    assert resolve_tasks("public,bolt_to_tray,ex_x") == [*PUBLIC_TASKS, "ex_x"]
    assert resolve_tasks("extra") == extra
    with pytest.raises(ValueError):
        resolve_tasks(" , ")


def test_learned_camera_requires_cuda_but_privileged_requires_cpu() -> None:
    validate_rollout_device("v13-learned", privileged=False, gpu=True, pairs=1)
    with pytest.raises(SystemExit, match="CUDA GPU"):
        validate_rollout_device("v13-learned", privileged=False, gpu=False, pairs=1)
    with pytest.raises(SystemExit, match="one policy per GPU"):
        validate_rollout_device("v13-learned", privileged=False, gpu=True, pairs=2)
    validate_rollout_device("v13-learned", privileged=True, gpu=False, pairs=4)
    with pytest.raises(SystemExit, match="RC_ENGINE_GPU=none"):
        validate_rollout_device("v13-learned", privileged=True, gpu=True, pairs=1)


@pytest.mark.parametrize("spec, seeds", [("0-3", [0, 1, 2, 3]), ("5", [5]), ("0-1,10-11,1", [0, 1, 10, 11]),
                                         ("9,2", [9, 2])])
def test_parse_seeds(spec: str, seeds: list[int]) -> None:
    assert parse_seeds(spec) == seeds


@pytest.mark.parametrize("spec", ["", "3-1", "-1", "a"])
def test_parse_seeds_rejects(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_seeds(spec)


def test_every_job_lands_in_exactly_one_shard_and_lane() -> None:
    tasks, seeds = ["a", "b", "c"], [0, 1, 2, 3, 4]
    shards = shard_jobs(tasks, seeds, shard_size=4)
    assert [len(s) for s in shards] == [4, 4, 4, 3]
    dealt = [job for shard in shards for lane in lanes(shard, 3) for job in lane]
    assert sorted(dealt) == sorted((t, s) for t in tasks for s in seeds)
    assert lanes([("a", 0)], 4) == [[("a", 0)]]
    with pytest.raises(ValueError):
        shard_jobs(tasks, seeds, 0)


def test_by_task_groups_consecutive_jobs() -> None:
    assert by_task([("a", 0), ("a", 2), ("b", 1), ("a", 4)]) == [("a", [0, 2]), ("b", [1]), ("a", [4])]


def test_judged_pins_read_the_lock(tmp_path: Path) -> None:
    lock = tmp_path / "requirements.txt"
    lock.write_text("# comment\nnumpy==2.2.6 \\\n    --hash=sha256:abc\nhuggingface-hub==1.33.0 ; python_version>'3'\n"
                    "Pillow==13.0.0\n")
    assert judged_pins(lock, ("numpy", "huggingface-hub", "pillow")) == [
        "numpy==2.2.6", "huggingface-hub==1.33.0", "pillow==13.0.0"]
    with pytest.raises(ValueError, match="torch"):
        judged_pins(lock, ("torch",))


def test_judged_pins_cover_the_policy_packages() -> None:
    lock = Path(__file__).resolve().parents[1] / "pack" / "runtime" / "locks" / "requirements.amd64.txt"
    if not lock.is_file():
        pytest.skip("pack/ not unzipped")
    names = ("numpy", "scipy", "mujoco", "opencv-contrib-python-headless", "pillow", "torch", "safetensors", "mink",
             "daqp", "qpsolvers", "httpx", "huggingface-hub")
    pins = judged_pins(lock, names)
    assert len(pins) == len(names) and "mujoco==4.0.1" in pins


def test_planned_cost_ceiling() -> None:
    from tools.eval.shards import planned_cost_usd

    assert planned_cost_usd(186) == 2.23  # one gate arm: 31 tasks x 3 seeds x 2 profiles / 2
    assert planned_cost_usd(1860) == 22.32  # the 16:41 scaled camera sweep
    assert planned_cost_usd(0) == 0.0


def test_protective_stop_details_are_kept_per_episode() -> None:
    from tools.eval.run_eval import _end_label, record_protective_stops, summarize

    class Engine:
        def step(self, episode_id: str, step: int, action: object, **_: object) -> dict:
            stop = {"limit": "speed:tcp", "value": 0.71, "step": 3} if step == 3 else None
            return {"observation": {}, "done": stop is not None, "info": {"protective_stop": stop} if stop else {}}

    engine = Engine()
    stops = record_protective_stops(engine)
    for k in range(4):
        engine.step("ep1", k, None)
    engine.step("ep2", 0, None)
    assert stops == {"ep1": {"limit": "speed:tcp", "value": 0.71, "step": 3}}
    rows = [{"task": "a", "seed": 0, "success": False, "score": 1.0, "steps": 3, "end_reason": "protective_stop",
             "protective_stop": stops["ep1"]},
            {"task": "a", "seed": 1, "success": False, "score": 0.0, "steps": 1200, "end_reason": "step_limit",
             "protective_stop": None}]
    assert _end_label(rows[0]) == "protective_stop:speed:tcp"
    assert summarize(rows)["a"]["ended_by"] == "protective_stop:speed:tcp ×1, step_limit ×1"


def test_eval_image_installs_every_package_the_policy_imports() -> None:
    """A learned reader whose package is missing silently falls back in the eval image (torchvision, 21:25)."""
    import ast
    import sys

    from tools.eval.shards import IMPORT_PACKAGES, POLICY_PACKAGES, REPO_ROOT

    local = {"policy", "rc_sdk"}
    imported: set[str] = set()
    for root in ("policy", "rc_sdk"):
        for path in (REPO_ROOT / root).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    imported.add(node.module.split(".")[0])
    third_party = imported - local - set(sys.stdlib_module_names)
    missing = {IMPORT_PACKAGES.get(name, name) for name in third_party} - set(POLICY_PACKAGES)
    assert not missing, f"policy/ imports packages the eval image does not install: {sorted(missing)}"
