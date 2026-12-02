import json
import sys
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from tools.train.flux.modal_bench import (
    CAMERAS,
    RGB_SHAPE,
    benchmark_staged_compile,
    copy_compile_cache,
    copy_offline_weights,
    decode_jpegs,
    droid_observation,
    encode_jpegs,
    estimate_act_seconds,
    load_offline_frames,
)
from tools.train.flux import continue_lora, modal_lora
from tools.train.flux.modal_lora import (
    B23, DATASET, DATASET_REV, HORIZON, PACK, approved_sources, b23_trajectories, cache_source_index,
    check_holdout_split, latent_frame_indices, latest_checkpoint_step, publish_adapter, select_b23_rows,
    validate_cache_windows, validate_run, window_starts,
)


@pytest.fixture
def sample():
    return {
        "observation.state": np.array([-3, -1, -2, -1.3, 1.5, 6.9, 0.25], dtype=np.float32),
        "task": "Put the bolt in the tray.",
        **{f"observation.images.{view}": np.full(RGB_SHAPE, i / 4, dtype=np.float32)
           for i, view in enumerate(CAMERAS)},
    }


def test_droid_observation_keeps_ur_joint_order_and_camera_identity(sample):
    batch = droid_observation(sample)
    np.testing.assert_array_equal(batch["state"][0, :6], sample["observation.state"][:6])
    np.testing.assert_array_equal(batch["state"][0, 6:], [0, 0.75])
    assert batch["task"] == [sample["task"]]
    for view in CAMERAS:
        np.testing.assert_array_equal(batch[f"images.{view}"], sample[f"observation.images.{view}"][None])


@pytest.mark.parametrize("staged_license", [False, True])
def test_publish_adapter_preserves_provenance_without_shipping_the_optimizer(tmp_path, monkeypatch, staged_license):
    from tools import hf_push

    checkpoint = tmp_path / "step-0025"
    checkpoint.mkdir()
    (checkpoint / "adapter_and_head.safetensors").write_bytes(b"adapter")
    (checkpoint / "optimizer.pt").write_bytes(b"optimizer")
    (checkpoint / "run.json").write_text(json.dumps({"step": 25, "config": {}, "training_sources": {"real_done": [0]}}))
    (tmp_path / "LICENSE.md").write_text("license")
    monkeypatch.setattr(modal_lora, "WEIGHTS_ROOT", tmp_path if staged_license else tmp_path / "not-staged")

    def license_file(repo, name, revision):
        assert not staged_license
        assert repo == "black-forest-labs/flux-3-action-droid"
        assert len(revision) == 40
        return tmp_path / name

    def push(kind, folder, repo, *, message, board):
        assert (kind, repo, board) == ("model", "adapter-test", False)
        assert hf_push.check_model_folder(folder).errors == []
        assert not (folder / "optimizer.pt").exists()
        assert (folder / "LICENSE.md").read_text() == "license"
        notice = (folder / "NOTICE").read_text()
        assert "Copyright Black Forest Labs Inc." in notice
        assert "JobSeekers modified the FLUX Model" in notice
        assert "not a standalone" in (folder / "README.md").read_text()
        assert json.loads((folder / "run.json").read_text())["training_sources"] == {"real_done": [0]}
        assert json.loads((folder / "config.json").read_text())["text_encoder_id"] == "/weights/bf16/text_encoder"
        return SimpleNamespace(url="url", sha="sha", files=7, total_bytes=100)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=license_file))
    monkeypatch.setattr(hf_push, "push", push)
    assert publish_adapter(checkpoint, "adapter-test")["revision"] == "sha"


def test_droid_observation_rejects_non_model_frame_shape(sample):
    sample["observation.images.wrist"] = np.zeros((360, 640, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="wrist"):
        droid_observation(sample)


def test_jpeg_round_trip_preserves_three_rgb_inputs(sample):
    batch = droid_observation(sample)
    decoded = decode_jpegs(encode_jpegs(batch))
    assert set(decoded) == {f"images.{view}" for view in CAMERAS}
    for key, image in decoded.items():
        assert image.shape == (1, *RGB_SHAPE)
        np.testing.assert_allclose(image, batch[key], atol=1 / 255)


def test_act_estimate_distinguishes_open_loop_and_legal_chunks():
    latency = {"p50_ms": 750.0, "p95_ms": 1000.0}
    stats = estimate_act_seconds({16: latency, 32: latency}, {"p50_ms": 5.0, "p95_ms": 10.0})
    assert stats[16]["calls_per_rep"] == 75
    assert stats[16]["runner_chunk_legal"]
    assert stats[16]["p95_s"] == pytest.approx(75.75)
    assert stats[16]["p95_within_pack_budget"] and not stats[16]["p95_within_team_target"]
    assert stats[32]["calls_per_rep"] == 38
    assert not stats[32]["runner_chunk_legal"]
    assert stats[32]["p50_s"] == pytest.approx(28.69)


def test_lora_requires_pin_and_explicit_done_episode_lists():
    manifest = {
        "b20_pack_revision": PACK,
        "b20_repo": "team/expert",
        "b20_revision": "d" * 40,
        "b20_done": [7],
        "real_done": [3],
    }
    assert approved_sources(manifest) == [("team/expert", "d" * 40, [7]), (DATASET, DATASET_REV, [3])]
    with pytest.raises(ValueError, match="regenerated"):
        approved_sources({**manifest, "b20_pack_revision": "f864e36a"})
    with pytest.raises(ValueError, match="successful"):
        approved_sources({**manifest, "real_done": []})


def test_lora_windows_never_include_another_episode():
    ids = [7] * (HORIZON + 2) + [8] * HORIZON + [9] * (HORIZON + 1)
    assert window_starts(ids, [7, 8, 9]) == [0, 1, 2 * HORIZON + 2]
    with pytest.raises(ValueError, match="approved"):
        window_starts(ids, [7, 9])


def test_b23_train_and_holdout_are_disjoint_and_interleaved_by_task():
    rows = [
        {"task": task, "profile": "public", "seed": seed, "steps": 40, "success": True,
         "protective_stop": None, "file": f"episodes/{task}__public__{seed}.npz"}
        for task in ("bolt", "nut") for seed in range(12)
    ]
    train = select_b23_rows(rows, "train", 20)
    holdout = select_b23_rows(rows, "holdout", 10)
    assert [row["task"] for row in train[:4]] == ["bolt", "nut", "bolt", "nut"]
    assert {(row["task"], row["seed"]) for row in train}.isdisjoint(
        (row["task"], row["seed"]) for row in holdout)
    assert {row["seed"] for row in holdout} == {0, 10}


def test_b23_seed_partition_is_global_when_groups_have_different_eligible_seeds():
    rows = [
        {"task": task, "profile": "public", "seed": seed, "steps": steps, "success": True,
         "protective_stop": None, "file": f"episodes/{task}__public__{seed}.npz"}
        for task, seed, steps in (("bolt", 0, 40), ("bolt", 1, 40), ("nut", 0, HORIZON),
                                  ("nut", 1, 40), ("nut", 2, 40))
    ]
    train = select_b23_rows(rows, "train", 8)
    holdout = select_b23_rows(rows, "holdout", 8)
    assert {row["seed"] for row in train} == {1, 2}
    assert {row["seed"] for row in holdout} == {0}
    assert select_b23_rows(rows, "holdout", 8, exclude_seeds=[0]) == []


def test_holdout_rejects_shared_b23_seeds_even_when_episode_files_differ():
    manifest = {"b23_revision": "d" * 40}
    training = {"manifest": manifest, "b23_files": ["episodes/bolt__public__1011.npz"]}
    holdout = {"manifest": manifest, "b23_files": ["episodes/nut__eval__1011.npz"], "b23_seeds": [1011]}
    with pytest.raises(ValueError, match="overlap"):
        check_holdout_split(training, holdout)
    check_holdout_split(training, {**holdout, "b23_seeds": [1012],
                                   "b23_files": ["episodes/nut__eval__1012.npz"]})


@pytest.mark.parametrize(("checkpoint_steps", "requested_steps", "evaluated_steps"), [
    ([25, 50], [25, 50], [25, 50]),
    ([25, 50], [], [50]),
    ([25], [], [25]),
])
def test_holdout_uses_each_checkpoints_saved_normalization_on_the_same_cache(
    tmp_path, monkeypatch, checkpoint_steps, requested_steps, evaluated_steps,
):
    revision = {"b23_revision": "d" * 40}
    training, holdout, run = [tmp_path / name for name in ("train", "holdout", "run")]
    for path in (training, holdout, run):
        path.mkdir()
    (training / "cache.json").write_text(json.dumps({"manifest": revision, "b23_files": [],
                                                     "stats": {"old": True}}))
    (holdout / "cache.json").write_text(json.dumps({"manifest": {**revision, "b23_split": "holdout"},
                                                   "b23_files": [], "windows": 1}))
    stats_by_step = {step: {"state_normalization": {"q01": [step]}, "action_normalization": None}
                     for step in checkpoint_steps}
    for step, stats in stats_by_step.items():
        path = run / f"step-{step:04d}"
        path.mkdir()
        (path / "run.json").write_text(json.dumps({"config": stats, "cache_id": "train"}))

    seen_stats, seen_windows = [], []

    class Policy:
        def eval(self):
            pass

        def __call__(self, _, *, prepared):
            return prepared, None

    def build(stats, seed, *, cached):
        seen_stats.append(stats)
        return Policy(), []

    def load_window(_, path):
        seen_windows.append(path)
        return 1.0

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        manual_seed=lambda _: None, inference_mode=nullcontext, autocast=lambda *_, **__: nullcontext(),
        bfloat16=None, isfinite=lambda value: SimpleNamespace(item=lambda: np.isfinite(value)),
    ))
    monkeypatch.setattr(modal_lora, "LATENT_CACHE", tmp_path)
    monkeypatch.setattr(modal_lora, "build_policy", build)
    monkeypatch.setattr(modal_lora, "load_adapter", lambda *_: None)
    monkeypatch.setattr(modal_lora, "cached_window", load_window)

    scores = modal_lora.evaluate_holdout(run, holdout, requested_steps, 42)
    assert [score["step"] for score in scores] == evaluated_steps
    assert seen_stats == [score["normalization"] for score in scores] == [stats_by_step[s] for s in evaluated_steps]
    assert seen_windows == [holdout / "00000.safetensors"] * len(evaluated_steps)


def test_b23_maps_observed_joints_to_state_and_next_targets_to_actions():
    steps = 4
    joints = np.arange(steps * 6, dtype=np.float32).reshape(steps, 6)
    commands = np.array([0.25, 0.70, 0.30, 0.90], dtype=np.float32)
    shard = {"joint_pos": joints, "target": joints + 0.1,
             "gripper": np.ones(steps, dtype=np.float32), "action_gripper": commands,
             "prev_gripper": np.r_[1, commands[:-1]]}
    trajectories = b23_trajectories(shard, steps)
    np.testing.assert_array_equal(trajectories["observation.state"][:, :6], joints[:-1])
    np.testing.assert_array_equal(trajectories["action"][:, :6], shard["target"][1:])
    np.testing.assert_array_equal(trajectories["action"][:, 6], commands[:-1])
    with pytest.raises(ValueError, match="aligned"):
        b23_trajectories({**shard, "prev_gripper": commands}, steps)


def test_b23_manifest_pins_the_revision_and_never_trains_on_holdout():
    manifest = {"real_done": [0], "b23_pack_revision": PACK, "b23_revision": "d" * 40, "b23_episodes": 32}
    assert approved_sources(manifest) == [(B23, "d" * 40, {"split": "train", "limit": 32}),
                                          (DATASET, DATASET_REV, [0])]
    with pytest.raises(ValueError, match="pinned"):
        approved_sources({**manifest, "b23_revision": "main"})
    with pytest.raises(ValueError, match="seed exclusions"):
        approved_sources({**manifest, "b23_exclude_seeds": [1]})
    with pytest.raises(ValueError, match="approval"):
        validate_run({**manifest, "b23_only": True, "b23_split": "holdout"}, "test", 25, "mohamad-go")


def test_offline_copy_is_self_contained_and_excludes_hub_metadata(tmp_path):
    source, target = tmp_path / "source", tmp_path / "weights"
    source.mkdir()
    blob = tmp_path / "blob"
    blob.write_text("weights")
    (source / "model.safetensors").symlink_to(blob)
    (source / ".cache").mkdir()
    copy_offline_weights(source, target)
    blob.unlink()
    assert (target / "model.safetensors").read_text() == "weights"
    assert not (target / "model.safetensors").is_symlink() and not (target / ".cache").exists()


def test_offline_frame_fixture_checks_episode_and_retains_batch_dimensions(tmp_path):
    (tmp_path / "frames.json").write_text(json.dumps({"episode": 2, "sample_indices": [0, 5]}))
    np.savez(tmp_path / "frames.npz", state=np.arange(16).reshape(2, 8), task=["first", "second"])
    observations, _ = load_offline_frames(tmp_path, 2, 2)
    assert observations[1]["task"] == ["second"]
    assert observations[1]["state"].shape == (1, 8)
    assert observations[0]["state"].base is observations[1]["state"].base
    with pytest.raises(ValueError, match="requested"):
        load_offline_frames(tmp_path, 0, 2)


def test_organiser_only_lora_is_limited_to_the_approved_pilot():
    manifest = {"real_done": [0, 3]}
    assert validate_run(manifest, "pilot", 25, "mohamad-go") == [(DATASET, DATASET_REV, [0, 3])]
    with pytest.raises(ValueError, match="25 updates"):
        validate_run(manifest, "pilot", 26, "mohamad-go")
    with pytest.raises(ValueError, match="approval"):
        validate_run(manifest, "pilot", 25, "")


def test_b23_resume_can_target_beyond_the_completed_gate():
    manifest = {"b23_only": True, "b23_pack_revision": PACK, "b23_revision": "d" * 40, "b23_episodes": 32}
    assert validate_run(manifest, "gate", 500, "mohamad-go", resume=400) == approved_sources(manifest)
    for resume in (0, 399):
        with pytest.raises(ValueError, match="400 updates"):
            validate_run(manifest, "gate", 500, "mohamad-go", resume=resume)
    with pytest.raises(ValueError, match="below the target"):
        validate_run(manifest, "gate", 400, "mohamad-go", resume=400)


def test_detached_resume_forks_exact_checkpoint_within_phase_budget(tmp_path):
    source = tmp_path / "old" / "step-4900"
    source.mkdir(parents=True)
    (source / "run.json").write_text('{"step": 4900}')
    for file in ("adapter_and_head.safetensors", "optimizer.pt", "rng.pt"):
        (source / file).write_bytes(file.encode())
    modal_lora.fork_checkpoint(tmp_path, "old", "new", 4900)
    assert {p.name: p.read_bytes() for p in source.iterdir()} == {
        p.name: p.read_bytes() for p in (tmp_path / "new" / "step-4900").iterdir()
    }
    with pytest.raises(FileExistsError):
        modal_lora.fork_checkpoint(tmp_path, "old", "new", 4900)
    seconds, reserve = modal_lora.detached_timing(150, 27, 21, 3)
    assert seconds > modal_lora.MAX_SEGMENT_SECONDS
    assert reserve <= 99
    with pytest.raises(ValueError, match="headroom"):
        modal_lora.detached_timing(150, 148, 0, 3)


def test_waypoint_summary_pairs_seeds_and_rejects_unsafe_hybrid():
    from tools.train.flux.waypoint_eval import summarize

    tasks = ("bolt_to_tray", "bolt_and_nut_to_fixture")
    scripted = [dict(task=task, seed=seed, success=True, score=80., end_reason=None,
                     force_steps_ge_150_n=0, safety_peaks={"tcp_force_n": 60.})
                for task in tasks for seed in range(10)]
    hybrid = [dict(row, score=82., learned_actions_emitted=4) for row in reversed(scripted)]
    result = summarize({"scripted": scripted, "hybrid": hybrid}, tasks)
    assert result["ci95"] == [2., 2.]
    assert result["public_sim_gate_pass"]
    hybrid[0]["force_steps_ge_150_n"] = 1
    assert not summarize({"scripted": scripted, "hybrid": hybrid}, tasks)["public_sim_gate_pass"]
    with pytest.raises(ValueError, match="exactly one"):
        summarize({"scripted": scripted, "hybrid": hybrid[:-1]}, tasks)


def test_manual_waypoint_phase_cap_counts_detached_and_rollout_reserves(tmp_path, monkeypatch):
    from datetime import datetime

    from tools.train.flux import contact_continuation as contact, waypoint_eval

    started = datetime.fromisoformat("2026-11-28T19:59:00+00:00")
    app = {"app_id": "ap-detached", "description": "rc-b28-flux-lora", "state": "ephemeral (detached)"}
    billing = [dict(description=app["description"], object_id="ap-settled", cost="50")]
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: [app] if entry == "app" else billing)
    contact.record_detached_reserve(tmp_path, "ap-detached", 97.)
    waypoint_eval.check_rollout_budget(tmp_path, started.date(), started, 0., 150.)
    (tmp_path / "b28-contact-rollout-other.log").touch()
    with pytest.raises(RuntimeError, match="commitments=\\$100.00, rollout=\\$3.00"):
        waypoint_eval.check_rollout_budget(tmp_path, started.date(), started, 0., 150.)


def test_manual_waypoint_passes_verified_zero_charge_ids_to_phase_budget(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from tools.train.flux import contact_continuation as contact, waypoint_eval

    started = datetime.fromisoformat("2026-11-28T19:59:00+00:00")
    app = dict(app_id="ap-zero", description="rc-b28-flux-lora", state="ephemeral (detached)")
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: [app] if entry == "app" else [])
    contact.record_detached_reserve(tmp_path, "ap-zero", 99.)

    def check(**kwargs):
        waypoint_eval.check_rollout_budget(tmp_path, started.date(), started, 0., 100., **kwargs)

    with pytest.raises(RuntimeError, match="phase cap refuses"):
        check(confirmed_zero=["ap-zero"])
    app.update(state="stopped", stopped_at=(datetime.now(timezone.utc) - contact.BILLING_LAG).isoformat())
    with pytest.raises(RuntimeError, match="phase cap refuses"):
        check()
    check(confirmed_zero=["ap-zero"])


def test_warm_start_checks_gate_provenance_without_optimizer_access(tmp_path):
    manifest = {"real_done": [0], "b23_pack_revision": PACK, "b23_revision": "d" * 40, "b23_episodes": 6}
    assert validate_run(manifest, "next", 403, "mohamad-go", warm_run="gate", warm_step=400)
    with pytest.raises(ValueError, match="no exact resume"):
        validate_run(manifest, "next", 403, "mohamad-go", resume=401, warm_run="gate", warm_step=400)
    path = tmp_path / "gate" / "step-0400"
    path.mkdir(parents=True)
    stats = {"state_normalization": None, "action_normalization": None}
    (path / "run.json").write_text(json.dumps({"step": 400, "training_sources": manifest, "config": stats}))
    assert modal_lora.warm_start_metadata(path, stats, manifest, 400) == {"run": "gate", "step": 400}
    with pytest.raises(ValueError, match="normalization"):
        modal_lora.warm_start_metadata(path, {}, manifest, 400)


def test_full_cache_parts_cover_every_episode_and_keep_sources_separate(tmp_path):
    manifest = {"real_done": [0, 5], "b23_pack_revision": PACK, "b23_revision": "d" * 40, "b23_episodes": 5}
    jobs = modal_lora.full_cache_jobs(manifest, "full", 2)
    assert [job[2] for job in jobs] == [2, 3, 2]
    assert [modal_lora.episode_partition(5, rank, 2) for rank in range(2)] == [slice(0, 2), slice(2, 5)]
    parts = [{"manifest": source, "windows": count, "seed": 42,
              "b23_files": [f"{cache_id}/{i}" for i in range(count)] if workers else [],
              "b23_seeds": [rank] if workers else []}
             for source, cache_id, count, rank, workers in jobs]
    info = modal_lora.full_cache_metadata(manifest, jobs, parts, {}, 42)
    b23, organiser = modal_lora.cache_windows_by_source(tmp_path, "full", info, 2)
    assert [len(b23), len(organiser)] == [5, 2]
    assert b23[-1] == tmp_path / "full-b23-01" / "00002.safetensors"
    assert organiser[0] == tmp_path / "full-organiser" / "00000.safetensors"
    parts[1]["b23_files"][0] = parts[0]["b23_files"][0]
    with pytest.raises(ValueError, match="duplicate"):
        modal_lora.full_cache_metadata(manifest, jobs, parts, {}, 42)


def test_episode_window_selection_includes_each_episode_once():
    starts = [2, 3, 10, 11, 12]
    chosen = modal_lora.sample_episode_starts(starts, lambda i: i >= 10, 42)
    assert len(chosen) == 2 and chosen[0] in starts[:2] and chosen[1] in starts[2:]


def test_continuation_reserves_timeout_and_limits_the_final_segment():
    now = datetime(2026, 11, 29, 13, tzinfo=timezone.utc)
    assert continue_lora.segment_plan(now, now + timedelta(hours=2)) == (5700, 28.7)
    assert continue_lora.segment_plan(now, now + timedelta(minutes=30)) == (1200, 8.7)
    assert continue_lora.segment_plan(now, now + timedelta(minutes=9)) == (0, 0)
    assert continue_lora.active_task_budget([{"state": "ephemeral", "tasks": "8"},
                                             {"state": "stopped", "tasks": "7"}]) == 16
    assert continue_lora.terminal_result('{"step":1}\n{\n  "updates": 7\n}\n✓ App completed') == {"updates": 7}


def test_b23_force_audit_only_classifies_matching_completed_replays():
    from types import SimpleNamespace

    from tools.train.flux.b23_force_audit import replay_episode

    row = {"steps": 1, "seed": 1010, "profile": "public"}
    shard = {"joint_pos": np.zeros((1, 6)), "gripper": [1.],
             "delta": np.zeros((1, 6)), "action_gripper": [0.5]}
    obs = SimpleNamespace(joint_pos=np.zeros(6), gripper=1.)
    result = SimpleNamespace(obs=obs, limits={"safety_peaks": {"tcp_force_n": 100.}},
                             done=True, success=True)
    env = SimpleNamespace(reset=lambda **kwargs: obs, step=lambda action: result)
    assert replay_episode(env, row, shard, tuple_action) == {
        "status": "replayed", "peak_force_n": 100., "low_force": False,
    }
    result.limits["safety_peaks"]["tcp_force_n"] = 99.
    assert replay_episode(env, row, shard, tuple_action)["low_force"] is True
    obs.gripper = 0.8
    assert replay_episode(env, row, shard, tuple_action) == {"status": "state_mismatch", "step": 0}


def tuple_action(values, gripper):
    return values, gripper


def test_force_filtered_cache_keeps_partition_order_and_normalization(tmp_path):
    from tools.train.flux.b23_force_audit import filtered_cache

    files = [f"episodes/bolt__public__{seed}.npz" for seed in range(1001, 1005)]
    source = dict(manifest={"b23_revision": "rev"}, windows=5, b23_files=files,
                  b23_seeds=list(range(1001, 1005)), stats={"state_normalization": "unchanged"},
                  window_groups=[[{"cache_id": "p0", "windows": 2}, {"cache_id": "p1", "windows": 2}],
                                 [{"cache_id": "organiser", "windows": 1}]])
    holdout = dict(manifest={"b23_revision": "rev"}, b23_files=[], b23_seeds=[1000])
    audit = dict(revision="rev", records=[
        dict(file=files[3], status="state_mismatch"),
        dict(file=files[1], status="protective_stop", peak_force_n=150.),
        dict(file=files[0], status="replayed", peak_force_n=80.),
        dict(file=files[2], status="replayed", peak_force_n=115.),
    ])
    info = filtered_cache("previous", source, holdout, audit)
    assert info["stats"] == source["stats"]
    assert info["parent_cache_id"] == "previous"
    assert info["b23_seeds"] == [1001, 1003, 1004]
    assert [[str(p.relative_to(tmp_path)) for p in group]
            for group in modal_lora.cache_windows_by_source(tmp_path, "filtered", info, 2)] == [
        ["p0/00000.safetensors", "p1/00000.safetensors", "p1/00001.safetensors"], ["organiser/00000.safetensors"],
    ]
    with pytest.raises(ValueError, match="complete unfiltered"):
        filtered_cache("previous", source, holdout, {**audit, "records": audit["records"][:-1]})


@pytest.mark.parametrize("audit_reserve,audit_posted,budget,expected_steps", [
    (0., 0., 18., ["900", "1100"]),
    (1.5, 0., 18., ["900"]),
    (1.5, 2., 19., ["900"]),
])
def test_contact_continuation_stops_at_phase_budget_after_publishing(
    tmp_path, monkeypatch, audit_reserve, audit_posted, budget, expected_steps
):
    from types import SimpleNamespace

    from tools.train.flux import contact_continuation as contact

    initial = tmp_path / "initial"
    initial.write_text('{\n  "updates": 900\n}')
    calls = []

    def run_job(name, entry, gpus, reserve, logs, *flags, **kwargs):
        calls.append((entry, flags))
        if entry == "launch":
            assert flags[flags.index("--resume") + 1] == "900"
            assert flags[flags.index("--updates") + 1] == "1100"
            return {"updates": 1100, "world_size": 2}
        if entry == "publish":
            return {"revision": "rev"}
        if entry == "holdout_main":
            return {"scores": [{"mean_loss": 0.2}]}
        pytest.fail(f"unexpected {entry}")

    monkeypatch.setattr(contact, "run_job", run_job)
    def exposure(*args):
        if len(calls) >= 2:
            return (16.3 if any(entry == "launch" for entry, _ in calls) else 13.), 0.
        return 10. + audit_posted, max(0., audit_reserve - audit_posted)

    monkeypatch.setattr(contact, "phase_exposure", exposure)
    contact.run(SimpleNamespace(
        initial_train_log=initial, manifest=tmp_path / "manifest", run_id="test", cache_id="train",
        holdout_cache="holdout", logs=tmp_path / "logs", billing_start="2026-11-28", baseline=36.,
        phase_start=None,
        budget=budget, first_eval_in=1800,
    ))
    assert sum(entry == "launch" for entry, _ in calls) == len(expected_steps) - 1
    assert [flags[-1] for entry, flags in calls if entry == "publish"] == expected_steps
    assert [flags[-1] for entry, flags in calls if entry == "holdout_main"] == expected_steps


def test_flux_billing_separates_force_audit_from_other_phase_jobs(monkeypatch):
    monkeypatch.setattr(continue_lora, "modal_json", lambda *args: [
        {"description": "rc-b28-b23-force-audit", "cost": ".35"},
        {"description": "rc-b28-b23-force-audit", "cost": ".15"},
        {"description": "rc-b28-flux-lora", "cost": "10"},
        {"description": "other", "cost": "20"},
    ])
    assert continue_lora.posted_spend_breakdown("2026-11-28") == (10., 0.5)


@pytest.mark.parametrize("budget,entries", [
    (12., ["publish", "holdout_main"]),
    (15., ["publish", "holdout_main", "main"]),
])
def test_contact_continuation_prioritizes_checkpoint_over_due_rollout(tmp_path, monkeypatch, budget, entries):
    from types import SimpleNamespace

    from tools.train.flux import contact_continuation as contact

    initial = tmp_path / "initial"
    initial.write_text('{\n  "updates": 900\n}')
    calls = []

    def run_job(name, entry, gpus, reserve, logs, *flags, **kwargs):
        calls.append(entry)
        return {"revision": "rev", "scores": [{"mean_loss": 0.2}], "variants": {}}

    monkeypatch.setattr(contact, "run_job", run_job)
    monkeypatch.setattr(contact, "phase_exposure", lambda *args: (10., 1.5 if calls else 0.))
    contact.run(SimpleNamespace(
        initial_train_log=initial, manifest=tmp_path / "manifest", run_id="test", cache_id="train",
        holdout_cache="holdout", logs=tmp_path / "logs", billing_start="2026-11-28", baseline=36.,
        phase_start=None,
        budget=budget, first_eval_in=0,
    ))
    assert calls == entries


@pytest.mark.parametrize("settled_spend,rollout", [(10.5, True), (11.5, False)])
def test_contact_waits_for_due_rollout_without_training_headroom(tmp_path, monkeypatch, settled_spend, rollout):
    from types import SimpleNamespace

    from tools.train.flux import contact_continuation as contact

    initial = tmp_path / "initial"
    initial.write_text('{\n  "updates": 2100\n}')
    calls = []

    def run_job(name, entry, gpus, reserve, logs, *flags, **kwargs):
        calls.append(entry)
        return {"revision": "rev", "scores": [{"mean_loss": .2}], "variants": {}}

    def exposure(*args):
        if "wait" in calls:
            return settled_spend, 0.
        return 10., 1.5 if calls else 0.

    monkeypatch.setattr(contact, "phase_exposure", exposure)
    monkeypatch.setattr(contact, "run_job", run_job)
    monkeypatch.setattr(contact, "sleep", lambda seconds: calls.append("wait"))
    contact.run(SimpleNamespace(
        initial_train_log=initial, manifest=tmp_path / "manifest", run_id="test", cache_id="train",
        holdout_cache="holdout", logs=tmp_path / "logs", billing_start="2026-11-28", baseline=36.,
        phase_start=None, budget=14., first_eval_in=0,
    ))
    assert calls == ["publish", "holdout_main", "wait"] + (["main"] if rollout else [])


def test_contact_releases_settled_reserves_but_covers_active_and_unbilled_apps(tmp_path, monkeypatch):
    from tools.train.flux import contact_continuation as contact

    apps = [
        {"app_id": "ap-settled", "state": "stopped", "stopped_at": "2000-01-01T00:00:00+00:00"},
        {"app_id": "ap-unbilled", "state": "stopped", "stopped_at": "2000-01-01T00:00:00+00:00"},
        {"app_id": "ap-active", "state": "ephemeral"},
    ]
    billing = [
        {"description": "rc-b28-flux-lora", "object_id": "ap-settled", "cost": "1.2"},
        {"description": "rc-b28-flux-lora", "object_id": "ap-active", "cost": "0.25"},
        {"description": "rc-b28-b23-force-audit", "object_id": "ap-audit", "cost": "0.3"},
        {"description": "other", "object_id": "ap-other", "cost": "50"},
    ]
    for app in apps:
        app["description"] = "rc-b28-flux-lora"
        app_id = app["app_id"]
        (tmp_path / f"{app_id}.log").write_text(f"https://modal.com/apps/{contact.WORKSPACE}/main/{app_id}")
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: apps if entry == "app" else billing)
    reserves = {"ap-settled": 4.8, "ap-unbilled": 1.4, "ap-active": 4.8, "queued": 0.1}
    assert contact.phase_exposure("2026-11-28", 1., tmp_path, reserves) == pytest.approx((.75, 5. + 1.05))
    assert contact.phase_exposure("2026-11-28", 1., tmp_path, reserves, ("ap-unbilled", "ap-active")) == (
        pytest.approx((.75, 4.65))
    )


def test_contact_releases_billed_completed_apps_missing_from_modal_list(tmp_path, monkeypatch):
    import os

    from tools.train.flux import contact_continuation as contact

    for name in ("ap-completed", "ap-unbilled", "ap-indeterminate"):
        path = tmp_path / f"{name}.log"
        url = f"https://modal.com/apps/{contact.WORKSPACE}/main/{name}"
        done = f"✓ App completed. View run at \n{url}\n" if name != "ap-indeterminate" else ""
        path.write_text(f"✓ Initialized. View run at \n{url}\n{done}")
        os.utime(path, (1, 1))
    billing = [
        {"description": "rc-b28-flux-lora", "object_id": name, "cost": ".5"}
        for name in ("ap-completed", "ap-indeterminate")
    ]
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: [] if entry == "app" else billing)
    reserves = dict.fromkeys(("ap-completed", "ap-unbilled", "ap-indeterminate"), 2.)
    assert contact.phase_exposure("2026-11-28", 0., tmp_path, reserves) == pytest.approx((1., 3.5))


def test_contact_retains_full_detached_reserve_until_billing_settles(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from tools.train.flux import contact_continuation as contact

    app = {"app_id": "ap-detached", "description": "rc-b28-flux-lora", "state": "ephemeral (detached)"}
    apps = [app]
    billing = []
    observed_stops = {}
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: apps if entry == "app" else billing)
    contact.record_detached_reserve(tmp_path, "ap-detached", 99.86)

    def exposure():
        return contact.phase_exposure("2026-11-28", 0., tmp_path, {}, stopped_unlisted=observed_stops)

    assert exposure() == pytest.approx((0., 99.86))
    app.update(state="stopped", stopped_at=datetime.now(timezone.utc).isoformat())
    assert exposure() == pytest.approx((0., 99.86))
    billing.append(dict(description=app["description"], object_id=app["app_id"], cost="2.50"))
    apps.clear()
    assert exposure() == pytest.approx((2.50, 97.36))
    observed_stops["ap-detached"] -= contact.BILLING_LAG
    assert exposure() == pytest.approx((2.50, 0.))


def test_contact_does_not_restore_settled_detached_reserve_in_a_fresh_caller(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from tools.train.flux import contact_continuation as contact

    stopped = datetime.now(timezone.utc) - contact.BILLING_LAG
    apps = [dict(app_id="ap-detached", description="rc-b28-flux-lora", state="stopped",
                 stopped_at=stopped.isoformat())]
    billing = [dict(description="rc-b28-flux-lora", object_id="ap-detached", cost="2.50")]
    (tmp_path / "b28-detached-ap-detached.json").write_text("99.86")
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: apps if entry == "app" else billing)
    assert contact.phase_exposure("2026-11-28", 0., tmp_path, {}) == pytest.approx((2.50, 0.))
    apps.clear()
    assert contact.phase_exposure("2026-11-28", 0., tmp_path, {}) == pytest.approx((2.50, 0.))


def test_contact_reserves_unlogged_phase_apps_on_resume(tmp_path, monkeypatch):
    from datetime import datetime

    from tools.train.flux import contact_continuation as contact

    phase_start = datetime.fromisoformat("2026-01-01T20:00:00+00:00")
    apps = [
        {"app_id": f"ap-{name}", "state": "stopped", "description": description,
         "created_at": f"2026-01-01T{hour}:00:00+00:00", "stopped_at": "2026-01-01T21:00:00+00:00"}
        for name, description, hour in (
            ("previous", "rc-b28-flux-lora", 19),
            ("training", "rc-b28-flux-lora", 20),
            ("rollout", "rc-b28-flux-rollout", 20),
            ("recorded", "rc-b28-flux-lora", 20),
            ("other", "another-project", 20),
        )
    ]
    url = f"https://modal.com/apps/{contact.WORKSPACE}/main/ap-recorded"
    (tmp_path / "holdout.log").write_text(url)
    billing = [{"description": "rc-b28-flux-lora", "object_id": "ap-training", "cost": "1."}]
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: apps if entry == "app" else billing)
    stopped_unlisted = {"ap-forgotten": phase_start}
    assert contact.phase_exposure("2026-01-01", 0., tmp_path, {"holdout": 1.4},
                                  phase_start=phase_start, stopped_unlisted=stopped_unlisted) == pytest.approx(
        (1., 1.4 + 2 * contact.TRAIN_RESERVE_USD)
    )
    apps[:] = [app for app in apps if app["app_id"] != "ap-rollout"]
    assert contact.phase_exposure("2026-01-01", 0., tmp_path, {"holdout": 1.4},
                                  phase_start=phase_start, stopped_unlisted=stopped_unlisted) == pytest.approx(
        (1., 1.4 + 2 * contact.TRAIN_RESERVE_USD)
    )
    billing.extend({"description": "rc-b28-flux-rollout", "object_id": app_id, "cost": ".3"}
                   for app_id in ("ap-rollout", "ap-forgotten"))
    assert contact.phase_exposure("2026-01-01", 0., tmp_path, {"holdout": 1.4},
                                  phase_start=phase_start, stopped_unlisted=stopped_unlisted) == pytest.approx(
        (1.6, 1.4)
    )


def test_contact_retains_partial_reserves_during_unlisted_billing_grace(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    from tools.train.flux import contact_continuation as contact

    now = datetime.now(timezone.utc)
    phase_start = now - contact.BILLING_LAG
    apps = [{"app_id": "ap-recent", "state": "stopped", "description": "rc-b28-flux-lora",
             "created_at": phase_start.isoformat(), "stopped_at": now.isoformat()}]
    billing = [{"description": "rc-b28-flux-lora", "object_id": app_id, "cost": ".5"}
               for app_id in ("ap-recent", "ap-forgotten")]
    stopped_unlisted = {"ap-forgotten": None}
    monkeypatch.setattr(contact, "require_workspace", lambda: None)
    monkeypatch.setattr(contact, "modal_json", lambda entry, *args: apps if entry == "app" else billing)

    def exposure():
        return contact.phase_exposure(str(now.date()), 0., tmp_path, {},
                                      phase_start=phase_start, stopped_unlisted=stopped_unlisted)

    assert exposure() == pytest.approx((1., 2 * (contact.TRAIN_RESERVE_USD - .5)))
    apps.clear()
    assert exposure() == pytest.approx((1., 2 * (contact.TRAIN_RESERVE_USD - .5)))
    stopped_unlisted.update(dict.fromkeys(stopped_unlisted, phase_start))
    assert exposure() == pytest.approx((1., 0.))


def test_contact_waits_for_posting_before_reusing_headroom(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tools.train.flux import contact_continuation as contact

    initial = tmp_path / "initial"
    initial.write_text('{\n  "updates": 2100\n}')
    exposure = iter(((10., 3.), (10., 3.), (10., 0.), (17., 0.), (17., 0.)))
    calls = []

    def run_job(name, entry, gpus, reserve, logs, *flags, **kwargs):
        calls.append(entry)
        return {"revision": "rev", "scores": [{"mean_loss": .2}], "updates": 2300, "world_size": 2}

    monkeypatch.setattr(contact, "phase_exposure", lambda *args: next(exposure))
    monkeypatch.setattr(contact, "sleep", lambda seconds: calls.append(seconds))
    monkeypatch.setattr(contact, "run_job", run_job)
    contact.run(SimpleNamespace(
        initial_train_log=initial, manifest=tmp_path / "manifest", run_id="test", cache_id="train",
        holdout_cache="holdout", logs=tmp_path / "logs", billing_start="2026-11-28", baseline=36.,
        phase_start=None,
        budget=19., first_eval_in=1800, resume_published=True,
    ))
    assert calls == [60, "launch", "publish", "holdout_main"]


def test_final_benchmark_does_not_launch_if_posted_spend_overtakes_reserve(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    monkeypatch.setattr(continue_lora, "posted_spend", lambda _: 499)
    monkeypatch.setattr(continue_lora, "run_job",
                        lambda *args: pytest.fail("final benchmark launched without its reserve"))
    deadline = datetime(2026, 11, 29, 15, tzinfo=timezone.utc)
    monkeypatch.setattr(continue_lora, "segment_plan", lambda *args: (0, 0))
    continue_lora.run(SimpleNamespace(logs=tmp_path, spent_floor=490, billing_start="2026-11-28", resume=403,
                                      gate_loss=0.17, initial_loss=0.16, until=deadline,
                                      candidate_deadline=deadline, budget=500))
    assert "Skip final benchmark" in capsys.readouterr().out
    assert continue_lora.reserve_cost(490, 498.75, 1.25, 500) == 500


def test_continuation_checks_authenticated_workspace_before_launch(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    workspace = SimpleNamespace(name=None)
    workspace.hydrate = lambda: setattr(workspace, "name", "different-workspace")
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(
        Workspace=SimpleNamespace(from_context=lambda: workspace)))
    monkeypatch.setattr(continue_lora, "modal_json", lambda *args: pytest.fail("pre-launch guard did not run"))
    with pytest.raises(RuntimeError, match="different-workspace; no job launched|different-workspace.*no job launched"):
        continue_lora.run_job("test", "launch", 2, 1, tmp_path)
    assert not list(tmp_path.iterdir())


def test_latest_checkpoint_step_sorts_numerically_and_skips_incomplete_paths(tmp_path):
    for name in ("step-9999", "step-10000", "step-partial", "step-10001"):
        path = tmp_path / name
        path.mkdir()
        if name != "step-10001":
            (path / "run.json").write_text("{}")
    assert latest_checkpoint_step(tmp_path) == 10000


def test_compile_cache_requires_payload_that_fits_scratch(tmp_path, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "scratch"
    artifacts = source / "inductor" / "fxgraph"
    artifacts.mkdir(parents=True)
    with pytest.raises(ValueError, match="nonempty"):
        copy_compile_cache(source, dest)
    (artifacts / "graph").write_bytes(b"abc")
    monkeypatch.setattr("tools.train.flux.modal_bench.SCRATCH_LIMIT_BYTES", 2)
    with pytest.raises(ValueError, match="found 3 bytes"):
        copy_compile_cache(source, dest)
    monkeypatch.setattr("tools.train.flux.modal_bench.SCRATCH_LIMIT_BYTES", 3)
    assert copy_compile_cache(source, dest) == 3
    assert (dest / "inductor" / "fxgraph" / "graph").read_bytes() == b"abc"


def test_cache_benchmark_uses_nondefault_staged_fixture(tmp_path, monkeypatch):
    (tmp_path / "frames.json").write_text(json.dumps({"episode": 9, "sample_indices": [2, 14, 21]}))
    monkeypatch.setattr("tools.train.flux.modal_bench.OFFLINE_MOUNT", tmp_path)

    def bench(variant, episode, frames, *_):
        return {"fixture": (variant, episode, frames)}

    monkeypatch.setattr("tools.train.flux.modal_bench.offline_benchmark", bench)
    assert benchmark_staged_compile("fp8r") == {"fixture": ("fp8r", 9, 3)}


def test_cached_video_keeps_the_observation_and_droid_prediction_times():
    assert list(latent_frame_indices(HORIZON, 4)) == [0, 4, 8, 12, 16, 20, 24, 28, 32]
    with pytest.raises(ValueError, match="temporal stride"):
        latent_frame_indices(HORIZON - 1, 4)


def test_cached_training_keeps_the_three_to_one_source_mix():
    assert [cache_source_index(i, 2) for i in range(8)] == [0, 0, 0, 1, 0, 0, 0, 1]
    assert [cache_source_index(i, 1) for i in range(4)] == [0, 0, 0, 0]


@pytest.mark.parametrize("count", (1, 2, 3))
def test_mixed_cache_rejects_too_few_windows_before_encoding(count, tmp_path):
    manifest = {"real_done": [0], "b23_pack_revision": PACK, "b23_revision": "d" * 40, "b23_episodes": 32}
    dest = tmp_path / "cache"
    with pytest.raises(ValueError, match="at least 4 windows"):
        modal_lora.precompute_windows(manifest, dest, count, 42)
    assert not dest.exists()
    assert len(validate_cache_windows(manifest, 4)) == 2
    assert len(validate_cache_windows({"real_done": [0]}, count)) == 1
