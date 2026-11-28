"""B20 sweep scheduling and B35-to-LeRobot alignment."""
from __future__ import annotations

import json
import tarfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("mujoco")

from policy.common.kit import SIMREADY_ATTRIBUTION, SIMREADY_REVISION
from tools.datagen.lerobot_export import add_episode_success, export_episode
from tools.datagen.metadata import dataset_card, index_catalog, perception_card, protective_stop_counts
from tools.datagen.rollout import ROOMS, archive_episode, perception_sweep, sweep
from tools.datagen.verify_schema import verify
from tools.train.perception.record_gt import CAMERAS

PROVENANCE = {"pack_revision": "a4979fcf", "git_sha": "abc123", "git_dirty": True}


def test_smoke_grid():
    jobs = sweep("bolt_to_tray,ex_bolt_m16_to_tray", "0-12,0", "all", "public", 100)
    assert len(jobs) == len(set(jobs)) == 100
    assert jobs[0] == ("bolt_to_tray", 0, "workshop")
    assert jobs[-1] == ("bolt_to_tray", 12, "real_cell")
    assert {job[0] for job in jobs} == {"bolt_to_tray", "ex_bolt_m16_to_tray"}
    assert {job[2] for job in jobs} == {"workshop", "office", "industrial_bay", "real_cell"}
    assert sweep("bolt_to_tray", "1", "seed", "eval") == [("bolt_to_tray", 1, None)]
    with pytest.raises(ValueError, match="eval requires --rooms seed"):
        sweep("bolt_to_tray", "0", "all", "eval")
    with pytest.raises(ValueError, match="episode count"):
        sweep("bolt_to_tray", "0", "all", "public", 5)


@pytest.mark.parametrize(("episodes", "counts"), [(2000, {7, 8}), (8000, {31, 32})])
def test_perception_grid_balances_both_profiles_and_every_room(episodes, counts):
    tasks = [f"task_{i}" for i in range(32)]

    def room_at(seed, profile):
        return ROOMS[(seed + (profile == "eval")) % len(ROOMS)]

    jobs = perception_sweep(tasks, episodes, room_at)
    assert len(jobs) == len(set(jobs)) == episodes
    cells = Counter((task, room, profile) for task, seed, room, profile in jobs)
    assert len(cells) == 32 * 4 * 2
    assert set(cells.values()) == counts
    assert all(room == room_at(seed, profile) for _, seed, room, profile in jobs)
    with pytest.raises(ValueError, match="one episode per task/profile/room"):
        perception_sweep(tasks, 255, room_at)
    selected = perception_sweep(["task_0"], 4, room_at, profiles=("eval",), rooms=("office",))
    assert len(selected) == 4
    assert all(room == "office" and profile == "eval" and room_at(seed, profile) == room
               for _, seed, room, profile in selected)


def test_b35_archive_and_lerobot_alignment(tmp_path):
    source = tmp_path / "episode"
    source.mkdir()
    meta = {"task": "bolt_to_tray", "seed": 0, "room": "office", "profile": "public",
            "instruction": "Put the bolt in the tray.", "variant": 0, "goals": [], "parts": {},
            "clutter": [], "base_z": 0.187, "fixture_pose": [0, 0, 0, 1, 0, 0, 0],
            "frame_every": 1, "done": True, "success": True, "end_reason": "done"}
    bodies = {body: [0, 0, meta["base_z"], 1, 0, 0, 0] for body in ("base_link", "fixture")}
    rows = [{"step": i, "joint_pos": [i + 0.5] * 6, "joint_vel": [i + 0.2] * 6,
             "target": [i + 0.1] * 6, "gripper": 0.2 * i,
             "action": {"type": "joint_delta", "values": [0.05] * 6, "gripper": 0.3 * i} if i else None,
             "bodies": bodies} for i in range(3)]
    (source / "meta.json").write_text(json.dumps(meta))
    (source / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (source / "goal").mkdir()
    for role in CAMERAS:
        directory = source / "frames" / role
        directory.mkdir(parents=True)
        Image.new("RGB", (640, 360), (200, 0, 0)).save(source / "goal" / f"{role}.jpg")
        for i in range(3):
            Image.new("RGB", (640, 360), (0, i * 50, 0)).save(directory / f"{i:05d}.jpg")

    class Writer:
        samples = []
        saves = 0

        def add_frame(self, sample):
            self.samples.append(sample)

        def save_episode(self, parallel_encoding):
            assert not parallel_encoding
            self.saves += 1

    name = "bolt_to_tray_s0_office_public"
    archive_path = tmp_path / "000000.tar"
    archive_episode(source, archive_path, name)
    extracted = tmp_path / "b35"
    with tarfile.open(archive_path) as archive:
        archive.extractall(extracted, filter="data")
    writer = Writer()
    assert export_episode(writer, extracted / name) == (meta, True)
    assert writer.saves == 1 and len(writer.samples) == 2
    for i, sample in enumerate(writer.samples):
        assert sample["task"] == meta["instruction"]
        np.testing.assert_allclose(sample["observation.state"], [*rows[i]["joint_pos"], rows[i]["gripper"]])
        np.testing.assert_allclose(sample["observation.velocity"], rows[i]["joint_vel"])
        np.testing.assert_allclose(sample["action"], [*rows[i + 1]["target"], rows[i + 1]["action"]["gripper"]])
        np.testing.assert_array_equal(sample["next.done"], np.array([i == 1], dtype=np.bool_))
        assert sample["next.done"].dtype == np.bool_
        for role in CAMERAS:
            image = sample[f"observation.images.{role}"]
            assert image.shape == (360, 640, 3)
            assert int(image[0, 0, 1]) == pytest.approx(i * 50, abs=2)

    for end_reason in ("protective_stop", "max_steps", "done"):
        failed = {**meta, "success": False, "end_reason": end_reason}
        (extracted / name / "meta.json").write_text(json.dumps(failed))
        assert export_episode(writer, extracted / name) == (failed, False)
        assert export_episode(writer, extracted / name, include_all=True) == (failed, True)
    assert writer.saves == 4


def test_include_all_writes_boolean_success_to_episode_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "meta/episodes/chunk-000/file-000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"episode_index": [1, 0]}), path)
    add_episode_success(tmp_path, [True, False])
    assert pq.read_table(path).to_pydict() == {"episode_index": [1, 0], "success": [False, True]}


def test_schema_verifier_rejects_missing_feature_and_wrong_fps():
    reference = {"codebase_version": "v3.0", "fps": 20, "robot_type": "ur12e_robotiq_2f140",
                 "features": {"next.done": {"dtype": "bool", "shape": [1], "names": None}}}
    assert verify(reference, reference) == "Compatible: 1 features, 20 Hz, LeRobot v3.0"
    with pytest.raises(ValueError, match=r"(?s)fps: 10 != 20.*next.done: None"):
        verify({**reference, "fps": 10, "features": {}}, reference)


def test_simready_metadata_uses_exact_source_geometry_and_canonical_credit():
    catalog = [
        {"master": "masters/m16-short.usda", "nominal_size": "M16", "material": "brass", "id": "other_bolt"},
        {"master": "masters/m16-long.usda", "nominal_size": "M16", "material": "nylon", "id": "bolt_nylon"},
        {"master": "masters/m16-long.usda", "nominal_size": "M16", "material": "brass", "id": "bolt_brass"},
    ]
    manifest = {"parts": [{"file": "bolt_m16x50.obj", "source": "m16-long"}]}
    assert index_catalog(catalog, manifest) == {
        "bolt_m16x50": {"nominal_size": "M16", "source_geometry": "m16-long",
                       "source_materials": {"nylon": "bolt_nylon", "brass": "bolt_brass"}},
    }
    catalog[1]["nominal_size"] = "M24"
    with pytest.raises(ValueError, match="conflicting SimReady sizes"):
        index_catalog(catalog, manifest)
    card = dataset_card("smoke", {"episodes": 1, "successes": 0, "frames": 2, "b35_jpegs": 12,
                                 "lerobot_episodes": 1, "include_all": True}, PROVENANCE)
    assert SIMREADY_ATTRIBUTION in card and SIMREADY_REVISION in card
    card = perception_card("scans", {"episodes": 1, "b35_jpegs": 18, "tasks": ["bolt_to_tray"],
                                    "rooms": ["office"], "profiles": ["eval"]}, PROVENANCE)
    assert SIMREADY_ATTRIBUTION in card and SIMREADY_REVISION in card
    assert "a4979fcf" in card and "abc123" in card and "(dirty working tree)" in card
    assert "scripted scan" in card and "episode_results.jsonl" in card


def test_protective_stop_counts_preserve_engine_limits():
    episodes = [{"protective_stop": {"limit": limit, "step": 2, "value": 0.7} if limit else None}
                for limit in ("speed:tcp", None, "joint:J1", "plane:front", "speed:tcp")]
    assert protective_stop_counts(episodes) == {"joint:J1": 1, "plane:front": 1, "speed:tcp": 2}


@pytest.mark.parametrize("volume_only", [True, False])
def test_perception_index_is_committed_before_hf_403(tmp_path, monkeypatch, volume_only):
    pytest.importorskip("modal")
    from tools import hf_push
    from tools.datagen import hub, modal_app

    root = tmp_path / "run"
    archive = root / "b35/000000.tar"
    archive.parent.mkdir(parents=True)
    archive.touch()
    committed = []
    monkeypatch.setattr(modal_app, "Path", lambda path: tmp_path if path == "/out" else Path(path))
    monkeypatch.setattr(modal_app, "DATA_VOLUME",
                        SimpleNamespace(reload=lambda: None, commit=lambda: committed.append(True)))

    def denied(*args, **kwargs):
        assert not volume_only
        assert committed and (root / "episode_results.jsonl").is_file() and (root / "README.md").is_file()
        from urllib.error import HTTPError
        raise HTTPError("https://huggingface.co/", 403, "forbidden", {}, None)

    monkeypatch.setattr(hf_push, "get_token", lambda: "dummy")
    monkeypatch.setattr(hub, "preflight_write", denied)
    monkeypatch.setattr(hf_push, "push", lambda *args, **kwargs: pytest.fail("upload was not authorized"))
    episode = {"archive": "b35/000000.tar", "steps": 0, "frame_every": 4, "task": "bolt_to_tray",
               "room": "real_cell", "profile": "eval", "protective_stop": None,
               "mjtgeom_int_clearance": True, "split": "eval"}
    with pytest.warns(UserWarning, match="executing locally"):
        result = modal_app.publish_perception.local("run", [episode], "scans", PROVENANCE, volume_only)
    assert result["volume_path"] == "rc-data:/run"
    assert result.get("hf_http_status") == (None if volume_only else 403)
    assert result["published"] is False and result["episodes"] == 1


def test_republish_removes_only_stale_generated_files_and_returns_new_revision(tmp_path):
    from tools.datagen.hub import remove_stale_files
    from tools.hf_push import PushResult

    (tmp_path / "b35").mkdir()
    (tmp_path / "b35/000000.tar").touch()

    def list_repo_files(repo, **kwargs):
        assert kwargs["revision"] == "uploaded"
        return ["b35/000000.tar", "b35/000001.tar", "data/old.parquet", ".gitattributes", "notes.txt"]

    def delete_files(repo, files, **kwargs):
        assert files == ["b35/000001.tar", "data/old.parquet"]
        assert kwargs["parent_commit"] == "uploaded"
        return SimpleNamespace(oid="clean")

    api = SimpleNamespace(list_repo_files=list_repo_files, delete_files=delete_files)
    source = PushResult("dataset", "JobSeekers/scans", "uploaded", "old", 1, 0)
    result = remove_stale_files(api, source, tmp_path, "dummy")
    assert result.sha == "clean" and result.url.endswith("/tree/clean")
