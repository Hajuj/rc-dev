"""B35: round-trip an engine transcript through the shared ground-truth format."""
from __future__ import annotations

import base64
import io
import json
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q  # noqa: E402
from policy.episode import TargetTracker  # noqa: E402
from policy.kinematics import Kinematics  # noqa: E402
from tools.train.perception import record_gt  # noqa: E402


@pytest.fixture
def transcript(monkeypatch):
    task = {"task_id": "example", "variants": [
        {"goals": [{"part": "bolt", "seat": "tray"}]},
        {"goals": [{"part": "washer", "on": "bolt"}]},
    ]}
    shots = {}
    for index, view in enumerate(record_gt.CAMERAS):
        for goal in (False, True):
            stream = io.BytesIO()
            Image.new("RGB", (2, 2), (index * 60, int(goal) * 100, 0)).save(stream, format="JPEG")
            shots[view, goal] = stream.getvalue()
    action = {"type": "joint_delta", "values": [0.2, 0, 0, 0, 0, 0], "gripper": 0.3}
    responses = []
    for step in range(4):
        responses.append({
            "episode_id": "ep", "step": step, "done": step == 3,
            "observation": {
                "step": step, "instruction": "Put the washer onto the bolt.",
                "proprio": {"joint_pos": list(HOME_Q), "gripper": 1 - 0.02 * step},
                "images": {v: base64.b64encode(shots[v, False]).decode() for v in record_gt.CAMERAS},
                "goal": {v: base64.b64encode(shots[v, True]).decode() for v in record_gt.CAMERAS},
            },
            "render_pose": {
                "task": "example", "room": "office", "variant": 1,
                "parts": {"part_washer": ["washer_m33", "pla"], "part_bolt": ["bolt_m24x70", "pla"],
                          "part_clutter0": ["nut_m12", "pla"]},
                "bodies": {"base_link": [0, 0, 0.187, 1, 0, 0, 0],
                           "fixture": [0.51, -0.22, 0.115, 0.6, 0, 0, 0.8],
                           "part_washer": [0.669 + step * 0.001, -0.32, 0.12, 1, 0, 0, 0],
                           "part_bolt": [0.75, -0.12, 0.2, 1, 0, 0, 0],
                           "part_clutter0": [0.66, -0.32, 0.1, 1, 0, 0, 0],
                           "tool0": [0.33, 0.03, 0.57, 1, 0, 0, 0]},
            },
            "simulator_state": {"target": [HOME_Q[0] + step * 0.05, *HOME_Q[1:]],
                                "episode": {"seed": 3, "profile": "public"}, "clutter": ["clutter0"]},
        })
    calls = []

    def post(engine, path, body):
        assert engine == "http://engine"
        calls.append((path, body))
        return responses[len(calls) - 1]

    monkeypatch.setattr(record_gt, "post", post)
    return task, shots, action, responses, calls


def test_record_and_read_episode(tmp_path, transcript):
    task, shots, action, responses, calls = transcript
    tracker = TargetTracker(Kinematics())
    tracker.apply([0.01] * 6)
    summary = record_gt.record_episode("http://engine", tmp_path, task, 3, "public", "office",
                                       6, 2, tracker, lambda _: action)
    assert calls[0] == ("/reset", {"task_id": "example", "seed": 3, "max_steps": 6,
                                  "render_pose": True, "options": {"profile": "public", "room": "office"}})
    assert calls[1:] == [("/step", {"episode_id": "ep", "step": i, "action": action, "render_pose": True})
                         for i in range(3)]
    assert summary["steps"] == 3 and summary["files"] == 11
    assert summary["max_target_error_rad"] < 1e-12

    folder = tmp_path / "example_s3_office_public"
    meta, rows = record_gt.read_episode(folder)
    assert meta == {
        "task": "example", "seed": 3, "room": "office", "profile": "public",
        "instruction": "Put the washer onto the bolt.", "variant": 1,
        "goals": task["variants"][1]["goals"], "clutter": ["clutter0"],
        "parts": responses[0]["render_pose"]["parts"], "base_z": 0.187,
        "fixture_pose": pytest.approx([0.51, -0.22, -0.072, 0.6, 0, 0, 0.8], abs=1e-6),
        "frame_every": 2,
    }
    for i, (row, response) in enumerate(zip(rows, responses, strict=True)):
        assert row["step"] == i
        assert row["action"] == (action if i else None)
        assert row["target"] == pytest.approx(response["simulator_state"]["target"], abs=1e-12)
        assert row["joint_pos"] == list(HOME_Q)
        assert row["gripper"] == response["observation"]["proprio"]["gripper"]
        assert row["bodies"] == response["render_pose"]["bodies"]
    for role in record_gt.CAMERAS:
        assert (folder / "goal" / f"{role}.jpg").read_bytes() == shots[role, True]
        for i in (0, 2):
            assert (folder / "frames" / role / f"{i:05d}.jpg").read_bytes() == shots[role, False]

    (folder / "frames/wrist/00002.jpg").unlink()
    with pytest.raises(ValueError, match="frame set for wrist"):
        record_gt.read_episode(folder)


def test_snapshot_mismatch_does_not_publish_episode(tmp_path, transcript):
    task, _, action, responses, _ = transcript
    responses[1]["simulator_state"]["target"][0] += 0.001
    with pytest.raises(ValueError, match="commanded target disagrees with snapshot at step 1"):
        record_gt.record_episode("http://engine", tmp_path, task, 3, "public", "office",
                                 3, 1, TargetTracker(Kinematics()), lambda _: action)
    assert not list(tmp_path.iterdir())


def test_response_action_and_terminal_metadata(tmp_path, transcript):
    task, _, action, responses, _ = transcript
    for response in responses:
        response["observation"]["proprio"]["joint_vel"] = [0.12] * 6
        response["info"] = {"speed_scaled": {"tcp_speed": 1}}
    seen = []

    def drive(response):
        seen.append(response)
        return action

    def finish(meta, result, stats):
        assert result is responses[-1]
        meta.update(stats, success=False)

    recorded = record_gt.record_episode("http://engine", tmp_path, task, 3, "public", "office",
                                        6, 1, TargetTracker(Kinematics()), drive, action_uses_response=True,
                                        finish_metadata=finish)
    meta, rows = record_gt.read_episode(tmp_path / recorded["episode"])
    assert seen == responses[:-1]
    assert meta["success"] is False
    assert meta["steps"] == 3 and meta["clamps"] == {"tcp_speed": 3}
    assert all(row["joint_vel"] == [0.12] * 6 for row in rows)


def test_record_step_zero_without_requesting_any_action(tmp_path, transcript):
    task, _, _, _, calls = transcript
    recorded = record_gt.record_episode("http://engine", tmp_path, task, 3, "public", "office",
                                        0, 4, TargetTracker(Kinematics()), lambda _: pytest.fail("unexpected action"))
    _, rows = record_gt.read_episode(tmp_path / recorded["episode"])
    assert recorded["steps"] == 0 and recorded["files"] == 8
    assert len(calls) == 1 and calls[0][0] == "/reset" and calls[0][1]["max_steps"] == 1
    assert len(rows) == 1 and rows[0]["action"] is None


@pytest.mark.parametrize("scan", [False, True])
def test_modal_capture_sends_correct_reset_options(tmp_path, transcript, monkeypatch, scan):
    pytest.importorskip("modal")
    from tools.datagen import modal_app

    task, _, _, responses, calls = transcript
    monkeypatch.setattr(modal_app, "Path", lambda path: tmp_path if path == "/out" else Path(path))
    monkeypatch.setattr(modal_app, "subprocess", SimpleNamespace(run=lambda *args, **kwargs: None))
    commits = []
    monkeypatch.setattr(modal_app, "DATA_VOLUME", SimpleNamespace(commit=lambda: commits.append("rc-data")))
    monkeypatch.setattr(modal_app, "gl_renderer", lambda gl: "NVIDIA L4")
    monkeypatch.setattr(modal_app, "EngineProcesses",
                        lambda gl, **kwargs: nullcontext(SimpleNamespace(urls=["http://engine"], gl=gl)))
    monkeypatch.setattr(record_gt, "load_tasks", lambda _: {task["task_id"]: task})
    catalog = {kit: {} for kit, _ in responses[0]["render_pose"]["parts"].values()}

    provenance = {"pack_revision": "a4979fcf", "git_sha": "abc123", "git_dirty": True}
    result = modal_app._capture("run", 0, [(task["task_id"], 3, "office", "public")],
                                0, catalog, provenance, scan=scan, require_gpu_egl=scan)

    assert result["episodes"] == 1
    assert commits == ["rc-data"]
    assert result["gl"] == ("egl" if scan else None)
    assert calls[0][1]["options"] == ({"profile": "public"} if scan else {"profile": "public", "room": "office"})
    with tarfile.open(tmp_path / "run/b35/000000.tar") as archive:
        with archive.extractfile("example_s3_office_public/meta.json") as stream:
            meta = json.load(stream)
    assert meta["pack_revision"] == "a4979fcf" and meta["protective_stop"] is None
    assert meta["git_sha"] == "abc123" and meta["git_dirty"] is True and meta["end_reason"] == "step_zero"


@pytest.mark.parametrize("room", ["..", "office/workshop", "office\\workshop"])
def test_rejects_unsafe_engine_room(tmp_path, transcript, room):
    task, _, _, responses, _ = transcript
    responses[0]["render_pose"]["room"] = room
    with pytest.raises(ValueError, match="invalid episode room"):
        record_gt.record_episode("http://engine", tmp_path, task, 3, "public", None, 3, 1, None)
    assert not list(tmp_path.iterdir())


def test_rejects_destination_resolving_outside_output(tmp_path, transcript):
    task, _, _, _, _ = transcript
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "outside"
    try:
        (out / "example_s3_office_public").symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("creating symlinks on Windows requires Developer Mode or symlink privileges")
    with pytest.raises(ValueError, match="outside the output directory"):
        record_gt.record_episode("http://engine", out, task, 3, "public", None, 3, 1, None)
    assert not outside.exists()


def test_task_pack_only_indexes_public_tabletop_tasks(tmp_path):
    public = {"task_id": "extra", "kind": "tabletop", "visibility": "public", "goals": []}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [
        public, dict(public, task_id="hidden", visibility="hidden"), dict(public, task_id="cup", kind="cups"),
    ]}))
    assert record_gt.load_tasks(tmp_path) == {"extra": public}


def fake_sweep(monkeypatch, task_ids):
    pending = []
    monkeypatch.setattr(record_gt, "urlopen", lambda *a, **kw: io.StringIO(
        json.dumps({"ready": True, "tasks": task_ids})))

    def record(engine, out, task, seed, profile, room, *args):
        pending.append((task["task_id"], seed, room))
        return {}

    monkeypatch.setattr(record_gt, "record_episode", record)
    return pending


def test_sweep_deduplicates_selections_in_first_seen_order(tmp_path, monkeypatch):
    task_ids = ["b", "a"]
    monkeypatch.setattr(record_gt, "load_tasks", lambda _: {t: {"task_id": t} for t in task_ids})
    pending = fake_sweep(monkeypatch, task_ids)
    assert record_gt.main([
        "--out", str(tmp_path), "--tasks", "b,a,b", "--seeds", "3,1-3,1", "--rooms", "office,workshop,office",
    ]) == 0
    assert pending == [(task, seed, room)
                       for task in task_ids for seed in (3, 1, 2) for room in ("office", "workshop")]


def test_sweep_loads_public_tasks_from_rc_pack_dir(tmp_path, monkeypatch):
    pack = tmp_path / "venue"
    task_dir = pack / "engine/rc_engine/assets/tasks"
    task_dir.mkdir(parents=True)
    (task_dir / "custom.json").write_text(json.dumps({
        "task_id": "custom", "kind": "tabletop", "visibility": "public",
    }))
    monkeypatch.setenv("RC_PACK_DIR", str(pack))
    pending = fake_sweep(monkeypatch, ["custom"])
    assert record_gt.main(["--out", str(tmp_path / "out"), "--rooms", "seed"]) == 0
    assert pending == [("custom", 0, None)]
