import json

import numpy as np
import pytest

from tools.train.act_sean.schedule import TASKS, Episode, wave


def test_dart_shards_cover_each_task_seed_once_without_holdouts():
    jobs = [ep for shard in wave(TASKS, 5000, 48, 5) for ep in shard]
    assert len(jobs) == len(TASKS) * 48
    assert len({(ep.task, ep.seed) for ep in jobs}) == len(jobs)
    assert all(5000 <= ep.seed < 5048 for ep in jobs)
    assert {ep.profile for ep in jobs} == {"public", "eval"}
    with pytest.raises(ValueError, match="5000"):
        wave(TASKS, 4999, 48, 5)


def test_dart_offset_is_deterministic_scaled_and_fades_at_boundaries():
    pytest.importorskip("mujoco")
    from tools.train.act_sean.dart import FADE_STEPS, Noise

    class LinearKinematics:
        def tcp_jacobian(self, q):
            return np.eye(6)

    q = np.zeros(6)
    ep = Episode(TASKS[0], 5000, "public")
    noise = Noise(ep)
    kin = LinearKinematics()
    full = noise.offset(kin, q, FADE_STEPS, FADE_STEPS)
    np.testing.assert_array_equal(full, Noise(ep).offset(kin, q, FADE_STEPS, FADE_STEPS))
    assert 0.005 <= np.linalg.norm(full[:3]) <= 0.010
    assert not np.any(noise.offset(kin, q, 0, FADE_STEPS))
    assert not np.any(noise.offset(kin, q, FADE_STEPS, 0))
    assert not np.array_equal(full, Noise(Episode(TASKS[0], 5001, "eval")).offset(kin, q, FADE_STEPS, FADE_STEPS))


def test_dart_recovers_complete_success_without_rerunning_seed(tmp_path):
    pytest.importorskip("mujoco")
    from tools.train.act_sean.dart import recover

    prior = tmp_path / "prior"
    (prior / "episodes").mkdir(parents=True)
    good, broken = Episode(TASKS[0], 5000, "public"), Episode(TASKS[0], 5001, "eval")
    name = f"episodes/{good.task}__{good.profile}__{good.seed}.npz"
    row = {**vars(good), "success": True, "protective_stop": False}
    np.savez(prior / name, meta=np.frombuffer(json.dumps(row).encode(), dtype=np.uint8))
    (prior / f"episodes/{broken.task}__{broken.profile}__{broken.seed}.npz").write_bytes(b"partial")
    out = tmp_path / "new"
    recovered, pending = recover([good, broken], out, [prior])
    assert recovered == [{**row, "file": name}]
    assert pending == [broken]
    assert (out / name).read_bytes() == (prior / name).read_bytes()


def test_dart_restart_reuses_committed_seed_in_current_shard(tmp_path):
    pytest.importorskip("mujoco")
    from tools.train.act_sean.dart import recover

    shard = tmp_path / "shard-000"
    (shard / "episodes").mkdir(parents=True)
    done, missing = Episode(TASKS[0], 5000, "public"), Episode(TASKS[0], 5001, "eval")
    name = f"episodes/{done.task}__{done.profile}__{done.seed}.npz"
    row = {**vars(done), "success": True, "protective_stop": False}
    np.savez(shard / name, meta=np.frombuffer(json.dumps(row).encode(), dtype=np.uint8))

    recovered, pending = recover([done, missing], shard, [])

    assert recovered == [{**row, "file": name}]
    assert pending == [missing]
