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
