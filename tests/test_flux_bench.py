import numpy as np
import pytest

from tools.train.flux.modal_bench import (
    CAMERAS,
    RGB_SHAPE,
    decode_jpegs,
    droid_observation,
    encode_jpegs,
    estimate_act_seconds,
)
from tools.train.flux.modal_lora import DATASET, DATASET_REV, HORIZON, PACK, approved_sources, window_starts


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
