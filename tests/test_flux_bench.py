import numpy as np
import pytest

from tools.train.flux.modal_bench import CAMERAS, RGB_SHAPE, droid_observation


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
