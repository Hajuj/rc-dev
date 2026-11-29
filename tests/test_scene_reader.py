"""Scene reader (policy/learned/scene_reader.py): decoding network maps into metric estimates, merging views."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q, TABLE_Z_M  # noqa: E402
from policy.common.types import FixtureEstimate, StartState  # noqa: E402
from policy.learned.goal_state import KIT_IDS  # noqa: E402
from policy.learned.scene_geometry import (  # noqa: E402
    FIXTURE_KEYPOINTS, fixture_keypoints_base, rectified_direction, rest_height)
from policy.learned.scene_net import HEADS, IMAGE_SIZE, STATES, STRIDE  # noqa: E402
from policy.learned.scene_reader import (  # noqa: E402
    PartDetection, SceneReader, decode, merge_detections, part_estimate, refreshed, scene_estimate)

FIXTURE = ((0.56, 0.02), -1.34)


@pytest.fixture(scope="module")
def camera():
    from policy.kinematics import Kinematics
    from policy.perception.camera import camera_from_mujoco

    pose = Kinematics().wrist_camera(HOME_Q)
    return camera_from_mujoco(pose.position, pose.rotation)


def _empty_maps() -> dict[str, np.ndarray]:
    h, w = IMAGE_SIZE[0] // STRIDE, IMAGE_SIZE[1] // STRIDE
    maps = {name: np.zeros((channels, h, w), np.float32) for name, channels in HEADS.items()}
    maps["peaks"] = np.zeros((1, h, w), bool)
    return maps


def _mark(maps: dict[str, np.ndarray], head: str, channel: int, pixel: np.ndarray) -> tuple[int, int]:
    cx, cy = int(pixel[0] // STRIDE), int(pixel[1] // STRIDE)
    maps[head][channel, cy, cx] = 0.9
    maps["offset"][:, cy, cx] = (pixel[0] / STRIDE - cx, pixel[1] / STRIDE - cy)
    return cx, cy


def _scene_maps(camera, part_xy=(0.62, -0.3), kit="nut_m30", state="flat", yaw=0.4) -> dict[str, np.ndarray]:
    """Network maps as a perfect network would give them for one fixture and one part."""
    maps = _empty_maps()
    for index, point in enumerate(fixture_keypoints_base(*FIXTURE)):
        pixel = camera.project(point[None])[0]
        if 0 <= pixel[0] < IMAGE_SIZE[1] and 0 <= pixel[1] < IMAGE_SIZE[0]:
            _mark(maps, "keypoints", index, pixel)
    centre = np.array([*part_xy, TABLE_Z_M + rest_height(kit, state)])
    pixel = camera.project(centre[None])[0]
    cx, cy = _mark(maps, "parts", KIT_IDS.index(kit), pixel)
    maps["peaks"][0, cy, cx] = True
    maps["state"][STATES.index(state), cy, cx] = 5.0
    phi = rectified_direction(yaw, camera.rotation)
    maps["direction"][4:6, cy, cx] = (math.cos(6 * phi), math.sin(6 * phi))       # the 6-fold slot
    return maps


def test_decode_recovers_fixture_and_part(camera):
    reading = decode(_scene_maps(camera), camera)
    assert reading.fixture is not None and reading.fixture_points >= 6
    assert math.dist(reading.fixture.position[:2], FIXTURE[0]) < 2e-4
    assert abs(reading.fixture.yaw - FIXTURE[1]) < math.radians(0.05) and reading.fixture.confidence > 0.9
    (part,) = reading.parts
    assert (part.kit_id, part.state) == ("nut_m30", "flat")
    assert math.dist(part.position[:2], (0.62, -0.3)) < 2e-4
    assert abs(math.remainder(part.yaw - 0.4, math.pi / 3)) < math.radians(0.01)   # exact even in the oblique view


def test_image_direction_decoding_of_older_weights(camera):
    """Weights without `direction_frame: rectified` give the raw image direction: a few degrees off when oblique."""
    maps = _scene_maps(camera)
    ys, xs = np.nonzero(maps["peaks"][0])
    centre = np.array([0.62, -0.3, TABLE_Z_M + rest_height("nut_m30", "flat")])
    a, b = camera.project(np.stack([centre, centre + 0.02 * np.array([math.cos(0.4), math.sin(0.4), 0.0])]))
    phi = math.atan2(b[1] - a[1], b[0] - a[0])
    maps["direction"][4:6, ys[0], xs[0]] = (math.cos(6 * phi), math.sin(6 * phi))
    (part,) = decode(maps, camera, rectified=False).parts
    assert abs(math.remainder(part.yaw - 0.4, math.pi / 3)) < math.radians(9.0)


def test_top_down_view_gives_exact_yaw():
    from policy.perception.camera import Camera

    down = Camera(305.0, IMAGE_SIZE[1], IMAGE_SIZE[0], np.eye(3), np.array([0.6, -0.2, TABLE_Z_M + 0.7]))
    for yaw in (0.4, -1.0, 2.9):
        (part,) = decode(_scene_maps(down, yaw=yaw), down).parts
        assert math.dist(part.position[:2], (0.62, -0.3)) < 2e-4
        assert abs(math.remainder(part.yaw - yaw, math.pi / 3)) < math.radians(0.3)


def test_decode_without_keypoints_gives_no_fixture(camera):
    maps = _scene_maps(camera)
    maps["keypoints"][:] = 0.0
    reading = decode(maps, camera)
    assert reading.fixture is None and len(reading.parts) == 1


def test_state_is_restricted_to_the_kit_kind(camera):
    maps = _scene_maps(camera, kit="washer_m33", state="flat")
    ys, xs = np.nonzero(maps["peaks"][0])
    maps["state"][:, ys[0], xs[0]] = 0.0
    maps["state"][STATES.index("lying"), ys[0], xs[0]] = 9.0       # impossible for a washer
    (part,) = decode(maps, camera).parts
    assert part.state == "flat" and part.yaw is None


def _detection(kit="nut_m24", xy=(0.6, -0.3), score=0.8, state="flat") -> PartDetection:
    return PartDetection(kit, state, score, (*xy, TABLE_Z_M + rest_height(kit, state)), 0.0, (100.0, 100.0))


def test_merge_keeps_the_better_view_of_one_part():
    home = [_detection(score=0.5), _detection("bolt_m16x50", (0.5, -0.2), 0.9, "lying")]
    survey = [_detection("nut_m30", (0.61, -0.3), 0.9), _detection("washer_m33", (0.8, -0.4), 0.7)]
    merged = merge_detections(home, survey)
    assert [d.kit_id for d in merged] == ["nut_m30", "bolt_m16x50", "washer_m33"]


def test_scene_estimate_drops_block_detections_and_flags_the_tray():
    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    on_block = _detection(xy=(0.56 + 0.077, 0.02))              # over a hex pocket
    in_tray = _detection("washer_m33", (0.56 - 0.07, 0.02))
    free = _detection("bolt_m24x70", (0.6, -0.3), state="lying")
    scene = scene_estimate(fixture, [on_block, in_tray, free])
    assert [(p.part_id, p.in_seat) for p in scene.parts] == [("washer_m33", "tray"), ("bolt_m24x70", "")]
    assert scene.parts[1].start_state == StartState.LYING and not scene.privileged
    assert part_estimate("x", on_block, None) is not None       # without a fixture nothing is dropped


def test_refreshed_moves_only_the_looked_at_part():
    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    scene = scene_estimate(fixture, [_detection("nut_m30", (0.6, -0.3), state="on_edge"), _detection("nut_m24", (0.8, -0.4))])
    look = [_detection("nut_m24", (0.63, -0.31), 0.9), _detection("washer_m33", (0.6, -0.3))]
    update = refreshed(scene, "part0", look, 0.15)
    moved = update.part("part0")
    assert moved.part_id == "nut_m30" and moved.start_state == StartState.FLAT        # kit id kept, pose updated
    assert math.dist(moved.position[:2], (0.63, -0.31)) < 1e-9
    assert math.isclose(moved.position[2], TABLE_Z_M + rest_height("nut_m30", "flat"))
    assert update.part("part1") == scene.part("part1")
    assert refreshed(scene, "part0", [_detection("nut_m24", (0.9, 0.2))], 0.15) is None


def test_missing_weights_give_no_reader(tmp_path):
    assert SceneReader.load(tmp_path) is None


def test_network_shapes_and_reader_on_noise(tmp_path, camera):
    """The untrained network runs end to end and the reader returns a reading (never raises) on a noise frame."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import json

    from safetensors.torch import save_file

    from policy.learned.scene_net import build_net

    net = build_net()
    out = net(torch.zeros(1, 3, *IMAGE_SIZE), torch.tensor([[0.65, 0.0, 0.39, 0.92, 305.0]]))
    assert {name: tuple(v.shape[1:]) for name, v in out.items()} == {
        name: (channels, IMAGE_SIZE[0] // STRIDE, IMAGE_SIZE[1] // STRIDE) for name, channels in HEADS.items()}
    folder = tmp_path / "scene_reader"
    folder.mkdir()
    save_file(net.state_dict(), str(folder / "scene_reader.safetensors"))
    (folder / "config.json").write_text(json.dumps({"weights": "scene_reader.safetensors", "kit_ids": list(KIT_IDS),
                                                    "keypoints": list(FIXTURE_KEYPOINTS)}))
    reader = SceneReader.load(tmp_path)
    assert reader is not None
    frame = np.random.default_rng(0).integers(0, 255, (*IMAGE_SIZE, 3), dtype=np.uint8)
    assert reader.read(frame, camera) is not None
    assert reader.read(np.zeros((4, 4)), camera) is None


def test_fixture_distance():
    from policy.learned.scene_reader import fixture_distance

    fixture = FixtureEstimate((0.56, 0.02, TABLE_Z_M), 0.0)
    assert fixture_distance(fixture, (0.56, 0.02)) == 0.0                      # inside the footprint
    assert math.isclose(fixture_distance(fixture, (0.56 + 0.125 + 0.03, 0.02)), 0.03, abs_tol=1e-9)
    assert math.isclose(fixture_distance(fixture, (0.56 - 0.125 - 0.03, 0.02 + 0.115 + 0.04)), 0.05, abs_tol=1e-9)


# ------------------------------------------------- an upright bolt whose lean the network misjudges

BOLT_XY = (0.62, -0.30)


def _standing_bolt_maps(camera, kit: str, tilt_deg: float) -> dict[str, np.ndarray]:
    """An upright bolt on its head at `BOLT_XY`, centre pixel exact, with the tilt head saying `tilt_deg`."""
    maps = _empty_maps()
    centre = np.array([*BOLT_XY, TABLE_Z_M + rest_height(kit, "on_head")])
    cx, cy = _mark(maps, "parts", KIT_IDS.index(kit), camera.project(centre[None])[0])
    maps["peaks"][0, cy, cx] = True
    maps["state"][STATES.index("on_head"), cy, cx] = 5.0
    maps["tilt"][0, cy, cx] = math.radians(tilt_deg)
    return maps


@pytest.mark.parametrize("kit", ["bolt_m24x70", "bolt_m30x100"])
def test_a_leaning_read_also_carries_the_upright_centre(camera, kit):
    """The read lean picks the plane the centre pixel is projected onto, so a misread lean moves the centre.
    The detection keeps where the same pixel puts an upright bolt."""
    (leaning,) = decode(_standing_bolt_maps(camera, kit, 21.0), camera).parts
    assert leaning.state == "on_head" and leaning.tilt == pytest.approx(math.radians(21.0))
    assert math.dist(leaning.position[:2], BOLT_XY) > 3e-4          # the bias: 0.5-0.7 mm from HOME
    assert math.dist(leaning.upright_xy, BOLT_XY) < 1e-6
    (upright,) = decode(_standing_bolt_maps(camera, kit, 0.0), camera).parts
    assert upright.upright_xy is None and math.dist(upright.position[:2], BOLT_XY) < 1e-6


def _washer_on_bolt_scene(camera, tilt_deg: float, kit: str = "bolt_m30x100"):
    from policy.common.types import Placement

    washer = _detection("washer_m33", (0.70, -0.35))
    (bolt,) = decode(_standing_bolt_maps(camera, kit, tilt_deg), camera).parts
    detections = [washer, bolt]
    scene = scene_estimate(FixtureEstimate((*FIXTURE[0], TABLE_Z_M), FIXTURE[1]), detections)
    assert [part.part_id for part in scene.parts] == ["washer_m33", kit]
    return scene, detections, (Placement("part0", "", on="part1"),)


@pytest.mark.parametrize("tilt_deg", [12.0, 21.0, 36.0])
def test_washer_base_read_as_leaning_is_stood_upright_where_it_stands(camera, tilt_deg):
    from policy.config import DEFAULT_PARAMS
    from policy.controller.washer_stack import washer_on_bolt
    from policy.learned.scene_geometry import part_orientation
    from policy.learned.scene_reader import upright_washer_bases

    scene, detections, placements = _washer_on_bolt_scene(camera, tilt_deg)
    fixed = upright_washer_bases(scene, detections, placements, DEFAULT_PARAMS.washer_base_upright_min_down)
    base = fixed.part("part1")
    assert math.dist(base.position[:2], BOLT_XY) < 1e-6
    assert base.position[2] == pytest.approx(TABLE_Z_M + rest_height("bolt_m30x100", "on_head"))
    assert base.orientation == part_orientation("bolt_m30x100", "on_head", 0.0)
    assert fixed.part("part0") == scene.part("part0") and fixed.fixture == scene.fixture
    release, approach = washer_on_bolt(base, 0.0, 0.135, DEFAULT_PARAMS)      # what the controller then plans
    assert math.dist(release.position[:2], BOLT_XY) < 1e-6 and math.dist(approach[:2], BOLT_XY) < 1e-6


def test_other_bolts_keep_the_pose_they_were_read_with(camera):
    from policy.common.types import Placement
    from policy.learned.scene_reader import upright_washer_bases

    scene, detections, placements = _washer_on_bolt_scene(camera, 8.0)        # inside the old limit: as read
    assert upright_washer_bases(scene, detections, placements, 0.98) == scene
    assert upright_washer_bases(scene, detections, placements, 1.0) != scene  # the knob: every on-head base
    scene, detections, placements = _washer_on_bolt_scene(camera, 40.0)       # read as leaning: not a base
    assert scene.part("part1").start_state == StartState.LEANING
    assert upright_washer_bases(scene, detections, placements, 0.98) == scene
    scene, detections, _ = _washer_on_bolt_scene(camera, 21.0)                # not under a washer: as read
    for placements in ((Placement("part1", "tray"),), (Placement("part0", "tray"),), ()):
        assert upright_washer_bases(scene, detections, placements, 0.98) == scene
