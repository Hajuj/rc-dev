"""Scene reader: one wrist frame + the FK camera pose -> fixture pose and parts in the robot base frame.

The network (`scene_net.py`) marks part centres and fixture keypoints in the image; this module turns them into
metric estimates. Nothing here estimates depth: every keypoint and every part rests at a known height (the fixture
stands on the table, a part's height follows from its kit id and how it rests), so each pixel is intersected with
that horizontal plane through the exact camera pose from FK. Several views of one scene are merged with
`merge_detections`; `scene_estimate` builds the `SceneEstimate` the controller consumes.

Loads from `<weights>/scene_reader/`; every entry point returns None instead of raising.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import KIT, SEATS, TRAY_FLOOR_Z, TRAY_INNER_X, TRAY_INNER_Y, PartKind, SeatKind
from policy.common.types import FixtureEstimate, PartEstimate, SceneEstimate, StartState
from policy.learned.goal_state import KIT_IDS
from policy.learned.scene_geometry import (
    FIXTURE_KEYPOINTS, MIN_TILT_RAD, MM, STANDING_STATES, keypoint_heights, part_orientation, rest_height,
    robust_fit_fixture, standing_state, symmetry_order, yaw_from_rectified)
from policy.learned.scene_net import IMAGE_SIZE, STATES, STRIDE, SYMMETRY_ORDERS, build_net, camera_vector, normalise

SUBDIR = "scene_reader"
PART_THRESHOLD = 0.30          # centre heatmap score to accept a part
KEYPOINT_THRESHOLD = 0.30
NMS_CELLS = 5                  # one part per 5x5 cells (20 px), whatever its kit id
MAX_PARTS = 24
DIRECTION_STEP_PX = 20.0       # length of the image segment turned into a base-frame heading
MIN_FIXTURE_POINTS = 3
FIXTURE_GOOD_RMS_M = 0.002     # a fit this tight on six or more keypoints has confidence ~1
MERGE_RADIUS_M = 0.03          # two detections of one kind closer than this are the same part
FIXTURE_AGREE_M = 0.02         # a second reader's fixture further than this from the first is not trusted
FIXTURE_AGREE_RAD = 0.05       # ... nor one turned more than this (about 3 degrees)
BLOCK_MARGIN_M = 0.004         # detections inside the block's footprint (shrunk by this) are dropped
BLOCK_X_MM, BLOCK_Y_MM = (-26.0, 125.0), (-115.0, 115.0)
FOOTPRINT_HALF_MM = (125.0, 115.0)   # fixture_v3.json footprint 250 x 230, centred on the fixture origin
MAX_TILT_RAD = math.radians(50.0)
RECTIFIED = "rectified"        # config.json "direction_frame" of weights trained on rectified headings
TILT_HEAD = "heads.tilt."      # weights trained before the tilt head existed load without it (bolts read upright)
_VALID_STATES: dict[PartKind, tuple[str, ...]] = {
    PartKind.BOLT: ("lying", "on_head", "leaning", "head_up"), PartKind.NUT: ("flat", "on_edge"),
    PartKind.WASHER: ("flat",)}


@dataclass(frozen=True)
class PartDetection:
    """One part seen in one view. `yaw` is the base-frame heading of its yaw axis (None when it has none)."""

    kit_id: str
    state: str
    score: float
    position: tuple[float, float, float]
    yaw: float | None
    pixel: tuple[float, float]
    tilt: float = 0.0            # a bolt on its head: lean from vertical (rad)

    @property
    def kind(self) -> PartKind:
        return KIT[self.kit_id].kind


@dataclass(frozen=True)
class ViewReading:
    """What one frame shows. `fixture` is None when too few keypoints were found for a fit."""

    fixture: FixtureEstimate | None
    fixture_points: int
    fixture_rms_m: float
    parts: tuple[PartDetection, ...]


class SceneReader:
    """Wraps the network; one forward pass per look."""

    def __init__(self, net: Any, device: Any, reads_tilt: bool = True, rectified: bool = True) -> None:
        self.net, self.device, self.reads_tilt, self.rectified = net, device, reads_tilt, rectified

    @classmethod
    def load(cls, weights_dir: str | Path, device: str = "cpu", subdir: str = SUBDIR) -> SceneReader | None:
        """The reader from `<weights_dir>/<subdir>/` (default `scene_reader/`), or None when it is absent or
        unreadable. CPU by default: it runs a few times per episode, and a CUDA context would add gigabytes to the
        judged peak memory."""
        try:
            import torch
            from safetensors.torch import load_file

            folder = Path(weights_dir) / subdir
            if not folder.is_dir():
                return None
            config = json.loads((folder / "config.json").read_text())
            if list(config.get("kit_ids", KIT_IDS)) != list(KIT_IDS) or \
                    list(config.get("keypoints", FIXTURE_KEYPOINTS)) != list(FIXTURE_KEYPOINTS):
                raise ValueError("config.json does not match this code's kit ids / keypoints")
            net = build_net()
            result = net.load_state_dict(load_file(str(folder / config["weights"])), strict=False)
            if result.unexpected_keys or any(not key.startswith(TILT_HEAD) for key in result.missing_keys):
                raise ValueError(f"weights do not fit the network: {result}")
            target = torch.device(device)
            return cls(net.to(target).eval(), target, reads_tilt=not result.missing_keys,
                       rectified=config.get("direction_frame") == RECTIFIED)
        except Exception as exc:  # noqa: BLE001 - a missing or broken model must never stop the policy
            print(f"[scene_reader] not loaded: {exc!r}", flush=True)
            return None

    def read(self, image_rgb: Any, camera: Any) -> ViewReading | None:
        """`image_rgb`: (360, 640, 3) uint8 wrist frame; `camera`: `policy.perception.camera.Camera` of that frame
        (from `Kinematics().wrist_camera(joint_pos)`). None on any problem."""
        try:
            return decode(self.forward(image_rgb, camera), camera, self.rectified)
        except Exception as exc:  # noqa: BLE001
            print(f"[scene_reader] read failed: {exc!r}", flush=True)
            return None

    def forward(self, image_rgb: Any, camera: Any) -> dict[str, np.ndarray]:
        """Network maps as numpy arrays: heatmaps as probabilities, offsets in cells, the rest raw."""
        import torch

        frame = np.asarray(image_rgb)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected an RGB frame, got shape {frame.shape}")
        if frame.shape[:2] != IMAGE_SIZE:
            import cv2

            frame = cv2.resize(frame, (IMAGE_SIZE[1], IMAGE_SIZE[0]), interpolation=cv2.INTER_AREA)
        batch = normalise(torch.from_numpy(np.ascontiguousarray(frame)).to(self.device).unsqueeze(0))
        vector = torch.tensor([camera_vector(camera.position[2], camera.rotation, camera.focal_px, TABLE_Z_M)],
                              dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            out = self.net(batch, vector)
            maps = {"parts": torch.sigmoid(out["parts"]), "keypoints": torch.sigmoid(out["keypoints"]),
                    "offset": torch.sigmoid(out["offset"]), "state": out["state"], "direction": out["direction"],
                    "tilt": out["tilt"] if self.reads_tilt else torch.zeros_like(out["tilt"])}
            best = maps["parts"].max(dim=1, keepdim=True).values
            pooled = torch.nn.functional.max_pool2d(best, NMS_CELLS, stride=1, padding=NMS_CELLS // 2)
            maps["peaks"] = (pooled == best) & (best > PART_THRESHOLD)
        return {name: value[0].float().cpu().numpy() for name, value in maps.items()}


def decode(maps: dict[str, np.ndarray], camera: Any, rectified: bool = True) -> ViewReading:
    """Network maps of one frame -> metric fixture pose and part detections. `rectified`: the direction head
    gives headings in the rectified image frame (`scene_geometry.rectified_direction`); older weights give the
    raw image direction of the part's axis."""
    fixture, points, rms = _decode_fixture(maps, camera)
    parts = _decode_parts(maps, camera, rectified)
    return ViewReading(fixture, points, rms, tuple(parts))


def _pixel(maps: dict[str, np.ndarray], cx: int, cy: int) -> tuple[float, float]:
    return ((cx + float(maps["offset"][0, cy, cx])) * STRIDE, (cy + float(maps["offset"][1, cy, cx])) * STRIDE)


def _decode_fixture(maps: dict[str, np.ndarray], camera: Any) -> tuple[FixtureEstimate | None, int, float]:
    heat = maps["keypoints"]
    heights = keypoint_heights()
    names, points, weights = [], [], []
    for index, name in enumerate(FIXTURE_KEYPOINTS):
        cy, cx = np.unravel_index(int(heat[index].argmax()), heat[index].shape)
        score = float(heat[index, cy, cx])
        if score < KEYPOINT_THRESHOLD:
            continue
        point = camera.backproject_to_plane(np.array([_pixel(maps, int(cx), int(cy))]), float(heights[index]))[0]
        if not np.isfinite(point).all():
            continue
        names.append(name)
        points.append(point[:2])
        weights.append(score)
    if len(names) < MIN_FIXTURE_POINTS:
        return None, len(names), math.inf
    fit = robust_fit_fixture(np.array(points), names, weights)
    if fit is None or fit[3] < MIN_FIXTURE_POINTS:
        return None, len(names), math.inf
    (x, y), yaw, rms, used = fit
    confidence = min(1.0, used / 6.0) * min(1.0, FIXTURE_GOOD_RMS_M / max(rms, 1e-6))
    return FixtureEstimate((x, y, TABLE_Z_M), yaw, float(confidence)), used, rms


def _decode_parts(maps: dict[str, np.ndarray], camera: Any, rectified: bool) -> list[PartDetection]:
    heat = maps["parts"]
    ys, xs = np.nonzero(maps["peaks"][0])
    scores = heat[:, ys, xs]
    order = np.argsort(-scores.max(axis=0))[:MAX_PARTS]
    detections = []
    for i in order:
        cx, cy = int(xs[i]), int(ys[i])
        kit_id = KIT_IDS[int(scores[:, i].argmax())]
        kind = KIT[kit_id].kind
        logits = maps["state"][:, cy, cx]
        state = max(_VALID_STATES[kind], key=lambda s: float(logits[STATES.index(s)]))
        pixel = _pixel(maps, cx, cy)
        tilt = 0.0
        if state in STANDING_STATES:
            tilt = min(max(float(maps["tilt"][0, cy, cx]), 0.0), MAX_TILT_RAD)
            tilt = tilt if tilt >= MIN_TILT_RAD else 0.0
            state = standing_state(tilt)
        z = TABLE_Z_M + rest_height(kit_id, state, tilt)
        point = camera.backproject_to_plane(np.array([pixel]), z)[0]
        if not np.isfinite(point).all():
            continue
        yaw = None
        symmetry = symmetry_order(kit_id, state)
        if symmetry in SYMMETRY_ORDERS and (state not in STANDING_STATES or tilt > 0.0):
            slot = SYMMETRY_ORDERS.index(symmetry)
            c, s = maps["direction"][2 * slot:2 * slot + 2, cy, cx]
            phi = math.atan2(float(s), float(c)) / symmetry
            if rectified:
                yaw = yaw_from_rectified(phi, camera.rotation)
            else:
                ahead = (pixel[0] + DIRECTION_STEP_PX * math.cos(phi), pixel[1] + DIRECTION_STEP_PX * math.sin(phi))
                tip = camera.backproject_to_plane(np.array([ahead]), z)[0]
                if np.isfinite(tip).all():
                    yaw = math.atan2(float(tip[1] - point[1]), float(tip[0] - point[0]))
        detections.append(PartDetection(kit_id, state, float(scores[:, i].max()),
                                        (float(point[0]), float(point[1]), float(z)), yaw,
                                        (float(pixel[0]), float(pixel[1])), tilt))
    return detections


# ---------------------------------------------------------------- views -> scene

def merge_detections(known: Sequence[PartDetection], new: Sequence[PartDetection],
                     radius_m: float = MERGE_RADIUS_M) -> list[PartDetection]:
    """Union of two views' detections: a new detection within `radius_m` of a known one of the same kind is the
    same part, and the higher-scoring of the two is kept."""
    merged = list(known)
    for detection in new:
        twin = next((i for i, other in enumerate(merged) if other.kind == detection.kind and
                     math.dist(other.position[:2], detection.position[:2]) < radius_m), None)
        if twin is None:
            merged.append(detection)
        elif detection.score > merged[twin].score:
            merged[twin] = detection
    return merged


def fixture_local(fixture: FixtureEstimate, xy: Sequence[float]) -> tuple[float, float]:
    """Base-frame xy -> fixture-local millimetres."""
    c, s = math.cos(fixture.yaw), math.sin(fixture.yaw)
    dx, dy = xy[0] - fixture.position[0], xy[1] - fixture.position[1]
    return (c * dx + s * dy) / MM, (-s * dx + c * dy) / MM


def fixture_distance(fixture: FixtureEstimate, xy: Sequence[float]) -> float:
    """Distance (m) from a base-frame xy to the fixture's footprint (tray and block); 0 inside it."""
    lx, ly = fixture_local(fixture, xy)
    return math.hypot(max(abs(lx) - FOOTPRINT_HALF_MM[0], 0.0), max(abs(ly) - FOOTPRINT_HALF_MM[1], 0.0)) * MM


def better_fixture(a: FixtureEstimate | None, b: FixtureEstimate | None) -> FixtureEstimate | None:
    if a is None or b is None:
        return a or b
    return b if b.confidence > a.confidence else a


def part_estimate(track_id: str, detection: PartDetection, fixture: FixtureEstimate | None) -> PartEstimate | None:
    """A detection as the controller's `PartEstimate`. None for a detection on the fixture block (a false alarm
    on a seat, or a part already placed: neither is something to pick)."""
    position, in_seat = detection.position, ""
    if fixture is not None:
        lx, ly = fixture_local(fixture, position[:2])
        margin = BLOCK_MARGIN_M / MM
        if BLOCK_X_MM[0] + margin < lx < BLOCK_X_MM[1] - margin and BLOCK_Y_MM[0] + margin < ly < BLOCK_Y_MM[1] - margin:
            return None
        if TRAY_INNER_X[0] < lx < TRAY_INNER_X[1] and TRAY_INNER_Y[0] < ly < TRAY_INNER_Y[1]:
            in_seat = "tray"
            position = (position[0], position[1], position[2] + TRAY_FLOOR_Z * MM)
    orientation = part_orientation(detection.kit_id, detection.state, detection.yaw or 0.0, detection.tilt)
    return PartEstimate(track_id=track_id, part_id=detection.kit_id, position=position, orientation=orientation,
                        start_state=StartState(detection.state), confidence=detection.score, in_seat=in_seat)


def scene_estimate(fixture: FixtureEstimate, detections: Sequence[PartDetection], step: int = 0) -> SceneEstimate:
    """The merged detections as a `SceneEstimate` (track ids `part0`, `part1`, ... in detection order)."""
    parts = []
    for detection in detections:
        part = part_estimate(f"part{len(parts)}", detection, fixture)
        if part is not None:
            parts.append(part)
    return SceneEstimate(fixture=fixture, parts=tuple(parts), step=step)


def refreshed(scene: SceneEstimate, track_id: str, detections: Sequence[PartDetection],
              radius_m: float, near_xy: Sequence[float] | None = None) -> SceneEstimate | None:
    """`scene` with `track_id` moved to where a new look shows it: the nearest detection of the same kind within
    `radius_m` of `near_xy` (default: its last position), same kit id preferred, that is not another known part
    still where the scene has it. None when the look does not show it."""
    part = scene.part(track_id)
    if part is None or part.kit is None:
        return None
    centre = part.position[:2] if near_xy is None else near_xy
    others = [p.position[:2] for p in scene.parts if p.track_id != track_id and p.kit is not None
              and p.kit.kind == part.kit.kind]
    candidates = [d for d in detections if d.kind == part.kit.kind and
                  math.dist(d.position[:2], centre) < radius_m and
                  not any(math.dist(d.position[:2], xy) < MERGE_RADIUS_M for xy in others)]
    if not candidates:
        return None
    best = min(candidates, key=lambda d: (d.kit_id != part.part_id, math.dist(d.position[:2], centre)))
    # Keep the kit id of the first identification: a part does not change size, a second look can misjudge it.
    update = part_estimate(track_id, replace(best, kit_id=part.part_id, position=(
        best.position[0], best.position[1], TABLE_Z_M + rest_height(part.part_id, best.state, best.tilt))),
        scene.fixture)
    if update is None:
        return None
    return replace(scene, parts=tuple(update if p.track_id == track_id else p for p in scene.parts))


def with_bore_poses(scene: SceneEstimate, bore_tracks: Sequence[str], detections: Sequence[PartDetection],
                    radius_m: float = MERGE_RADIUS_M) -> SceneEstimate:
    """`scene` with each bolt in `bore_tracks` moved to the nearest detection of the same kit id and start state
    within `radius_m` (from a second, more precise reader). Only xy and orientation change: track id, kit id,
    start state and height stay from the first identification. A bolt with no such detection is left as it is.

    Why only bolts going into a bore: the precise reader shifts where along the shaft a bolt is held, which
    helps the 2-2.5 mm bore clearance but moved tray drops onto the tray rim."""
    tracks = set(bore_tracks)
    parts = []
    for part in scene.parts:
        if part.track_id in tracks and part.kit is not None and part.kit.kind == PartKind.BOLT:
            near = [d for d in detections if d.kit_id == part.part_id and d.state == part.start_state.value
                    and math.dist(d.position[:2], part.position[:2]) < radius_m]
            if near:
                best = min(near, key=lambda d: math.dist(d.position[:2], part.position[:2]))
                moved = part_estimate(part.track_id, replace(best, position=(
                    best.position[0], best.position[1], part.position[2])), scene.fixture)
                if moved is not None and moved.in_seat == part.in_seat:
                    part = replace(part, position=moved.position, orientation=moved.orientation)
        parts.append(part)
    return replace(scene, parts=tuple(parts))


def bore_bolt_tracks(placements: Sequence[Any]) -> tuple[str, ...]:
    """Track ids of the parts that a task puts into a fixture bore (HOLE seat)."""
    return tuple(p.part_track_id for p in placements
                 if p.seat_kind == SeatKind.HOLE or (p.seat in SEATS and SEATS[p.seat].kind == SeatKind.HOLE))


def agreeing_fixture(precise: FixtureEstimate | None, main: FixtureEstimate | None) -> FixtureEstimate | None:
    """`precise` when it agrees with `main` (within FIXTURE_AGREE_M and FIXTURE_AGREE_RAD), else `main`. A single
    bad view of the second reader must not move every seat; the main reader stays the reference."""
    if precise is None or main is None:
        return main
    turn = abs((precise.yaw - main.yaw + math.pi) % (2 * math.pi) - math.pi)
    if math.dist(precise.position[:2], main.position[:2]) > FIXTURE_AGREE_M or turn > FIXTURE_AGREE_RAD:
        return main
    return precise
