"""Scene labels for the step-0 scene reader: what a reset shows, in the robot base frame and in wrist pixels.

`scene_views(env, obs, rng)` is called right after `env.reset()`. It records the fixture pose and every live part
(kit id, pose, start state), and for each wrist view (the reset's own at HOME plus random top-down looks): the
camera pose from our own FK (the pose the policy will use), the pixel of every fixture keypoint and part centre,
the image direction of each part's yaw axis, how much of each part is visible and what hides its centre.
Engine poses are in the world frame; the base frame sits `BASE_Z` above it with no rotation.
"""
from __future__ import annotations

import math
import random
from typing import Any, Sequence

import numpy as np

from policy.common.config import HOME_Q, TABLE_Z_M
from policy.common.kit import KIT, PartKind
from policy.controller.grasp import classify_bolt, classify_nut
from policy.kinematics import Kinematics, Pose, down_rotation
from policy.learned.scene_geometry import (
    FIXTURE_KEYPOINTS, SURVEY_HEIGHT_M, SURVEY_XY_M, fixture_keypoints_base)
from policy.perception.camera import camera_from_mujoco
from tools.expert.expert import BASE_Z, PARKED_Z, _matrix_to_quat

WRIST = "wrist"
_kin: Kinematics | None = None


def _kinematics() -> Kinematics:
    global _kin
    if _kin is None:
        _kin = Kinematics()
    return _kin


def segmentation(env: Any, camera: str = WRIST) -> np.ndarray:
    """Per-pixel body id of the nearest geom in the policy's wrist frame (-1 where there is none)."""
    import mujoco

    cam = next(c for c in env.spec.cameras if c.name == camera)
    renderer = env._renderer(cam.width, cam.height)  # noqa: SLF001 - the env's own frame renderer
    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(env.data, camera=camera)
        seg = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    geom, kind = seg[:, :, 0], seg[:, :, 1]
    body = np.full(geom.shape, -1, dtype=np.int32)
    is_geom = (kind == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
    body[is_geom] = env.model.geom_bodyid[geom[is_geom]]
    return body


def _owner_names(env: Any) -> dict[int, str]:
    """body id -> "fixture", "robot", "table"/other, or a part name."""
    model = env.model
    names: dict[int, str] = {}
    part_of = {body: name for name, body in env.part_body.items()}
    fixture = model.body("fixture").id
    for body in range(model.nbody):
        root, owner = body, ""
        while root > 0 and not owner:
            if root in part_of:
                owner = part_of[root]
            elif root == fixture:
                owner = "fixture"
            elif model.body(root).name in ("base_link", "base", "shoulder_link") or \
                    model.body(root).name.startswith(("gripper/", "tool", "wrist_", "flange")):
                owner = "robot"
            root = int(model.body_parentid[root])
        names[body] = owner or "world"
    return names


# Extra wrist views per scene: the camera looking straight down from a random height over a random table point.
# "high" looks are surveys of the spawn area, "low" looks are close looks at one part.
LOOK_HEIGHTS_M = {"look_high": (0.52, 0.82), "look_low": (0.18, 0.50)}
LOOK_X_M, LOOK_Y_M = (0.40, 0.90), (-0.50, 0.20)
LOOK_PART_JITTER_M = 0.06
AXIS_STEP_M = 0.02


def _part_axis(kit_id: str, state: str, rot: np.ndarray) -> np.ndarray | None:
    """Base-frame direction that carries the part's yaw: a bolt's head direction, a flat nut's flat normal, an
    on-edge nut's axis. None when the part has no yaw (washers, standing bolts)."""
    kit = KIT.get(kit_id)
    if kit is None or kit.kind == PartKind.WASHER:
        return None
    if kit.kind == PartKind.BOLT:
        return rot[:, 0] if state in ("lying", "leaning") else None
    return rot[:, 0] if state == "flat" else rot[:, 2]


def static_parts(env: Any) -> list[dict]:
    """Every live part: name, kit id, base-frame pose, start state, whether a goal moves it."""
    goal_parts = {g.part for g in env.task.goals}
    parts = []
    for name, task_part in env._parts.items():  # noqa: SLF001 - engine has no public part table
        pos, rot = env.part_pose(name)
        if pos[2] < PARKED_Z:
            continue
        kit_id = task_part.part.part_id
        kit = KIT.get(kit_id)
        if kit is not None and kit.kind == PartKind.BOLT:
            state = classify_bolt(rot[:, 0]).value
        elif kit is not None and kit.kind == PartKind.NUT:
            state = classify_nut(rot).value
        else:
            state = "flat"
        axis = _part_axis(kit_id, state, rot)
        parts.append({"name": name, "kit": kit_id, "goal": name in goal_parts,
                      "pos": [round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2] - BASE_Z), 5)],
                      "quat": [round(float(v), 6) for v in _matrix_to_quat(rot)], "state": state,
                      "yaw": None if axis is None else round(math.atan2(axis[1], axis[0]), 5),
                      "axis": None if axis is None else [round(float(v), 5) for v in axis]})
    return parts


def view_label(env: Any, joint_pos: Sequence[float], parts: list[dict], fixture: tuple[float, float, float]) -> dict:
    """What the wrist camera sees with the arm at `joint_pos` (the env's data must already be at that pose).
    Pixels are (u right, v down) in the 640x360 wrist frame."""
    kin = _kinematics()
    pose = kin.wrist_camera(joint_pos)
    camera = camera_from_mujoco(pose.position, pose.rotation)
    body_map = segmentation(env)
    owners = _owner_names(env)
    height, width = body_map.shape

    def pixel_info(point: np.ndarray) -> tuple[list[float], bool, str]:
        u, v = camera.project(np.asarray(point, float)[None])[0]
        inside = bool(np.isfinite([u, v]).all() and 0 <= u < width and 0 <= v < height)
        hit = owners.get(int(body_map[int(v), int(u)]), "world") if inside else ""
        return [round(float(u), 2), round(float(v), 2)], inside, hit

    keypoints = []
    for point in fixture_keypoints_base(fixture[:2], fixture[2]):
        px, inside, hit = pixel_info(point)
        keypoints.append([px[0], px[1], int(inside), "" if hit in ("fixture", "world") else hit])
    seen = []
    for part in parts:
        centre = np.array(part["pos"])
        px, inside, hit = pixel_info(centre)
        entry = {"px": px, "in_frame": inside, "hidden_by": "" if hit in (part["name"], "world") else hit,
                 "visible_px": int((body_map == env.part_body[part["name"]]).sum())}
        if part["axis"] is not None:
            tip = camera.project((centre + AXIS_STEP_M * np.array(part["axis"]))[None])[0]
            entry["dir"] = round(math.atan2(float(tip[1] - px[1]), float(tip[0] - px[0])), 5)
        seen.append(entry)
    return {"joint_pos": [float(v) for v in joint_pos],
            "camera": {"pos": [float(v) for v in pose.position], "rot": [float(v) for v in pose.rotation.flatten()],
                       "focal_px": camera.focal_px},
            "keypoints": keypoints, "parts": seen}


def _look_joints(rng: random.Random, kind: str, parts: list[dict]) -> np.ndarray | None:
    """Joint target of one random top-down look, or None when IK finds no safe pose."""
    lo, hi = LOOK_HEIGHTS_M[kind]
    height = rng.uniform(lo, hi)
    if kind == "look_high" and rng.random() < 0.5:      # near the policy's own survey pose
        xy = (SURVEY_XY_M[0] + rng.uniform(-0.05, 0.05), SURVEY_XY_M[1] + rng.uniform(-0.05, 0.05))
        height = SURVEY_HEIGHT_M + rng.uniform(-0.06, 0.06)
    elif kind == "look_low" and parts and rng.random() < 0.8:
        target = rng.choice(parts)["pos"]
        xy = (target[0] + rng.uniform(-1, 1) * LOOK_PART_JITTER_M, target[1] + rng.uniform(-1, 1) * LOOK_PART_JITTER_M)
    else:
        xy = (rng.uniform(*LOOK_X_M), rng.uniform(*LOOK_Y_M))
    # One random camera heading at a time (not `look_pose`'s nearest-to-HOME choice): the policy may look from
    # any heading, and the first safe solution is several times cheaper than trying all eight.
    kin = _kinematics()
    position = np.array([xy[0], xy[1], TABLE_Z_M + height])
    for yaw in rng.sample([i * math.pi / 4 for i in range(8)], 3):
        down = down_rotation(yaw)
        rotation = np.column_stack([down[:, 0], -down[:, 1], -down[:, 2]])
        result = kin.solve_ik(Pose(position, rotation), HOME_Q, frame="wrist_camera")
        if result.ok:
            return result.q
    return None


def scene_views(env: Any, obs: Any, rng: random.Random, looks: Sequence[str] = ("look_high", "look_low")
                ) -> tuple[dict, dict[str, np.ndarray]]:
    """(label, {view name: RGB frame}) for the reset's own wrist view ("home") and the extra `looks`.

    The extra views are rendered by placing the arm at the look pose (kinematically; parts and gripper as they
    are) and restoring the state afterwards."""
    import mujoco

    fixture_body = env.model.body("fixture").id
    xmat = env.data.xmat[fixture_body]
    fixture = (float(env.data.xpos[fixture_body][0]), float(env.data.xpos[fixture_body][1]),
               float(math.atan2(xmat[3], xmat[0])))
    parts = static_parts(env)
    views = {"home": view_label(env, [float(v) for v in obs.joint_pos], parts, fixture)}
    frames: dict[str, np.ndarray] = {}
    cam = next(c for c in env.spec.cameras if c.name == WRIST)
    qpos, qvel = env.data.qpos.copy(), env.data.qvel.copy()
    try:
        for kind in looks:
            q = _look_joints(rng, kind, parts)
            if q is None:
                continue
            env.data.qpos[:len(q)] = q
            mujoco.mj_forward(env.model, env.data)
            frames[kind] = env._grab(env.data, WRIST, (cam.width, cam.height))  # noqa: SLF001 - the policy's frame
            views[kind] = view_label(env, q, parts, fixture)
    finally:
        env.data.qpos[:], env.data.qvel[:] = qpos, qvel
        mujoco.mj_forward(env.model, env.data)
    label = {"fixture": [round(v, 6) for v in fixture], "keypoint_names": list(FIXTURE_KEYPOINTS),
             "parts": parts, "views": views}
    return label, frames
