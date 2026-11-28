"""Forward kinematics on the simulator's own robot model (B04).

`kinematics_model.xml` is the engine's UR12e + bracket + 2F-140 with every mesh removed, exported by
`tools/expert/export_kinematics.py`. All poses are in the robot base frame (UR `base_link`), the frame of
`proprio.ee_pos` and of `TABLE_Z_M`. Use `joint_pos` (or the commanded target) as input; `ee_pos` /
`ee_quat` are only a cross-check (api.md).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from policy.common.config import ELBOW_INDEX, ELBOW_LIMIT_RAD, HOME_Q, JOINT_LIMIT_RAD, TABLE_Z_M
from policy.config import SAFETY_BOX_BODIES, SAFETY_BOX_MAX, SAFETY_BOX_MIN

MODEL_XML = Path(__file__).with_name("kinematics_model.xml")

# IK (damped least squares on the 6x6 Jacobian, several seeds).
IK_MAX_ITERS = 200
IK_DAMPING = 1e-3
IK_MAX_STEP_RAD = 0.3
IK_POS_TOL_M = 1e-4
IK_ROT_TOL_RAD = 1e-3
# Lowest allowed point of any arm/mount collision primitive above the tabletop.
CLEARANCE_MARGIN_M = 0.01
# Extra seeds around HOME_Q explore other IK branches (deterministic).
N_EXTRA_SEEDS = 12
SEED_SPREAD_RAD = 1.2

ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
TCP_SITE = "gripperframe"  # 2F-140 palm TCP: +z approach, +y finger-open (engine embodiment.py)
TOOL0_BODY = "tool0"
WRIST_CAMERA = "wrist"
ELBOW_BODY = "forearm_link"  # its origin is the elbow joint (engine arm_limits.py)


@dataclass(frozen=True)
class Pose:
    """A frame in the base frame: `position` (3,) in metres, `rotation` (3, 3) with the frame's axes as columns."""

    position: np.ndarray
    rotation: np.ndarray


@dataclass(frozen=True)
class IKResult:
    """`ok` = converged within tolerance, inside joint limits and `clearance_m` >= CLEARANCE_MARGIN_M."""

    q: np.ndarray
    ok: bool
    pos_err_m: float
    rot_err_rad: float
    clearance_m: float
    lowest_geom: str


def down_rotation(yaw: float) -> np.ndarray:
    """A frame whose +z points straight down (-z of the base) and whose +x has heading `yaw`."""
    c, s = math.cos(yaw), math.sin(yaw)
    x = np.array([c, s, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])


def _rot_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation vector taking `current` to `target`, in the base frame."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (target @ current.T).flatten())
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


def _within_limits(q: np.ndarray) -> np.ndarray:
    """Clamp to the runner's joint target limits (±2π; elbow ±160°)."""
    q = np.clip(q, -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD)
    q[ELBOW_INDEX] = np.clip(q[ELBOW_INDEX], -ELBOW_LIMIT_RAD, ELBOW_LIMIT_RAD)
    return q


def nearest_equivalent(q: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Shift each non-elbow joint by multiples of 2π toward `reference`, staying within ±2π."""
    out = np.array(q, dtype=float)
    for j in range(len(out)):
        if j == ELBOW_INDEX:
            continue
        k = round((reference[j] - out[j]) / (2 * math.pi))
        shifted = out[j] + 2 * math.pi * k
        if abs(shifted) <= JOINT_LIMIT_RAD:
            out[j] = shifted
    return out


class Kinematics:
    """FK and Jacobians for the six arm joints. Not thread-safe: one instance per thread."""

    def __init__(self, xml_path: Path = MODEL_XML) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(name) for name in ARM_JOINTS]
        self._qpos_adr = np.array([self.model.jnt_qposadr[j.id] for j in joints])
        self._dof_adr = np.array([self.model.jnt_dofadr[j.id] for j in joints])
        self._tcp = self.model.site(TCP_SITE).id
        self._tool0 = self.model.body(TOOL0_BODY).id
        self._base = self.model.body("base_link").id
        self._box_bodies = [self.model.body(name).id for name in SAFETY_BOX_BODIES]
        self._camera = self.model.camera(WRIST_CAMERA).id
        self._elbow = self.model.body(ELBOW_BODY).id
        # Collision primitives of the arm and the wrist mount; the gripper's own geoms are excluded
        # because the fingers reach the table by design.
        self._clearance_geoms = [
            g for g in range(self.model.ngeom)
            if self.model.geom_contype[g] and not self.model.body(self.model.geom_bodyid[g]).name.startswith("gripper/")
            and self.model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER,
                                             mujoco.mjtGeom.mjGEOM_BOX)
        ]
        rng = np.random.default_rng(0)
        home = np.array(HOME_Q)
        self._extra_seeds = [_within_limits(home + rng.uniform(-SEED_SPREAD_RAD, SEED_SPREAD_RAD, 6))
                             for _ in range(N_EXTRA_SEEDS)]

    def _forward(self, q: Sequence[float]) -> None:
        q = np.asarray(q, dtype=float)
        if q.shape != (len(ARM_JOINTS),):
            raise ValueError(f"expected {len(ARM_JOINTS)} joint values, got shape {q.shape}")
        self.data.qpos[self._qpos_adr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def tcp(self, q: Sequence[float]) -> Pose:
        """Gripper TCP (`gripperframe` site)."""
        self._forward(q)
        return Pose(self.data.site_xpos[self._tcp].copy(), self.data.site_xmat[self._tcp].reshape(3, 3).copy())

    def tool0(self, q: Sequence[float]) -> Pose:
        """UR `tool0` (flange frame, +z along the tool axis); input to `perception.camera.wrist_camera`."""
        self._forward(q)
        return Pose(self.data.xpos[self._tool0].copy(), self.data.xmat[self._tool0].reshape(3, 3).copy())

    def flange_position(self, q: Sequence[float]) -> np.ndarray:
        self._forward(q)
        return self.data.xpos[self._tool0].copy()

    def safety_box_margin(self, q: Sequence[float]) -> float:
        self._forward(q)
        pos = self.data.xpos[self._box_bodies] - self.data.xpos[self._base]
        return float(np.min(np.minimum(pos - SAFETY_BOX_MIN, SAFETY_BOX_MAX - pos)))

    def wrist_camera(self, q: Sequence[float]) -> Pose:
        """Wrist camera in MuJoCo's convention: looks along -z, image-up +y."""
        self._forward(q)
        return Pose(self.data.cam_xpos[self._camera].copy(), self.data.cam_xmat[self._camera].reshape(3, 3).copy())

    def tcp_jacobian(self, q: Sequence[float]) -> np.ndarray:
        """(6, 6) Jacobian of the TCP: rows linear (3) then angular (3), columns the six arm joints."""
        return self._jacobian(q, "tcp")

    def step_speeds(self, target: Sequence[float], dq: Sequence[float], dt: float) -> tuple[float, float]:
        """Commanded (TCP, elbow) speed in m/s of a joint-target change `dq` ending at `target`.

        The engine's rule (arm_limits.SpeedScaler): position Jacobians of `gripperframe` and of the
        `forearm_link` origin, evaluated at the new commanded target.
        """
        self._forward(target)
        mujoco.mj_comPos(self.model, self.data)
        jt = np.zeros((3, self.model.nv))
        je = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jt, None, self._tcp)
        mujoco.mj_jacBody(self.model, self.data, je, None, self._elbow)
        dq = np.asarray(dq, dtype=float)
        return (float(np.linalg.norm(jt[:, self._dof_adr] @ dq)) / dt,
                float(np.linalg.norm(je[:, self._dof_adr] @ dq)) / dt)

    def _jacobian(self, q: Sequence[float], frame: str) -> np.ndarray:
        self._forward(q)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_comPos(self.model, self.data)
        if frame == "tcp":
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self._tcp)
        else:
            body = self.model.cam_bodyid[self._camera]
            mujoco.mj_jac(self.model, self.data, jacp, jacr, self.data.cam_xpos[self._camera], body)
        return np.vstack([jacp[:, self._dof_adr], jacr[:, self._dof_adr]])

    def _frame(self, q: Sequence[float], frame: str) -> Pose:
        if frame == "tcp":
            return self.tcp(q)
        if frame == "wrist_camera":
            return self.wrist_camera(q)
        raise ValueError(f"unknown frame {frame!r}")

    # -------------------------------------------------------------- clearance

    @cached_property
    def _self_collision_pairs(self) -> tuple[tuple[int, int], ...]:
        proximal, distal = [], []
        for g in range(self.model.ngeom):
            if not (self.model.geom_contype[g] or self.model.geom_conaffinity[g]):
                continue
            body = self.model.body(self.model.geom_bodyid[g]).name
            name = self.model.geom(g).name
            if body in ("upper_arm_link", "forearm_link"):
                proximal.append(g)
            elif body.startswith("gripper/") or name.startswith("wrist_") or name == "spacer_collision":
                distal.append(g)
        return tuple((g, h) for g in distal for h in proximal)

    def has_self_clearance(self, q: Sequence[float], margin_m: float) -> bool:
        """Check wrist and gripper primitives at the embedded model's nominal finger pose."""
        self._forward(q)
        return all(mujoco.mj_geomDistance(self.model, self.data, g, h, margin_m, None) >= margin_m
                   for g, h in self._self_collision_pairs)

    def table_clearance(self, q: Sequence[float]) -> tuple[float, str]:
        """Lowest point of any arm/mount collision primitive above the tabletop (m), and that geom's name."""
        self._forward(q)
        lowest, name = math.inf, ""
        for g in self._clearance_geoms:
            z = self.data.geom_xpos[g][2]
            rot = self.data.geom_xmat[g].reshape(3, 3)
            size = self.model.geom_size[g]
            gtype = self.model.geom_type[g]
            if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
                bottom = z - abs(rot[2, 2]) * size[1] - size[0]
            elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                bottom = z - abs(rot[2, 2]) * size[1] - size[0] * math.sqrt(max(0.0, 1 - rot[2, 2] ** 2))
            else:
                bottom = z - float(np.abs(rot[2, :]) @ size)
            if bottom - TABLE_Z_M < lowest:
                lowest, name = bottom - TABLE_Z_M, self.model.geom(g).name
        return lowest, name

    # -------------------------------------------------------------- IK

    def _solve_from(self, target: Pose, q0: np.ndarray, frame: str) -> tuple[np.ndarray, float, float]:
        q = _within_limits(np.array(q0, dtype=float))
        pos_err = rot_err = math.inf
        for _ in range(IK_MAX_ITERS):
            pose = self._frame(q, frame)
            e_pos = target.position - pose.position
            e_rot = _rot_error(pose.rotation, target.rotation)
            pos_err, rot_err = float(np.linalg.norm(e_pos)), float(np.linalg.norm(e_rot))
            if pos_err < IK_POS_TOL_M and rot_err < IK_ROT_TOL_RAD:
                break
            jac = self._jacobian(q, frame)
            err = np.concatenate([e_pos, e_rot])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + IK_DAMPING * np.eye(6), err)
            norm = float(np.max(np.abs(dq)))
            if norm > IK_MAX_STEP_RAD:
                dq *= IK_MAX_STEP_RAD / norm
            q = _within_limits(q + dq)
        return q, pos_err, rot_err

    def solve_ik(self, target: Pose, seed: Sequence[float], frame: str = "tcp", local: bool = False) -> IKResult:
        """IK for `frame` ("tcp" or "wrist_camera") reaching `target`.

        Tries `seed` (normally the commanded target), HOME_Q and fixed perturbations of HOME_Q; among the
        converged solutions inside the limits with table clearance it returns the one closest to `seed`
        (smallest largest joint move). If none qualifies, the best-effort result has ok=False.
        `local=True` tries `seed` only: for dense waypoints along a path that must stay on one branch.
        """
        seed = np.asarray(seed, dtype=float)
        best: IKResult | None = None
        best_key: tuple[float, float] | None = None
        seeds = [seed] if local else [seed, np.array(HOME_Q), *self._extra_seeds]
        for q0 in seeds:
            q, pos_err, rot_err = self._solve_from(target, q0, frame)
            q = nearest_equivalent(q, seed)
            clearance, geom = self.table_clearance(q)
            converged = pos_err < IK_POS_TOL_M * 10 and rot_err < IK_ROT_TOL_RAD * 10
            ok = converged and clearance >= CLEARANCE_MARGIN_M
            result = IKResult(q, ok, pos_err, rot_err, clearance, geom)
            # ok solutions first, then the smallest largest joint move; failures ranked by error.
            key = (0.0, float(np.max(np.abs(q - seed)))) if ok else (1.0, pos_err + rot_err - min(clearance, 0.0))
            if best_key is None or key < best_key:
                best, best_key = result, key
        assert best is not None
        return best

    def look_pose(self, xy: Sequence[float], height_m: float, seed: Sequence[float],
                  yaws: Sequence[float] = tuple(np.linspace(-math.pi, math.pi, 8, endpoint=False))) -> IKResult:
        """Joint target putting the wrist camera `height_m` above the tabletop point `xy`, looking straight down.

        The camera's own heading is free: every yaw in `yaws` is tried and the ok solution closest to `seed`
        wins. MuJoCo cameras look along their -z, so the camera frame's +z points up here.
        """
        position = np.array([xy[0], xy[1], TABLE_Z_M + height_m])
        best: IKResult | None = None
        for yaw in yaws:
            down = down_rotation(yaw)
            camera_rot = np.column_stack([down[:, 0], -down[:, 1], -down[:, 2]])  # -z_cam looks down
            result = self.solve_ik(Pose(position, camera_rot), seed, frame="wrist_camera")
            if best is None or (result.ok, -np.max(np.abs(result.q - np.asarray(seed)))) > (
                    best.ok, -np.max(np.abs(best.q - np.asarray(seed)))):
                best = result
        assert best is not None
        return best
