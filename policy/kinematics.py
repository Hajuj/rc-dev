"""Forward kinematics on the simulator's own robot model (B04).

`kinematics_model.xml` is the engine's UR12e + bracket + 2F-140 with every mesh removed, exported by
`tools/expert/export_kinematics.py`. All poses are in the robot base frame (UR `base_link`), the frame of
`proprio.ee_pos` and of `TABLE_Z_M`. Use `joint_pos` (or the commanded target) as input; `ee_pos` /
`ee_quat` are only a cross-check (api.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

MODEL_XML = Path(__file__).with_name("kinematics_model.xml")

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


@dataclass(frozen=True)
class Pose:
    """A frame in the base frame: `position` (3,) in metres, `rotation` (3, 3) with the frame's axes as columns."""

    position: np.ndarray
    rotation: np.ndarray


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
        self._camera = self.model.camera(WRIST_CAMERA).id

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

    def wrist_camera(self, q: Sequence[float]) -> Pose:
        """Wrist camera in MuJoCo's convention: looks along -z, image-up +y."""
        self._forward(q)
        return Pose(self.data.cam_xpos[self._camera].copy(), self.data.cam_xmat[self._camera].reshape(3, 3).copy())

    def tcp_jacobian(self, q: Sequence[float]) -> np.ndarray:
        """(6, 6) Jacobian of the TCP: rows linear (3) then angular (3), columns the six arm joints."""
        self._forward(q)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self._tcp)
        return np.vstack([jacp[:, self._dof_adr], jacr[:, self._dof_adr]])
