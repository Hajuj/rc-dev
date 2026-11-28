"""Check the swept arm and gripper against the fixture for bolt-to-hole motions."""
from __future__ import annotations

from collections.abc import Sequence
from math import cos, sin

import mujoco
import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import FIXTURE_TOP_Z, TRAY_INNER_X, TRAY_INNER_Y
from policy.common.types import FixtureEstimate, PartEstimate
from policy.config import ControllerParams
from policy.kinematics import MODEL_XML


# Oriented bounds of the Robotiq housing and linkage meshes omitted from the IK XML (metres).
_GRIPPER_BOUNDS = {
    "base_mount": ("0 0 0", ".0071 .0376 .0376", "0 .707107 0 .707107"),
    "base": ("0 0 .0436", ".0376 .0426 .0466", "1 0 0 0"),
    "driver": ("-.0002 .00404 .00446", ".0121 .0118 .0332", ".391646 .920116 0 0"),
    "coupler": ("-.00023 .04042 -.01556", ".0087 .0137 .0494", ".572251 .416861 -.416993 .569977"),
    "spring_link": (".00182 .04992 -.00111", ".0063 .02 .0569", ".516038 .48579 -.502851 .494828"),
    "follower": ("-.0002 .01808 -.01459", ".0077 .0134 .0282", ".823381 .567490 0 0"),
}


class BoltClearance:
    def __init__(self, params: ControllerParams) -> None:
        wall = params.bolt_fixture_wall_m
        block_min_x = TRAY_INNER_X[1] * 0.001
        xmax = -TRAY_INNER_X[0] * 0.001 + wall
        half_y = TRAY_INNER_Y[1] * 0.001 + wall
        block_height = FIXTURE_TOP_Z * 0.001
        tray_height = params.bolt_fixture_tray_height_m
        boxes = (
            ("bolt_block", (block_min_x + xmax) / 2, block_height / 2, (xmax - block_min_x) / 2, block_height / 2),
            ("bolt_tray", (block_min_x - xmax) / 2, tray_height / 2, (block_min_x + xmax) / 2, tray_height / 2),
        )
        geoms = "".join(f'<geom name="{name}" type="box" pos="{x} 0 {z}" size="{hx} {half_y} {hz}" '
                        f'conaffinity="3" margin="{params.bolt_collision_margin_m}"/>'
                        for name, x, z, hx, hz in boxes)
        xml = MODEL_XML.read_text()
        xml = xml.replace('<geom name="forearm_collision"', '<geom name="forearm_collision" conaffinity="3"')
        for link, (pos, size, quat) in _GRIPPER_BOUNDS.items():
            names = (link,) if link.startswith("base") else (f"left_{link}", f"right_{link}")
            for name in names:
                at = xml.index(">", xml.index(f'<body name="gripper/{name}"')) + 1
                geom = f'<geom class="gripper/collision" type="box" pos="{pos}" size="{size}" quat="{quat}" ' \
                       'contype="2" conaffinity="0" mass="0"/>'
                xml = xml[:at] + geom + xml[at:]
        washer_probe = ('<body mocap="true"><geom name="washer_probe" type="cylinder" size=".03 .002" '
                        'contype="0" conaffinity="0"/></body>')
        xml = xml.replace("</worldbody>", f'<body mocap="true">{geoms}</body>{washer_probe}</worldbody>')
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.finger_pads = np.array([self.model.geom(f"gripper/{side}_pad1").id for side in ("left", "right")])
        self.washer_probe = self.model.geom("washer_probe").id
        grip_joints = ("driver", "spring_link", "follower")
        self.jaws = np.array([
            int(self.model.joint(f"gripper/{side}_{link}_joint").qposadr[0])
            for side in ("right", "left") for link in grip_joints
        ])
        self.gripper_range = float(self.model.joint("gripper/right_driver_joint").range[0])
        self.data.mocap_pos[0, 2] = TABLE_Z_M

    def clear(self, path: Sequence[np.ndarray], fixture: FixtureEstimate, opening: float,
              finger_clearance: float | None = None) -> bool:
        self.data.mocap_pos[0, :2] = fixture.position[:2]
        self.data.mocap_quat[0] = (cos(fixture.yaw / 2), 0.0, 0.0, sin(fixture.yaw / 2))
        self._set_opening(opening)
        for q in path:
            self.data.qpos[:6] = q
            mujoco.mj_fwdPosition(self.model, self.data)
            if self.data.ncon:
                return False
            if finger_clearance is not None:
                pads = self.finger_pads
                vertical = self.data.geom_xmat[pads, 6:]
                bottom = self.data.geom_xpos[pads, 2] - np.sum(np.abs(vertical) * self.model.geom_size[pads], axis=1)
                if np.any(bottom < TABLE_Z_M + finger_clearance):
                    return False
        return True

    def _set_opening(self, opening: float) -> None:
        angle = (1.0 - opening) * self.gripper_range
        self.data.qpos[self.jaws] = (angle, angle, -angle) * 2

    def washer_contact_opening(self, q: np.ndarray, washer: PartEstimate, opening: float,
                               samples: int) -> float:
        """Opening at two-pad contact with a flat washer at its observed depth; zero if no pinch is found."""
        kit = washer.kit
        assert kit is not None
        self.model.geom_size[self.washer_probe, :2] = (kit.outer_diameter * 0.0005, kit.height * 0.0005)
        self.data.mocap_pos[1] = washer.position
        self.data.qpos[:6] = q

        def pinches(value: float) -> bool:
            self._set_opening(value)
            mujoco.mj_kinematics(self.model, self.data)
            return all(mujoco.mj_geomDistance(self.model, self.data, int(pad), self.washer_probe, 1.0, None) <= 0.0
                       for pad in self.finger_pads)

        previous = opening
        for value in np.linspace(opening, 0.0, samples + 1):
            if pinches(value):
                for _ in range(samples):
                    middle = (value + previous) / 2
                    if pinches(middle):
                        value = middle
                    else:
                        previous = middle
                return float(value)
            previous = value
        return 0.0
