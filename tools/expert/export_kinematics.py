"""Export the engine's UR12e + 2F-140 model without meshes to policy/kinematics_model.xml (B04).

The policy loads that file for FK, IK and collision checks, so its kinematics are the simulator's own.
Mesh geoms (visual and collision) and their mesh/texture/material assets are dropped; joints, bodies,
sites, cameras and the primitive collision geoms (arm capsules, mount boxes) stay.

Usage (from the repo root, pack/ unzipped):
    PYTHONPATH=pack/engine uv run --no-project --with mujoco==4.0.1 --with numpy --with pillow \
        python -m tools.expert.export_kinematics
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "policy" / "kinematics_model.xml"


def stripped_robot_spec() -> mujoco.MjSpec:
    try:
        from rc_engine import embodiment
    except ImportError as exc:  # dev-only: rc_engine lives in pack/engine, not in the judged image (KSI-019)
        raise SystemExit("needs the contestant pack's engine on sys.path (pack/engine)") from exc

    spec = embodiment.robot_spec()
    # Some bodies take mass from their mesh geoms; pin the compiled inertia before the meshes go.
    model = spec.compile()
    for body in spec.bodies[1:]:
        b = model.body(body.name)
        body.explicitinertial = True
        body.mass = float(b.mass[0])
        body.ipos = b.ipos.tolist()
        body.iquat = b.iquat.tolist()
        body.inertia = b.inertia.tolist()
    for geom in list(spec.geoms):
        if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_MESH):
            spec.delete(geom)
    for asset in [*spec.meshes, *spec.materials, *spec.textures]:
        spec.delete(asset)
    for geom in spec.geoms:
        geom.material = ""
    spec.meshdir = ""
    spec.texturedir = ""
    spec.modelname = "rc_kinematics"
    return spec


def main() -> int:
    spec = stripped_robot_spec()
    spec.compile()
    OUT.write_text(spec.to_xml(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)} ({OUT.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
