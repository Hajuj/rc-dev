"""B04: FK of policy/kinematics_model.xml matches the engine's own robot model.

The engine comparisons need the contestant pack (pack/engine) and are skipped without it; the model-only
tests always run, as in the judged image where pack/ is absent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from policy.common.config import ELBOW_INDEX, ELBOW_LIMIT_RAD, HOME_Q  # noqa: E402
from policy.kinematics import ARM_JOINTS, MODEL_XML, Kinematics  # noqa: E402

PACK = Path(__file__).resolve().parents[1] / "pack"
PACK_ENGINE = PACK / "engine"
# kinematics_model.xml is exported from the venue pack; other pack versions have a different tool mount.
VENUE_PACK = "f864e36"
N_RANDOM = 100
TOL_M = 1e-4  # B04 done-when: < 0.1 mm


def random_q(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.uniform(-np.pi, np.pi, size=(n, len(ARM_JOINTS)))
    q[:, ELBOW_INDEX] = rng.uniform(-ELBOW_LIMIT_RAD, ELBOW_LIMIT_RAD, size=n)
    return q


@pytest.fixture(scope="module")
def kin() -> Kinematics:
    return Kinematics()


@pytest.fixture(scope="module")
def engine():
    """The engine's compiled robot model and data, and a function returning a frame in base_link."""
    if not (PACK_ENGINE / "rc_engine" / "embodiment.py").is_file():
        pytest.skip("pack/engine not unzipped (bash tools/get_pack.sh <zip>)")
    published = (PACK / "PUBLISHED_FROM").read_text(encoding="utf-8").strip() if (PACK / "PUBLISHED_FROM").is_file() else ""
    if not published.startswith(VENUE_PACK):
        pytest.skip(f"pack/ is {published[:7] or 'unknown'}, not the venue zip {VENUE_PACK}: re-unzip it")
    sys.path.insert(0, str(PACK_ENGINE))
    try:
        from rc_engine import embodiment
    finally:
        sys.path.remove(str(PACK_ENGINE))
    model = embodiment.robot_spec().compile()
    data = mujoco.MjData(model)
    qadr = [model.jnt_qposadr[model.joint(name).id] for name in ARM_JOINTS]
    base = model.body("base_link").id

    def frame(q, kind: str, name: str) -> tuple[np.ndarray, np.ndarray]:
        data.qpos[qadr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        if kind == "site":
            i = model.site(name).id
            pos, rot = data.site_xpos[i], data.site_xmat[i].reshape(3, 3)
        elif kind == "body":
            i = model.body(name).id
            pos, rot = data.xpos[i], data.xmat[i].reshape(3, 3)
        else:
            i = model.camera(name).id
            pos, rot = data.cam_xpos[i], data.cam_xmat[i].reshape(3, 3)
        r_base = data.xmat[base].reshape(3, 3)
        return r_base.T @ (pos - data.xpos[base]), r_base.T @ rot

    return frame


def test_model_is_self_contained() -> None:
    text = MODEL_XML.read_text(encoding="utf-8")
    assert "file=" not in text, "kinematics_model.xml must not reference mesh or texture files"
    assert MODEL_XML.stat().st_size < 200 * 1024


def test_rejects_wrong_joint_count(kin: Kinematics) -> None:
    with pytest.raises(ValueError):
        kin.tcp([0.0] * 5)


def test_tcp_matches_engine(kin: Kinematics, engine) -> None:
    worst = 0.0
    for q in random_q(N_RANDOM):
        pos, rot = engine(q, "site", "gripperframe")
        pose = kin.tcp(q)
        worst = max(worst, float(np.linalg.norm(pose.position - pos)))
        np.testing.assert_allclose(pose.rotation, rot, atol=1e-6)
    assert worst < TOL_M, f"worst TCP error {worst * 1e3:.4f} mm"


def test_tool0_and_wrist_camera_match_engine(kin: Kinematics, engine) -> None:
    for q in random_q(20, seed=1):
        for kind, name, ours in (("body", "tool0", kin.tool0(q)), ("camera", "wrist", kin.wrist_camera(q))):
            pos, rot = engine(q, kind, name)
            np.testing.assert_allclose(ours.position, pos, atol=TOL_M, err_msg=name)
            np.testing.assert_allclose(ours.rotation, rot, atol=1e-6, err_msg=name)


def test_home_tcp_is_above_table_and_pointing_down(kin: Kinematics) -> None:
    from policy.common.config import TABLE_Z_M

    pose = kin.tcp(HOME_Q)
    assert pose.position[2] > TABLE_Z_M + 0.05
    assert pose.rotation[2, 2] < -0.9  # approach axis (+z) points at the table


def test_ik_rejects_arm_through_table(kin: Kinematics) -> None:
    clearance, geom = kin.table_clearance(HOME_Q)
    assert geom and np.isfinite(clearance) and clearance > 0

    q = [0.0, 0.7, -1.6, -3.8, 1.57, 0.0]
    result = kin.solve_ik(kin.tcp(q), q, local=True)
    assert result.lowest_geom == "upper_arm_collision"
    assert result.clearance_m < 0
    assert not result.ok


def test_jacobian_matches_finite_differences(kin: Kinematics) -> None:
    eps = 1e-6
    for q in random_q(5, seed=2):
        jac = kin.tcp_jacobian(q)
        p0 = kin.tcp(q).position
        for j in range(len(ARM_JOINTS)):
            dq = q.copy()
            dq[j] += eps
            np.testing.assert_allclose(jac[:3, j], (kin.tcp(dq).position - p0) / eps, atol=1e-5)
