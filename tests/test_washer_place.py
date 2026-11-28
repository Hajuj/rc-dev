from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from policy.common.config import HOME_Q  # noqa: E402
from policy.common.types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, TaskSpec  # noqa: E402
from policy.controller.state_machine import Controller, Phase  # noqa: E402
from policy.controller.washer_place import washer_grasp  # noqa: E402


@pytest.mark.parametrize(("x", "wraps"), [(0.36, False), (0.385, True)])
def test_washer_retries_cycle_through_clear_yaws_near_fixture(x: float, wraps: bool) -> None:
    kin = SimpleNamespace(solve_ik=lambda *_args, **_kwargs: SimpleNamespace(ok=True, q=np.array(HOME_Q)),
                          flange_position=lambda _: np.zeros(3))
    controller = Controller(kin)
    fixture = FixtureEstimate((0.55, 0.0, -0.187), yaw=0.0)
    washer = PartEstimate("ring", "washer_m33", (x, 0.04, -0.1845), (1.0, 0.0, 0.0, 0.0))
    scene = SceneEstimate(fixture, (washer,))
    spec = TaskSpec((Placement("ring", "tray"),))
    clear = washer_grasp(washer, fixture, controller.params).yaws
    attempts = controller.params.max_grasp_retries + 1
    if wraps:
        assert len(clear) == 2 < attempts
    else:
        assert attempts <= len(clear) < 16

    visited = []
    for _ in range(attempts):
        controller.plan(scene, spec, HOME_Q, 1.0)
        assert controller.state.phase == Phase.DESCEND
        visited.append(controller.state.grasp_yaw)
        controller._retry(np.array(HOME_Q))
        controller._queue.clear()

    assert visited == [clear[i % len(clear)] for i in range(attempts)]
    assert controller.state.placement_index == 1
