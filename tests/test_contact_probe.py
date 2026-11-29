from inspect import signature
from types import SimpleNamespace

from tools.eval.contact_probe import install


def test_probe_preserves_reset_options_for_the_engine_dispatcher():
    class SafetyMeter:
        def measure(self, data):
            return (0.0, 0.0, 0.0)

    class TabletopEnv:
        def reset(self, seed, *, options=None):
            return seed, options

        def step(self, action):
            return action

    original = signature(TabletopEnv.reset)
    install(SimpleNamespace(SafetyMeter=SafetyMeter), SimpleNamespace(TabletopEnv=TabletopEnv))
    assert signature(TabletopEnv.reset) == original
    assert TabletopEnv().reset(9, options={"room": "real_cell"}) == (9, {"room": "real_cell"})
