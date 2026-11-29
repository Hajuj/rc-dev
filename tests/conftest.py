"""Shared test setup: eval switches a developer or a gate run may have exported must not leak into the tests."""
from __future__ import annotations

import pytest

EVAL_SWITCHES = ("RC_CONTACT_PROBE", "RC_SAFETY_STOP", "RC_CONTACT_GATE", "RC_CONTACT_LIMITS")


@pytest.fixture(autouse=True)
def _no_eval_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in EVAL_SWITCHES:
        monkeypatch.delenv(name, raising=False)
