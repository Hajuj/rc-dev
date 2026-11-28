"""Perception interface. Scaffold (BOARD B12-B16)."""
from __future__ import annotations

from typing import Any, Mapping

from policy.common.types import SceneEstimate


class Perception:
    """Estimates the fixture and part poses from the three current views (and the goal views)."""

    def load(self, weights_dir: str | None) -> None:
        """Load models from the /weights snapshot (v1). v0 needs nothing. TODO(Ricktho)."""

    def estimate(self, obs: Mapping[str, Any]) -> SceneEstimate:
        """`obs` is the /act request body (images are base64 JPEGs). TODO(Ricktho, B12-B13)."""
        raise NotImplementedError
