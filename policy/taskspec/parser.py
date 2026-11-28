"""Instruction (+ goal images) -> TaskSpec: the closed-grammar parse bound to the observed scene."""
from __future__ import annotations

from typing import Any, Mapping

from policy.common.types import SceneEstimate, TaskSpec

from .grammar import Program, parse_text
from .resolve import resolve


def parse(instruction: str, scene: SceneEstimate, goal_obs: Mapping[str, Any] | None = None) -> TaskSpec:
    """Resolve the instruction against the observed parts into a TaskSpec. Never raises.

    `goal_obs` is reserved for the goal-image cross-check (B18); unused until then.
    """
    try:
        return resolve(parse_text(instruction), scene)
    except Exception as exc:  # noqa: BLE001 - act() must never raise
        print(f"[taskspec] parse failed: {exc!r}", flush=True)
        return TaskSpec((), instruction=instruction, confidence=0.0, notes=(f"parse failed: {exc!r}",))


__all__ = ["Program", "parse", "parse_text", "resolve"]
