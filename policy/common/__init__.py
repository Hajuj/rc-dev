"""Shared types, kit geometry and team config. Stdlib only; safe to import at runtime and in tools."""
from .config import HF_ORG, HOME_Q
from .kit import KIT, SEATS, KitPart, FixtureSeat, PartKind, SeatKind, matching_seat
from .types import FixtureEstimate, PartEstimate, Placement, SceneEstimate, StartState, TaskSpec

__all__ = [
    "HF_ORG", "HOME_Q", "KIT", "SEATS", "KitPart", "FixtureSeat", "PartKind", "SeatKind", "matching_seat",
    "FixtureEstimate", "PartEstimate", "Placement", "SceneEstimate", "StartState", "TaskSpec",
]
