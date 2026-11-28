"""Goal state: what the goal images show, as a small closed vocabulary.

The goal views are rendered from the episode's own start with every goal part in its seat, so the picture alone
says which kit part ends in which hole or pocket, what lies (or stands) in the tray, and whether a washer sits on a
standing bolt. That is everything a TaskSpec needs except the order. This module turns goals into training targets
and network outputs back into goals; it has no torch dependency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

KIT_IDS: tuple[str, ...] = (
    "bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33",
    "nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20",
)
BOLTS: tuple[str, ...] = tuple(k for k in KIT_IDS if k.startswith("bolt_"))
WASHERS: tuple[str, ...] = tuple(k for k in KIT_IDS if k.startswith("washer_"))
SEATS: tuple[str, ...] = ("bore_m16", "bore_m24", "bore_m30", "hex_m24", "hex_m30", "hex_m36")
EMPTY = "empty"
STACK_SEPARATOR = "+"          # "washer_m33+bolt_m30x100": the bolt stands in the hole through the washer
# Every occupant a fixture seat can show: nothing, one kit part, or a washer with a bolt through it.
OCCUPANTS: tuple[str, ...] = (EMPTY, *KIT_IDS, *(f"{w}{STACK_SEPARATOR}{b}" for w in WASHERS for b in BOLTS))
TRAY_COUNT_CLASSES = 3         # 0, 1, 2 or more of one kit part in the tray
NO_BOLT = "none"
ON_BOLT_CLASSES: tuple[str, ...] = (NO_BOLT, *BOLTS)

Goal = tuple[str, str, str, str]  # (kit id, seat, kit id of the part it sits on, pose): the engine's Goal by kit id


@dataclass(frozen=True)
class GoalState:
    """The end state read from the goal images. Probabilities are the reader's own (1.0 for ground truth)."""

    seats: dict[str, str] = field(default_factory=dict)        # seat id -> occupant (EMPTY when free)
    tray: dict[str, int] = field(default_factory=dict)         # kit id -> how many lie or stand in the tray
    standing: tuple[str, ...] = ()                             # bolts that stand on their head in the tray
    on_bolt: dict[str, str] = field(default_factory=dict)      # washer kit id -> the standing bolt it sits on
    confidence: float = 1.0                                    # lowest head probability behind this reading

    def goals(self) -> list[Goal]:
        """The engine-style goals this state implies (washer goals before the bolts that go through them)."""
        out: list[Goal] = []
        for seat in SEATS:
            occupant = self.seats.get(seat, EMPTY)
            if occupant == EMPTY:
                continue
            if STACK_SEPARATOR in occupant:
                washer, bolt = occupant.split(STACK_SEPARATOR)
                out += [(washer, seat, "", ""), (bolt, seat, washer, "")]
            else:
                out.append((occupant, seat, "", ""))
        for kit_id in KIT_IDS:
            # `standing` records that one bolt of this kit stands; further copies of it lie (see `state_from_goals`).
            poses = ["standing" if kit_id in self.standing else "", *[""] * (self.tray.get(kit_id, 0) - 1)]
            out += [(kit_id, "tray", "", pose) for pose in poses[:self.tray.get(kit_id, 0)]]
        out += [(washer, "", bolt, "") for washer, bolt in self.on_bolt.items()]
        return out


def state_from_goals(goals: list[Goal] | list[list[str]]) -> GoalState:
    """Ground-truth goal state for a task's goals given by kit id.

    Two limits of the vocabulary, both outside every task we have seen (a task has at most 4 parts): the tray count
    of one kit part tops out at `TRAY_COUNT_CLASSES - 1` (a third identical part is not represented), and of several
    identical bolts in the tray only one is recorded as standing."""
    seats = {seat: EMPTY for seat in SEATS}
    tray: dict[str, int] = {}
    standing: list[str] = []
    on_bolt: dict[str, str] = {}
    stacked: dict[str, tuple[str, str]] = {}
    for kit_id, seat, on, pose in (tuple(g) for g in goals):
        if seat == "tray":
            tray[kit_id] = tray.get(kit_id, 0) + 1
            if pose == "standing" and kit_id not in standing:
                standing.append(kit_id)
        elif seat and on:
            stacked[seat] = (on, kit_id)
        elif seat:
            seats.setdefault(seat, EMPTY)
            if seat not in stacked:
                seats[seat] = kit_id
        elif on:
            on_bolt[kit_id] = on
    for seat, (washer, bolt) in stacked.items():
        seats[seat] = f"{washer}{STACK_SEPARATOR}{bolt}"
    return GoalState(seats, tray, tuple(standing), on_bolt)


# ---------------------------------------------------------------- targets <-> class indices
HEAD_SIZES: dict[str, tuple[int, int]] = {     # head -> (slots, classes per slot); "standing" is one logit per bolt
    "seats": (len(SEATS), len(OCCUPANTS)),
    "tray": (len(KIT_IDS), TRAY_COUNT_CLASSES),
    "standing": (len(BOLTS), 1),
    "on_bolt": (len(WASHERS), len(ON_BOLT_CLASSES)),
}


def encode(state: GoalState) -> dict[str, list[int]]:
    """Class index per slot for every head (training targets)."""
    return {
        "seats": [OCCUPANTS.index(state.seats.get(seat, EMPTY)) for seat in SEATS],
        "tray": [min(state.tray.get(kit_id, 0), TRAY_COUNT_CLASSES - 1) for kit_id in KIT_IDS],
        "standing": [int(bolt in state.standing) for bolt in BOLTS],
        "on_bolt": [ON_BOLT_CLASSES.index(state.on_bolt.get(washer, NO_BOLT)) for washer in WASHERS],
    }


def decode(indices: dict[str, list[int]], confidence: float = 1.0) -> GoalState:
    """Inverse of `encode` (a tray count of 2 stands for two or more)."""
    return GoalState(
        seats={seat: OCCUPANTS[i] for seat, i in zip(SEATS, indices["seats"])},
        tray={kit_id: n for kit_id, n in zip(KIT_IDS, indices["tray"]) if n},
        standing=tuple(bolt for bolt, flag in zip(BOLTS, indices["standing"]) if flag),
        on_bolt={washer: ON_BOLT_CLASSES[i] for washer, i in zip(WASHERS, indices["on_bolt"]) if i},
        confidence=confidence,
    )
