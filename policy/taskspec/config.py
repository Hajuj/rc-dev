"""Tunables and vocabulary of the instruction grammar (B17). Words are lower case."""
from __future__ import annotations

from policy.common.kit import PartKind

# Part nouns (plural forms included) -> kind.
KIND_WORDS: dict[str, PartKind] = {
    "bolt": PartKind.BOLT, "bolts": PartKind.BOLT, "screw": PartKind.BOLT, "screws": PartKind.BOLT,
    "nut": PartKind.NUT, "nuts": PartKind.NUT,
    "washer": PartKind.WASHER, "washers": PartKind.WASHER, "ring": PartKind.WASHER, "rings": PartKind.WASHER,
}
PLURAL_KIND_WORDS = frozenset({"bolts", "screws", "nuts", "washers", "rings"})
# Nouns that name "a part" without its kind ("the smaller one", "the other part").
GENERIC_PART_WORDS = frozenset({"part", "parts", "piece", "pieces", "fastener", "fasteners", "one", "item"})
PRONOUNS = frozenset({"it", "them"})

# Seat nouns.
TRAY_WORDS = frozenset({"tray", "bin", "box", "dish"})
HOLE_WORDS = frozenset({"hole", "holes", "bore", "bores", "opening", "openings"})
POCKET_WORDS = frozenset({"pocket", "pockets", "socket", "sockets", "recess", "recesses", "cavity", "cutout"})
GENERIC_SEAT_WORDS = frozenset({"seats", "spot", "spots", "places", "positions", "home", "homes", "receptacle"})
HEX_WORDS =frozenset({"hex", "hexagonal", "hexagon", "six-sided"})

# Size selectors (comparative or superlative; the scene decides which part they pick).
MIN_WORDS = frozenset({
    "smaller", "smallest", "shorter", "shortest", "little", "littler", "littlest", "thinner", "thinnest",
    "narrower", "narrowest", "small", "short", "lighter", "lightest", "tiny", "skinnier", "slimmer", "lesser", "least",
})
MAX_WORDS = frozenset({
    "larger", "largest", "bigger", "biggest", "longer", "longest", "big", "large", "long", "thicker",
    "thickest", "wider", "widest", "heavier", "heaviest", "fatter", "chunkier", "huge", "greater", "greatest",
})
MID_WORDS = frozenset({"middle", "medium", "mid", "intermediate", "middle-sized", "mid-sized", "medium-sized"})
OTHER_WORDS = frozenset({"other", "remaining", "second", "leftover", "rest"})
ALL_WORDS = frozenset({"both", "all", "each", "every", "two", "three"})

# Seat qualifiers meaning "the seat that fits this part".
MATCH_WORDS = frozenset({
    "matching", "matches", "match", "its", "their", "own", "corresponding", "correspond", "corresponds",
    "fits", "fit", "fitting", "right", "correct", "proper", "sized", "appropriate",
})

# Pose "standing on its head" (only for a bolt).
STANDING_WORDS = frozenset({"standing", "stand", "stands", "upright", "vertical", "vertically", "erect", "upward", "upwards"})
STANDING_PHRASES = ("on its head", "head down", "head-down", "on end", "head first on", "on their heads",
                    "shank-up", "shank up", "pointing up", "points up", "pointing straight up", "straight up")

# Words that put the following part noun in the `on` relation.
ON_MARKERS_BOLT_THROUGH = frozenset({"through", "thru", "via"})          # bolt through a washer
ON_MARKERS_WASHER_ON = frozenset({"onto", "on", "around", "over", "down"})  # washer onto a bolt
ON_MARKERS_WITH = frozenset({"with", "under", "beneath", "below"})        # bolt with the washer under its head

# Clauses that name a part to leave alone.
NEGATION_WORDS = frozenset({"not", "dont", "never", "alone", "untouched", "except", "nor", "stays", "stay",
                            "remain", "remains", "shouldnt", "stationary", "unmoved", "no"})
LEAVE_VERBS = frozenset({"leave", "ignore", "skip", "keep"})

# Clause separators and order markers.
ORDER_WORDS = frozenset({"then", "afterwards", "afterward", "next", "finally", "later", "subsequently", "lastly", "finish"})
ANY_ORDER_PHRASES = ("any order", "either order", "whichever", "either first", "do either", "either one first", "whichever order", "order does not matter",
                     "order doesn't matter", "in no particular order")

# "nearer the tray" / "farther from the robot". Distances are measured from the part to the reference.
NEAR_WORDS = frozenset({"nearer", "nearest", "closer", "closest", "near", "close", "next"})
FAR_WORDS = frozenset({"farther", "farthest", "further", "furthest", "far", "away"})
REFERENCE_WORDS: dict[str, str] = {
    "tray": "tray", "robot": "robot", "arm": "robot", "base": "robot", "you": "robot",
}

# A washer goes over the hole of the largest bolt whose shank passes its bore (M33 -> the M30 hole).
# Tolerance (mm) when an instruction names a seat or part by a measured size ("the 20 mm hole").
SIZE_MATCH_TOL_MM: float = 1.5
# Tray centre in fixture-local millimetres (inner floor centre; kit.TRAY_INNER_X/Y).
TRAY_CENTRE_LOCAL_MM: tuple[float, float] = (-73.5, 0.0)
# Confidence of a pick that the scene could not make unique (several equal candidates, unknown sizes).
AMBIGUOUS_CONFIDENCE: float = 0.4
UNRESOLVED_CONFIDENCE: float = 0.1

# ------------------------------------------------------------------------------- goal-image diff (B18)
# The goal picture's arm pose (pack engine/rc_engine/tasks/tabletop.py GOAL_ARM_Q, with the tool mount's
# 7π/8 yaw from embodiment.py TOOL_MOUNT_YAW); the wrist camera then looks down on the fixture from ~0.6 m.
GOAL_ARM_Q: tuple[float, ...] = (-0.5729, -1.8367, 1.9775, -1.9350, -1.1251, 1.8863 - 7 * 3.141592653589793 / 8)
# Seat samples: a disc of this fraction of the seat mouth radius, in rings of 6, 12, ... points.
GOAL_SAMPLE_RADIUS_FRACTION: float = 0.85
GOAL_SAMPLE_RINGS: int = 3
# A seat counts when this share of its samples is in the image; filled / empty by grey-sample share.
GOAL_MIN_VISIBLE: float = 0.8
GOAL_FILLED_MIN: float = 0.725
GOAL_EMPTY_MAX: float = 0.15
# Confidence after the goal picture confirms the parse, or after it corrected it.
GOAL_AGREE_BONUS: float = 0.3
GOAL_FIXED_CONFIDENCE: float = 0.8
