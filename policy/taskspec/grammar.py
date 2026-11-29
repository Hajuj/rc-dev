"""Instruction text -> scene-free `Program` (B17).

The grammar is closed over the kit: every instruction names parts by kind plus a selector (size word,
M-size, measured size, "nearer the tray") and a seat (tray, the matching hole or hex pocket, a hole by
size, on a bolt, through a washer, standing). Parts the instruction says to leave alone ("the nut stays
put", "without moving the washer") become `avoid` references. `resolve.py` binds the program to the
observed parts, so the same program can be re-resolved when perception learns more (sizes from close looks).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from policy.common.kit import PartKind

from . import config as C

SEAT_TRAY = "tray"
SEAT_HOLE = "hole"
SEAT_POCKET = "hex_pocket"
POSE_STANDING = "standing"


@dataclass(frozen=True)
class PartRef:
    """Which part a phrase means. Empty selectors mean "the only part of this kind"."""

    kind: PartKind | None = None
    size: str = ""                 # "min" | "max" | "mid"
    metric: int | None = None      # "M24"
    length_mm: float | None = None  # "the 100 mm bolt", "the 60 mm washer" (any kit dimension)
    near: str = ""                 # "tray" | "robot": the part nearest to it
    far: bool = False              # with `near`: the part farthest from it instead
    plural: bool = False           # "both bolts", "the nuts": every task part of the kind
    other: bool = False            # "the other bolt": not one already placed
    pronoun: bool = False          # "it": the previous step's part

    @property
    def selective(self) -> bool:
        return bool(self.size or self.metric or self.length_mm or self.near)


@dataclass(frozen=True)
class SeatRef:
    kind: str = ""                 # SEAT_TRAY | SEAT_HOLE | SEAT_POCKET | "" (not named)
    match: bool = False            # "its hole", "the hole that matches its size"
    size: str = ""                 # "min" | "max" | "mid" over the seats of that kind
    metric: int | None = None      # "the M16 hole"
    size_mm: float | None = None   # "the 20 mm hole", "the 51 mm hex pocket"
    match_part: PartRef | None = None  # "the hole that matches the bolt", "the bolt's own hole"
    offset: int = 0                # +1 "one size up" / "next larger", -1 "one size down"

    @property
    def explicit(self) -> bool:
        return bool(self.size or self.metric or self.size_mm or self.match_part is not None or self.offset)


@dataclass(frozen=True)
class Step:
    part: PartRef
    seat: SeatRef = field(default_factory=SeatRef)
    on: PartRef | None = None      # washer under a bolt's head, or the bolt a washer goes onto
    pose: str = ""                 # POSE_STANDING: bolt on its head in the tray


@dataclass(frozen=True)
class Program:
    steps: tuple[Step, ...]
    ordered: bool = False
    text: str = ""
    avoid: tuple[PartRef, ...] = ()   # parts to leave where they are


# ---------------------------------------------------------------------------------------------- text

_TOKEN = re.compile(r"m\d+(?:x\d+)?|\d+(?:\.\d+)?mm|\d+(?:\.\d+)?|_[a-z_]+|[a-z]+(?:-[a-z]+)*|[;,.:]")
_METRIC = re.compile(r"^m(\d+)(?:x(\d+))?$")
_MM = re.compile(r"^(\d+(?:\.\d+)?)mm$")
_POSSESSIVE_SEAT = re.compile(
    r"\b(bolt|screw|nut|washer)'s\s+(?=(?:matching\s+|own\s+)?(?:hex\s+)?(?:hole|bore|pocket|seat|socket|recess|opening))")

# Markers the splitter puts at the front of a clause.
_NEG = "_neg"        # "without moving the nut": a part to leave alone
_DESC = "_desc"      # "while the bolt stands": a description, not a step
_POSS = "_poss_"     # "the screw's hole": the possessor is the subject when no other part is named


def normalise(text: str) -> str:
    t = text.lower().replace("×", "x").replace("’", "'").replace("�", "x")
    t = re.sub(r"\bm\s*(\d+)\s*(?:x|by)\s*(\d+)\b", r"m\1x\2", t)
    t = re.sub(r"\bm\s+(\d+)\b", r"m\1", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*-?\s*(?:mm|millimet(?:re|er)s?)\b", r"\1mm", t)
    t = re.sub(r"\bwith (?:a |the )?(greater|larger|shorter|smaller|lesser) distance (?:to|from)\b",
               lambda m: "farther from" if m[1] in C.MAX_WORDS else "nearer to", t)
    t = _POSSESSIVE_SEAT.sub(lambda m: f"{_POSS}{m.group(1)} its ", t)
    t = re.sub(r"\b(\w+)'s\b", r"\1", t)
    t = t.replace("'", "")
    return t


def tokenise(text: str) -> list[str]:
    return _TOKEN.findall(normalise(text))


def _is_size_word(tok: str) -> bool:
    return (tok in C.MIN_WORDS or tok in C.MAX_WORDS or tok in C.MID_WORDS
            or _METRIC.match(tok) is not None or _MM.match(tok) is not None)


# ------------------------------------------------------------------------------------------- clauses

_COORD_SPLIT = frozenset({"and", "plus", "also"})
_CLAUSE_SPLIT = frozenset({";", ".", ",", ":", "?"}) | _COORD_SPLIT
_ORDER_SPLIT = frozenset({"before", "after", "once", "first", "until"})
_NEG_SPLIT = frozenset({"without"})
_DESC_SPLIT = frozenset({"while", "whilst"})


def _has_until_placement(tokens: list[str], start: int) -> bool:
    boundary = _CLAUSE_SPLIT | _ORDER_SPLIT | C.ORDER_WORDS
    end = next((i for i in range(start, len(tokens)) if tokens[i] in boundary), len(tokens))
    condition = tokens[start:end]
    if _is_negative(condition):
        return False
    step = _parse_clause(condition)
    return (step is not None and not step.part.pronoun and
            (_has_seat(step) or bool(_PLACEMENT_VERBS.intersection(condition))))


def _is_mid_clause_order(current: list[str], tokens: list[str], next_idx: int) -> bool:
    """True when an order adverb ("the bolt then goes through it") sits between a bare subject and its predicate."""
    if not current or not _mentions_part(current) or _PLACEMENT_VERBS.intersection(current):
        return False
    step = _parse_clause(current)
    if step is None or _has_seat(step):
        return False
    boundary = _CLAUSE_SPLIT | _ORDER_SPLIT | C.ORDER_WORDS | _NEG_SPLIT | _DESC_SPLIT
    end = next((j for j in range(next_idx, len(tokens)) if tokens[j] in boundary), len(tokens))
    rest = tokens[next_idx:end]
    if not rest:
        return False
    return not any(
        _is_part_mention(m) and m.noun not in C.PRONOUNS and not _on_marker_before(rest, m.index)
        for m in _mentions(rest)
    )


def _is_non_order_next(tokens: list[str], i: int) -> bool:
    nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
    if nxt in ("to", "size"):
        return True
    if (nxt in C.MAX_WORDS or nxt in C.MIN_WORDS) and i > 0 and tokens[i - 1] == "the":
        nxt2 = tokens[i + 2] if i + 2 < len(tokens) else ""
        if nxt2 in C.HEX_WORDS:
            nxt2 = tokens[i + 3] if i + 3 < len(tokens) else ""
        return nxt2 in C.HOLE_WORDS or nxt2 in C.POCKET_WORDS or nxt2 in C.GENERIC_SEAT_WORDS or nxt2 in ("seat", "one")
    return False


def _split_clauses(tokens: list[str]) -> tuple[list[list[str]], bool, int]:
    """Split on separators and order words. Returns clauses in execution order, whether an order was
    stated, and how many clauses came before a colon (a heading such as "Use the bolt and the nut:")."""
    clauses: list[list[str]] = []
    swaps: list[int] = []          # swap clause i with i + 1
    ordered = False
    heading = 0
    current: list[str] = []
    prefix: list[str] = []
    delayed: list[str] | None = None

    def close() -> None:
        nonlocal current, prefix
        if current:
            clauses.append(prefix + current)
        current, prefix = [], []

    def finish_prerequisites() -> None:
        nonlocal delayed
        close()
        if delayed is not None:
            clauses.append(delayed)
            delayed = None

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if delayed is not None and not (tok == "next" and _is_non_order_next(tokens, i)):
            if (tok in _ORDER_SPLIT or tok in C.ORDER_WORDS or tok in _NEG_SPLIT or tok in _DESC_SPLIT
                    or (tok in _CLAUSE_SPLIT and
                        (tok not in _COORD_SPLIT or not _has_until_placement(tokens, i + 1)))):
                finish_prerequisites()
        if tok == "next" and _is_non_order_next(tokens, i):
            current.append(tok)
        elif tok == "followed" and nxt == "by":
            ordered = True
            close()
            i += 1
        elif tok == "after" and nxt in ("that", "this", "which"):
            ordered = True                         # "..., after that the nut": plain sequence
            close()
            i += 1
        elif tok in _ORDER_SPLIT:
            ordered = True
            if tok == "after" and current:
                swaps.append(len(clauses))
            if tok == "until" and current:
                start = i + (2 if nxt == "after" else 1)
                if _has_until_placement(tokens, start):
                    if current[0] == "dont" and len(current) > 1:
                        current = current[1:]
                    delayed = prefix + current
                    current = []
                    i = start - 1
            if tok == "before" and not current and not clauses:
                swaps.append(0)                    # "Before A, B": B runs first
            close()
        elif tok in C.ORDER_WORDS:
            ordered = True
            if not _is_mid_clause_order(current, tokens, i + 1):
                close()
        elif tok in _NEG_SPLIT:
            close()
            prefix = [_NEG]
        elif tok in _DESC_SPLIT and current:
            close()
            prefix = [_DESC]
        elif tok in _CLAUSE_SPLIT:
            if tok == ":" and not heading:
                close()
                heading = len(clauses)
            close()
        else:
            current.append(tok)
        i += 1
    finish_prerequisites()
    for idx in reversed(swaps):
        if idx + 1 < len(clauses):
            clauses[idx], clauses[idx + 1] = clauses[idx + 1], clauses[idx]
    return clauses, ordered, heading


def _mentions_part(clause: list[str]) -> bool:
    return any(t in C.KIND_WORDS or t in C.GENERIC_PART_WORDS or t in C.PRONOUNS or t.startswith(_POSS)
               or _METRIC.match(t) is not None for t in clause)


def _is_negative(clause: list[str]) -> bool:
    """"not the washer", "the nut stays put", "leave the other nut alone": parts to leave where they are."""
    if clause and clause[0] == _NEG:
        return True
    if any(t in C.NEGATION_WORDS for t in clause):
        return True
    if not clause or clause[0] not in C.LEAVE_VERBS:
        return False
    if clause[-3:] in (["where", "it", "is"], ["where", "they", "are"]):
        return True
    rest, _, _ = _strip_position(clause)
    _, standing = _strip_standing(rest)
    return not (clause[0] == "leave" and standing) and not any(
        t in C.TRAY_WORDS or t in C.HOLE_WORDS or t in C.POCKET_WORDS for t in rest)


def _kind_in(clause: list[str]) -> str | None:
    return next((t for t in clause if t in C.KIND_WORDS), None)


def _complete_ellipsis(clauses: list[list[str]]) -> list[list[str]]:
    """"the shorter and the longer bolt", "Of the two bolts, the longer goes ...": give a noun-less sized
    clause the part noun of the nearest clause that has one (the next one first)."""
    out = [list(c) for c in clauses]
    for i, clause in enumerate(out):
        dangling = [j for j, t in enumerate(clause)
                    if (_is_size_word(t) or (t in C.OTHER_WORDS and j == len(clause) - 1
                                             and j > 0 and clause[j - 1] == "the"))
                    and not any(_noun(n) for n in clause[j + 1:j + 3])]
        if _mentions_part([t for t in clause if t not in C.PRONOUNS]) or not dangling:
            continue
        noun = next((k for c in out[i + 1:] if (k := _kind_in(c))), None) or \
            next((k for c in reversed(out[:i]) if (k := _kind_in(c))), None)
        if noun is not None:
            clause.insert(dangling[-1] + 1, noun)
    return out


# -------------------------------------------------------------------------------------------- clause

@dataclass
class _Mods:
    size: str = ""
    metric: int | None = None
    length_mm: float | None = None
    match: bool = False
    hex: bool = False
    other: bool = False
    all: bool = False

    def take(self, tok: str) -> bool:
        """Absorb a modifier token; False when it is not one."""
        if tok in C.MIN_WORDS:
            self.size = "min"
        elif tok in C.MAX_WORDS:
            self.size = "max"
        elif tok in C.MID_WORDS:
            self.size = "mid"
        elif tok in C.MATCH_WORDS:
            self.match = True
        elif tok in C.HEX_WORDS:
            self.hex = True
        elif tok in C.OTHER_WORDS:
            self.other = True
        elif tok in C.ALL_WORDS:
            self.all = True
        elif (m := _METRIC.match(tok)) is not None:
            self.metric = int(m.group(1))
            if m.group(2):
                self.length_mm = float(m.group(2))
        elif (m := _MM.match(tok)) is not None:
            self.length_mm = float(m.group(1))
        else:
            return False
        return True


@dataclass
class _Mention:
    noun: str
    index: int
    mods: _Mods


def _strip_position(clause: list[str]) -> tuple[list[str], str, bool]:
    """Remove "nearer (to) the tray" / "farther from the robot"; return (rest, reference, far)."""
    for i, tok in enumerate(clause):
        near, far = tok in C.NEAR_WORDS, tok in C.FAR_WORDS
        if not (near or far):
            continue
        j = i + 1
        head = []
        if j + 1 < len(clause) and clause[j] in C.KIND_WORDS and clause[j + 1] in ("to", "from"):
            head = [clause[j]]
            j += 1
        if far and j < len(clause) and clause[j] == "to":
            continue
        while j < len(clause) and clause[j] in ("to", "from", "the", "of", "a"):
            j += 1
        if j < len(clause) and clause[j] in C.REFERENCE_WORDS:
            if tok == "next" and (i + 1 >= len(clause) or clause[i + 1] != "to"):
                continue
            end = j + 1
            if clause[end:end + 3] == ["point", "of", "view"]:
                end += 3
            return clause[:i] + head + clause[end:], C.REFERENCE_WORDS[clause[j]], far
    return clause, "", False


def _strip_standing(clause: list[str]) -> tuple[list[str], bool]:
    text = " ".join(clause)
    standing = False
    for phrase in C.STANDING_PHRASES:
        if phrase in text:
            text = text.replace(phrase, " ")
            standing = True
    rest = text.split()
    if any(t in C.STANDING_WORDS for t in rest):
        standing = True
        rest = [t for t in rest if t not in C.STANDING_WORDS]
    return rest, standing


_OFFSET_UP = re.compile(
    r"\b(?:one|a|the\s+next|next)\s+(?:(hex\s+)?(pocket|hole|bore|socket|recess)\s+)?size\s+(?:up|larger|bigger)\b"
    r"|\bthe\s+next\s+(?:larger|bigger)\b(?=\s+(?:hex\s+)?(?:pocket|hole|bore|socket|recess|seat|one)\b)"
)
_OFFSET_DOWN = re.compile(
    r"\b(?:one|a|the\s+next|next)\s+(?:(hex\s+)?(pocket|hole|bore|socket|recess)\s+)?size\s+(?:down|smaller)\b"
    r"|\bthe\s+next\s+(?:smaller)\b(?=\s+(?:hex\s+)?(?:pocket|hole|bore|socket|recess|seat|one)\b)"
)


def _strip_seat_offset(clause: list[str]) -> tuple[list[str], int]:
    """Extract relative seat-size phrases ("one pocket size up", "next larger") while preserving any seat noun."""
    text = " ".join(clause)
    for pattern, delta in ((_OFFSET_UP, 1), (_OFFSET_DOWN, -1)):
        m = pattern.search(text)
        if m is not None:
            kept = " ".join(g.strip() for g in m.groups() if g)
            text = (text[:m.start()] + " " + kept + " " + text[m.end():]).strip()
            return text.split(), delta
    return clause, 0


_SEAT_ONE_PREPS = frozenset({"in", "into", "inside", "within"})
_SKIP_BEFORE_SEAT_ONE = frozenset({"the", "a", "an", "its", "their", "that", "this"})


def _seat_one_before(clause: list[str], index: int) -> bool:
    j = index - 1
    while j >= 0 and (clause[j] in _SKIP_BEFORE_SEAT_ONE or _Mods().take(clause[j])):
        j -= 1
    return j >= 0 and clause[j] in _SEAT_ONE_PREPS


def _mentions(clause: list[str]) -> list[_Mention]:
    """Part and seat nouns with the modifiers in front of them (and relative clauses after seats).
    A bare M-size ("the M36", "the M16x50") with no noun after it is a part of unknown kind."""
    out: list[_Mention] = []
    pending = _Mods()
    relative = False
    features = C.HEX_WORDS | {"width", "length", "diameter", "thickness", "height"}
    skip_through = -1
    for i, tok in enumerate(clause):
        if i <= skip_through or (tok == "one" and clause[i + 1:i + 3] == ["for", "each"]):
            continue
        if tok == "with" and out and out[-1].noun in C.KIND_WORDS:
            j = i + 1
            if j < len(clause) and clause[j] in ("the", "a", "an"):
                j += 1
            if j + 1 < len(clause) and clause[j + 1] in features and _is_size_word(clause[j]):
                out[-1].mods.take(clause[j])
                skip_through = j + 1
                continue
        if tok == "one":
            adj_match = i > 0 and clause[i - 1] in C.MATCH_WORDS
            match_rel = (i + 2 < len(clause) and clause[i + 1] in ("that", "which")
                         and any(t in C.MATCH_WORDS for t in clause[i + 2:i + 5]))
            if adj_match or match_rel or (any(_is_part_mention(m) for m in out) and _seat_one_before(clause, i)):
                out.append(_Mention("seat", i, pending))
                pending, relative = _Mods(), False
                continue
        is_seat = (tok in C.TRAY_WORDS or tok in C.HOLE_WORDS or tok in C.POCKET_WORDS
                   or tok in C.GENERIC_SEAT_WORDS or (tok == "seat" and i > 0))
        is_part = tok in C.KIND_WORDS or tok in C.GENERIC_PART_WORDS or tok in C.PRONOUNS
        if is_seat or is_part:
            out.append(_Mention(tok, i, pending))
            pending, relative = _Mods(), False
            continue
        if tok in ("that", "which", "whose"):
            relative = True
            continue
        last = out[-1] if out else None
        attach_back = last is not None and (
            (last.noun not in C.KIND_WORDS and tok in C.MATCH_WORDS) or relative
        )
        if attach_back and last is not None and last.mods.take(tok):
            continue
        pending.take(tok)
        nxt = clause[i + 1] if i + 1 < len(clause) else ""
        noun_follows = any(_noun(t) for t in clause[i + 1:i + 3])
        if _METRIC.match(tok) and not noun_follows and nxt not in C.KIND_WORDS:
            out.append(_Mention("", i, pending))          # "the M36 goes in the tray"
            pending, relative = _Mods(), False
    return out


def _noun(tok: str) -> bool:
    return (tok in C.KIND_WORDS or tok in C.GENERIC_PART_WORDS or tok in C.TRAY_WORDS or tok in C.HOLE_WORDS
            or tok in C.POCKET_WORDS or tok in C.GENERIC_SEAT_WORDS)


def _is_part_mention(m: _Mention) -> bool:
    return m.noun == "" or m.noun in C.KIND_WORDS or m.noun in C.GENERIC_PART_WORDS or m.noun in C.PRONOUNS


def _seat_kind(m: _Mention) -> str:
    if m.noun in C.TRAY_WORDS:
        return SEAT_TRAY
    if m.noun in C.POCKET_WORDS or m.mods.hex:
        return SEAT_POCKET
    if m.noun in C.HOLE_WORDS:
        return SEAT_HOLE
    return ""                                     # "their seats": the matching seat of each part


def _part_ref(m: _Mention, near: str, far: bool) -> PartRef:
    if m.noun in C.PRONOUNS:
        return PartRef(pronoun=True)
    kind = C.KIND_WORDS.get(m.noun)
    selective = bool(m.mods.size or m.mods.metric or m.mods.length_mm or near)
    plural = (m.noun in C.PLURAL_KIND_WORDS or m.mods.all) and not selective
    return PartRef(kind=kind, size=m.mods.size, metric=m.mods.metric, length_mm=m.mods.length_mm,
                   near=near, far=far, plural=plural, other=m.mods.other)


_SKIP_BEFORE_PART = frozenset({"the", "a", "an", "its", "their", "of", "shank", "that", "this", "upright"})


def _on_marker_before(clause: list[str], index: int) -> str:
    j = index - 1
    while j >= 0 and (clause[j] in _SKIP_BEFORE_PART or _Mods().take(clause[j])):
        j -= 1
    if j < 0:
        return ""
    tok = clause[j]
    if tok in C.ON_MARKERS_BOLT_THROUGH or tok in C.ON_MARKERS_WASHER_ON or tok in C.ON_MARKERS_WITH:
        return tok
    return ""


def _parse_clause(clause: list[str]) -> Step | None:
    possessor = next((C.KIND_WORDS.get(t[len(_POSS):]) for t in clause if t.startswith(_POSS)), None)
    bare = clause[1:] if clause[:1] == ["the"] else clause
    fronted_possessive = bool(bare and bare[0].startswith(_POSS))
    clause = [t for t in clause if not t.startswith("_")]
    clause, near, far = _strip_position(clause)
    clause, standing = _strip_standing(clause)
    clause, seat_offset = _strip_seat_offset(clause)
    mentions = _mentions(clause)
    parts = [m for m in mentions if _is_part_mention(m)]
    seats = [m for m in mentions if not _is_part_mention(m)]
    if not parts or (fronted_possessive and all(m.noun in C.PRONOUNS for m in parts)):
        if possessor is None:
            return None
        parts = [_Mention({PartKind.BOLT: "bolt", PartKind.NUT: "nut", PartKind.WASHER: "washer"}[possessor], -1, _Mods())]
    # The subject is the first part not introduced by "onto/through/with ..." ("With the bolt on its
    # head, slide the washer onto it": the washer).
    named = [m for m in parts if m.noun not in C.PRONOUNS] or parts
    unmarked = [m for m in named if m.index < 0 or not _on_marker_before(clause, m.index)]
    subject = unmarked[0] if unmarked else named[0]
    verb = clause[0] if clause else ""
    encircling = verb in {"collar", "encircle", "surround"} or verb in C.ON_MARKERS_WASHER_ON
    if encircling:
        subject = next((m for m in named if C.KIND_WORDS.get(m.noun) is PartKind.WASHER
                        and _on_marker_before(clause, m.index) == "with"), subject)
    others = [m for m in parts if m is not subject]
    on_ref: PartRef | None = None
    subject_kind = C.KIND_WORDS.get(subject.noun)
    for m in others:
        marker = _on_marker_before(clause, m.index)
        kind = C.KIND_WORDS.get(m.noun)
        washer_under_bolt = subject_kind is PartKind.BOLT and kind is PartKind.WASHER
        washer_onto_bolt = subject_kind is PartKind.WASHER and kind is PartKind.BOLT
        if (marker and (washer_under_bolt or washer_onto_bolt)) or (encircling and washer_onto_bolt):
            on_ref = _part_ref(m, "", False)
            break
        if marker and m.noun in C.PRONOUNS and subject_kind is PartKind.WASHER:
            on_ref = PartRef(kind=PartKind.BOLT)    # "... then put the washer onto it"
            break
        if m.noun in C.PRONOUNS and subject_kind is PartKind.BOLT and marker in C.ON_MARKERS_BOLT_THROUGH:
            on_ref = PartRef(kind=PartKind.WASHER)  # "... then put the bolt through it"
            break
    seat = SeatRef()
    if seats:
        s = seats[0]
        kind = _seat_kind(s)
        match_part: PartRef | None = None
        if possessor is not None and possessor is not subject_kind:
            match_part = PartRef(kind=possessor)
        elif on_ref is None:
            for m in others:
                if m.index > s.index and m.noun not in C.PRONOUNS:
                    between = clause[s.index + 1:m.index]
                    if s.mods.match or any(t in C.MATCH_WORDS or t in ("for", "of") for t in between):
                        match_part = _part_ref(m, "", False)
                        break
        explicit = bool(s.mods.size or s.mods.metric or s.mods.length_mm or match_part is not None or seat_offset)
        seat = SeatRef(kind=kind, match=(kind != SEAT_TRAY and (s.mods.match or not explicit)),
                       size=s.mods.size, metric=s.mods.metric, size_mm=s.mods.length_mm,
                       match_part=match_part, offset=seat_offset)
    elif seat_offset:
        seat = SeatRef(offset=seat_offset)
    pose = ""
    bolt_like = subject_kind is PartKind.BOLT or subject.noun in C.PRONOUNS
    if standing and bolt_like and on_ref is None and seat.kind in ("", SEAT_TRAY):
        pose = POSE_STANDING                     # standing is a tray pose; "stand it in its hole" is an insert
        if not seat.kind and not seat.match:
            seat = SeatRef(kind=SEAT_TRAY)
    if not seat.kind and not seat.explicit and on_ref is None and verb.startswith(_SEATING_VERBS):
        seat = SeatRef(kind="", match=True)
    if not seat.kind and subject_kind is PartKind.BOLT and on_ref is not None:
        seat = SeatRef(kind=SEAT_HOLE, match=True)   # a bolt through a washer always ends in a hole
    return Step(part=_part_ref(subject, near, far), seat=seat, on=on_ref, pose=pose)


_SEATING_VERBS = ("insert", "seat", "fit", "slot", "plug", "sink", "drive", "feed")
_PLACEMENT_VERBS = frozenset({"place", "put", "set", "move", "drop", "position", *_SEATING_VERBS})
_LEADING_PREPOSITIONS = frozenset({"in", "into", "onto", "on", "around", "over", "through", "to", "with", "for"})


def _has_seat(step: Step) -> bool:
    return bool(step.seat.kind or step.seat.match or step.seat.explicit or step.on is not None or step.pose)


def _same_part(a: PartRef, b: PartRef) -> bool:
    return a == b and a.kind is not None and not a.other


def _merge_seat(first: Step, second: Step) -> Step:
    """One part named twice ("find the hole that fits the bolt and insert the bolt")."""
    seat = first.seat if first.seat.kind else second.seat if second.seat.kind else first.seat if first.seat.match else second.seat
    return Step(part=first.part, seat=seat, on=first.on or second.on, pose=first.pose or second.pose)


def _inherited(seat: SeatRef) -> SeatRef:
    """A seat named for another part, reused for this one: by kind, matched to this part."""
    if seat.explicit and seat.kind != SEAT_TRAY:
        return SeatRef(kind=seat.kind, match=True)
    return seat


# ------------------------------------------------------------------------------------------- program

def parse_text(instruction: str) -> Program:
    """Parse an instruction into a scene-free program. Never raises; unknown text gives no steps."""
    try:
        return _parse_text(instruction)
    except Exception:  # noqa: BLE001 - the parser must never take the policy down
        return Program(steps=(), ordered=False, text=instruction)


def _merge_fragments(clauses: list[list[str]]) -> list[list[str]]:
    """Partless clauses join a neighbour: a leading one ("In the tray, place the nut") the next clause,
    any other one ("..., standing on its head") the previous clause."""
    merged: list[list[str]] = []
    lead: list[str] = []
    for i, clause in enumerate(clauses):
        if (clause[0] in C.ON_MARKERS_WASHER_ON | {"with"} and
                i + 1 < len(clauses) and _kind_in(clause) in ("bolt", "screw") and
                not any(C.KIND_WORDS.get(t) is PartKind.WASHER for t in clause) and
                any(C.KIND_WORDS.get(t) is PartKind.WASHER for t in clauses[i + 1]) and
                (clause[0] != "with" or _strip_standing(clause)[1])):
            if clause[0] == "with":
                placement, _, _ = _strip_position(clauses[i + 1])
                if any(not _is_part_mention(m) for m in _mentions(placement)):
                    continue
                context, _ = _strip_standing(clause)
                part_end = context.index(_kind_in(context)) + 1
                seat_start = next((m.index for m in _mentions(context) if not _is_part_mention(m)), len(context))
                if seat_start < len(context):
                    seat_start = next((j for j in range(seat_start - 1, part_end - 1, -1)
                                       if context[j] in _LEADING_PREPOSITIONS), seat_start)
                clause = context[:seat_start]
            lead = lead + clause
        elif _mentions_part(clause):
            merged.append(lead + clause)
            lead = []
        elif not merged:
            lead = lead + clause
        else:
            merged[-1] = merged[-1] + clause
    if lead and merged:
        merged[-1] = merged[-1] + lead
    return merged


def _partitive_kind(clause: list[str]) -> PartKind | None:
    """"Of the two bolts, ..." names the kind the next phrases choose from."""
    if clause and clause[0] == "of":
        noun = _kind_in(clause)
        return C.KIND_WORDS.get(noun) if noun else None
    return None


def _negates_seat_only(clause: list[str]) -> bool:
    """True when a negative clause negates a seat ("not the one that matches the bolt"), not a part."""
    clean = [t for t in clause if not t.startswith("_")]
    clean, _, _ = _strip_position(clean)
    clean, _ = _strip_standing(clean)
    clean, _ = _strip_seat_offset(clean)
    mentions = _mentions(clean)
    seats = [m for m in mentions if not _is_part_mention(m)]
    parts = [m for m in mentions if _is_part_mention(m)]
    if not seats or not parts:
        return False
    s = seats[0]
    linkers = (C.MATCH_WORDS - {"its", "their", "own"}) | {"that", "which", "for", "of"}
    return all(
        m.index > s.index and any(t in linkers for t in clean[s.index + 1:m.index])
        for m in parts
    )


def _parse_text(instruction: str) -> Program:
    tokens = tokenise(instruction)
    text = " ".join(tokens)
    clauses, ordered, heading = _split_clauses(tokens)
    if any(p in text for p in C.ANY_ORDER_PHRASES):
        ordered = False
    clauses = _complete_ellipsis(clauses)
    avoid_clauses = [c for c in clauses if _is_negative(c)]
    described = [c for c in clauses if c and c[0] == _DESC]
    kept = [c for c in clauses if c not in avoid_clauses and c not in described]
    partitive = next((k for c in kept if (k := _partitive_kind(c)) is not None), None)
    kept = [c for c in kept if _partitive_kind(c) is None]
    avoid = tuple(
        s.part for c in avoid_clauses
        if not _negates_seat_only(c) and (s := _parse_clause(c)) is not None and not s.part.pronoun
    )

    steps: list[Step] = []
    heading_steps = 0
    for idx, clause in enumerate(_merge_fragments(kept)):
        step = _parse_clause(clause)
        if step is None:
            continue
        if steps and step.part == PartRef():
            continue                           # "...: its matching one" restates the seat, not a new part
        if step.part.kind is None and not step.part.pronoun and not step.part.plural and step.part.metric is None:
            fallback = steps[-1].part.kind if steps else partitive
            if fallback is not None:
                step = replace(step, part=replace(step.part, kind=fallback))   # "the smaller one"
        if step.part.pronoun and steps:
            prev = steps[-1]
            if not _has_seat(prev):            # "pick up the bolt and place it in the tray"
                steps[-1] = replace(step, part=prev.part)
            elif step.pose and prev.part.kind is PartKind.BOLT and prev.seat.kind in ("", SEAT_TRAY):
                steps[-1] = replace(prev, pose=step.pose, seat=SeatRef(kind=SEAT_TRAY))
            continue                           # "... and let go of it there", "centred on it"
        if steps and _same_part(steps[-1].part, step.part):
            steps[-1] = _merge_seat(steps[-1], step)
            continue
        steps.append(step)
        if idx < heading:
            heading_steps = len(steps)
    # "Use the bolt and the nut: ..." or "Each nut goes ...: the smaller nut ..., the larger nut ...":
    # heading steps before ':' that are seatless or plural summaries only announce the breakdown after ':'.
    if heading_steps and len(steps) > heading_steps:
        body_kinds = {s.part.kind for s in steps[heading_steps:] if s.part.kind is not None}
        steps = [
            s for i, s in enumerate(steps)
            if i >= heading_steps or (
                _has_seat(s) and not (s.part.plural and (s.part.kind is None or s.part.kind in body_kinds))
            )
        ]
    # "Both parts go on the fixture: the bolt in ..., the nut in ...": a kindless group is only a heading.
    if any(s.part.kind is not None for s in steps):
        steps = [s for s in steps if s.part.kind is not None or s.part.metric is not None]
    # "Put the bolt and the nut in the tray": a seatless step takes the next step's seat ...
    for i in range(len(steps) - 2, -1, -1):
        if not _has_seat(steps[i]) and _has_seat(steps[i + 1]):
            nxt = steps[i + 1]
            steps[i] = replace(steps[i], seat=_inherited(nxt.seat),
                               pose=nxt.pose if steps[i].part.kind is PartKind.BOLT else "")
    # ... or, at the end ("put the nut in the tray, and the washer too"), the previous step's seat.
    for i in range(1, len(steps)):
        if not _has_seat(steps[i]) and _has_seat(steps[i - 1]):
            steps[i] = replace(steps[i], seat=_inherited(steps[i - 1].seat))
    return Program(steps=tuple(steps), ordered=ordered and len(steps) > 1, text=instruction, avoid=avoid)
