"""Instruction text -> scene-free `Program` (B17).

The grammar is closed over the kit: every instruction names parts by kind plus a selector (size word,
M-size, measured size, "nearer the tray") and a seat (tray, the matching hole or hex pocket, a hole by
size, on a bolt, through a washer, standing). `resolve.py` binds the program to the observed parts, so
the same program can be re-resolved when perception learns more (sizes from close looks).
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


@dataclass(frozen=True)
class SeatRef:
    kind: str = ""                 # SEAT_TRAY | SEAT_HOLE | SEAT_POCKET | "" (not named)
    match: bool = False            # "its hole", "the hole that matches its size"
    size: str = ""                 # "min" | "max" | "mid" over the seats of that kind
    metric: int | None = None      # "the M16 hole"
    size_mm: float | None = None   # "the 20 mm hole", "the 51 mm hex pocket"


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


# ---------------------------------------------------------------------------------------------- text

_TOKEN = re.compile(r"m\d+(?:x\d+)?|\d+(?:\.\d+)?mm|\d+(?:\.\d+)?|[a-z]+(?:-[a-z]+)*|[;,.:]")
_METRIC = re.compile(r"^m(\d+)(?:x(\d+))?$")
_MM = re.compile(r"^(\d+(?:\.\d+)?)mm$")
_NUMBER_WORDS = {"two": 2, "three": 3}


def normalise(text: str) -> str:
    t = text.lower().replace("×", "x").replace("’", "'")
    t = re.sub(r"\bm\s*(\d+)\s*(?:x|by)\s*(\d+)\b", r"m\1x\2", t)
    t = re.sub(r"\bm\s+(\d+)\b", r"m\1", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:mm|millimet(?:re|er)s?)\b", r"\1mm", t)
    # "the bolt's hole" = its matching hole; "the bolt's shank" = the bolt.
    t = re.sub(r"\b(?:bolt|screw|nut|washer)'s\s+(?=(?:matching\s+|own\s+)?(?:hex\s+)?(?:hole|bore|pocket|seat|socket))", "its ", t)
    t = re.sub(r"\b(\w+)'s\b", r"\1", t)
    t = t.replace("'", "")
    return t


def tokenise(text: str) -> list[str]:
    return _TOKEN.findall(normalise(text))


# ------------------------------------------------------------------------------------------- clauses

_CLAUSE_SPLIT = frozenset({";", ".", ",", ":", "and", "before", "after", "once", "first", "plus", "also", "while"})


def _split_clauses(tokens: list[str]) -> tuple[list[list[str]], bool]:
    """Split on separators and order words; returns clauses in execution order and whether order was stated."""
    clauses: list[list[str]] = []
    swap_next: list[int] = []
    ordered = False
    current: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if tok == "next" and nxt == "to":
            current.append(tok)
        elif tok in C.ORDER_WORDS or tok in _CLAUSE_SPLIT:
            if tok in C.ORDER_WORDS or tok in ("before", "after", "once", "first"):
                ordered = True
            if tok == "after" and current:
                swap_next.append(len(clauses))   # "A after B": B runs first
            if current:
                clauses.append(current)
            current = []
        else:
            current.append(tok)
        i += 1
    if current:
        clauses.append(current)
    for idx in reversed(swap_next):
        if idx + 1 < len(clauses):
            clauses[idx], clauses[idx + 1] = clauses[idx + 1], clauses[idx]
    return clauses, ordered


def _mentions_part(clause: list[str]) -> bool:
    return any(t in C.KIND_WORDS or t in C.GENERIC_PART_WORDS or t in C.PRONOUNS for t in clause)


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
        while j < len(clause) and clause[j] in ("to", "from", "the", "of", "a"):
            j += 1
        if j < len(clause) and clause[j] in C.REFERENCE_WORDS:
            if tok == "next" and (i + 1 >= len(clause) or clause[i + 1] != "to"):
                continue
            return clause[:i] + clause[j + 1:], C.REFERENCE_WORDS[clause[j]], far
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


def _mentions(clause: list[str]) -> list[_Mention]:
    """Part and seat nouns with the modifiers in front of them (and relative clauses after seats)."""
    out: list[_Mention] = []
    pending = _Mods()
    relative = False
    for i, tok in enumerate(clause):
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
    return out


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


def _on_marker_before(clause: list[str], index: int) -> str:
    j = index - 1
    while j >= 0 and clause[j] in ("the", "a", "an", "its", "their", "of", "shank"):
        j -= 1
    if j < 0:
        return ""
    tok = clause[j]
    if tok in C.ON_MARKERS_BOLT_THROUGH or tok in C.ON_MARKERS_WASHER_ON or tok in C.ON_MARKERS_WITH:
        return tok
    return ""


def _parse_clause(clause: list[str]) -> Step | None:
    clause, near, far = _strip_position(clause)
    clause, standing = _strip_standing(clause)
    mentions = _mentions(clause)
    parts = [m for m in mentions if m.noun in C.KIND_WORDS or m.noun in C.GENERIC_PART_WORDS or m.noun in C.PRONOUNS]
    seats = [m for m in mentions if m not in parts]
    if not parts:
        return None
    subject = parts[0]
    on_ref: PartRef | None = None
    subject_kind = C.KIND_WORDS.get(subject.noun)
    for m in parts[1:]:
        marker = _on_marker_before(clause, m.index)
        kind = C.KIND_WORDS.get(m.noun)
        washer_under_bolt = subject_kind is PartKind.BOLT and kind is PartKind.WASHER
        washer_onto_bolt = subject_kind is PartKind.WASHER and kind is PartKind.BOLT
        if marker and (washer_under_bolt or washer_onto_bolt):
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
        explicit = bool(s.mods.size or s.mods.metric or s.mods.length_mm)
        seat = SeatRef(kind=kind, match=(kind != SEAT_TRAY and (s.mods.match or not explicit)),
                       size=s.mods.size, metric=s.mods.metric, size_mm=s.mods.length_mm)
    pose = ""
    bolt_like = subject_kind is PartKind.BOLT or subject.noun in C.PRONOUNS
    if standing and bolt_like and on_ref is None and seat.kind in ("", SEAT_TRAY):
        pose = POSE_STANDING                     # standing is a tray pose; "stand it in its hole" is an insert
        if not seat.kind and not seat.match:
            seat = SeatRef(kind=SEAT_TRAY)
    verb = clause[0] if clause else ""
    if not seat.kind and on_ref is None and verb.startswith(_SEATING_VERBS):
        seat = SeatRef(kind="", match=True)
    if not seat.kind and subject_kind is PartKind.BOLT and on_ref is not None:
        seat = SeatRef(kind=SEAT_HOLE, match=True)   # a bolt through a washer always ends in a hole
    return Step(part=_part_ref(subject, near, far), seat=seat, on=on_ref, pose=pose)


_SEATING_VERBS = ("insert", "seat", "fit", "slot", "plug", "sink", "drive")


def _has_seat(step: Step) -> bool:
    return bool(step.seat.kind or step.seat.match or step.on is not None or step.pose)


# ------------------------------------------------------------------------------------------- program

def parse_text(instruction: str) -> Program:
    """Parse an instruction into a scene-free program. Never raises; unknown text gives no steps."""
    try:
        return _parse_text(instruction)
    except Exception:  # noqa: BLE001 - the parser must never take the policy down
        return Program(steps=(), ordered=False, text=instruction)


def _is_negative(clause: list[str]) -> bool:
    """"not the washer", "leave the other nut alone", "ignore the bolt": parts to leave where they are."""
    if any(t in C.NEGATION_WORDS for t in clause):
        return True
    return bool(clause) and clause[0] in C.LEAVE_VERBS and not any(
        t in C.TRAY_WORDS or t in C.HOLE_WORDS or t in C.POCKET_WORDS for t in clause)


def _is_size_word(tok: str) -> bool:
    return (tok in C.MIN_WORDS or tok in C.MAX_WORDS or tok in C.MID_WORDS
            or _METRIC.match(tok) is not None or _MM.match(tok) is not None)


def _complete_ellipsis(clauses: list[list[str]]) -> list[list[str]]:
    """"the shorter and the longer bolt": give a noun-less sized clause the next clause's part noun."""
    out = [list(c) for c in clauses]
    for i, clause in enumerate(out):
        if _mentions_part(clause) or not any(_is_size_word(t) for t in clause):
            continue
        nxt = next((t for c in out[i + 1:] for t in c if t in C.KIND_WORDS), None)
        if nxt is not None:
            clause.append(nxt)
    return out


def _same_part(a: PartRef, b: PartRef) -> bool:
    return a == b and a.kind is not None and not a.plural and not a.other


def _merge_seat(first: Step, second: Step) -> Step:
    """One part named twice ("find the hole that fits the bolt and insert the bolt")."""
    seat = first.seat if first.seat.kind else second.seat if second.seat.kind else first.seat if first.seat.match else second.seat
    return Step(part=first.part, seat=seat, on=first.on or second.on, pose=first.pose or second.pose)


def _parse_text(instruction: str) -> Program:
    tokens = tokenise(instruction)
    text = " ".join(tokens)
    clauses, ordered = _split_clauses(tokens)
    if any(p in text for p in C.ANY_ORDER_PHRASES):
        ordered = False
    clauses = _complete_ellipsis([c for c in clauses if not _is_negative(c)])
    merged: list[list[str]] = []
    for clause in clauses:
        if merged and not _mentions_part(clause):
            merged[-1] = merged[-1] + clause     # "..., standing on its head"
        else:
            merged.append(clause)
    steps: list[Step] = []
    for clause in merged:
        step = _parse_clause(clause)
        if step is None:
            continue
        if steps and step.part == PartRef():
            continue                           # "...: its matching one" restates the seat, not a new part
        if step.part.kind is None and not step.part.pronoun and not step.part.plural and steps:
            step = replace(step, part=replace(step.part, kind=steps[-1].part.kind))   # "the smaller one"
        if step.part.pronoun and steps:
            prev = steps[-1]
            if not _has_seat(prev):            # "pick up the bolt and place it in the tray"
                steps[-1] = replace(step, part=prev.part)
            elif step.pose and prev.seat.kind in ("", SEAT_TRAY):   # "... into the tray and stand it on its head"
                steps[-1] = replace(prev, pose=step.pose, seat=SeatRef(kind=SEAT_TRAY))
            continue                           # "... and let go of it there", "centred on it"
        if steps and _same_part(steps[-1].part, step.part):
            steps[-1] = _merge_seat(steps[-1], step)
            continue
        steps.append(step)
    # "Both parts go on the fixture: the bolt in ..., the nut in ...": a kindless group is only a heading.
    if any(s.part.kind is not None for s in steps):
        steps = [s for s in steps if s.part.kind is not None]
    # "Put the bolt and the nut in the tray": a seatless step takes the next step's seat ...
    for i in range(len(steps) - 2, -1, -1):
        if not _has_seat(steps[i]) and _has_seat(steps[i + 1]):
            nxt = steps[i + 1]
            steps[i] = replace(steps[i], seat=nxt.seat, pose=nxt.pose if steps[i].part.kind is PartKind.BOLT else "")
    # ... or, at the end ("put the nut in the tray, and the washer too"), the previous step's seat.
    for i in range(1, len(steps)):
        if not _has_seat(steps[i]) and _has_seat(steps[i - 1]):
            steps[i] = replace(steps[i], seat=steps[i - 1].seat)
    return Program(steps=tuple(steps), ordered=ordered and len(steps) > 1, text=instruction)
