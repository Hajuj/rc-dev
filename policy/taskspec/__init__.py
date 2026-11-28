"""Instruction (+ goal images) -> TaskSpec."""
from .grammar import PartRef, Program, SeatRef, Step, parse_text
from .parser import parse
from .resolve import resolve

__all__ = ["PartRef", "Program", "SeatRef", "Step", "parse", "parse_text", "resolve"]
