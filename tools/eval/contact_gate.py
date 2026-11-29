"""Contact-load gate: fail a candidate whose grip or fingertip loads would hurt the real arm (REAL_ARM_READINESS R3).

The loads come from the engine-side probe (`tools/eval/contact_probe.py`, on with RC_CONTACT_PROBE=1) and reach every
episode row as `contact_peaks` (`tools/eval/run_eval.py`; `contact` in the arena's compact rows). Limits live in
`tools/eval/contact_limits.json` (RC_CONTACT_LIMITS=<path> swaps the file); a `null` limit is reported, never enforced.

    RC_CONTACT_PROBE=1 RC_EVAL_COMMIT=<sha> modal run -m tools.eval.modal_eval --revision <model sha> \
        --tasks public --seeds 0-49 --room real_cell --label contact-<name>
    python -m tools.eval.contact_gate runs/<HHMM>-contact-<name>/episodes.json     # exit 0 PASS, 1 FAIL, 2 no data

Also a check of `python -m tools.eval.arena gate <name>` (`contact_loads`): FAIL when any repetition is over a limit,
SKIP when the suite ran without the probe (no data is never a pass). RC_CONTACT_GATE=warn reports without failing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from tools.eval.contact_probe import CONTACT_KEYS, PROBE_ENV

LIMITS_PATH = Path(__file__).with_name("contact_limits.json")
LIMITS_ENV = "RC_CONTACT_LIMITS"
MODE_ENV = "RC_CONTACT_GATE"
MODES = ("enforce", "warn")
MAX_EXAMPLES = 5

Limits = dict[str, float | None]


def load_limits(path: Path | str | None = None) -> Limits:
    """Limit per contact key from the config file; keys it leaves out or sets to null are report-only."""
    raw = json.loads(Path(path or os.environ.get(LIMITS_ENV) or LIMITS_PATH).read_text())
    unknown = sorted(k for k in raw if not k.startswith("_") and k not in CONTACT_KEYS)
    if unknown:
        raise ValueError(f"unknown contact limit keys {unknown}; known: {list(CONTACT_KEYS)}")
    limits: Limits = {}
    for key in CONTACT_KEYS:
        value = raw.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0):
            raise ValueError(f"contact limit {key} must be a non-negative number or null, got {value!r}")
        limits[key] = None if value is None else float(value)
    return limits


def rep_peaks(row: dict[str, Any]) -> dict[str, float] | None:
    """A repetition's contact peaks (`contact_peaks` in eval rows, `contact` in arena rows); None = not measured."""
    peaks = row.get("contact_peaks") or row.get("contact")
    return peaks if isinstance(peaks, dict) and any(k in peaks for k in CONTACT_KEYS) else None


def violations(peaks: dict[str, float], limits: Limits) -> dict[str, float]:
    """The keys of one repetition that are over their limit, with the measured value."""
    return {key: float(peaks[key]) for key, limit in limits.items()
            if limit is not None and float(peaks.get(key) or 0.0) > limit}


def _rep_label(row: dict[str, Any]) -> str:
    profile = f"/{row['profile']}" if row.get("profile") else ""
    return f"{row.get('task', '?')}/{row.get('seed', '?')}{profile}"


def analyse(rows: list[dict[str, Any]], limits: Limits) -> dict[str, Any]:
    measured = [(row, peaks) for row in rows if (peaks := rep_peaks(row)) is not None]
    over = [(row, bad) for row, peaks in measured if (bad := violations(peaks, limits))]
    worst: dict[str, dict[str, Any]] = {}
    for row, peaks in measured:
        for key in CONTACT_KEYS:
            value = float(peaks.get(key) or 0.0)
            if value > worst.get(key, {"value": 0.0})["value"]:
                worst[key] = {"value": value, "rep": _rep_label(row)}
    return {"reps": len(rows), "measured": len(measured), "over": len(over), "worst": worst,
            "examples": [{"rep": _rep_label(row), **bad} for row, bad in over[:MAX_EXAMPLES]]}


def contact_check(rows: list[dict[str, Any]], limits: Limits | None = None, mode: str | None = None) -> dict[str, Any]:
    """The gate check: {"status": PASS | FAIL | SKIP, "detail": ...} plus the numbers behind it."""
    mode = mode or os.environ.get(MODE_ENV) or MODES[0]
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {MODES}, got {mode!r}")
    limits = load_limits() if limits is None else limits
    found = analyse(rows, limits)
    if not found["measured"]:
        return {"status": "SKIP", **found,
                "detail": f"no contact loads in {found['reps']} reps: re-run the eval with {PROBE_ENV}=1 "
                          "(not real-arm clearance)"}
    worst = ", ".join(f"{key} {entry['value']:.1f} ({entry['rep']})" for key, entry in found["worst"].items())
    part = "" if found["measured"] == found["reps"] else f" ({found['reps'] - found['measured']} reps not measured)"
    detail = f"{found['over']} of {found['measured']} reps over a contact limit{part}; worst: {worst or 'no contact'}"
    if found["over"] and mode == "warn":
        return {"status": "PASS", **found, "detail": f"WARN ({MODE_ENV}=warn, not real-arm clearance): {detail}"}
    return {"status": "FAIL" if found["over"] else "PASS", **found, "detail": detail}


def report_md(rows: list[dict[str, Any]], limits: Limits, source: str) -> str:
    found = analyse(rows, limits)
    lines = [f"# Contact loads: {source}", "",
             f"{found['measured']} of {found['reps']} reps measured, {found['over']} over a limit.", "",
             "| load | limit | worst | rep | reps over |", "|---|---|---|---|---|"]
    measured = [peaks for row in rows if (peaks := rep_peaks(row)) is not None]
    for key in CONTACT_KEYS:
        limit, entry = limits.get(key), found["worst"].get(key)
        over = "–" if limit is None else str(sum(1 for peaks in measured if float(peaks.get(key) or 0.0) > limit))
        lines.append(f"| {key} | {'report only' if limit is None else f'{limit:g}'} | "
                     f"{entry['value']:.2f} | {entry['rep']} | {over} |" if entry else
                     f"| {key} | {'report only' if limit is None else f'{limit:g}'} | 0.00 | – | {over} |")
    if found["over"]:
        lines += ["", "| rep over a limit | " + " | ".join(CONTACT_KEYS) + " |", "|---|" + "---|" * len(CONTACT_KEYS)]
        for row in rows:
            peaks = rep_peaks(row)
            if peaks is not None and violations(peaks, limits):
                lines.append(f"| {_rep_label(row)} | "
                             + " | ".join(f"{float(peaks.get(k) or 0.0):.2f}" for k in CONTACT_KEYS) + " |")
    return "\n".join(lines) + "\n"


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Episode rows of a modal_eval / run_eval `episodes.json` or an arena result file."""
    payload = json.loads(path.read_text())
    rows = payload.get("episodes") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"{path}: no episode list")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools.eval.contact_gate", description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="episodes.json files (or their run directories)")
    ap.add_argument("--limits", type=Path, default=None, help=f"limits file (default {LIMITS_PATH.name})")
    args = ap.parse_args(argv)
    limits = load_limits(args.limits)
    codes = []
    for run in args.runs:
        path = run / "episodes.json" if run.is_dir() else run
        rows = load_rows(path)
        check = contact_check(rows, limits, mode="enforce")
        print(report_md(rows, limits, str(path)))
        print(f"CONTACT GATE {check['status']}: {check['detail']}\n", flush=True)
        codes.append({"PASS": 0, "FAIL": 1, "SKIP": 2}[check["status"]])
    return max(codes)


if __name__ == "__main__":
    sys.exit(main())
