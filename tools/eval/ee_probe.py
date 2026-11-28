"""Gate check: the policy must not depend on `ee_pos`/`ee_quat` (the real runner's palm frame differs from the sim's).

    python tools/eval/ee_probe.py --tree <candidate checkout> --weights-repo <org/name> --revision <sha> [--steps 48]

Loads the candidate's manifest entry point from `--tree` with its weights (pulled like /weights), then plays three
episodes on the starter's sample observation with the commanded joint target integrated from the policy's own
actions: A (proprio as given), C (identical to A: determinism control) and B (ee_pos/ee_quat replaced by values a
metre and a half-turn away). PASS when B's actions equal A's. If A and C already differ (a sampling policy), the
probe can't separate the two and says INCONCLUSIVE (exit 0, warning). Exit 1 on a dependence, 2 on a crash.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / "runs" / "weights-cache"
STEP_CLAMP = 0.05  # rad per step, as the runner clamps
TOLERANCE = 1e-6
FAR_EE_POS = [-0.4, 0.9, 1.2]
FAR_EE_QUAT = [0.0, 1.0, 0.0, 0.0]


TREE_PACKAGES = ("policy", "rc_sdk")


def use_tree(tree: Path) -> None:
    """Put the candidate's packages first and drop the evaluator's copies already imported (tools.hf_pull imports
    our policy.common.config): otherwise modules that only the candidate has, e.g. policy.learned.scene_policy,
    resolve against the evaluator's checkout and are not found."""
    for name in [m for m in sys.modules if m.split(".")[0] in TREE_PACKAGES]:
        del sys.modules[name]
    sys.path[:0] = [str(tree), str(tree / "rc_sdk"), str(tree / "scripts")]
    importlib.invalidate_caches()


def load_policy(tree: Path, weights: Path) -> Any:
    manifest = json.loads((tree / "manifest.json").read_text())
    entry = manifest["entry_point"]
    if ":" not in entry:
        raise SystemExit(f"entry point {entry!r} is a program, not a class: probe not applicable")
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    module, attr = entry.split(":")
    policy = getattr(importlib.import_module(module), attr)()
    policy.load()
    return policy


def increments(action: dict[str, Any]) -> list[list[float]]:
    if action.get("type") == "action_chunk":
        return [list(a.get("values", [0.0] * 6)) for a in action.get("actions", [])]
    return [list(action.get("values", [0.0] * 6))]


def episode(policy: Any, base_obs: dict[str, Any], episode_id: str, steps: int, home_q: list[float],
            ee: tuple[list[float], list[float]] | None) -> list[dict[str, Any]]:
    q = list(home_q)
    step, actions = 0, []
    while step < steps:
        obs = json.loads(json.dumps(base_obs))
        obs.update(episode_id=episode_id, step=step)
        obs["proprio"]["joint_pos"] = list(q)
        if ee is not None:
            obs["proprio"]["ee_pos"], obs["proprio"]["ee_quat"] = list(ee[0]), list(ee[1])
        action = policy.act(obs)
        actions.append(action)
        for inc in increments(action) or [[0.0] * 6]:
            q = [qi + max(-STEP_CLAMP, min(STEP_CLAMP, float(d))) for qi, d in zip(q, inc)]
            step += 1
    return actions


def flat(actions: list[dict[str, Any]]) -> list[float]:
    out: list[float] = []
    for a in actions:
        for inc in increments(a):
            out += [float(v) for v in inc]
        out.append(float(a.get("gripper", 0.0) or 0.0))
    return out


def max_diff(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> float:
    fa, fb = flat(a), flat(b)
    if len(fa) != len(fb):
        return math.inf
    return max((abs(x - y) for x, y in zip(fa, fb)), default=0.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tree", required=True, type=Path)
    ap.add_argument("--weights-repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--steps", type=int, default=48)
    args = ap.parse_args(argv)
    tree = args.tree.resolve()

    sys.path.insert(0, str(REPO_ROOT))
    from tools.hf_pull import pull

    weights, _ = pull(args.weights_repo, args.revision, out_dir=str(CACHE / f"{args.weights_repo.replace('/', '__')}"
                                                                         f"@{args.revision[:12]}"))
    use_tree(tree)
    selftest = importlib.import_module("selftest")
    home_q = list(importlib.import_module("policy.common.config").HOME_Q) if (
        tree / "policy" / "common" / "config.py").is_file() else list(selftest.HOME_Q)
    try:
        policy = load_policy(tree, Path(weights))
        base = selftest.sample_observation(0, "probe")
        a = episode(policy, base, "ee-probe-a", args.steps, home_q, None)
        c = episode(policy, base, "ee-probe-c", args.steps, home_q, None)
        b = episode(policy, base, "ee-probe-b", args.steps, home_q, (FAR_EE_POS, FAR_EE_QUAT))
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - reported as a crash, never silent
        print(f"EE_PROBE CRASH {type(exc).__name__}: {exc}", flush=True)
        return 2
    noise, dep = max_diff(a, c), max_diff(a, b)
    moved = max((abs(float(v)) for act in a for inc in increments(act) for v in inc), default=0.0)
    if noise > TOLERANCE:
        print(f"EE_PROBE INCONCLUSIVE: the policy is not deterministic (A vs C max diff {noise:.3g}); ee diff {dep:.3g}",
              flush=True)
        return 0
    if dep > TOLERANCE:
        print(f"EE_PROBE FAIL: actions change by up to {dep:.3g} when ee_pos/ee_quat change ({len(a)} calls)",
              flush=True)
        return 1
    weak = "" if moved > 0 else " (weak: the policy held the arm on this observation, so only its hold path was probed)"
    print(f"EE_PROBE PASS: identical actions over {args.steps} steps ({len(a)} calls, max |joint delta| {moved:.3g} rad)"
          f" with ee_pos/ee_quat moved{weak}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
