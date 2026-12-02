"""Collect read-only step telemetry in the practice engine, outside the policy."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

FORCE_LIMIT_N = 150.0


def capture_repetitions(rows, trace, http_times, policy_times):
    episodes = {}
    trajectories = {}
    for line in trace.splitlines():
        record = json.loads(line)
        episode = record.pop("episode_id")
        if record["step"] == 0:
            episodes[record.pop("task"), record.pop("seed")] = episode
        trajectories.setdefault(episode, []).append(record)
    artifacts = []
    for row in rows:
        episode = episodes[row["task"], row["seed"]]
        trajectory = trajectories[episode]
        if [p["step"] for p in trajectory] != list(range(row["steps"] + 1)):
            raise ValueError(f"incomplete engine trajectory for {row['task']} seed {row['seed']}")
        forces = [p["tcp_force_n"] for p in trajectory[1:]]
        above = [force > FORCE_LIMIT_N for force in forces]
        force_peak = row["safety_peaks"].get("tcp_force_n")
        if forces and (force_peak is None or not np.isclose(max(forces), force_peak, rtol=1e-7)):
            raise ValueError(f"trajectory force does not match runner peak for {row['task']} seed {row['seed']}")
        row["force_steps_gt_150_n"] = sum(above)
        row["force_events_gt_150_n"] = sum(hit and not prev for prev, hit in zip([False] + above, above))
        row["force_steps_ge_150_n"] = sum(force >= FORCE_LIMIT_N for force in forces)
        latency = []
        for (ident, step), http_ms in sorted(http_times.items()):
            key = ident, step
            if ident == episode and key in policy_times:
                stages = policy_times[key]
                latency.append({"step": step, **stages, "http_total_ms": http_ms,
                                "http_overhead_ms": max(0, http_ms - stages["policy_ms"])})
        row["timed_calls"] = len(latency)
        row["stage_p95_ms"] = {
            key: round(float(np.percentile([call[key] for call in latency], 95)), 2)
            for key in latency[0] if key != "step"
        } if latency else {}
        artifacts.append({"task": row["task"], "seed": row["seed"], "trajectory": trajectory, "latency": latency})
    return artifacts


def install_trajectory_capture(manager, meter, stream):
    reset, step, measure = manager.reset, manager.step, meter.measure
    forces = None

    def sample(self, data):
        values = measure(self, data)
        if forces is not None:
            forces.append(values[0])
        return values

    def write(response, **fields):
        state = response["observation"]["proprio"]
        row = {"episode_id": response["episode_id"], "step": response["step"],
               "target_rad": response["simulator_state"]["target"], "tcp_m": state["ee_pos"],
               "score": response.get("score"), "doneness": response.get("doneness"), **fields}
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")

    def record_reset(self, body):
        response = reset(self, body)
        write(response, task=body["task_id"], seed=body["seed"], tcp_force_n=None)
        return response

    def record_step(self, body):
        nonlocal forces
        forces = []
        try:
            response = step(self, body)
            if (applied := response["info"]["applied"]):
                if applied != 1 or not forces:
                    raise ValueError("trajectory capture requires one safety-measured step per engine request")
                write(response, tcp_force_n=sum(forces) / len(forces), force_substeps=len(forces))
            return response
        finally:
            forces = None

    manager.reset, manager.step, meter.measure = record_reset, record_step, sample


def main():
    try:
        from rc_engine.__main__ import main as engine_main
        from rc_engine.arm_limits import SafetyMeter
        from rc_engine.episode import EpisodeManager
    except ImportError as exc:
        raise RuntimeError("trajectory capture needs the pinned practice engine") from exc

    with Path(os.environ["RC_FLUX_TRAJECTORY"]).open("w", buffering=1) as stream:
        install_trajectory_capture(EpisodeManager, SafetyMeter, stream)
        engine_main()


if __name__ == "__main__":
    main()
