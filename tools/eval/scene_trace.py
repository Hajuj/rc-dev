"""Transition trace for camera-only ScenePolicy diagnostics."""
from __future__ import annotations

import importlib
import json


def trace_state(episode):
    state = episode.controller.state if episode.controller is not None else None
    spec, scene = episode.spec, episode.scene
    return {
        "stage": episode.stage,
        "look": episode.look_purpose,
        "placement": state.placement_index if state else None,
        "phase": state.phase.value if state else None,
        "retries": state.retries if state else None,
        "bore_retries": state.bore_retries if state else None,
        "topples": state.topples if state else None,
        "notes": list(state.notes) if state else [],
        "ordered": spec.ordered if spec else None,
        "program": [{"part": p.part_track_id, "seat": p.seat, "on": p.on, "pose": p.pose}
                    for p in spec.placements] if spec else [],
        "scene": {p.track_id: {"kit": p.part_id, "start": p.start_state.value}
                  for p in scene.parts} if scene else {},
    }


def __getattr__(name):
    if name != "TracedScenePolicy":
        raise AttributeError(name)
    base = importlib.import_module("policy.learned.scene_policy").ScenePolicy

    class TracedScenePolicy(base):
        def act(self, obs):
            action = super().act(obs)
            try:
                if self.episode is not None:
                    marker = trace_state(self.episode)
                    key = (self.episode.episode_id, marker)
                    if key != getattr(self, "_last_trace", None):
                        print("[scene_trace] " + json.dumps(
                            {"episode": key[0], "step": obs.get("step"), **marker}), flush=True)
                        self._last_trace = key
            except Exception:
                pass
            return action

    return TracedScenePolicy
