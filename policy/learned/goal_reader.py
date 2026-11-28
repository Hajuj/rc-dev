"""Goal-image reader: goal + first live views -> GoalState -> placements, a second opinion on the instruction parser.

The parser reads *what the sentence says*; the goal images show *what the scene must look like*. On unseen
phrasings the parser sometimes moves a decoy or picks the wrong seat while fully confident, and a decoy in a seat
zeroes the repetition. The reader fixes which parts move and where; the parser still decides the order, which the
images cannot show. Loads from `<weights>/goal_reader/`; every entry point returns None instead of raising.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from policy.common.types import Placement, SceneEstimate, TaskSpec
from policy.learned.goal_net import IMAGE_SIZE, VIEWS, build_net, normalise
from policy.learned.goal_state import HEAD_SIZES, GoalState, decode

SUBDIR = "goal_reader"
MIN_CONFIDENCE = 0.95          # below this the reader abstains and the parser's TaskSpec stands (v2: no wrong
                               # reading at or above it on 528 unseen-task test scenes)


class GoalReader:
    """Wraps the network: one forward pass per episode (the goal views never change within an episode)."""

    def __init__(self, net: Any, device: Any) -> None:
        self.net, self.device = net, device

    @classmethod
    def load(cls, weights_dir: str | Path, device: str = "cpu") -> GoalReader | None:
        """The reader from `<weights_dir>/goal_reader/`, or None when it is absent or unreadable.
        CPU by default: it runs once per episode, and a CUDA context would add gigabytes to the judged peak memory."""
        try:
            import torch
            from safetensors.torch import load_file

            folder = Path(weights_dir) / SUBDIR
            config = json.loads((folder / "config.json").read_text())
            net = build_net()
            net.load_state_dict(load_file(str(folder / config["weights"])))
            target = torch.device(device)
            return cls(net.to(target).eval(), target)
        except Exception as exc:  # noqa: BLE001 - a missing or broken model must never stop the policy
            print(f"[goal_reader] not loaded: {exc!r}", flush=True)
            return None

    def read(self, goal_images: Mapping[str, Any], live_images: Mapping[str, Any]) -> GoalState | None:
        """Both: view name -> (H, W, 3) uint8 RGB array for wrist, left and right; `live_images` from step 0, when
        the arm is at HOME like in the goal views. None on any problem."""
        try:
            import numpy as np
            import torch

            pairs = []
            for view in VIEWS:
                pair = []
                for frame in (np.asarray(goal_images[view]), np.asarray(live_images[view])):
                    if frame.ndim != 3 or frame.shape[2] != 3:
                        return None
                    if frame.shape[:2] != IMAGE_SIZE:
                        import cv2

                        frame = cv2.resize(frame, (IMAGE_SIZE[1], IMAGE_SIZE[0]), interpolation=cv2.INTER_AREA)
                    pair.append(frame)
                pairs.append(np.concatenate(pair, axis=2))
            batch = normalise(torch.from_numpy(np.ascontiguousarray(np.stack(pairs))).to(self.device)).unsqueeze(0)
            with torch.inference_mode():
                outputs = {name: logits[0].float() for name, logits in self.net(batch).items()}
            return state_from_outputs(outputs)
        except Exception as exc:  # noqa: BLE001
            print(f"[goal_reader] read failed: {exc!r}", flush=True)
            return None


def state_from_outputs(outputs: Mapping[str, Any]) -> GoalState:
    """Head logits (slots, classes) -> GoalState; confidence = the least certain slot of any head."""
    import torch

    indices: dict[str, list[int]] = {}
    confidence = 1.0
    for name, logits in outputs.items():
        if HEAD_SIZES[name][1] == 1:
            prob = torch.sigmoid(logits.squeeze(-1))
            indices[name] = (prob > 0.5).long().tolist()
            certainty = torch.maximum(prob, 1.0 - prob)
        else:
            prob = torch.softmax(logits, dim=-1)
            certainty, choice = prob.max(dim=-1)
            indices[name] = choice.tolist()
        confidence = min(confidence, float(certainty.min()))
    return decode(indices, confidence)


def placements_from_state(state: GoalState, scene: SceneEstimate,
                          parsed: Sequence[Placement] = ()) -> tuple[Placement, ...] | None:
    """Bind the goal state's kit ids to observed parts. None when a needed part is not (yet) identified.
    The goal state names kit ids, not which of two identical parts moves: a part the parser sent to the same
    seat and pose is taken first ("the nut nearer the tray"), then the parser's other choices, then the first
    one seen."""
    free: dict[str, list[str]] = {}
    for part in scene.parts:
        if part.part_id and not part.in_seat:
            free.setdefault(part.part_id, []).append(part.track_id)
    prefer = [p.part_track_id for p in parsed] + [p.on for p in parsed if p.on]
    rank = {track: i for i, track in reversed(list(enumerate(prefer)))}
    for tracks in free.values():
        tracks.sort(key=lambda track: rank.get(track, len(rank)))
    reserved: dict[tuple[str, str, str], list[str]] = {}
    for p in parsed:
        part = scene.part(p.part_track_id) if p.part_track_id else None
        if part is not None and part.part_id:
            reserved.setdefault((part.part_id, p.seat, p.pose), []).append(p.part_track_id)
    goals = state.goals()
    wanted = {(kit_id, seat, pose) for kit_id, seat, _, pose in goals}   # a reservation counts only where a goal is
    bound: dict[tuple[str, str], str] = {}     # (kit id, seat) -> track id, for the `on` references
    placements: list[Placement] = []
    for kit_id, seat, on, pose in goals:
        if not free.get(kit_id):
            return None
        mine = reserved.get((kit_id, seat, pose), [])
        theirs = {t for key, tracks in reserved.items() if key != (kit_id, seat, pose) and key in wanted
                  for t in tracks}
        track = next((t for t in mine if t in free[kit_id]), None) or \
            next((t for t in free[kit_id] if t not in theirs), free[kit_id][0])
        free[kit_id].remove(track)
        bound[(kit_id, seat)] = track
        on_track = ""
        if on and seat:                         # bolt through the washer already placed over this hole
            on_track = bound.get((on, seat), "")
            if not on_track:
                return None
        elif on:                                # washer onto a standing bolt that keeps its place
            candidates = free.get(on) or []
            if not candidates:
                return None
            on_track = candidates[0]
        placements.append(Placement(part_track_id=track, seat=seat, on=on_track, pose=pose))
    return tuple(placements)


def _key(placement: Placement) -> tuple[str, str, str, str]:
    return (placement.part_track_id, placement.seat, placement.on, placement.pose)


def combine(parsed: TaskSpec, state: GoalState | None, scene: SceneEstimate,
            min_confidence: float = MIN_CONFIDENCE) -> TaskSpec:
    """The TaskSpec to execute. Parser and reader agree: the parser's. They differ and the reader is confident:
    the reader's parts and seats, in the parser's order where it names them. Otherwise the parser's."""
    if state is None or state.confidence < min_confidence:
        return parsed
    read = placements_from_state(state, scene, parsed.placements)
    if read is None:
        return parsed
    if {_key(p) for p in read} == {_key(p) for p in parsed.placements} and len(read) == len(parsed.placements):
        return parsed
    rank = {p.part_track_id: i for i, p in reversed(list(enumerate(parsed.placements)))}
    ordered = sorted(enumerate(read), key=lambda item: (rank.get(item[1].part_track_id, len(rank)), item[0]))
    placements = [p for _, p in ordered]
    for placement in list(placements):          # a washer always goes down before the bolt through it
        if placement.on and placement.seat:
            washer = next((p for p in placements if p.part_track_id == placement.on), None)
            if washer is not None and placements.index(washer) > placements.index(placement):
                placements.remove(washer)
                placements.insert(placements.index(placement), washer)
    note = f"goal reader ({state.confidence:.2f}) replaced {[_key(p) for p in parsed.placements]}"
    return replace(parsed, placements=tuple(placements), notes=(*parsed.notes, note))
