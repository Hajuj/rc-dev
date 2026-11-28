"""ACT (B23) constants shared by the runtime policy, the recorder and the trainer.

The model's own hyper-parameters travel with the weights (`<weights>/act/config.json`); these are the
defaults a new training run starts from and the runtime tunables.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

SUBDIR = "act"
WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "config.json"
VIEWS: tuple[str, ...] = ("wrist", "left", "right")

# State vector: joint_pos (6), measured gripper (1), commanded target (6), last gripper command (1).
STATE_DIM = 14
# Action vector per chunk step: commanded-target offset from the chunk's start (6), gripper command (1).
ACTION_DIM = 7


@dataclass(frozen=True)
class ActConfig:
    """Network shape and input size. Saved beside the weights; the runtime rebuilds the net from it."""

    image_width: int = 320
    image_height: int = 180
    chunk: int = 32                 # predicted steps per query
    dim: int = 384
    heads: int = 8
    encoder_layers: int = 4
    decoder_layers: int = 4
    feedforward: int = 1536
    dropout: float = 0.1
    backbone: str = "resnet18"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> ActConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass(frozen=True)
class ActRuntime:
    """Runtime tunables (`config.json` key "runtime" overrides any of them)."""

    execute_steps: int = 8          # actions returned per query (<= 16); the rest of the chunk is kept for blending
    # Temporal ensembling: blend the newest chunk with up to this many earlier ones where they overlap (1 = off).
    ensemble_chunks: int = 1
    ensemble_decay: float = 0.5     # weight of each older chunk relative to the next newer one
    gripper_open: float = 1.0
    # Governor: the flange may move this far per 50 ms step (0.45 m/s; the protective stop is at 0.6 m/s).
    flange_step_m: float = 0.0225
    # ... and its per-step displacement may change by at most this much from one step to the next: the engine's
    # servo feeds the commanded velocity forward, so a sudden change of direction overshoots past 0.6 m/s.
    flange_accel_step_m: float = 0.012
    box_margin_m: float = 0.02
    joint_margin_rad: float = 0.035
    # Lowest TCP (palm frame) height above the tabletop: the finger pads are about 0.095 m below it and the
    # expert never goes under 0.105 m, so anything lower is the gripper pressing on the table.
    min_tcp_height_m: float = 0.10
    # Below this TCP height a downward step is slower still: contact with the table, the fixture or a part
    # happens there, and within a chunk nothing can notice it, so the chunk must not be able to press far.
    contact_zone_height_m: float = 0.28
    contact_flange_step_m: float = 0.008
    # Anti-windup. A blocked arm (pressing on the fixture or the table) lets the commanded target run away from
    # the measured joints; when the contact slips the arm snaps after it, past 0.6 m/s. The expert's own contacts
    # leave up to 37 mm between the two TCPs, and free motion lags by about 1.4-1.8 commanded steps.
    blocked_gap_m: float = 0.045        # gap beyond the motion lag that counts as blocked
    lag_steps: float = 1.8
    release_gap_m: float = 0.01         # a blocked chunk walks the target back to this far from the measured pose
    blocked_slow_queries: int = 4       # ... and the next queries move at most blocked_flange_step_m per step
    blocked_flange_step_m: float = 0.006
    # Parts are picked up from the table: an open gripper is not closed while the TCP is higher than this above
    # it (the network sometimes "sees" a far part between the fingers in the wrist view and closes at HOME,
    # after which the closed gripper keeps it confused).
    close_max_height_m: float = 0.22
    # The expert's gripper commands are 0 or 1; a hesitant 0.5 would half-close on a part.
    gripper_threshold: float = 0.5

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> ActRuntime:
        known = {f.name: f.type for f in fields(cls)}
        return cls(**{k: (int(v) if known[k] == "int" else float(v)) for k, v in raw.items() if k in known})


def resize_bgr(image: Any, width: int, height: int) -> Any:
    """The one resize used for stored demonstrations and for live frames (area averaging)."""
    import cv2

    if image.shape[1] == width and image.shape[0] == height:
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def state_vector(joint_pos: Any, gripper: float, target: Any, last_command: float) -> list[float]:
    """The proprio input, in the one order the recorder, the trainer and the runtime share."""
    return [*(float(v) for v in joint_pos), float(gripper), *(float(v) for v in target), float(last_command)]
