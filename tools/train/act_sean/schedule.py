"""Independent B43 training seeds and task shards."""
from dataclasses import dataclass

MIN_SEED = 5000
TASKS = (
    "bolt_to_tray", "ex_bolt_m16_to_tray", "ex_bolt_m24_to_tray", "ex_bolt_m30_to_tray_decoy",
    "ex_shorter_bolt_to_tray", "ex_nut_m24_to_tray", "ex_nut_m30_to_tray", "ex_nut_m36_to_tray",
    "ex_smaller_nut_to_tray", "ex_washer_to_tray", "ex_nut_m24_to_pocket", "ex_nut_m30_to_pocket",
    "ex_nut_m36_to_pocket", "ex_larger_nut_to_pocket", "ex_two_nuts_any_order", "ex_two_nuts_ordered",
)
BOLT_TASKS = ("ex_bolt_m16_to_hole", "ex_bolt_m24_to_hole", "ex_bolt_m30_to_hole")


@dataclass(frozen=True)
class Episode:
    task: str
    seed: int
    profile: str


def wave(tasks: tuple[str, ...], start: int, seeds_per_task: int, shards: int) -> list[list[Episode]]:
    if start < MIN_SEED or min(seeds_per_task, shards) < 1 or len(set(tasks)) != len(tasks):
        raise ValueError("expected unique tasks, seeds >= 5000 and positive shard sizes")
    blocks = [
        [Episode(task, seed, ("public", "eval")[seed % 2])
         for seed in range(lo, min(lo + 8, start + seeds_per_task))]
        for lo in range(start, start + seeds_per_task, 8) for task in tasks
    ]
    return [[ep for block in blocks[index::shards] for ep in block] for index in range(shards)]
