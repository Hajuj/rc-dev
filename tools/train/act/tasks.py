"""Which tasks and seeds the ACT demonstrations may use (stdlib only: the Modal entrypoint imports it locally)."""
from __future__ import annotations

# Seeds 0-9 are evaluation seeds on the public and tasks_extra tasks; training starts here.
MIN_TRAIN_SEED = 1000
# Tasks the privileged expert finishes on pack a4979fcf (expert_suite, seeds 1000-1007, public profile:
# bolt->tray 62-100 %, nut->tray and nut->pocket 100 %, washer->tray 75 %). Held-out tasks never appear here.
EXPERT_TASKS: tuple[str, ...] = (
    "bolt_to_tray", "ex_bolt_m16_to_tray", "ex_bolt_m24_to_tray", "ex_bolt_m30_to_tray_decoy",
    "ex_shorter_bolt_to_tray", "ex_nut_m24_to_tray", "ex_nut_m30_to_tray", "ex_nut_m36_to_tray",
    "ex_smaller_nut_to_tray", "ex_washer_to_tray", "ex_nut_m24_to_pocket", "ex_nut_m30_to_pocket",
    "ex_nut_m36_to_pocket", "ex_larger_nut_to_pocket", "ex_two_nuts_any_order", "ex_two_nuts_ordered",
)
