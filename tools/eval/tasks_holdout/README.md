# tools/eval/tasks_holdout (owner: Mohamad)

Thirteen tasks in the engine's task JSON, all `"visibility": "public"`, covering **legal goal shapes that
`tools/tasks_extra` does not have**. Hidden tasks are 75% of the judged score, so this pack is the check that the
pipeline generalises instead of fitting the proxy pack.

**Rule: score on it, never tune on it.** Do not add its phrasings to the parser tests, do not fit thresholds or
controller parameters on its seeds, do not train on its episodes. If a failure here leads to a fix, verify the fix
on `tools/tasks_extra` and report the held-out number afterwards.

| Task | Shape tasks_extra lacks |
|---|---|
| `ho_bolt_m24_to_bore_m30` | bolt into a larger hole than its own (legal: the 36 mm head rests on the 35 mm rim) |
| `ho_nut_m24_to_hex_m36`, `ho_nuts_one_size_up` | nut into a larger hex pocket |
| `ho_washer_over_bore_m24`, `ho_washer_over_bore_m16` | washer over a hole other than the 35 mm one |
| `ho_bolt_m24_through_washer` | bolt through the washer with the M24 bolt and hole (ordered) |
| `ho_nut_pocket_and_bolt_tray` | two goals mixing a fixture seat and the tray |
| `ho_washer_tray_then_nut_pocket` | ordered task whose first goal is the tray |
| `ho_twin_nuts_to_tray` | two identical parts |
| `ho_small_parts_to_tray` | clutter-sized kit parts (M20 nut and washer) as task parts |
| `ho_bolt_m16_stand_from_standing` | standing-in-tray goal from a standing start, with a same-kind decoy |
| `ho_nut_m36_to_tray_30s` | `episode_seconds: 30` (600 steps) |
| `ho_bolt_m16_far_spawn` | spawn pad far from the usual ones |

Use:

    PYTHONPATH=pack/engine python -m tools.eval.expert_suite --suite holdout --seeds 0-5      # skill ceiling
    PYTHONPATH=pack/engine python -m tools.eval.taskspec_eval --suite all --seeds 0-39        # parser accuracy
    python -c "from tools.eval.packs import build_task_packs; build_task_packs('/tmp/rc-packs', with_holdout=True)"

Parts are SimReady Hardware kit parts ("SimReady Hardware" by projectsim, CC BY 4.0), as in the engine.
