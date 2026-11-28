# tools/tasks_extra (owner: Matteo)

Our own task pack for hidden-task generalisation: the same JSON as `pack/engine/rc_engine/assets/tasks/*.json`,
registered with `packs.py:load_packs(dir, catalog)`. Only SimReady kit parts (`policy/common/kit.py`).

Coverage target (B19), every row at least one task, each with a paraphrased instruction pool:

| Shape | Parts |
|---|---|
| part -> tray | each bolt, each nut, washer_m33 |
| bolt -> its hole | M16x50, M24x70, M30x100 (lying, on head, leaning) |
| nut -> its hex pocket | M24, M30, M36 (flat, on edge) |
| washer over the 35 mm hole; bolt through washer into the hole (`on`) | washer_m33 + M30x100 |
| washer on a bolt standing on its head (`on`, no seat) | washer_m33 + a bolt |
| bolt standing on its head in the tray (`pose: standing`) | each bolt |
| two placements, any order / ordered ("then") | bolt + nut, two bolts, two nuts |
| size-only ("the larger nut") and position ("nearer the tray") phrasing | pairs of one kind |
| clutter (M12-M20) and decoys | all |

## Held-out skill matrix

The matrix is separate from the hand-written tasks below and from Arena. Keep generated JSON out of Git.
Use the development set for investigation (seed 72001 by default; `--seed` overrides it). Do not train or tune
on the frozen set (seed 82001, hash-checked); use that set for gate comparisons. With pack `a4979fcf` installed:

```sh
PYTHONPATH=pack/engine python -m tools.tasks_extra.skill_matrix "$HOME/skill-matrix-tasks" --seed-set frozen
```

This produces 182 tasks, including two- or three-placement compositions. The engine's full task validator
enumerates legal cells, including non-matching seats and washer/bolt stacks. Each single-skill cell has a
plain and same-kind-decoy layout, and the compositions test both ordered and unordered execution.
`_matrix/manifest.json` records the seed, pack revision, modifier and cell labels. The engine does not score
nut-on-bolt goals or upside-down starts. Task files use `visibility: public` for practice-engine access only.
The frozen 182-task set does not include bolts that start leaning. Its camera and privileged
scores do not measure leaning-start performance, even though a bolt may end up leaning during a run.

Use `--seed-set leaning` (seed 92001, hash-checked; a different output folder) for bolts that start leaning: on
their head, tilted against the fixture's -y face. It has 28 tasks: the 14 legal placements, each plain and with a
decoy. Decoys start lying, so they leave the goal bolt room to lean. Run it like the frozen set and report the two
separately. It is diagnostic only (the gate's matrix column still takes just the frozen set), and nothing should be
trained or tuned on it. The engine lays a bolt down when it finds no room for it to lean, so check the actual start
(`env.reset`) before counting a run at another seed or profile as a leaning start.
At rollout seed 31001, the engine's layout leans the goal bolt in all 28 tasks (eval and public profiles).

For a comparable camera-only rollout use `RC_EVAL_TASK_PACK_DIR=$HOME/skill-matrix-tasks`, the eval profile,
rollout seed `31001` and a pinned policy commit and weight revision. For example, after registering GPU and spend
limits:

```sh
tasks=$(jq -r '.tasks | keys | join(",")' "$HOME/skill-matrix-tasks/_matrix/manifest.json")
RC_EVAL_TASK_PACK_DIR="$HOME/skill-matrix-tasks" RC_EVAL_COMMIT="$CODE_SHA" \
  RC_EVAL_IMAGE=v13-learned RC_EVAL_MAX_CONTAINERS=6 RC_EVAL_GPUS=L40S,A10G,L4 \
  bash tools/modal_mohamad.sh modal run -m tools.eval.modal_eval --revision "$WEIGHTS_SHA" \
  --tasks "$tasks" --seeds 31001 --profile eval --pairs 1 --act-budget 60 --label skill-matrix --budget-usd 6

python -m tools.tasks_extra.skill_matrix_report "$HOME/skill-matrix-tasks/_matrix/manifest.json" \
  "Candidate=$EPISODES_JSON" > "$HOME/skill_matrix.md"
```

The report separates scored partial progress from missing episodes. In multi-step cells it reports whole-task
completion and partial points; one episode can contribute to several cells. The overall row counts each task once.
For rollouts saved before matrix identity was recorded, regenerate the manifest and pass
`--legacy-identity GENERATOR_SEED` only if you know the original generator seed. The report labels those results
unverified; the flag never overrides a recorded identity.
The original v1 seed-62001 matrix is archived by code pin `d74b603`; it is not the frozen v2 gate set.

For a diagnostic comparison, repeat the rollout with the same inputs and
`RC_ENGINE_GPU=none RC_EVAL_MAX_CONTAINERS=6`, adding `--privileged` and a different `--label`.
This uses the candidate's pinned controller and weight config with engine scene estimates and goals, render-off
on CPU. It also bypasses camera recovery and parsing, so treat the difference as an operational oracle gap,
not an isolated perception-only effect. Report both modes and the paired per-cell gap:

```sh
python -m tools.tasks_extra.skill_matrix_report "$HOME/skill-matrix-tasks/_matrix/manifest.json" \
  --camera "$CAMERA_EPISODES_JSON" --privileged "$ORACLE_EPISODES_JSON"
```

The pre-submit gate always displays a **skill matrix** column. To populate it, pass
`--matrix-manifest "$HOME/skill-matrix-tasks/_matrix/manifest.json"` plus
`--candidate-matrix "$EPISODES_JSON"` and/or `--baseline-matrix "$BASELINE_EPISODES_JSON"` to
`python -m tools.eval.gate` alongside the usual gate arguments. Attach only the full fixed matrix for that
policy commit and weights; identity-less legacy results are not gate inputs. This adds no Modal jobs, and neither a
missing run nor an infrastructure-incomplete matrix changes the existing public/eval verdict.
For camera-only ScenePolicy diagnostics, `--scene-trace` records policy phase transitions and the bound
TaskSpec keyed by episode ID; it does not expose engine state to the policy. Traced runs are
diagnostic only and cannot be reused by the gate or attached as a matrix gate result.

## Tasks (29; one JSON file per task, all `"visibility": "public"`, no `wire_id`)

Spawn xy are in the task-file frame of the public tasks (the engine shifts them with the fixture's
nominal pose); every region is off the fixture's -y side. Clutter: never a kind the instruction names.

| Task | Parts (start poses) | Goals | Order | Decoy | Phrasing |
|---|---|---|---|---|---|
| ex_bolt_m16_to_tray | M16x50 (lying/standing/leaning) | tray | - | - | the bolt |
| ex_bolt_m24_to_tray | M24x70 (lying/standing/leaning) | tray | - | - | the bolt |
| ex_bolt_m30_to_tray_decoy | M30x100 (lying/leaning/standing), washer_m33 | bolt -> tray | - | washer not in tray | the bolt |
| ex_nut_m24_to_tray | nut_m24 (flat/on edge) | tray | - | - | the nut |
| ex_nut_m30_to_tray | nut_m30 (flat/on edge) | tray | - | - | the nut |
| ex_nut_m36_to_tray | nut_m36 (flat/on edge) | tray | - | - | the nut |
| ex_washer_to_tray | washer_m33 | tray | - | - | the washer |
| ex_bolt_m16_to_hole | M16x50 (lying/standing/leaning) | bore_m16 | - | - | its matching hole |
| ex_bolt_m24_to_hole | M24x70 (lying/standing/leaning) | bore_m24 | - | - | its matching hole |
| ex_bolt_m30_to_hole | M30x100 (lying/standing/leaning) | bore_m30 | - | - | its matching hole |
| ex_nut_m24_to_pocket | nut_m24 (flat/on edge) | hex_m24 | - | - | its matching hex pocket |
| ex_nut_m30_to_pocket | nut_m30 (flat/on edge) | hex_m30 | - | - | its matching hex pocket |
| ex_nut_m36_to_pocket | nut_m36 (flat/on edge) | hex_m36 | - | - | its matching hex pocket |
| ex_washer_over_bore_m30 | washer_m33 | washer over bore_m30 | - | - | the largest hole |
| ex_bolt_through_washer | M30x100 (lying/standing), washer_m33 | washer over bore_m30, then bolt in bore_m30 `on` washer | ordered | - | washer, then bolt |
| ex_washer_on_standing_bolt | variants: M30x100 or M24x70 standing, washer_m33 | washer `on` bolt (no seat) | - | - | the standing bolt |
| ex_bolt_standing_in_tray | variants: M16x50 / M24x70 / M30x100 lying | tray, `pose: standing` | - | - | stand it on its head |
| ex_bolt_and_nut_any_order | M24x70 (lying/leaning), nut_m36 | bore_m24, hex_m36 | any | - | bolt and nut |
| ex_bolt_then_nut_ordered | M30x100 (lying/leaning), nut_m24 | bore_m30, then hex_m24 | ordered | - | "then", "first" |
| ex_smaller_bolt_and_nut | M16x50, M30x100, nut_m24 | bore_m16, hex_m24 | any | M30 not in any hole | the smaller bolt; nearer the robot (`when`) |
| ex_two_bolts_any_order | M16x50, M24x70 (spawn_swap) | bore_m16, bore_m24 | any | - | both bolts |
| ex_two_bolts_ordered | M30x100, M16x50 (spawn_swap) | bore_m30, then bore_m16 | ordered | - | larger first, then smaller |
| ex_two_nuts_any_order | nut_m30, nut_m36 (spawn_swap) | hex_m30, hex_m36 | any | - | both nuts |
| ex_two_nuts_ordered | nut_m24, nut_m36 (spawn_swap) | hex_m24, then hex_m36 | ordered | - | smaller first, then larger |
| ex_washer_and_nut_to_tray | washer_m33, nut_m30 (spawn_swap) | both tray | any | - | the washer and the nut (no clutter) |
| ex_larger_nut_to_pocket | nut_m36, nut_m24 (spawn_swap) | hex_m36 | - | M24 not in any pocket | the larger nut; nearer robot/tray (`when`) |
| ex_smaller_nut_to_tray | nut_m30, nut_m36 (spawn_swap) | M30 -> tray | - | M36 not in tray | the smaller nut; nearer tray/robot (`when`) |
| ex_shorter_bolt_to_tray | M16x50, M30x100 (spawn_swap) | M16 -> tray | - | M30 not in tray | the shorter bolt; nearer tray/robot (`when`) |
| ex_longer_bolt_to_hole | M24x70, M16x50 (spawn_swap) | bore_m24 | - | M16 not in any hole | the longer bolt; nearer tray/robot (`when`) |

Check: `python tools/tasks_extra/validate.py` (registers the pack with the engine's `load_packs`; prints
task count, kit parts used vs missing, goal shapes) and `pytest -q tests/test_tasks_extra.py`. Without
MuJoCo the validator uses a stand-in module: load_packs still runs its full JSON validation, but no
scene is built and no episode drawn (`--reset-seeds N` does that on a machine with the engine's deps).

This pack is for training and eval only; never copy hidden-task guesses into `policy/`.
