# B20: expert and perception datagen on Modal

Each worker starts a B21 `EngineProcesses` server on its own port, then uses
the B35 recorder's Python API. For expert capture, B07 plans from the engine's
public ground-truth pose response; the recorder writes each applied action
and its synchronized labels and frames. Public
and `tools/tasks_extra` tabletop tasks are available. Public jitter supports
four forced rooms; the wider B33 eval profile uses seed-selected rooms
(`--profile eval --rooms seed`).

From the repo root with venue pack `a4979fcf` installed and Modal's
`huggingface` secret available:

```sh
modal run -m tools.datagen.modal_app::main --task bolt_to_tray,ex_bolt_m16_to_tray \
  --seeds 0-12 --rooms all --episodes 100 --steps 240 --workers 4 \
  --repo-name b20-datagen-smoke
```

This takes the first 100 elements of the seed-major task/room grid, with a
240-step smoke cap; ordinary runs default to the 1,200-step engine budget.
The smoke has two tray tasks and all four rooms, with both completed and
unsuccessful rollouts retained in B35. The app prints its `rc-data:/b20-...` staging
path; the B35 archives are committed there before CPU export. It publishes
only through `tools.hf_push.push("dataset", ..., board=False)` and prints the
HF URL, revision, counts and elapsed times without touching BOARD.md.
Each episode and card identify the full pack revision, Git commit and dirty
working-tree status. Episodes also record the engine's protective stop detail,
if any. The published summary counts stops by the engine's limit name.

In a workspace with no writable Hugging Face secret, set `B20_VOLUME_ONLY=1`
before `modal run`. The app attaches no HF secret and commits the complete
output under `rc-data` without attempting an upload.

## Smoke cost estimate before launch

Four L4 capture workers at four CPUs and 8 GiB per worker. For a maximum of
24,000 steps, budgeting 10 recorded steps/s per worker (versus B21's raw
41.7 HTTP steps/s per engine on venue L4, before recorder overhead) gives 40 aggregate worker-minutes, or about 10
minutes elapsed plus boot and image setup. At $0.000222/s for L4,
$0.0000131/core/s and $0.00000222/GiB/s, capture is about $0.70.
Allowing 30 minutes at four CPUs and 8 GiB for CPU video export and the HF
upload adds $0.13. Budget **$2** including startup and throughput margin,
well below the $20 launch threshold and $500 team cap. Queue/build time and
volume storage are separate; the four one-hour capture timeouts plus the
two-hour publisher timeout bound requested runtime compute to about $4.72
at those rates, excluding setup.

## Perception-only dataset

First compare CPU and L4 using the same 64-episode pilot (no HF upload):

```sh
modal run -m tools.datagen.modal_app::perception --benchmark --backend cpu
modal run -m tools.datagen.modal_app::perception --benchmark --backend l4
```

Multiply each pilot's reported worker-seconds per episode by the episode target and by
its worker rate (4 CPUs + 8 GiB, plus L4 on GPU). Choose the cheaper backend,
allow for CPU publication and volume storage, then run:

```sh
modal run --detach -m tools.datagen.modal_app::perception --backend l4 \
  --episodes 8000 --steps 0 --repo-name b20-perception-labels \
  --holdout-rooms real_cell --background
```

At 8,000 episodes, each of the 31 tasks × four rooms × two profiles gets
32–33 seeds. These are all the rooms, profiles, and public tabletop tasks
available with the venue pack and task extensions.

For a step-0-only dataset, use `--steps 0`: each B35 archive contains the
three reset frames, the three goal views, and one ground-truth pose row.
Use `--profiles public,eval`, `--rooms all`, and `--task-set all` for B16,
or select a profile, room list, or `public`/`tasks_extra` task set explicitly.
`--holdout-rooms real_cell` retains that room and marks it `split: eval` in
`episode_results.jsonl`; use `--exclude-rooms real_cell` to omit it entirely.
The command prints the output path under `rc-data`. The publisher commits the
archives, index and card there before uploading them to the specified JobSeekers
dataset via `hf_push`; a Hugging Face 403 leaves the volume copy available.
The app selects seeds using the engine's room draw and checks the actual
room after reset. Up to 20 L4 containers process 16 episodes per batch and reject
software rendering rather than silently falling back from NVIDIA EGL.
The B35 scripted wrist-view sweep defaults to 16 steps near HOME and samples frames every
four steps, with separate goal images. No training demo or LeRobot export
is produced; success is recorded but is not a selection criterion.

At the smoke estimate's rates, the 500 batch timeouts of 15 minutes each
bound requested L4 capture compute to about $132; two hours of CPU publication
and three hours of orchestration add under $0.45, excluding startup, storage
and any retry. The detached Modal workflow handles publication after capture;
record its function call ID to retrieve the final result. Check the pilot
estimate before the full launch against the $150 approval.

## Dataset layout

The HF root is a LeRobot v3 dataset. Camera streams are 640×360 RGB at 20 Hz;
`observation.state` has six measured joint positions and measured gripper
opening, and `observation.velocity` has six measured joint velocities.
`action` has the next commanded absolute joint targets and requested
gripper opening. `next.done` is true when the action reaches the last
observation. The terminal observation has no next action and is retained
only in B35. No end-effector pose is used because the organisers' raw
demonstrations use an older palm convention. The publisher checks the
emitted metadata against `w3joe/reality-check-dataset@v3.0`. To repeat the
check against the published snapshot:

```sh
python -m tools.datagen.verify_schema \
  https://huggingface.co/datasets/JobSeekers/b20-datagen-smoke/raw/<revision>/meta/info.json
```

The check compares feature names, dtypes, shapes, axis names, stream properties
and FPS, not encoder settings that do not affect the training interface. Use
the Hub revision printed by the app when constructing `LeRobotDataset`.

Each `b35/<capture_index>.tar` (one archive per episode to avoid uploading
tens of thousands of JPEGs as separate Hub objects) extracts to the
[unmodified B35 directory layout](../train/perception/README.md). Meta adds
jittered side-camera poses, the engine outcome, clamp counts and expert notes;
each step additionally records its measured `joint_vel`.
`simready_parts` is keyed by body name and records the pinned catalog's
nominal size and material variants for the exact source geometry. The
unaltered B35 `parts` map still names the rendered material (grey PLA),
which is not one of those source materials.
`episode_results.jsonl` maps each archive to the LeRobot episode index (or
`null` when excluded), simulation task, seed, room, and outcome. By default
only successes with `end_reason: done` enter LeRobot; `--include-all` also includes
failed episodes and adds a boolean `success` column to LeRobot's episode metadata.
The dataset card credits the SimReady
CC BY 4.0 source and the simulator adaptations.
