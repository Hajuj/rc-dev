# B20: expert datagen on Modal

The app reuses the B21 engine image and renderer probe. Each worker runs Sean's
B07 scene/spec adapters, controller and chunk handling in-process, so the B35
labels and rendered frames come from the exact same simulation steps. Public
and `tools/tasks_extra` tabletop tasks are available. Public jitter supports
four forced rooms; the wider B33 eval profile uses seed-selected rooms
(`--profile eval --rooms seed`).

From the repo root with the verified venue pack installed and Modal's
`huggingface` secret available:

```sh
modal run -m tools.datagen.modal_app --task bolt_to_tray,ex_bolt_m16_to_tray \
  --seeds 0-12 --rooms all --episodes 100 --steps 240 --workers 4 \
  --repo-name b20-datagen-smoke
```

This takes the first 100 elements of the seed-major task/room grid, with a
240-step smoke cap; ordinary runs default to the 1,200-step engine budget.
The smoke has two tray tasks and all four rooms, with both completed and
unsuccessful rollouts retained. The app prints its `rc-out:/b20-...` staging
path; the B35 archives are committed there before CPU export. It publishes
only through `tools.hf_push.push("dataset", ..., board=False)` and prints the
HF URL, revision, counts and elapsed times without touching BOARD.md.

## Smoke cost estimate before launch

Four L4 capture workers at four CPUs and 8 GiB per worker. For a maximum of
24,000 steps, budgeting 10 rendered steps/s per worker (versus B21's raw
41.7 steps/s on venue L4) gives 40 aggregate worker-minutes, or about 10
minutes elapsed plus boot and image setup. At $0.000222/s for L4,
$0.0000131/core/s and $0.00000222/GiB/s, capture is about $0.70.
Allowing 30 minutes at four CPUs and 8 GiB for CPU video export and the HF
upload adds $0.13. Budget **$2** including startup and throughput margin,
well below the $20 launch threshold and $500 team cap. Queue/build time and
volume storage are separate; the four one-hour capture timeouts plus the
two-hour publisher timeout bound requested runtime compute to about $4.72
at those rates, excluding setup.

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

Each `b35/<episode_index>.tar` (one archive per episode to avoid uploading
tens of thousands of JPEGs as separate Hub objects) extracts to the
[unmodified B35 directory layout](../train/perception/README.md). Meta adds
jittered side-camera poses, the engine outcome, clamp counts and expert notes;
each step additionally records its measured `joint_vel`.
`simready_parts` is keyed by body name and records the pinned catalog's
nominal size and material variants for the exact source geometry. The
unaltered B35 `parts` map still names the rendered material (grey PLA),
which is not one of those source materials.
`episode_results.jsonl` maps LeRobot episode indices to the simulation
task, seed, room, and outcome. The dataset card credits the SimReady
CC BY 4.0 source and the simulator adaptations.
