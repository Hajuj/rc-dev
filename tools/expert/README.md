# tools/expert (owner: Sean)

Scripted expert = `policy.controller.Controller` fed **privileged** engine ground truth instead of perception.
Same controller as the submission, so every expert improvement is a submission improvement.

- `scene_from_engine(env)` builds a `SceneEstimate` from `TabletopEnv.part_pose(name)`, the fixture pose and
  `bolt_points(name)`; `seated_pose(goal)` gives the target pose for each `Placement`.
- `task_spec_from_engine(task)` builds the `TaskSpec` from the task JSON goals (also ground truth for parser tests).
- Handles bolts lying / on head / leaning, nuts flat / on edge, washers (B07-B10).
- Used by `tools/datagen/` to record episodes.

Run the engine on a GPU machine or Modal (EGL), see `pack/contestants/PRACTICE.md`. Never import this from `policy/`.

The nut-pocket expert runs in-process without rendering. It rolls and regrips on-edge nuts on the table,
then uses the observed hand-to-nut transform and the fixture pose to align the flats.

```sh
python -m tools.eval.packs "$HOME/rc-b09-proxy-pack"
for profile in public eval; do
  for metric in 24 30 36; do
    PYTHONPATH=pack/engine RC_SAFETY_STOP=enforce OPENBLAS_NUM_THREADS=1 \
      python -m tools.expert.expert --task-pack "$HOME/rc-b09-proxy-pack" \
      --task "ex_nut_m${metric}_to_pocket" --seeds 0-19 --profile "$profile"
  done
done
```

The JSON lines include the observed start state, finish quality, limit events, and protective stops.
The shared controller needs refreshed nut poses after lifting and releasing; a cached step-zero scene is
not enough to run this skill from cameras.

Dimensions come from `policy.common.kit`. For the approach speed, use the PA66 sidecars from
[SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware/tree/827f45cdffe63ae699351fdba58c50de73e4d40a)
by projectsim (CC BY 4.0): M24 **0.017833161570 kg**, M30 **0.035275512847 kg**, M36 **0.060639679671 kg**;
all have static friction **0.35** and sliding friction **0.28** (estimated dry contact on steel).
At 0.20 m/s, even a full speed change in one 50 ms control step is 4 m/s². For the heaviest sidecar,
`2 × m × (g + 4) / (2 × 0.28)` is about 3 N per jaw including a 2× margin. This is an offline
tuning estimate, not measured jaw force or a command: the API only sets gripper position. The venue
parts are lighter PLA and use engine contact parameters, not the sidecar's nylon/steel friction.
