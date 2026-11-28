# tools/expert (owner: Sean)

Scripted expert = `policy.controller.Controller` fed **privileged** engine ground truth instead of perception.
Same controller as the submission, so every expert improvement is a submission improvement.

- `scene_from_engine(env)` builds a `SceneEstimate` from `TabletopEnv.part_pose(name)`, the fixture pose and
  `bolt_points(name)`; `seated_pose(goal)` gives the target pose for each `Placement`.
- `task_spec_from_engine(task)` builds the `TaskSpec` from the task JSON goals (also ground truth for parser tests).
- Handles bolts lying / on head / leaning, nuts flat / on edge, washers (B07-B10).
- Used by `tools/datagen/` to record episodes.

Run the engine on a GPU machine or Modal (EGL), see `pack/contestants/PRACTICE.md`. Never import this from `policy/`.
