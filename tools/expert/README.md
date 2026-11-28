# tools/expert (owner: Sean)

Scripted expert = `policy.controller.Controller` fed **privileged** engine ground truth instead of perception.
Same controller as the submission, so every expert improvement is a submission improvement.

- `scene_from_engine(env)` builds a `SceneEstimate` from `TabletopEnv.part_pose(name)`, the fixture pose and
  `bolt_points(name)`; `seated_pose(goal)` gives the target pose for each `Placement`.
- `task_spec_from_engine(task)` builds the `TaskSpec` from the task JSON goals (also ground truth for parser tests).
- Handles bolts lying / on head / leaning, nuts flat / on edge, washers (B07-B10).
- Used by `tools/datagen/` to record episodes.

Run the engine on a GPU machine or Modal (EGL), see `pack/contestants/PRACTICE.md`. Never import this from `policy/`.

The local expert also runs with rendering disabled. To reproduce the B10 washer sweeps with the venue
engine, build the proxy pack (extra tasks plus B33's wider profile) and run:

```sh
python -m tools.eval.packs "$HOME/packs/b10-proxy"
for pair in ex_washer_to_tray:public ex_washer_over_bore_m30:public ex_washer_to_tray:eval ex_washer_over_bore_m30:eval bolt_to_tray:public; do
    PYTHONPATH=pack/engine OPENBLAS_NUM_THREADS=1 python -m tools.expert.expert \
        --task-packs "$HOME/packs/b10-proxy" --profile "${pair#*:}" --task "${pair%:*}" --seeds 0-29
done
```

### B10 grip sizing

[SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware) by projectsim
(CC BY 4.0, revision `827f45cdffe63ae699351fdba58c50de73e4d40a`): the catalogue and
`packages/washer_din125a_m33_nylon/simready_usd/washer_din125a_m33_nylon.json` give a 60 mm OD,
34 mm bore, 5 mm thickness, 10.94 g PA66 mass, and dry-on-steel static/sliding friction 0.35/0.28.
The venue uses the same geometry but models printed PLA: the sidecar volume × 680 kg/m³ is 6.52 g.
Treating 0.28 as a reference only, a symmetric rim pinch needs about 0.19 N normal force per jaw
to balance the nylon washer's weight (0.11 N at the venue PLA mass). These are static estimates,
not a rubber-on-PLA calibration; the venue engine uses its own contact friction.

The finger target is fully closed (`gripper=0`) during transport, so the opposing outer rims set
the effective jaw width (approximately one OD; about 0.44 observed normalized opening). The
policy API has no force command: the Robotiq model's existing limit is about 46 N per pad at this
width. No force increase is needed. The runtime uses the kit's thickness to place the fingertip
pinch above the table and carries slowly without turning the wrist to preserve contact on the
thin rim.
