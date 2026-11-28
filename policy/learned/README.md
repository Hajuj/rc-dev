# policy/learned (owner: Mohamad)

Learned components, loaded from `RC_WEIGHTS_DIR` by path. Nothing here drives the arm directly.

## Goal-image reader (`goal_state.py`, `goal_net.py`, `goal_reader.py`)

Reads the **goal state** from the three goal views paired with the first live views (pack `a4979fcf` renders the
goal with the arm at HOME, so the pairs are pixel-aligned): which kit part ends in each hole and pocket, what lies
or stands in the tray, and whether a washer sits on a standing bolt. It is a second opinion on the instruction
parser, which on unseen phrasings sometimes moves a decoy or picks the wrong seat while fully confident.

    reader = GoalReader.load(weights_dir)                 # None when <weights>/goal_reader/ is absent
    state = reader.read(goal_images, live_images)         # once per episode, at step 0; None on any problem
    spec = combine(parse(instruction, scene), state, scene)   # again whenever the scene's part ids change

`combine` keeps the parser's TaskSpec when both agree, when the reader's confidence is below `MIN_CONFIDENCE`, or
when a part the picture needs is not identified yet. Otherwise the reader decides which parts move and where; the
parser's order is kept (the pictures cannot show order). Runs on CPU, once per episode.

- Train: `tools/datagen/goal_scenes.py` (random legal tasks, labels from the task JSON) → `tools/train/goal_reader/`.
- Score: `python -m tools.eval.taskspec_eval --reader tools.eval.goal_reader_eval:parser_plus_reader`.
- Weights: `<weights>/goal_reader/{goal_reader.safetensors, config.json}`; trained from scratch on renders of
  SimReady Hardware meshes ("SimReady Hardware" by projectsim, CC BY 4.0).

## End-to-end policies (ACT / SmolVLA / FLUX 3 Action)

Not here yet: B23 (ACT ablation) and B28 (FLUX) are gated on BOARD.md.
