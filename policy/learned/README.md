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

## End-to-end ACT (`act_policy.py`, `act_model.py`, `act_governor.py`, `act_config.py`) — B23, ablation and fallback

`ActPolicy` is a complete `rc_sdk` policy, not part of `TeamPolicy`: three live views + the three goal views
(ACT has no language input; the goal pictures carry the task) + proprio -> a chunk of 32 future commanded-target
offsets and gripper commands; the first 8 are returned as an `action_chunk`.

    RC_WEIGHTS_DIR=<dir with act/> PYTHONPATH=rc_sdk:. python -m rc_sdk --policy policy.learned.act_policy:ActPolicy

- Weights: `<weights>/act/{model.safetensors, config.json}` (ResNet-18 backbone, ImageNet-initialised from
  torchvision, BSD-3-Clause; nothing is fetched at runtime). Without them every action is a hold.
- Every chunk goes through `act_governor.govern` before it is returned: flange speed <= 0.45 m/s and slower
  descents near the table, a flange acceleration limit, the safety box and J1/J3 ranges with margins, a TCP
  height floor, and anti-windup when the measured joints fall behind the commanded target (a blocked arm).
  The chunk is followed as a path, so a slowed chunk still closes the gripper where the plan closes it.
- Train: `tools/train/act/` (`record.py` demonstrations from the privileged expert, clean or perturbed;
  `train.py`; `modal_app.py`). Score: `tools/eval/act_eval.py` (the pack's runner) and
  `tools/train/act/rollout.py` (in-process, with how far each repetition got). Latency: `tools/train/act/bench.py`.
- Measured on pack `a4979fcf` (v1: 2,067 clean demonstrations, 40k steps; seeds 0-4, public profile): about
  half of the tray repetitions of the tasks it was trained on (bolt, nut or washer into the tray), almost no
  nut-to-pocket repetition and no held-out task. Weaker than the scripted hybrid, as expected; contact forces
  are higher than the expert's. The lane is parked after v1.

## Other end-to-end policies (SmolVLA / FLUX 3 Action)

Not here yet: B28 (FLUX) is gated on BOARD.md.
