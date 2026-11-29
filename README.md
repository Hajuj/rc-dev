# JobSeekers: Reality Check policy

A UR12e policy that reads a toolbox instruction and a goal image, finds the parts with learned readers, and
places them with an engineered controller built on the simulator's exact kinematics.

**Best official score: 89.86** (EngineExchange #411, 10th place at scoring on Sun 29 Nov 2026).
Details and history in [Results](#results). One-page summary (architecture, data, evaluation, tech stack):
[`docs/one-pager.pdf`](docs/one-pager.pdf) (source [`docs/one-pager.md`](docs/one-pager.md)).

What makes it different:
- **Learned where it must generalise, engineered where the physics is known.** Small learned networks read the
  scene and the goal image; a scripted controller with exact MuJoCo kinematics moves the arm.
- **Nothing ships without evidence.** Every candidate runs the same proxy suite of hidden-like tasks plus a safety
  gate before it can take a submission slot.
- **Safety is a gate, not a bonus.** Flange speed, workspace box, joint ranges and contact force are enforced in the
  planner and checked on every evaluated episode, because the best sim policy runs unchanged on a real arm.

## The challenge

- A simulated UR12e must put kit fasteners (bolts, nuts, washers) into a fixture or a tray.
- Each task comes as a text instruction plus goal images of the finished scene.
- Six tasks are judged, two public and four hidden. The hidden tasks are 75% of the score.
- The top teams' best sim policy runs unchanged on a real arm, so it must be safe as well as accurate.

## Our approach

```mermaid
flowchart LR
    A["Task text<br/>+ goal images"] --> B["Task understanding<br/>parser + goal-image reader"]
    C["Live cameras<br/>wrist + 2 side views"] --> D["Perception<br/>scene reader: fixture + parts"]
    B --> E["Planner<br/>which part, which seat, what order"]
    D --> E
    E --> F["Engineered controller<br/>exact MuJoCo kinematics,<br/>force and speed limits"]
    F --> G["Actions<br/>joint deltas, chunks of up to 16"]
```

**Task understanding (parser engineered, goal reader learned).** A closed-grammar parser turns the instruction
into parts, seats and order ("the smaller bolt", "then", "nearer the tray"). A small network reads the goal images
and reports which part ends in each hole, pocket and tray. It overrides the parser only when it is confident, so a
paraphrase we never saw cannot send the arm to the wrong seat. Why: wording is open-ended, but the picture of the
finished scene is not. Parser plus reader match the true task on 98.2% and 97.8% of two unseen-phrasing sets, and
on 260/260 held-out episodes.

**Perception (learned).** A scene reader finds the fixture and every part from the wrist camera, first at the home
pose and then from one survey look above the spawn area. It reports each part's kit id, size, pose and start state
(lying, standing, leaning). Why learned: lighting, colour and clutter vary, and our hand-tuned colour detector lost
most parts in dark rooms. On our 44-task suite it finds 600/600 goal parts on both variation profiles, with a median
position error of 0.5-0.6 mm.

**Planner (engineered).** Combines the task and the scene into an ordered list of placements. It re-plans when the
scene changes (a nut tipped over, a grasp came up empty). When a placement fails it moves on to the next independent
one, because a placed part still earns points.

**Engineered controller.** One state machine per placement: pre-grasp, grasp by start state, lift, reorient, carry,
insert, release, retreat, with verify steps after grasp and insert. Inverse kinematics runs on the engine's own
MuJoCo model (mink), so planned and simulated poses match. Every move respects the safety limits below. Why
engineered: the geometry, the kit dimensions and the limits are known exactly; a learned arm controller would have
to rediscover them and could not guarantee them.

**Actions.** Joint deltas of at most 0.05 rad per step, in chunks of up to 16, planned against the commanded joint
target (never the measured pose). `act()` never raises; on any internal error it holds still.

**What we tried and dropped.** End-to-end policies (ACT, FLUX 3 Action) completed nothing the hybrid could not, and
produced unsafe contact forces in our tests. They are not in the submission.

## How we decide what ships

Every candidate goes through the **arena** ([`arena/README.md`](arena/README.md), code in `tools/eval/arena.py`):

1. **Proxy hidden-task suite.** 31 tasks (the 2 public ones plus 29 of our own in `tools/tasks_extra/`, covering
   every part-to-seat shape) x 3 seeds x 2 variation profiles = 186 episodes on Modal GPUs, in judged mode.
2. **Wider variation.** Our `eval` profile pushes fixture pose, cameras and clutter to the engine's limits.
3. **Safety gate.** No more protective stops or contacts at or above 150 N than the banked best; max `/act` per
   repetition under the 60 s budget; `pytest`, the selftest, a check that actions ignore `ee_pos`/`ee_quat`, and a
   load test in the judged image.
4. **Rolling 30-minute submissions, only after required checks.** Candidates are compared on matched tasks and
   seeds, with small repeatable gains kept when completions and safety do not regress. Exact pins need the arena,
   contact, public, pytest/selftest, independent-review and submission-package checks appropriate to the change.

<!-- RESULTS:START -->
## Results

Official EngineExchange scores. Times are London (28–29 Nov 2026).

| # | Scored | Score | What changed |
|---|---|---:|---|
| B01 | 13:59 | 0.00 | Starter example, to prove the submission pipeline |
| 93 | 16:40 | 0.00 | Memory probe (0 by design); peak 64.2 GiB, no memory failure |
| 114 | 17:39 | 12.13 | First real policy: classical perception, parser, scripted controller; `bolt_to_tray` 4/4 |
| 134 | 19:11 | 10.62 | Contact-force fixes and the goal-image reader; one tray rep missed, not a new best |
| 145 | 20:46 | 30.30 | Learned scene reader (ScenePolicy) and guarded recovery; hidden task 3: 87.29 |
| 156 | 21:47 | 50.22 | Upright reach for bolt-into-bore; public assembly 42.65; hidden task 4: 79.34 |
| 173 | 22:48 | 67.95 | Skip a failed bolt, drop recovery, washer grasp fix; public assembly 61.93; hidden task 1: 78.30 |
| 186 | 23:47 | **85.62** | Standing bolt in tray from a lying start; hidden task 2: 0 → 94.25 |
| 213 | 01:48 | **87.98** | Leaning-bolt fixture pick and tray release recovery; all public reps succeeded |
| 238 | 03:31 | 87.70 | Held-bolt half offset; slightly below #213 officially despite a higher arena result |
| 263 | 05:55 | 87.77 | Final halftilt held-bolt correction; still below #213 |
| 274 | 07:01 | 85.65 | Long settle on all releases; one public fixture rep timed out |
| 289 | 08:01 | **88.21** | Precise-only release settling (`psettle-213-77`); new best at the time |
| 307 | 09:03 | 88.20 | `psettle-arm` safety/contact branch; essentially tied with #289 |
| 334 | 10:34 | **88.75** | `look-ab` step-saving changes; new best at the time |
| 349 | 10:51 | 86.10 | `look-a` only; one public fixture rep timed out, not a new best |
| 366 | 11:23 | **88.84** | `look-ab-tilt`; small official gain, but hidden tasks 1/4 remained weak |
| 383 | 11:53 | **88.98** | Guarded pickup fix (`6fd3219`); public fixture 80.01 → 81.13; new best |
| 396 | 12:23 | **88.98** | Staged nut release (`dd2f3b7`); exactly tied #383 with unchanged official scores and public step counts |
| 411 | — | **89.86** | Faster empty-gripper moves with normal guarded swept-closure steps; +0.88 over #383 |

| Official run | GitHub commit | Hugging Face weights revision |
|---|---|---|
| #411 (89.86) | [`d61a744`](https://github.com/Hajuj/rc-dev/commit/d61a744824ee5d18ef3a8fb7f8c6267b293c6dc0) | [`pptilt-fastempty3@7c4f8c5`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt-fastempty3/tree/7c4f8c54019863861bde5cef5b7ea79043ab86cb) |
| #383 (88.98) | [`6fd3219`](https://github.com/Hajuj/rc-dev/commit/6fd321944dd99ae97d34b839b8a493cf775095e0) | [`pptilt@22766a7`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt/tree/22766a79674023883e3a463ee521e66f30ae99b6) |
| #396 (88.98) | [`dd2f3b7`](https://github.com/Hajuj/rc-dev/commit/dd2f3b74a3e15468993ba8c5335c03d1bcada33d) | [`pptilt@c07f49f`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt/tree/c07f49fbe007e46d8e5d32b01c8e8a08c124b81e) |

#411 completed all **8/8** public repetitions: tray **103.82**, fixture **82.49**. Hidden scores were
**80.47 / 96.70 / 100.50 / 77.38**. Action latency p95 was **91.5 ms**, with **4.3 GiB** peak memory.
Full ledger: [`docs/results.md`](docs/results.md).

The best-scoring pin is **not cleared for the real arm**: no passing exact-pin enforced contact gate is recorded.
<!-- RESULTS:END -->

## Real-arm safety

Limits from the contestant pack's safety box, enforced when the motion is planned (not only clamped afterwards):

| Limit | Where |
|---|---|
| Flange speed <= 0.6 m/s (moves are subdivided, not scaled) | `policy/controller/motion.py`, `policy/safety.py` |
| Shoulder-to-flange joints inside the base-frame box; J1 within HOME +/- 90 deg; J3 in [-160, -30] deg | `policy/kinematics.py` |
| Joint step <= 0.05 rad, elbow limit, finite and well-formed actions | `policy/safety.py` |
| IK branch keeps the wrist clear of the table | `policy/kinematics.py` |
| Contacts below 150 N (gate rule; slow insert and release speeds) | `policy/config.py`, arena gate |

How we test them: `tests/test_safety_box.py` replays the expert and checks the box, joint ranges and flange speed,
both on the commanded target and on the engine's actual joints at every step. The arena records protective stops and
peak force for every episode; #156's commit had 0 protective stops on its 10-seed public run.

## Repo map

```
manifest.json          entry point the judge loads                                   [runtime]
policy/                everything the judge runs; never imports tools/              [runtime]
  learned/             scene reader, goal-image reader, ScenePolicy (submitted entry point)
  taskspec/            instruction parser and goal-image cross-check -> TaskSpec
  perception/          camera models, fixture finder, classical part detection
  controller/          state machine and skills: grasp, reorient, insert, washers
  kinematics.py        MuJoCo model + mink IK, FK, safety-box checks
  safety.py            action validation, limits, hold on error
  common/              shared types, kit dimensions (SimReady Hardware), config
  entry.py             TeamPolicy, the earlier entry point (#114, #134)
rc_sdk/ scripts/       HTTP server and selftest from the starter                     [runtime]
tools/                 expert, data generation, training, eval, submission tools     [tooling]
tests/                 pytest: contract, kinematics, safety, parser, latency         [tooling]
arena/                 candidates, results and leaderboard behind each submission   [tooling]
docs/                  results ledger, decisions, pitch                              [docs]
```

## How to run it

**Use the submitted commit for exact reproduction.** Each submission pins a Git commit and a Hugging Face
weights revision. The #411 manifest loads `policy.learned.scene_policy:ScenePolicy`:

```bash
COMMIT=d61a744824ee5d18ef3a8fb7f8c6267b293c6dc0
WEIGHTS=JobSeekers/rc-policy-weights-pptilt-fastempty3
REVISION=7c4f8c54019863861bde5cef5b7ea79043ab86cb
```

### 1. Set up (once)

You need Linux or macOS, `git`, [`uv`](https://docs.astral.sh/uv/) and about 1 GB free for the weights.

```bash
git clone https://github.com/Hajuj/rc-dev.git && cd rc-dev
git switch --detach "$COMMIT"
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ./rc_sdk numpy scipy mujoco mink opencv-contrib-python-headless pillow \
  pytest pyyaml safetensors huggingface-hub fastapi uvicorn httpx
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

The contestant pack (`reality-check-contestant-pack.zip`) is needed for the simulator and the eval tasks, but not
for the selftest. Unzip it into `pack/`, which git ignores and nobody edits:

```bash
bash tools/get_pack.sh /path/to/reality-check-contestant-pack.zip
```

### 2. Download the weights

```bash
python tools/hf_pull.py "$WEIGHTS" --revision "$REVISION"
```

The snapshot goes in `weights/<org>__<repo>@<short revision>/`, laid out exactly like the judge's `/weights` mount.
The repos are public, so you don't need a token.

### 3. Check the policy (selftest)

```bash
pytest -q
python scripts/selftest.py --weights "weights/${WEIGHTS//\//__}@${REVISION:0:12}"
```

This loads the policy offline from that folder, sends it sample observations and checks every reply. It must end
with `ALL PASS`. `pytest -q` runs the fast unit tests: contract, kinematics, safety, parser and latency.

### 4. Run episodes in the simulator

**On Modal GPUs, in the judged image** (needs a Modal account and `pack/`). This runs both public tasks once:

```bash
RC_EVAL_COMMIT="$COMMIT" RC_EVAL_IMAGE=v13-learned modal run -m tools.eval.modal_eval \
  --weights-repo "$WEIGHTS" --revision "$REVISION" --tasks public --seeds 0 --pairs 1
```

It prints, for each task: completion, points, Q, steps, the limiting measurement and `/act` p95. It saves the
results under `runs/`.

**The full proxy suite (the arena):** 31 tasks x 3 seeds x 2 variation profiles. Add a candidate file
`arena/candidates/<name>.yaml` (see [`arena/README.md`](arena/README.md)), then run:

```bash
python -m tools.eval.arena eval <name> --gpus 10 --image v13-learned
```

The result goes in `arena/results/v13-learned/<name>.json` and a row in `arena/ARCH_LEADERBOARD.md`.

**Locally:** start the pack's engine as the pack's own `docs/api.md` describes. It serves HTTP on
`127.0.0.1:8090`. Then drive it with the same policy class the judge loads, from `manifest.json`. For one episode:
`/reset` with a `task_id` and `seed`, then call `act()` and post each action to `/step` until `done`.

### 5. Prepare a submission

```bash
python tools/prepare_submission.py "$WEIGHTS" --revision "$REVISION"
```

This pulls the weights, runs the selftest on a clean copy and prints the four values to paste into EngineExchange:
repo, commit, model and revision. It never submits. Only the team member assigned on `BOARD.md` submits.

## Team

| Who | Role |
|---|---|
| Matteo | Lead: integration, task parser, submissions |
| Sean | Controller and expert (critical path): grasping, IK, safety limits |
| Ricktho | Perception: fixture and part detection |
| Mohamad | Data, training and evaluation (the arena), learned readers |

Devin sessions ran evaluations, gates and submissions in parallel; people made the decisions.

## Known limits and next steps

- **Hidden tasks are uneven:** #411 scored 100.50 on hidden task 3 and 77.38 on hidden task 4.
- **The proxy over-predicts.** Arena gains on hidden-like tasks have not always transferred (#134: arena 23.11,
  official 10.62), so a candidate must also not lose on the public tasks.
- **Hard starts remain:** a leaning bolt before insertion, and a nut standing on its edge after the bolt, still fail
  sometimes. The controller fails there even with ground-truth state, so these are skill limits, not perception.
- **Real arm not yet cleared:** simulated success is not a substitute for the exact-pin enforced contact gate.
- **Next:** standing bolts in the tray and washers on standing bolts (skipped today, scored 0), then precision and
  speed.

Part geometry: "SimReady Hardware" by projectsim, CC BY 4.0.
