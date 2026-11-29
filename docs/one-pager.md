# JobSeekers: Reality Check

UR12e fastening policy · team Matteo, Sean, Ricktho, Mohamad · **best official 88.98** (EngineExchange #383, Sun 29 Nov 11:53 London) = [`Hajuj/rc-dev@6fd3219`](https://github.com/Hajuj/rc-dev/commit/6fd321944dd99ae97d34b839b8a493cf775095e0) + [`JobSeekers/rc-policy-weights-pptilt@22766a7`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt/tree/22766a79674023883e3a463ee521e66f30ae99b6). PDF: [`docs/one-pager.pdf`](one-pager.pdf), rebuilt with `python3 tools/docs/one_pager.py`.

<figure class="wide"><img src="one-pager/architecture.svg" alt="Architecture: learned readers see; engineered planning and control act"/></figure>

## What we built

**Learn what must generalise; engineer what physics already tells us.** Lighting, clutter and wording vary, so small
learned networks read the scene and the goal image. Kit dimensions, kinematics and safety limits are known exactly,
so a scripted controller moves the arm on the simulator's own MuJoCo model.

- **Task understanding.** A closed-grammar parser maps the instruction to parts, seats and order ("the smaller bolt",
  "then", "nearer the tray"). A learned goal-image reader says which part ends in each hole, pocket and tray slot,
  and overrides the parser only when confident. Together: 98.2% / 97.8% correct on two unseen-phrasing sets,
  260/260 held-out episodes.
- **Perception (learned).** A scene reader finds the fixture and every part from the wrist camera at home and from one
  survey pose: kit id, size, pose, start state (lying, standing, leaning, on edge). 600/600 goal parts found on our
  44-task suite, median position error 0.5-0.6 mm. The learned fixture CNN finds the fixture 100% of the time against
  34% for our classical detector.
- **Planner (engineered).** Orders placements, re-plans when the scene changes (a nut topples, a grasp comes up
  empty) and skips a failed placement so the rest still score.
- **Controller (engineered).** One state machine per placement: pre-grasp, grasp by start state (lay a leaning bolt
  down, topple an on-edge nut, upend for the tray), lift, reorient, carry, insert, release, retreat, with verify steps.
  IK runs on the engine's MuJoCo model (mink), so planned and simulated poses match.
- **Actions.** Joint deltas of at most 0.05 rad a step, chunks of up to 16, planned against the commanded target,
  never the measured pose. `act()` never raises; on an internal error it holds still.

| Best run (#383) | Tray | Fixture | Hidden 1 | Hidden 2 | Hidden 3 | Hidden 4 |
|---|---:|---:|---:|---:|---:|---:|
| Points | 103.82 | 81.13 | 77.63 | 95.67 | 100.50 | 77.49 |

## Data and training

The scripted controller runs on simulator ground truth as an **expert**, so every rollout is labelled for free.
Modal jobs generated the episodes (a ground-truth recorder kept 196 venue-pack episodes); the scene, fixture and
goal readers were trained on them and published to Hugging Face with a loadable-snapshot check. At judging time the
same controller runs from camera estimates, which separates perception errors from skill errors.

## Evaluation: how a change earns a slot

- **Arena:** 31 tasks (2 public + 29 of ours covering all 7 goal shapes, several tasks each) x 3 seeds x
  2 variation profiles = 186 episodes per candidate on Modal GPUs. Learned policies run in the judged
  `rc-policy:v13` image, scripted ones in an image with the judged lock's pins. Our `eval` profile pushes fixture
  pose, cameras and clutter to the engine's limits. Ranking is balanced by goal shape, and its calibration against
  official scores improved from a 16-point gap overnight to 0.9 (#334) and 1.3 (#213).
- **Then:** matched public seeds 0-19, held-out seeds 50-99 and 200-209, and a paired, task-clustered bootstrap
  against the current best (gains and losses per task, Q and steps).
- **Gates:** pytest, the starter selftest, `/act` budget, protective stops, contact force, and an independent code
  review of the exact commit + weights before the `SUBMIT NOW` line.

## Sim-to-real and safety

The best sim policy runs unchanged on a real arm, so limits are enforced when the motion is planned: flange speed
<= 0.6 m/s, the workspace box, joint ranges, IK branches that keep the wrist off the table. `ee_pos` is never used
for control (the real palm frame differs). A **contact gate** (seeds 0-49, `real_cell`) allows no finger or pad
contact >= 50 N and no table penetration > 1 mm: the tray-clearance fix took over-limit runs from 13/100 to 0/100.

## What worked, what didn't

| Worked | Official effect |
|---|---|
| Learned scene reader (vs colour thresholds) | 10.62 → 30.30 → 50.22 |
| Grasp by start state (standing / leaning bolts) | 67.95 → 85.62 → 87.98 |
| Release settle only at bores and pockets | 88.21 |
| Skip the return to home after the first look | 88.20 → 88.75 |
| Guarded pickup (fixture task 80.01 → 81.13) | 88.98 |

- **Didn't:** end-to-end policies (ACT, FLUX 3 Action) completed nothing the hybrid could not and produced unsafe
  contact forces; config sweeps (release waits, held-bolt offsets) stayed within ±0.5 arena points; arena rank alone
  over-predicted official scores, so paired fresh-seed comparisons now decide.
- **Open:** hidden tasks 1 and 4 sit near 77 because releasing a second part can knock a seated M30 bolt; a staged
  nut release is being tested.

## Tech stack and sponsor tools

| Tool | Used for |
|---|---|
| **Modal** | Data generation, training, every arena / contact / public run, 4 team workspaces |
| **Hugging Face** | Versioned public weights and datasets; each submission pins one revision |
| **Devin** | Parallel cloud sessions: evaluations, contact gates, dry runs, submissions |
| **Claude Code** | Each teammate's coding agent: controller and perception changes, reviews |
| EngineExchange | Official scoring, one submission every 30-60 min |
| MuJoCo + mink | Kinematics, IK and collision checks on the engine's own model |
| PyTorch, OpenCV | Scene, fixture and goal-image readers; image decoding |
| GitHub Actions | pytest + selftest on every PR; `BOARD.md` coordinated 4 people and their agents |

## Results

<figure><img src="one-pager/scores.svg" alt="Official score per submission"/></figure>

Most of the gain came on Saturday (learned perception, grasps by start state); since 01:48 Sunday, precision and
step cuts added about 1 point. Per-submission notes: [`docs/one-pager/scores.csv`](one-pager/scores.csv); full
ledger: [`docs/results.md`](results.md).
