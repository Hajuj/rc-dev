# JobSeekers — Reality Check one-pager

As of Sun 29 Nov 2026, 12:10 London. Kept in step with the [README](../README.md) results; the newest score wins.

## What we built and how it works

Our best official score is **88.98** (EngineExchange #383): a UR12e policy that reads a fastening instruction and a
goal image, then places bolts, nuts and washers with an engineered controller. It pins
[`Hajuj/rc-dev@6fd3219`](https://github.com/Hajuj/rc-dev/commit/6fd321944dd99ae97d34b839b8a493cf775095e0) and
[`JobSeekers/rc-policy-weights-pptilt@22766a7`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt/tree/22766a79674023883e3a463ee521e66f30ae99b6).

**The design rule: learn what must generalise, engineer what physics already tells us.** Lighting, clutter and wording
vary, so small learned networks read the scene and the goal image. The kit dimensions, kinematics and safety limits
are known exactly, so a scripted controller moves the arm on the simulator's own MuJoCo model.

```mermaid
flowchart LR
    I["Instruction<br/>+ goal images"] --> T["Task understanding<br/>grammar parser +<br/>learned goal-image reader"]
    C["Cameras<br/>wrist + 2 side views"] --> S["Scene reader (learned)<br/>fixture + every part:<br/>kit id, pose, start state"]
    T --> P["Planner<br/>orders placements,<br/>re-plans on change"]
    S --> P
    P --> K["Controller<br/>state machine per part,<br/>MuJoCo IK (mink),<br/>speed + workspace limits"]
    K --> A["Joint deltas<br/>0.05 rad max, chunks of 16"]
    classDef learned fill:#dbe8fb,stroke:#2f6fd6,stroke-width:2px;
    class T,S learned;
```

Blue = learned networks (weights on Hugging Face); white = engineered from known geometry and limits.

- **Task understanding.** A closed-grammar parser turns the instruction into parts, seats and order. A learned
  goal-image reader reports which part ends in each hole, pocket and tray slot, and overrides the parser only when
  it is confident. They match the true task on 98.2% and 97.8% of two unseen-phrasing sets.
- **Perception (learned).** A scene reader finds the fixture and every part from the wrist camera, once at home and
  once from a survey pose. It reports each part's kit id, pose and start state (lying, standing, leaning). On our
  44-task suite it finds 600/600 goal parts, median position error 0.5-0.6 mm.
- **Planner (engineered).** Orders the placements and re-plans when the scene changes (a nut topples, a grasp comes up
  empty). A failed placement is skipped so the rest still score.
- **Controller (engineered).** One state machine per placement: pre-grasp, grasp by start state, lift, reorient,
  carry, insert, release, retreat, with verify steps. IK runs on the engine's MuJoCo model (mink), so planned and
  simulated poses match.
- **Actions.** Joint deltas of at most 0.05 rad a step, in chunks of up to 16, planned against the commanded target,
  never the measured pose. `act()` never raises; on any error it holds still.

## Data, sim-to-real and evaluation

Every candidate passes the same proxy suite and a contact gate before it can take a submission slot; gains are kept
only when they repeat on matched seeds.

**Data.** The scripted controller runs on simulator ground truth as an expert, so every rollout is labelled for
free. Modal jobs generated the episodes and a ground-truth recorder saved 196 venue-pack episodes. The scene and goal
readers were trained on them and published to Hugging Face. At judging time the same controller runs from camera
estimates, which separates perception errors from skill errors.

**Evaluation: the arena.** 31 tasks (the 2 public ones plus 29 of our own, one per part-to-seat shape) x 3 seeds x
2 variation profiles = 186 episodes on Modal GPUs in the judged image. Our `eval` profile pushes fixture pose, cameras
and clutter to the engine's limits. On top come matched public seeds 0-19, held-out seeds 50-99 and 200-209, and a
paired, task-clustered comparison against the current best.

**Sim-to-real.** The best sim policy runs unchanged on a real arm, so safety is enforced when the motion is planned:

- flange speed at most 0.6 m/s, the workspace box and joint ranges;
- the commanded target tracked exactly; `ee_pos` is never used for control (the real palm frame differs);
- a contact gate on seeds 0-49 in `real_cell`: no finger or pad contact of 50 N or more, no table penetration over 1 mm.

The tray-safe build `psettle-arm` had 0/100 runs over the limit, against 13/100 before the tray-clearance fix.

**What worked**

- Learned readers instead of colour thresholds: the hand-tuned detector lost most parts in dark rooms; the learned
  fixture CNN finds it 100% of the time against 34% for classical vision.
- Cutting steps every run pays: skipping the return to home after the opening look took 88.20 (#307) to 88.75 (#334).
- Release settling only at bores and pockets (#289), and a guarded pickup fix (#383: fixture task 80.01 to 81.13).

**What didn't**

- End-to-end policies (ACT, FLUX 3 Action) completed nothing the hybrid could not and produced unsafe contact forces.
- Config sweeps (release waits of 10/15/20 steps, held-bolt offsets) all landed within about ±0.5 arena points of
  each other and did not move the official score.
- Arena rank alone: it over-predicted official scores, so paired comparisons on fresh seeds now decide.
- Hidden tasks 1 and 4 stay near 77: a second part's release can knock an already seated M30 bolt.

## Tech stack and sponsor tools

The policy is Python 3.12 with only the judged image's packages, loaded offline from one public Hugging Face model repo.

| Tool | What we used it for |
| --- | --- |
| [Modal](https://modal.com) | Data generation, training and every arena, contact and public evaluation, across 4 team workspaces, in the judged `rc-policy:v13` image |
| [Hugging Face](https://huggingface.co/JobSeekers) | Versioned weights and datasets; each submission pins one public model revision |
| [Devin](https://devin.ai) | Parallel cloud sessions running evaluations, contact gates, dry runs and submissions on exact pins |
| [Claude Code](https://claude.com/claude-code) | Each teammate's coding agent: controller and perception changes, code reviews, the shared board |
| [EngineExchange](https://github.com/lucasucal/reality-check-contestants) | Official scoring of each submission, one every 30-60 minutes |
| MuJoCo + [mink](https://github.com/kevinzakka/mink) | The engine's own model for forward and inverse kinematics and collision checks |
| PyTorch, OpenCV | The scene and goal-image readers, and image decoding |
| GitHub Actions | pytest and the starter selftest on every PR |

[Hajuj/rc-dev](https://github.com/Hajuj/rc-dev) is the submission. A shared `BOARD.md` coordinated four people and
their agents, with one exact `SUBMIT NOW <commit> + <repo>@<revision>` line per submission.

## Results timeline

Most of the gain came on Saturday, from the learned scene reader and grasps by start state; since 01:48 Sunday,
precision and step cuts have added about 1 point.

| # | Scored (London) | Score | What changed |
|---|---|---:|---|
| 383 | Sun 11:53 | **88.98** | Guarded pickup fix; current best |
| 366 | Sun 11:23 | 88.84 | `look-ab` + tilted held-bolt offset |
| 349 | Sun 10:51 | 86.10 | `look-a` only |
| 334 | Sun 10:34 | 88.75 | Opening-look step cut (`look-ab`) |
| 307 | Sun 09:03 | 88.20 | Tray clearance and wording fixes |
| 289 | Sun 08:01 | 88.21 | Release settle at bores and pockets only |
| 274 | Sun 07:01 | 85.65 | Long settle on all releases |
| 263 | Sun 05:55 | 87.77 | Tilted held-bolt correction |
| 238 | Sun 03:31 | 87.70 | Held-bolt half offset |
| 213 | Sun 01:48 | 87.98 | Leaning-bolt fixture pick, tray release recovery |
| 186 | Sat 23:47 | 85.62 | Standing bolt in tray from a lying start |
| 173 | Sat 22:48 | 67.95 | Skip failed bolt, drop recovery, washer grasp |
| 156 | Sat 21:47 | 50.22 | Upright reach for bolt into bore |
| 145 | Sat 20:46 | 30.30 | Learned scene reader |
| 134 | Sat 19:11 | 10.62 | Contact-force fixes, goal-image reader |
| 114 | Sat 17:39 | 12.13 | First real policy |
| 93 | Sat 16:40 | 0.00 | Memory probe (0 by design) |
| B01 | Sat 13:59 | 0.00 | Starter example, pipeline test |

Full ledger: [`docs/results.md`](results.md). Live version with the drawn chart:
https://claude.ai/artifact/DP8Srx5rLRvjkvmfMesWBG (team members' link).
