# JobSeekers: Reality Check

UR12e fastening policy · team Matteo, Sean, Ricktho, Mohamad · **89.86 official, 10th at scoring (EngineExchange #411)**. [`Hajuj/rc-dev@d61a744`](https://github.com/Hajuj/rc-dev/commit/d61a744824ee5d18ef3a8fb7f8c6267b293c6dc0) + [`JobSeekers/rc-policy-weights-pptilt-fastempty3@7c4f8c5`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt-fastempty3/tree/7c4f8c54019863861bde5cef5b7ea79043ab86cb). Faster empty-gripper moves increased the official score by **0.88** over the #383/#396 tie.

<figure class="wide"><img src="one-pager/architecture.svg" alt="Architecture: learned readers see; engineered planning and control act"/></figure>

## What we built

**Hybrid learned-perception + scripted-controller policy.** Lighting, clutter and wording vary, so small learned networks read the scene and goal image; kit geometry, kinematics and safety limits are known exactly, so a scripted controller moves the arm on the engine's own MuJoCo model.

- **Task understanding.** A closed-grammar parser maps instructions to parts, seats and order; a learned goal-image reader predicts end seats and overrides only when confident (98.2% / 97.8% on two unseen-phrasing sets; 260/260 held-out episodes).
- **Perception (learned).** A learned scene reader + fixture CNN reads kit id, size, pose and start state (lying, standing, leaning, on edge) from the wrist camera at home and one survey pose: 600/600 goal parts bound across 440 episodes, median XY error 0.5–0.6 mm (public/eval).
- **Planner & controller (engineered).** Orders placements, re-plans on scene changes (toppled nut, empty grasp) and skips failed placements so remaining parts score. One state machine per placement on MuJoCo + mink IK: pre-grasp, grasp by start state, lift, reorient, carry, insert, release, retreat, with verify steps. `#383` stacks `look-ab` (opening-look step cut), held-bolt tilt correction (`pptilt`), `nut-c2`, and guarded first pickup; `d61a744` + `pptilt-fastempty3@7c4f8c5` adds faster empty-gripper approach/rise with fine-grained collision checks.
- **Actions.** Joint deltas clamped to `±0.05 rad/step`, chunks up to 16, planned against the commanded target (never measured pose). `act()` never raises; on internal error it holds still.

| Best run (#411, 8/8 public) | Tray | Fixture | Hidden 1 | Hidden 2 | Hidden 3 | Hidden 4 |
|---|---:|---:|---:|---:|---:|---:|
| Points (89.86 total) | 103.82 | 82.49 | 80.47 | 96.70 | 100.50 | 77.38 |

## Data and training

The scripted controller runs on simulator ground truth as an **expert**, generating labelled rollouts for free on Modal (3,600 step-0 perception episodes, 2,067 demo episodes, 196 venue-pack episodes recorded). The scene, fixture and goal readers were trained on these datasets and published to Hugging Face with a loadable-snapshot check. At judging time the same controller runs from camera estimates, separating perception errors from skill errors.

## Evaluation: how a change earns a slot

- **Exact paired public s0–19 + two Arena profiles on Modal L40S:** 31 tasks (2 public + 29 of ours covering all 7 goal shapes) × 3 seeds × 2 variation profiles (`public` + `eval`) = 186 episodes per candidate, plus exact paired public seeds `0–19` (40 episodes). Learned policies run in the judged `rc-policy:v13` image; scripted ones in a lock-pinned image. Shape-balanced ranking calibrated against official scores improved from a 16-point gap overnight to 0.9 (#334) and 1.3 (#213). Paired task-clustered bootstrap compares candidates against the current best on completions, Q and steps.
- **Pre-submission gates:** independent code review of the exact commit + weights, `pytest`, `tools/prepare_submission.py` (starter `selftest.py` ALL PASS), non-live dry run, `/act` budget, protective stops and contact checks before `SUBMIT NOW`.
- **Last-slot candidate (`d61a744` + `pptilt-fastempty3@7c4f8c5`):** public s0–19 40/40 (tray 103.83, fixture 80.79; 0 stops/clamps); Arena ranked 93.844 (177/180 vs #383's 93.890, 178/180).

## Sim-to-real and safety

The best sim submission runs unchanged on the real UR12e arm, so limits are enforced at planning time: **TCP and elbow speed < 1.5 m/s** (flange cap `<= 0.6 m/s`), **±0.05 rad/step** clamp, workspace box, joint ranges, IK branches keeping the wrist off the table, **0 protective stops**, and no `ee_pos` control (real palm frame differs). **Contact limits** (`real_cell`, seeds 0–49): no finger/pad contact `>= 50 N` and no table penetration `> 1 mm`. The tray-clearance fix cut over-limit runs from 13/100 to 0/100 (on `psettle-arm`; `look-ab` measured 1/100 at 57.3 N). Exact-pin `real_cell` contact clearance for `#383`, `#396` and `d61a744` is **unconfirmed (pending)**.

## What worked, what didn't

| Worked | Official effect |
|---|---|
| Learned scene reader (vs colour thresholds) | 10.62 → 30.30 → 50.22 |
| Grasp by start state (standing / leaning bolts) | 67.95 → 85.62 → 87.98 |
| Release settle at bores/pockets; opening-look cut (`look-ab`) | 88.21 → 88.75 (#334) |
| Tilt correction + `nut-c2` (#366); guarded pickup (#383) | 88.84 → 88.98 (#383) |
| Staged hex-pocket nut release (#396, `dd2f3b7`) | 88.98 (exact tie with #383) |
| Faster empty-gripper moves (#411, `d61a744`) | **89.86** |

- **Didn't:** end-to-end policies (ACT: 4/186 completions, 136 protective stops, 1,511.8 N peak; FLUX waypoint hybrid: 78.09 vs 83.32 public, 110.94 GiB peak); config sweeps stayed within ±0.5 arena points; uncalibrated arena rank over-predicted official (#134: 23.11 vs 7.96 arena, 10.62 vs 12.13 official).
- **Open:** hidden tasks 1 and 4 sit near 77; `#396` staged nut release matched `#383`'s public step counts exactly (no official gain).

## Tech stack and sponsor tools

| Tool | Used for |
|---|---|
| **Modal** | Data generation, training, L40S arena / public / contact runs, 4 workspaces |
| **Hugging Face** | Versioned public weights and datasets; each submission pins one revision |
| **Devin** | Parallel cloud sessions: evaluations, contact gates, dry runs, submissions |
| **Claude Code** | Coding agents for controller/perception changes and independent reviews |
| EngineExchange | Official scoring (30–60 min cooldown); MuJoCo + mink (FK/IK); PyTorch + OpenCV |
| GitHub Actions | `pytest` + `selftest` on every PR; `BOARD.md` coordinated 4 people + agents |

## Results

<figure><img src="one-pager/scores.svg" alt="Official score per submission"/></figure>

20 submissions through `#411` (89.86; `/act` p95 91.5 ms, 4.3 GiB peak). Full ledger: [`docs/results.md`](results.md); chart data: [`docs/one-pager/scores.csv`](one-pager/scores.csv).
