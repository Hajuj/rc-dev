# JobSeekers — Reality Check Technical Write-Up

**Team:** Matteo, Sean, Ricktho, Mohamad · **Robot:** UR12e with Robotiq 2F-140 gripper  
**Final Best Official Score:** **89.86** — EngineExchange **#411** (Sun 29 Nov 2026, 12:56 London; leaderboard **#10**)  
**Final Pin:** [`Hajuj/rc-dev@d61a744`](https://github.com/Hajuj/rc-dev/commit/d61a744824ee5d18ef3a8fb7f8c6267b293c6dc0) + [`JobSeekers/rc-policy-weights-pptilt-fastempty3@7c4f8c5`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt-fastempty3/tree/7c4f8c54019863861bde5cef5b7ea79043ab86cb)  
**Previous Best:** **88.98** — **#383** (`6fd3219` + `JobSeekers/rc-policy-weights-pptilt@22766a7`, tied at 88.98 by **#396** `dd2f3b7` + `pptilt@c07f49f`)

| Official Submission | Total | Tray | Fixture | Hidden 1 | Hidden 2 | Hidden 3 | Hidden 4 | Public Completed | `/act` p95 | Peak Mem |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#411 (Final Best)** | **89.86** | 103.82 | **82.49** | **80.47** | **96.70** | 100.50 | 77.38 | 8/8 | 91.5 ms | 4.3 GiB |
| #396 (Staged nut release) | 88.98 | 103.82 | 81.13 | 77.63 | 95.67 | 100.50 | 77.49 | 8/8 | 91.7 ms | 4.4 GiB |
| #383 (Guarded pickup) | 88.98 | 103.82 | 81.13 | 77.63 | 95.67 | 100.50 | 77.49 | 8/8 | — | — |
| #366 (Tilt + `nut-c2`) | 88.84 | 103.82 | 80.01 | 77.63 | 95.67 | 100.50 | 77.49 | 8/8 | — | — |
| #334 (`look-ab`) | 88.75 | 103.82 | 79.94 | 77.63 | 95.67 | 100.50 | 77.05 | 8/8 | 105.2 ms | 4.4 GiB |

*#411 ran with 0 clamps, 0 crashes, 0 timeouts, and 0 `/act` budget failures; fixture steps dropped from 534/662/857/704 (#383/#396) to 491/609/857/657.*

<figure class="wide"><img src="one-pager/architecture.svg" alt="Hybrid architecture: learned perception readers feed engineered planning, IK, and control"/></figure>

---

## 1. What We Built and How It Works

### Architecture: Hybrid Learned Perception + Classical Scripted Control

Our submission is **not an end-to-end VLA**. It is a **hybrid learned-perception + scripted-controller policy** (`policy/entry.py:TeamPolicy`): small neural networks handle the parts of the problem that must generalise across visual appearance, clutter, lighting, and goal specification, while a deterministic planner and state-machine controller execute motion using exact kit geometry and the simulator's own MuJoCo kinematics.

**Why we chose a hybrid architecture:**
- **Scoring rewards completion first (70+ points vs <15), then millimetre precision (`Q`), then speed.** End-to-end policies (ACT, Cosmos3-Edge, FLUX 3 Action) struggled to reach high completion rates and triggered severe contact/speed stops in simulation, whereas separating perception from control let us isolate and fix vision errors independently of manipulation skills.
- **Exact physics and geometry are known.** Fastener dimensions (M16/M24/M30 bolts, nuts, washers), fixture bores/pockets, joint limits, and the UR12e + 2F-140 kinematic chain are fixed. Solving IK directly on the engine's MuJoCo model eliminates kinematic mismatch and lets us enforce real-arm safety constraints at planning time.
- **Tight runtime budgets.** Judges restart and warm up the policy per task with a 60 s cumulative `/act` budget per 1,200-step repetition. Running learned perception only at key moments (home, survey, pre-grasp/relook) and streaming up to 16-step action chunks keeps `#411` at **91.5 ms `/act` p95** and **4.3 GiB peak memory**.

### Learned Components and Where Weights Live

All learned weights and runtime configuration live in a public, ungated Hugging Face model repository mounted offline at `RC_WEIGHTS_DIR` (`/weights`) during judging — for `#411`, [`JobSeekers/rc-policy-weights-pptilt-fastempty3@7c4f8c5`](https://huggingface.co/JobSeekers/rc-policy-weights-pptilt-fastempty3/tree/7c4f8c54019863861bde5cef5b7ea79043ab86cb):

1. **Scene Reader (`weights/scene_reader/`, B41 `scene_reader v3`):** Reads the wrist camera at `HOME_Q` and one opening survey pose to predict every part's kit ID, size, 3D pose, and start state (lying, standing, leaning, on edge). Across 440 episodes (public + eval), it bound **600/600** goal parts with **0.5–0.6 mm** median XY error.
2. **Fixture CNN (`weights/perception/fixture/`, B16):** Localises the fixture pose from wrist imagery across lighting and camera perturbations.
3. **Goal-Image Reader (`weights/goal_reader/`, B40 `goal_reader v2`):** Inspects the goal image to identify which part belongs in each bore, hex pocket, or tray slot, overriding the text parser only when confident.
4. **Runtime Skill Config (`weights/config.json`):** Stores validated controller parameters (e.g., `pptilt` tilt-only held-bolt offsets, `settle_before_release_steps`, `bolt_slow_only_when_held=1`, `bolt_fast_empty_step=1`) so ablations pin exact code + config snapshots cleanly.

### How Perception, Policy, and Control Fit Together

1. **Task Understanding (`policy/taskspec/`):** A closed-grammar instruction parser maps natural-language instructions ("the smaller bolt", "then", "nearer the tray") to an ordered `TaskSpec` of `(part, seat, pose, order)`. Combined with the learned goal-image reader, task grounding achieved **98.2% / 97.8%** accuracy on two unseen-phrasing sets and **260/260** on held-out episodes.
2. **Planning & Recovery (`policy/controller/`):** Orders placements, binds detected parts to target seats, re-plans when the scene changes (toppled nut, slipped/empty grasp), and skips a failed placement so remaining parts still score.
3. **Skill State Machine + Kinematics (`policy/kinematics.py`, `policy/controller/`):** Each placement runs a verified phase sequence (pre-grasp, start-state-specific grasp — laying down leaning bolts, toppling on-edge nuts, upending for tray — lift, reorient, carry, insert, release, retreat) solved with **mink IK** on the engine's MuJoCo model. `#411` stacks:
   - `look-ab` base (skips returning to home after the opening survey look),
   - `pptilt` held-bolt tilt correction (straight-down offsets zeroed, tilt-only compensation),
   - `nut-c2` (guarded nut relook/arrival checks),
   - **guarded first pickup** (`6fd3219` shank-point grip-gap guard), and
   - **`fastempty3`** (`d61a744` + `7c4f8c5`): faster empty-gripper pre-grasp approach and post-escape retreat rise, while keeping dense collision checks along the path (`_densify_joint_path`).
4. **Safety & Action Output (`policy/episode.py`, `policy/safety.py`):** Actions are joint deltas clamped to **±0.05 rad/step** (chunks of 1–16), always planned against the exact commanded target tracked from `HOME_Q` (never against measured `joint_pos` or `ee_pos`). `act()` never raises; any internal error logs and returns a zero-delta hold.

---

## 2. Data, Sim-to-Real, and Evaluation

### Data Collection and Proxy Task Pack

Because the scripted controller can run on simulator ground truth as a privileged **expert**, every rollout produces free, exact labels on Modal:
- **Perception labels (`JobSeekers/b20-perception-labels`):** 3,600 step-0 episodes (2,700 train + 900 `real_cell` holdout) on pack `a4979fcf` used to train the learned scene/fixture/goal readers.
- **Expert manipulation demos:** 2,067 successful, stop-free episodes (`JobSeekers/rc-act-demos@4919faa`, 16 task shapes, 3 cameras + proprio + instruction) plus 500 stop-free DART episodes (`JobSeekers/rc-act-sean`) and 196 recorded venue-pack episodes.
- **Proxy task pack (`tools/tasks_extra/`):** 29 custom tasks covering all **7 goal shapes** (tray, hole, pocket, washer over hole, standing, washer on bolt, multi-part/ordered) to prevent overfitting to the 2 public tasks.

### Generalisation, Sim-to-Real Gap, and Safety

The best simulation submission runs unchanged on the real UR12e cell, so we engineered for sim-to-real transfer from day one:
- **Domain variation profiles:** We evaluated across both the `public` profile and a wider `eval` variation profile (B33) pushing fixture pose, camera extrinsics, lighting, and clutter toward engine limits, plus the `real_cell` profile for contact testing.
- **Real-arm safety rules enforced at planning time:**
  - **TCP and elbow speed < 1.5 m/s** (with engine flange speed cap **≤ 0.6 m/s**);
  - **±0.05 rad/step** joint-delta clamp, workspace safety box, and joint/elbow limits (`J1`, `J3`, elbow `±2.79 rad`);
  - IK branch selection keeping the wrist-1 capsule above the table;
  - **No `ee_pos` control** (real runner's palm frame differs; FK comes from `joint_pos` + MuJoCo model);
  - **0 protective stops** required on every promoted candidate.
- **Contact-force checks (`real_cell`, seeds 0–49):** Enforces no finger/pad contact **≥ 50 N** and no table penetration **> 1 mm**. Our tray-clearance fix cut over-limit runs from **13/100** (75.47 N) to **0/100** on `psettle-arm` (`look-ab` measured 1/100 at 57.3 N). *Transparency note:* exact-pin `real_cell` contact probes for `#383`, `#396`, and `#411` (`d61a744`) have **not yet been completed** (`d61a744` is not yet contact-cleared; must be probed before any real-arm run).

### Evaluation Method, Metrics, and Ablations

Every candidate had to clear a strict multi-stage pipeline on **Modal NVIDIA L40S** GPUs (pack `a4979fcf`, judged `rc-policy:v13` image for learned policies, lock-pinned image for scripted) before earning an EngineExchange slot:
1. **Exact paired public `s0–19`** (2 public tasks × 20 seeds = 40 episodes, enforced safety stops) + **two Arena profiles** (31 tasks × 3 seeds × 2 profiles `public`/`eval` = 186 episodes).
2. **Metrics tracked:** completion rate, mean precision `Q`, median completed steps, shape-balanced ranked score (weighting all 7 goal shapes equally — reducing Arena-vs-official calibration error from **−16 points** overnight to **−0.9** on `#334` and **−1.3** on `#213`), paired task-clustered bootstrap 95% CIs, limiting measurements, clamps, protective stops, and `/act` p95.
3. **Release gates:** independent code review of the exact commit + weights, `pytest`, `tools/prepare_submission.py` (`scripts/selftest.py` ALL PASS), and a non-live dry run before submission.

| Experiment / Ablation | Key Measured Result | Verdict |
|---|---|---|
| Learned scene reader (`#145`→`#156`) + start-state grasps (`#173`→`#213`) | Official **10.62 → 30.30 → 50.22 → 67.95 → 85.62 → 87.98** | **Kept** — drove bulk of score gain |
| Release settle at bores/pockets only (`#289`) + `look-ab` (`#334`) | Official **88.21 → 88.75**; saved 25–31 steps/ep | **Kept** |
| Tilt correction + `nut-c2` (`#366`) + guarded first pickup (`#383`) | Official **88.84 → 88.98** (fixture 80.01 → 81.13) | **Kept** |
| **`fastempty3` faster empty-gripper moves (`#411`, `d61a744`+`7c4f8c5`)** | Public 40/40 (80.79 fixture, 103.83 tray); Arena 93.844 (177/180); **Official 89.86 (+0.88)** | **Kept — Final Best (#411)** |
| Staged hex-pocket nut release (`#396`, `dd2f3b7`+`c07f49f`) | Arena 93.864 vs 93.890 (Δ −0.023); Official **88.98** (exact tie, identical public steps) | **Not stacked** (no official gain) |
| Jaw-centre on tilt+nut-c2 (`1c16cd6`) | Arena 93.909 vs 93.890 (Δ +0.018, CI crosses 0); public identical to 0.01 | **Dropped** (no-op on tilt stack) |
| Camera-pose regrasp (`d7c9634`) | Arena **93.889 → 93.494**, 178/180 → 176/180 (2 new eval timeouts) | **Dropped** (lost runs) |
| End-to-end **ACT** (`rc-act-sean-v2`, step 32k) | Arena **4/186** completions, 1.325 ranked, 136 stops, 175 reps ≥150 N (peak **1,511.8 N**) | **Dropped** (unsafe & low completion) |
| **FLUX 3 Action** waypoint hybrid (B28, step 5,900) | Public s0–9 **78.09** (17/20) vs **83.32** scripted; warmup 142.85 s, peak **110.94 GiB** | **Dropped** (failed public & mem gates) |
| **Cosmos3-Edge / SmolVLA** (B42, 4× H100 DDP on 2,067 demos) | Passed offline latency/mem feasibility (SmolVLA 398 ms p95, 7.65 GiB on L40S), paused after stop-loss as hybrid reached 85+ | **Parked** (hybrid outperformed) |

<figure><img src="scores-411.svg" alt="Official EngineExchange score progression from 0 to 89.86 across 20 submissions"/></figure>

---

## 3. Tech Stack and Sponsor Tools

### Core Frameworks, Simulator, and Hardware

| Layer | Technology | Role in Our System |
|---|---|---|
| **Simulator & Runtime** | `rc_engine` (contestant pack `a4979fcf`), Docker image `ghcr.io/lucasucal/rc-policy:v13` | Offline MuJoCo/EGL evaluation environment, SafetyBox enforcement, `rc_sdk` policy contract |
| **Kinematics & Control** | **MuJoCo**, **mink**, NumPy, SciPy | Exact FK from `joint_pos`, damped IK with table-clearance constraints, collision checks |
| **Perception & ML** | **PyTorch**, **OpenCV**, Safetensors, **Hugging Face Hub** | Scene reader (`v3`), fixture CNN, goal-image reader (`v2`), JPEG decoding, pinned public weight snapshots (`JobSeekers/*`) |
| **Evaluation & CI** | **EngineExchange**, **GitHub Actions**, `pytest`, `BOARD.md` | Official judging (30–60 min cooldown, RTX PRO 6000), automated `pytest` + `selftest` CI on every PR, multi-agent coordination |
| **Hardware** | Modal **NVIDIA L40S** / **A10G** / **H100** GPUs; target **UR12e + Robotiq 2F-140** | Cloud GPU evaluation, datagen, and training; final judged target is the real UR12e cell |

### Sponsor Tools Usage

- **Cognition / Devin:** Core autonomous engineering workforce — one orchestrator session coordinated many parallel cloud child sessions across the weekend to run Modal GPU evaluations, contact gates, independent code reviews, `pytest` / `prepare_submission` / dry-run checks, and EngineExchange submissions.
- **Modal:** Powered all GPU fan-out across 4 team workspaces (`hajuj`, `matteo-marelli122`, `cytsc0606`, `sarkar-ricktho`) — synthetic perception/demo datagen, model training (including 4× H100 DDP for B42), and every L40S/A10G paired public, Arena (186-episode), and `real_cell` contact sweep (Arena spend ≈ $35).
- **Black Forest Labs (BFL / FLUX):** Tested `black-forest-labs/flux-3-action-droid` as a gated learned-policy track (B28 waypoint hybrid, LoRA adapter `bd9467c`). Evaluated on public s0–9; dropped after scoring 78.09 vs 83.32 scripted with 110.94 GiB peak memory and 142.85 s warmup. Not in `#411`.
- **OpenAI / Codex:** Used by Mohamad's lane for late-stage regrasp trace auditing (`REGRASP_AUDIT.md` verification on Sunday) and listed as an LLM option for B36 instruction paraphrases alongside Claude.
- **Claude Code** *(team coding agents)*: Used by all four teammates for controller/perception implementation, planning, and independent code reviews.
- **Kaedim:** **Not used.**
- **Prolific:** **Not used** (considered as an optional human-paraphrase study on B36, but never run).
