# Reality Check — team brief v2

Updated Sat 28 Nov 2026, 11:50 London, from the **official contestant pack** (`github.com/lucasucal/reality-check-contestants`, published 09:59 today), the kickoff notes, and the FLUX 3 Action docs.
Tags: **[V]** verified in the pack or code · **[K]** kickoff notes · **[I]** our inference · **[?]** unknown, ask or check the dashboard.
The dashboard, the organisers and newer pack publishes override this file. v1 of this brief (GB10/aarch64, Docker image, single wrist camera, 100 ms timeout) is **obsolete**; ignore it.

---

## 1. The contest in one table [V]

| | |
|---|---|
| Tasks | 6: public `bolt_to_tray`, `bolt_and_nut_to_fixture`; 4 hidden, sent as `task_id` `"1"`–`"4"` |
| Weighting | total = (p1 + p2 + 1.5 × (h1 + h2 + h3 + h4)) / 8, so **hidden = 75%** |
| Judged run | 6 tasks × 4 repetitions from unpublished starts, the same for every team; 90-min run deadline |
| Repetition | Ends on success, after **60 sim s (1,200 steps at 20 Hz)**, or when the **90 s cumulative `/act` budget** runs out. No retries |
| Input per step | `instruction` (one phrasing per episode), **current and goal** JPEGs for `wrist`, `left`, `right` (640×360), proprio (joint pos/vel, gripper opening, palm pos + quat wxyz in UR `base_link`) |
| Output | `joint_delta` (6 values clamped to ±0.05 rad, absolute gripper 0–1) or `action_chunk` of 1–16 |
| Submission | Public GitHub repo (Python source only) + public, **ungated** HF model repo (everything the policy loads). One accepted submission per team **per hour**; best score counts; 8 team-caused failures per rolling hour |
| Judging hardware | NVIDIA RTX PRO 6000 Blackwell (96 GB), **amd64**, image `ghcr.io/lucasucal/rc-policy:v13` (Python 3.12, CUDA 13, torch 2.14, lerobot 0.7, mujoco 4.0.1, mink, opencv, open3d) |
| Approach | One track, any approach; training or fine-tuning encouraged; FLUX and LeRobot (SmolVLA) suggested |
| Final | Top 3 by sim score at the **Sunday 12:30 cutoff** run their **best submission, unchanged**, once per **public** task on the real arm; fixture at nominal pose; ranked by mean real score |
| Team | 3 or 4 people, all approved and checked in, before you can submit |

From the kickoff [K]: architecture is also judged qualitatively, and the best architecture can win even off the top of the leaderboard. FLUX 3 Action is the suggested baseline. Isaac Sim/Lab/Lab-Arena/Replicator, Newton and Cosmos are available. Credits: Modal $500, Devin $200 (max plan), BFL $100, Prolific $100, Kaedim API $100, OpenAI API $50.

---

## 2. Scoring: what actually earns points [V `engine/rc_engine/score.py`]

- **Completed**: 70 + Q × (5 + B), with B = 10 × log2(1200 / t), where t is control steps through the end of the 6-step success hold. **Not completed: < 15.**
- So completion is worth about 5× everything else. Then precision Q multiplies the speed bonus.
- Q = the worst measurement over all goal parts and every hold sample. Full credit inside 25% of the pass tolerance, falling linearly to 0 at the tolerance. Pass tolerances: bolt in hole axis ≥ 3 mm (play-based), bolt height 3 mm, face height 2 mm, washer centre 5 mm, tilt within 10°.
- Examples (Q = 1): 600 steps → 85; 300 → 95; 150 → 105; 75 → 115. With Q = 0.5 the same times give 77.5 / 82.5 / 87.5 / 92.5.
- A decoy in a goal seat, or a part in another part's seat, scores 0. Ordered tasks count placements only in order. Partial credit (< 15) for each placement made, plus progress beyond the first 1 cm.

**Implication:** reliable completion on hidden tasks first, then mm precision, then speed. A slow, safe policy that always completes beats a fast, flaky one.

---

## 3. The hidden task space is small and documented [V `tasks/tabletop.py` docstring, RULES.md]

Every task, public or hidden, uses only parts from the package. Hidden tasks phrase instructions like the public ones and "may tell parts apart by size alone". Each task has n = 1 or 2 placements and may be ordered.

**Parts:** hex bolts M16×50, M24×70, M30×100; hex nuts M24, M30, M36; an M33 washer (60 mm OD); smaller M12–M20 nuts and washers as clutter. All grey PLA, differing only in shape and size.

**Fixture v3** (cyan, `assets/fixture/fixture_v3.json`): a tray; three vertical bores, one per bolt (`bore_m16` 20 mm, `bore_m24` 28 mm, `bore_m30` 35 mm; 8 mm mouth chamfers); three hex pockets, one per nut (`hex_m24` 41 mm, `hex_m30` 51 mm, `hex_m36` 60 mm across flats; 4 mm lead-ins; flats facing ±y). A nut in a bigger pocket than its own does not count.

**Seat grammar** (this is the hidden-task space):
- `tray`: the part rests inside the tray (a bolt may be in any pose; a goal may require `pose: standing`, head down).
- `hole_vertical`: a bolt stands head-up in **its own** bore (axis within 10°, shank within ~3 mm, head on the top face or chamfer, or on a washer the goal puts it `on`); or a washer lies flat on the top face, centred over a hole.
- `hex_pocket`: a nut lies flat on the pocket floor with its flats inside the fit.
- No seat: a washer `on` a bolt standing on its head (around the shank).

**Public instruction pools** are in RULES.md. Phrasings name kind, size and comparatives (smaller, shorter), position ("nearer the tray", only when unambiguous), and order words ("then"). Never colour or material.

**Scene variation:** part poses of several cm and tens of degrees; start states (bolt lying, leaning on the fixture, standing on its head; nut on a flat or on edge); four rooms (one is `real_cell`); lighting; side cameras ±1.5 cm/±1.5° (wrist fixed); fixture ±4 cm, ±15°; up to two clutter parts. **"Some judged repetitions vary the scene more than the public ranges, so act on what you see."**

**Goal images:** three views of this episode's finished scene with the same parts, fixture pose and lighting, on every step. They state where each part must end up. This is the strongest generalisation signal in the contest, and many teams will ignore it (the SmolVLA example does).

---

## 4. The cell and kinematics [V PRACTICE.md, api.md, `cell.json`]

- UR12e on a pedestal; base plane 0.187 m above the table (table at z = −0.187 in `base_link`). Fixture nominal about 0.59 m in front of the base, tray to the robot's left.
- Cameras: left and right Gemini 336 at calibrated poses (54.9° vertical FOV, poses in `cell.json`, marked provisional, may move a few cm); wrist Gemini 335Lg on the bracket (61.1° vertical FOV, fixed). No distortion, exposure or noise modelled.
- Motion: the commanded target starts at `HOME_Q = [-0.2055, -1.1091, 1.6007, -1.9708, -1.5708, 1.5708]`. Each applied delta adds to the target, **not** to `joint_pos`. The servo tracks with a 0.1 s lookahead lag. Track the target yourself (exact unless the 1.5 m/s scaling kicks in).
- Limits: 0.05 rad per step per joint (1 rad/s, the real driver applies the same clamp), joint targets ±2π (elbow ±160°), TCP and elbow speed 1.5 m/s (step scaled down). Force, momentum and power are measured only; the protective stop is off in judged runs.
- **Use the simulator's own model for IK** (`engine/rc_engine/embodiment.py`). The image ships the same MuJoCo (4.0.1) plus `mink`, so FK and IK inside the policy match the judge exactly. The arm collides through primitives (capsules plus a 90 × 50 mm cylinder on wrist 3).
- Known traps from the organisers: on the default IK branch, holding the tool horizontal about 15 cm above the table puts the wrist-1 capsule into the table. At home, the parked gripper hides parts from the left camera, and the wrist camera sees the spawn area only cut off at the bottom edge.
- `ee_pos`/`ee_quat` are the sim's `gripperframe` site (+Z approach, +Y finger opening). The **real runner's native palm uses a different frame** and needs explicit conversion. [I] Don't depend on `ee_pos`: compute FK from `joint_pos` with the embedded model, and treat `ee_pos` only as a cross-check.

---

## 5. Runtime constraints [V SUBMIT.md, KNOWN-ISSUES.md]

- Python only; nothing is installed. Use the image's packages plus pure-Python code vendored under your own top-level name. Rejected: native binaries, archives, symlinks, and a package named like an image package (`torch`, `lerobot`, `rc_sdk`).
- Offline (`HF_HUB_OFFLINE=1`). Load everything by path from `/weights` (`RC_WEIGHTS_DIR`), including tokenizers and nested hub ids. `/scratch` (8 GB) is the only writable path.
- Startup plus warmup: 30 min per start. **The policy restarts before each of the 6 tasks**, so load time counts six times. The model is downloaded fresh once per run (counts toward the 90 min).
- One combined CPU + GPU memory limit (value on the dashboard [?]); going over it **fails the whole run**.
- `/act` budget arithmetic: 1 action per call gives 75 ms per call; 16 per call gives 1.2 s per call. Measured overhead is about 23 ms per call. Malformed replies become a held step (not fatal). Responses over 2 MiB end the repetition.
- flash-attn is not available: use SDPA. NATTEN uses the `flex-fna` backend in v13 (FLUX 3 Action's video VAE needs it; KSI-030).
- What you see after a run: public per-repetition rows (success, steps, precision, limiting measurement, clamps), each hidden task's score under its anonymous id, load time, peak memory, `/act` p50/p95, and logs from loading, warmup and public tasks only.

---

## 6. FLUX 3 Action: the suggested baseline [V BFL/HF docs]

- 7B open-weights "world action model" (video and actions denoised together). Inputs: camera frames, robot state, text instruction (text encoder Qwen3-VL-4B). Outputs an action chunk plus predicted frames. In LeRobot: `lerobot.policies.flux3.Flux3Policy`, with a LoRA recipe (`lora.json`).
- Checkpoints: **DROID** (Franka, **3 cameras: wrist plus 2 exterior, the same layout as ours**, 32 actions at 15 Hz) and SO-101 (2 cameras, 42 predicted / 32 executed at 30 Hz, joint deltas plus absolute gripper). The base was adapted on about 200 teleop episodes for SO-101 pick-and-place.
- DROID policy: about 32 GB of GPU memory in BF16. It fits the 96 GB card, but check the combined memory limit. Latency per chunk on the RTX PRO 6000 [?]: measure it first.
- It "outputs joint targets. Nothing in the model bounds joint velocity, force or workspace." The wrapper must enforce limits.
- **Licence blocker [?]:** `flux-3-action-base` is gated on HF under the FLUX Kommunity License (non-commercial; derivatives under the same licence). The contest refuses gated repos and allows re-uploads only where the licence permits public, ungated redistribution, with licence files kept. **Get an explicit yes from BFL or the organisers before building on it.**
- Known weakness: WAMs are sensitive to how spatial instructions are phrased (about −12 points when a relation is phrased through the reference object; arXiv 2610.16242). Hidden tasks use new phrasings, so augment instructions and lean on the goal images.
- The organisers' own toolbox entry (HF `w3joe/rc-flux-droid-lora-ema`): FLUX LoRA on 1,300 scripted demos with end-effector heads, **plus a scripted placement finisher and a scripted vision-IK fallback**. Even they did not trust the learned policy alone for the final centimetres.

---

## 7. Strategy (attack it, then commit)

**What most of the room will do:** fine-tune FLUX or SmolVLA on the demo data, ignore the goal images, chase the public board, and fail hidden-task completions or the mm tolerances.

**Our architecture: goal-conditioned perceive → ground → act → verify**, learned where it must generalise, engineered where the physics is known:

1. **Perception (learned).** Detect the fixture and parts in all three views. Triangulate with the calibrated cameras, refine the side-camera extrinsics per episode against the fixture and arm, and classify kind and size from measured 3D geometry. Classify the start state (lying, leaning, standing, on edge). Train on auto-labelled renders from the judged engine itself (privileged poses are free) across all four rooms, with noise, blur and exposure augmentation for the real arm.
2. **Grounding.** (a) A parser over the closed instruction grammar (kinds, sizes, comparatives, "nearer the tray", seats, order words). (b) A **goal-image diff**: which part sits in which seat in the goal views. (c) Reconcile them: goal images decide *where*, the instruction decides *order*, and disagreements are logged. Output: a program of (part → seat, pose, order).
3. **Skills (engineered, parameters optimised).** Picks for each start state, bolt reorientation to head-up, insert into bore, seat nut with flats aligned, washer over hole or on bolt, tray drop, retreat-and-hold. IK uses the embedded MuJoCo model (mink), avoids collisions with the arm's primitives, and runs at maximum safe speed in free space and slow near contact.
4. **Verification and recovery.** Grasp check from gripper opening against expected part width, a wrist-camera check before release, re-observation after release, at most 2 retries, then fall back.
5. **Learned policy track.** FLUX 3 Action LoRA on the kickoff demos plus thousands of our expert's successful rollouts, including our proxy tasks. It serves as the early baseline submission, as a fallback when the structured pipeline has low confidence or a skill fails twice, and as the head-to-head comparison. Ship whichever wins on the proxy suite.
6. **Overnight training.** CEM or Bayesian optimisation of skill parameters (approach heights, descent speeds, release heights, yaw offsets) for precision and speed across randomised scenes; perception training at scale; FLUX LoRA; large eval sweeps.

**Evaluation edge:** write our own **proxy hidden-task pack** in the engine's own JSON grammar (the engine mounts packs; `packs.py`), with 12–20 tasks spanning the seat grammar: each nut to its pocket, each bolt to its bore, washer over hole, washer on bolt, bolt through washer, two-part and ordered tasks, standing-in-tray, and size-only phrasings. Add a **wider variation profile** than `public.json` (bigger fixture and camera offsets, more clutter) because judged repetitions go beyond the public ranges. The engine already loads an `eval` profile from a file (`tasks/variation.py`, `load_eval_profile`), and judging uses that mechanism, so write our own wider `eval` profile in the same schema. Select by proxy score, never by the two public tasks.

**Hourly slots:** about 24 submissions remain. A lower score never replaces the best, so every slot is a free experiment. Fill every slot with a candidate that passed the self-test and practice. Use per-hidden-task scores to compare variants. Do **not** design submissions to fingerprint hidden tasks; the rules forbid trying to learn hidden task contents.

**Real-arm consequence:** whatever scores best in sim is what runs on the real arm, unchanged. Real robustness has to be in every candidate: FK from joints rather than `ee_pos`, no dependence on exact side-camera extrinsics, the wrist camera for final alignment, conservative contact speeds, and validation in the `real_cell` room.

**About the NVIDIA stack:** the judged simulator is MuJoCo (`rc_engine`). Generating data in Isaac Sim adds a sim-to-sim gap for no gain on the leaderboard. Use it only where it clearly pays: Cosmos Transfer to make renders photoreal for perception in the real final, or Newton/MuJoCo-Warp parallel physics if RL on one skill becomes the bottleneck. Check the NVIDIA bounty criteria; a small, scoped Cosmos use may win it cheaply.

---

## 8. Open items [?]: ask now

1. **FLUX 3 Action licence:** can we upload the base plus our LoRA to a public, ungated HF repo? (Ask the BFL mentor and an organiser; get it in writing on Discord.)
2. **Demonstration data:** where is the kickoff dataset (HF id), what format, which tasks, how many episodes?
3. **Memory limit** value for the policy container (dashboard).
4. **Real final:** will `ee_pos`/`ee_quat` be converted to the sim's `gripperframe`? Does the real runner keep a tracking-error abort (the Whistle runner aborted at 0.25 rad lag)? Real camera exposure and noise? Speed slider?
5. **Architecture judging:** who judges, when, in what format (no slides), and what they look for.
6. **Bounties:** NVIDIA, BFL, Modal, Cognition, Prolific, Kaedim criteria.
7. Is submitting through the API (`POST /api/submissions`) allowed for scheduled overnight submissions?

---

## 9. Credits plan

| Credit | Use | Priority |
|---|---|---|
| Modal $500 | GPU workers running `rc_engine` (EGL) for data generation and eval sweeps (~$150); FLUX LoRA training on H100/H200 (~$250); reserve ~$100 | High |
| Devin $200 | Background infra: Modal data-gen and eval pipeline, results dashboard, submission bookkeeping | Medium |
| OpenAI $50 | Instruction paraphrases for parser tests and FLUX language augmentation; a third-opinion reviewer | Medium |
| Prolific $100 | Human-written paraphrases of the instruction grammar (hidden pools are human-written): a 10-min study, ~30 people, results in about an hour. Good for the data-strategy story | Optional |
| BFL $100 | FLUX image editing for realistic lighting and background variants for perception robustness | Optional |
| Kaedim $100 | Low value: the parts set is fixed. Only for a bounty or background props | Skip unless a bounty |
