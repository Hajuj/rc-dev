# PLAN: Reality Check (London, Sat 28 – Sun 29 Nov 2026)

Building ends **Sunday 12:30 London** (roster lock and submission cutoff). Read this, then `BOARD.md`.
Source of truth for rules: `pack/` (contestant pack, git-ignored). If this file disagrees with the pack, the pack wins.

## 1. What wins

| Fact (verified in `pack/`) | Consequence |
|---|---|
| Judged run = 6 tasks × 4 reps; 2 public (weight 1), 4 hidden (weight 1.5) → hidden = **75%** of the total | Generalise across part → seat combinations; never special-case public part ids, seeds, phrasings or the nominal fixture pose |
| Completed rep = 70 + Q × (5 + 10·log2(1200/steps)); not completed < 15 (15/n per placement + up to 4.29/n for distance closed) | **Finishing reliably dominates.** Then precision Q (it multiplies the speed bonus), then speed |
| An extra part or decoy in a goal's seat scores the rep **0**; a part in another part's seat scores nothing | Never drop clutter in seats; pick the right part by size |
| Ordered tasks exist (only in-order placements count); neither public task is ordered | Parse "then"/order; default to any order |
| 1,200 steps (60 s sim) and **90 s cumulative `/act`** per rep; joint step clamped 0.05 rad; 1.5 m/s TCP/elbow speed scaled | Chunks of 16 for free motion; heavy perception only at key moments; plan fast but under the clamp |
| Policy restarts before each task: load + warmup counts 6× inside the 90-min run | Keep load < ~1 min; warm up in `load()` |
| Real-arm final: top 3 run the best sim submission unchanged, fixture at nominal pose, real grey PLA prints | Safety (no table hits, sane speeds) and robustness to real images matter for the final |
| Some judged reps vary the scene **more** than the public ranges | Act on what you see; closed-loop verify each skill |

## 2. The world (verified)

**Parts: SimReady Hardware kit.** The fasteners (and three of the four rooms) are Project Sim's
[SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware) set made for this event,
revision `827f45cdffe63ae699351fdba58c50de73e4d40a`, **CC-BY-4.0**. The engine's converted copies are in
`pack/engine/rc_engine/assets/fasteners/` (`VENDORED.md`, `manifest.json`). **This kit is our single source
of geometry**: `policy/common/kit.py` holds its dimensions; the expert, perception labels, datagen and
`tools/tasks_extra/` use only these parts. Every hidden task uses only kit parts, including ones no public task uses.
Anything we publish that is rendered from these meshes (datasets, perception models) carries the CC-BY attribution
("SimReady Hardware" by projectsim, CC BY 4.0) in its card.

| Kit id | Dimensions (mm) | Seat |
|---|---|---|
| `bolt_m16x50`, `bolt_m24x70`, `bolt_m30x100` | d 16/24/30, L 50/70/100, head k 10/15/18.7, s 24/36/46 | holes `bore_m16` Ø20, `bore_m24` Ø28, `bore_m30` Ø35 (head-up, chamfered) |
| `nut_m24`, `nut_m30`, `nut_m36` | s 36/46/55, m 21.5/25.6/31 | `hex_m24` 41 AF, `hex_m30` 51 AF, `hex_m36` 60 AF (flats aligned, either face down) |
| `washer_m33` | ID 34, OD 60, t 5 | tray, flat over the Ø35 hole, around a bolt shank |
| clutter: `nut_m12/m16/m20`, `washer_m12/m16/m20` | small | must stay out of goal seats |

All parts are grey PLA (one shared shade per episode). Fixture: `fixture_v3.json` (tray on the robot's left,
block 115 mm, 3 bores at x=7.2 mm, 3 hex pockets at x=77.35 mm, fixture-local, +x away from the robot).
Fixture pose varies ±4 cm, ±15°; side cameras ±1.5 cm/±1.5°; wrist camera fixed. Tabletop at z = −0.187 m
in the base frame. HOME_Q = `[-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]`.

**Goal grammar** (`engine/rc_engine/tasks/tabletop.py`, `Goal`): `{part, seat}` (tray, a hole, a hex pocket;
a washer "in" a hole lies flat over its mouth); `{part, seat: tray, pose: standing}` (bolt on its head in
the tray); `{part, seat: <hole>, on: <washer>}` (bolt through a washer into the hole);
`{part, on: <bolt>}` (washer around a bolt standing on its head). Plus decoys and an optional order.
Hidden tasks are this same JSON in a hidden pack, so **our `tools/tasks_extra/` pack covers every one of these
shapes** with every kit part.

**Start states:** bolt lying, standing on its head, or leaning on the fixture; nut flat or standing on a flat;
washer flat. Up to two extra small parts.

**Engine hooks for the expert** (`TabletopEnv`): `part_pose(name)`, `seated_pose(goal)`, `bolt_points(name)`;
tasks in `assets/tasks/*.json`; `packs.py:load_packs(dir, catalog)` registers extra packs.

## 3. Architecture: one shared controller

```
cameras ─► perception ─► SceneEstimate ─┐
instruction + goal images ─► taskspec ─► TaskSpec ─┴─► controller (state machine + IK) ─► joint deltas ─► safety ─► /act
engine ground truth ───────► SceneEstimate (privileged) ─► same controller = expert + data generator
```

Runtime code lives in `policy/` (this repo's root is the submission; `policy/` is the starter's package):

| Folder | What | Interface |
|---|---|---|
| `policy/common/` | Shared dataclasses `SceneEstimate`, `PartEstimate`, `FixtureEstimate`, `TaskSpec`, `Placement`; `kit.py` (SimReady dims, fixture seats); `config.py` (HF_ORG, HOME_Q, limits) | imported by everything |
| `policy/controller/` | State machine per placement: pregrasp → align → descend → grasp → lift → reorient → over seat → insert → release → retreat. IK via mink (in the image with daqp; no ikpy fallback) on the engine's MuJoCo model; a `look(xy, height)` skill puts the wrist camera over a point for FK-exact measurements; ≤ 0.05 rad deltas in 16-step chunks; commanded-target tracking from HOME_Q; verify step after grasp/insert | `Controller.plan(scene, spec, state) -> list[action]` |
| `policy/perception/` | **Side views coarse, wrist camera metric.** Side views (1.5–2.2 mm/px, ±1.5°/±1.5 cm jitter) find the fixture and parts to ~±2 cm and choose wrist look poses; the wrist camera (pose exact from FK, 0.5–0.8 mm/px close up) measures the fixture (planar fit at the known 115 mm top), each part before grasp (kind/size/start state) and each seat before insert. v0 classical (adaptive colour segmentation + kit dims); v1 learned keypoints only if v0 misses on `real_cell`/eval ranges | `Perception.estimate(obs) -> SceneEstimate` |
| `policy/taskspec/` | Closed-grammar instruction parser: kind; smaller/shorter/larger/M-size; "nearer the tray"; seat = tray / matching hole / matching hex pocket / over a hole / on a bolt / standing; "then" = order; cross-checked against goal images | `parse(instruction, scene, goal_obs) -> TaskSpec` |
| `policy/learned/` | (a) **Learned insert correction**: a small net on the wrist image (+ proprio) near the seat that outputs a residual xy/yaw correction for the final centimetres of insert/seat; trained on expert rollouts with injected perception error (labels = true offset), gated by confidence, bounded by safety. (b) Optional end-to-end model wrapper (ACT/SmolVLA/FLUX 3 Action) | `InsertCorrector.correct(obs, phase) -> (dx, dy, dyaw, confidence)` |

Dev-only code lives in `tools/` (never imported by `policy/`):

| Folder | What |
|---|---|
| `tools/expert/` | Controller + privileged ground truth from the engine = scripted expert and data generator. Handles bolts lying/on head/leaning, nuts flat/on edge, washers |
| `tools/tasks_extra/` | Our own task pack (same JSON as `assets/tasks/`): every part → seat combination, ordered and multi-part tasks, all goal shapes above, paraphrased instructions |
| `tools/datagen/` | Modal jobs running the expert across seeds/rooms/tasks → one ground-truth folder per episode (same format as B35: `meta.json`, `steps.jsonl` with joints, commanded target and every body pose, `frames/<cam>/<step>.jpg`) plus a LeRobot v3 export for E2E/FLUX, pushed to the team HF org by `hf_push` |
| `tools/train/` | Perception model; E2E baseline (ACT or SmolVLA) on expert data + `w3joe/reality-check-dataset` (rev `v3.0`); optional FLUX 3 Action LoRA side bet |
| `tools/tune/` | **Overnight controller tuning**: CEM/Bayesian optimisation of skill parameters (approach/release heights, descent speeds, yaw offsets, chunk sizes, retry thresholds) on randomised scenes from public + tasks_extra + a wider variation profile; objective = completion, then Q, then steps. Runs the env in-process with rendering off (`TabletopEnv.render = False`, no GL) on CPU workers, privileged state plus injected perception noise; final comparison on held-out seeds. Best params ship as `/weights/config.json`, loaded by `policy/config.py` |
| `tools/eval/` | Wraps the pack's `rc_runner.practice.practice()` (engine + our policy server per Modal container; the engine runs one episode per process, so several engines per container). Public + tasks_extra seeds × profile `public` / our wider `eval` (`<task-packs>/profiles/eval.json`, up to the engine's bounds: fixture ±6 cm/±35°, cameras ±5 cm, clutter 4; `options.profile = "eval"`) × room `real_cell`; per-task completion, Q + limiting measurement, steps, clamps, `/act` p95 → `docs/results.md`. Also logs each submission's per-hidden-task scores (our only hidden-task signal) |
| `tools/hf_push.py`, `hf_pull.py`, `prepare_submission.py`, `sync.sh` | HF publishing, `/weights`-identical pulls, submission check, team sync |

**Submission:** this repo is public and is the submission (teammate decision `508f27f`). Matteo submits
`<this repo URL> @ <commit SHA>` + `<HF_ORG>/<model> @ <revision SHA>` after `tools/prepare_submission.py`
prints ALL PASS. To publish only the submitted commit, push it to a fresh repo (`git push <fresh> <sha>:main`).

### Data: what we gather and generate

| Source | What | Used by | Row |
|---|---|---|---|
| **Expert rollouts in sim** (main source) | The privileged expert runs over engine HTTP on Modal GPUs and Ricktho's PC across seeds × 4 rooms × public + `tools/tasks_extra` tasks × public and wider variation; LeRobot v3 episodes (3 cameras, joints, actions), successes and failures labelled | E2E baseline, FLUX LoRA, parameter tuning, eval | B20, B21, B32, B33 |
| **Ground-truth harness** | Engine `/reset`/`/step` with `render_pose: true`: JPEGs + every body's pose, incl. wrist look poses; one label format shared with datagen | Perception v0/v1 metrics and training, insert correction | B35 |
| **Perturbed inserts** | Expert inserts with injected perception error (±5 mm/±5°) and the true offset as label | Learned insert correction | B31 |
| **Organisers' real data** | `w3joe/reality-check-dataset` v3.0: 93 real UR12e episodes (absolute joint actions) | Real-image checks for perception, E2E/FLUX co-training | B16, B23, B28 |
| **Instruction paraphrases** | LLM-generated (OpenAI $50 credit / Claude) paraphrases of every instruction shape, checked by hand; the closed grammar stays the parser's basis. *Optional, value unclear:* a small Prolific study ($100 credit) for human-written phrasings, only if LLM paraphrases miss real-world wording | Parser tests (B17), FLUX/E2E language augmentation | B36 |

### NVIDIA stack (Isaac Lab / Replicator / Cosmos): where it fits

Scoring runs in MuJoCo (`rc_engine`), so the expert, datagen, tuning and every eval stay on the judged engine. Isaac Lab
is still useful in two ways (B37):
- **Physics / parallel training:** PhysX in Isaac Lab runs thousands of envs in parallel with richer contact, good for
  training the hard contact skills (regrasp, insert) with RL or for checking that a skill is robust across two physics
  engines (closer to the real arm). Because contact behaviour differs, anything trained there is accepted only if it
  matches or beats the MuJoCo-only version on `rc_engine` seeds.
- **Realism for perception:** Cosmos Transfer / Isaac Replicator make photoreal, varied versions of our renders so
  perception and the insert correction survive real lighting and the grey PLA parts in the real-arm final.
Check the NVIDIA bounty criteria.

**B42 feasibility:** check Cosmos3-Edge first, then SmolVLA as the fallback, while the scripted policy and other
learned tracks continue in parallel. Check offline dependencies, latency and memory in v13 before spending on fine-tuning.

### Training and heavy runs on the Devin Modal outpost

Devin Teams has a Modal GPU outpost (`rc-gpu-h100`): a Devin session runs directly in a Modal GPU sandbox with Modal
credentials and persistent Volumes, so the same Devin writes the training code, trains, evaluates and ships
(Devin docs: "Post-train custom models with Devin and Modal"). Our pattern for every trained component (FLUX 3 Action
LoRA, perception, insert correction, E2E, RL residual):
1. The owner writes `@Devin: <row, data, done-when>`; the orchestrator starts a session on the outpost.
2. Data lives on a Modal Volume or in our HF datasets; the HF `huggingface` secret is attached.
3. Progress every 15 min in the BOARD "Devin" section; validate **every checkpoint on `rc_engine` seeds** (completion,
   Q, steps), not on training loss; pick the best checkpoint, not the last (overfitting).
4. Ship = `tools/hf_push.py` to JobSeekers (pinned on BOARD) + a PR wiring it into `policy/`, with the eval table.
5. Alternatives (LoRA vs full fine-tune, data mixes, RL settings) run as **child sessions** in parallel on the outpost.

### RL fine-tuning (B39)

1. **Scripted skill first:** diagnose the nut skill, then train a bounded **residual RL policy** on top of the weakest
   scripted skill, starting with nut handling. Use privileged state and headless MuJoCo CPU containers on Modal for
   rollout generation; then test with camera observations and perception noise. Keep the residual only if it beats
   the unchanged scripted baseline on matched `rc_engine` seeds without hurting other skills or safety.
2. **Learned-policy follow-up:** consider RL fine-tuning FLUX or another learned policy once its checkpoint completes
   tasks. Use the same matched comparison and safety gate.

### FLUX 3 Action track (Mohamad; promoted to a real track)

FLUX 3 Action is the organisers' suggested baseline. Plan: LoRA fine-tune on expert rollouts + the real dataset (DROID
checkpoint, 3 cameras like ours) on Modal H100s overnight; enforce our action limits in the wrapper; use it as the
comparison baseline and as a fallback when the structured pipeline has low confidence. **Gate first (B28):** the base
model is gated under the FLUX licence, and judging only accepts public, ungated weights that may be redistributed;
get a written yes from BFL/organisers, and check memory (~32 GB BF16) and latency in the v13 image (NATTEN flex-fna).

## 4. Team and ownership

| ID | Who | Owns (folders) | Machine |
|---|---|---|---|
| Matteo | Lead, integration, submissions (Claude Pro) | `policy/taskspec/`, `policy/common/`, `policy/entry.py`, `manifest.json`, `tools/tasks_extra/`, `tools/hf_*.py`, `tools/prepare_submission.py`, `tools/sync.sh`, PLAN.md, BOARD.md Pinned/Decisions/backlog | Weak laptop: **Modal only**. Also runs Devin on backlog rows |
| Sean | Controller + expert (NVIDIA GPU, Claude Pro) | `policy/controller/`, `policy/kinematics.py`, `policy/safety.py`, `policy/episode.py`, `tools/expert/` (**critical path**) | Local engine with EGL (Docker `--gpus all`) |
| Ricktho | Perception (NVIDIA GPU, Claude Pro) | `policy/perception/`, `tools/train/perception/` | Local engine with EGL |
| Mohamad | Datagen, training, eval, research; **Claude Ultra** (many parallel sub-sessions, Fable for research) (Mac) | `tools/datagen/`, `tools/train/` (infra, E2E), `tools/eval/`, `policy/learned/` | Engine native on macOS (`MUJOCO_GL=cgl`), Modal |

`policy/common/` changes: announce on BOARD.md first (everyone imports it).

**Agent capacity.** Mohamad has Claude Ultra: he runs the most parallel sub-sessions and uses Fable for research rows,
and takes rows handed over by the others. Matteo, Sean and Ricktho are on Claude Pro (usage-limited): one subagent at a
time, focused work, and hand research/bulk rows to Mohamad or Devin.

**Devin (Cognition) Teams:** Matteo is team lead: one Devin Teams workspace, everyone else joins on a **Flex seat** (never
Full seat) and adds their $200 code to the team's on-demand pool (~$800). Set up once for all: repo connection, environment
(`pip install pytest huggingface_hub safetensors`, `pack/` from the zip), team secret `HF_TOKEN` (fine-grained write on
JobSeekers), and a playbook = CLAUDE.md + AGENTS.md rules. Devin takes well-specified backlog rows on branches and opens PRs;
a human reviews and merges. **Everyone runs their Claude session and Devin cloud sessions at the same time**, on different
rows (Status cell says `doing (Claude)` / `doing (Devin)`; never two agents on one row or the same files). Pro users can launch Devin sessions from Claude Code via the Devin MCP
(`https://mcp.devin.ai/mcp`) to offload work instead of spending their own limits. Use Fusion to stretch credits.

## 5. Timeline (London)

| When | Milestone |
|---|---|
| Sat 13:30 | Repo ready; everyone on Modal + HF org with `HF_TOKEN`; engine running for Sean/Ricktho/Mohamad; **submit the starter example** to prove the pipeline |
| 15:30 | Expert v0 solves `bolt_to_tray` with privileged state (B07); parser v0; classical perception v0 |
| 17:00 | Datagen running on `bolt_to_tray`; hybrid v0 (classical perception + controller) on `bolt_to_tray` submitted |
| 19:00 (target) | Expert: nut → pocket (B09) and bolt → hole from standing/lying-flat starts (B08 part 1). Regrasp from leaning/on-head starts goes overnight |
| 19:00 | Venue closes. Overnight jobs launched on Modal **and on ≥ 2 team PCs** (Sean/Ricktho GPU machines run local engines): datagen incl. tasks_extra, perception training, insert-correction training, controller parameter tuning, E2E, optional FLUX; Devin has overnight rows; ≥ 2 people continue remotely |
| Overnight | Integrate learned perception, insert correction and tuned parameters; eval; submit hourly |
| Sun 09:00–11:30 | Robustness (`real_cell` room, wider variation) and speed; **last submission by 11:30** (hourly cooldown) |
| Sun 12:30 | Cutoff. 13:00 qualitative judging: one person prepares a 3-minute explanation |

## 6. Budget (Modal $500 per person, $2,000 total)

Each person's runs use their own workspace. Team caps: datagen $500, perception $400, E2E $400, eval $200,
FLUX $200, reserve $300. Cheap GPUs (L4/T4) for rendering and eval; A100/H100 only for training. Log spend
in your BOARD.md section at each milestone.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Expert can't reorient lying/leaning bolts (head-up insert needs a regrasp) | Regrasp primitive: lay flat → side grasp → place standing in tray/on table → top grasp; or push-to-stand against fixture. Measure per start state |
| Perception precision (holes have ~2.5–5 mm clearance; side cams jitter ±1.5 cm/±1.5°) | Fixture pose from its known geometry (cyan, PnP) in both side views; per-episode extrinsic refinement; wrist-camera refinement before insert; compliance via chamfers |
| `/act` latency (90 s budget, ~23 ms overhead/call) | 16-step chunks; perception at episode start, pre-grasp, pre-place only; measure p95 in practice |
| Hidden-task phrasing / goal shapes | Closed grammar over kit names + goal-image cross-check; tasks_extra paraphrase set; fall back to goal-image diff when parse is ambiguous |
| Wrist-1 capsule hits table on default IK branch when tool is horizontal ~15 cm up (api.md) | Choose branch/heading; check capsule heights in a test |
| Memory limit not final | Track peak in practice; bf16; load once |
| Merge conflicts | Own folders only; small commits; `tools/sync.sh` at least every 2 min; `policy/common/` changes announced |
| Public repo exposes our strategy and code to other teams | Accepted by the one-public-repo decision; keep secrets out; reconsider (private dev + fresh public push per submission) if it matters |
| Failed submissions burn the cooldown | `tools/prepare_submission.py` ALL PASS + practice run before every submission |

## 8. Open questions

1. **Confirm with organisers** that a scripted controller driven by learned (camera-based) perception is OK ("any model that works from the cameras can drive the arm"; no track declaration).
2. Final memory limit and container CPU (dashboard).
3. Is the protective stop (`RC_SAFETY_STOP=enforce`) ever announced as on for judging?
4. Can a hidden task ask for a part that is absent or ambiguous by size alone (e.g. two nuts)? Plan: goal-image diff decides.
5. Does `w3joe/reality-check-dataset` (real arm, absolute joint actions) help the hybrid at all, or only the E2E baseline?
