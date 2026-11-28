# BOARD: the one live file (read after every `tools/sync.sh`)

**IDs are first names:** Matteo (lead), Sean (controller + expert), Ricktho (perception), Mohamad (datagen/training/eval/research). **Rules.** Edit only your own section plus backlog rows you own. Keep entries short and timestamped
(`HH:MM`, London). Never delete other people's text (strike it through: `~~old~~`). Messages to others go
inside **your own** section as `@Ricktho: ...`. Status values: `todo`, `doing`, `blocked`, `review`, `done`.
New backlog rows: propose them in your section; Matteo adds them.

## Pinned
- **Best score:** none yet
- **Last submission:** none yet (B01, Ricktho, in progress)
- **PLAN REVIEW ROUND (before any backlog work):** each person's session reviews PLAN.md + the backlog and posts its opinion in its own section under "Plan review". Edits to PLAN.md: only the parts about your own area (sync first, small commit `[Name] PLAN: ...`); cross-cutting changes are proposals in your section. Nobody starts backlog rows until Matteo writes **GO** here.
  - Review status: Matteo done · Sean done · Ricktho done · Mohamad pending
  - GO: not yet
- **HOURLY SUBMISSION (every hour, all event):** one accepted submission per team per hour and the best score counts, so every slot is used. Each hour at about :05 the submitter (Ricktho by default; Matteo can reassign) submits the **latest `main` commit + the latest model revision pinned under "HF publishes"**, after `tools/prepare_submission.py` shows ALL PASS (and a quick `practice run --judged` when time allows). Log each one here (time, commit, HF revision, submission id) and in `docs/results.md`, scores included. Before :00 each owner pushes whatever is ready and green; never push a red `main`.
- **Team priority now:** expert v0 solves `bolt_to_tray` with privileged state (B07, target 15:30); engine on Modal early (B21, Sean depends on it); starter example submitted (B01)
- **HF publishes** (tools/hf_push.py appends here: time, repo, revision, what):
  - Sat 12:38 [Matteo] model `JobSeekers/rc-policy-weights` @ `a67a2c5dee192e70beb93ebf559ee45835dc0eab`: starter example weights (pipeline check, B01) (https://huggingface.co/JobSeekers/rc-policy-weights/tree/a67a2c5dee192e70beb93ebf559ee45835dc0eab)

## Decisions
- 12:14 [Mohamad] One public repo; the starter is the repo root; `policy/` is the runtime package (commit 508f27f).
- 12:40 [Matteo] Runtime folders live under `policy/` (`common/`, `controller/`, `perception/`, `taskspec/`); dev-only under `tools/` (`expert/`, `tasks_extra/`, `datagen/`, `train/`, `eval/`). `policy/` never imports `tools/`.
- 12:40 [Matteo] `pack/` is unzipped locally and git-ignored (83 MB would eat the 200 MB repo limit).
- 12:40 [Matteo] SimReady Hardware kit (projectsim, rev 827f45cd, CC-BY-4.0) is our single source of part geometry (`policy/common/kit.py`).
- 13:30 [Matteo] HF org `JobSeekers` replaces `mhagog`: everyone pushes with their own fine-grained token (write on JobSeekers). Submission model repo `JobSeekers/rc-policy-weights`; `mhagog/rc-policy-weights` left as is, unused.
- ~~13:05 [Matteo] HF namespace `mhagog` (user account); submission model repo `mhagog/rc-policy-weights` (public, ungated; e5810d5 holds the starter example weights).~~
- 15:45 [Matteo] Hourly submissions of the latest green `main` + latest pinned model, by Ricktho by default (Pinned).
- 15:40 [Matteo] Ricktho runs the first submission (B01). Submitting is no longer Matteo-only: whoever Matteo assigns submits, and posts it on BOARD (one accepted submission per team per hour).
- 15:20 [Matteo] Everyone runs their Claude session **and** Devin cloud sessions at the same time, on different rows (CLAUDE.md §2). Isaac Lab may be used for physics/parallel training (B37), always scored on the judged MuJoCo engine.
- 15:00 [Matteo] Accepted Sean's review: order B04 → B06 → B05 (+ `look` skill) → B07 → B09 → B08; timeline B07 15:30, nut→pocket + bolt→hole (easy starts) by 19:00, regrasp overnight; harder washer shapes to stretch; no ikpy fallback; B25 runs on Ricktho's PC; B11 after completion. Expert dev on Modal GPUs (B21 first for Mohamad).
- 15:00 [Matteo] FLUX 3 Action stays as a gated side bet (B28, PLAN.md "FLUX track"); LLM paraphrases (B36; Prolific optional, value unclear); data plan in PLAN.md "Data"; Isaac/Cosmos only for perception realism (B37), never as the sim we train the controller in.
- 14:40 [Matteo] Names: Sean = controller+expert, Ricktho = perception, Mohamad = datagen/training/eval/research. Mohamad (Claude Ultra) runs most parallel sub-sessions and Fable research and takes handed-over rows; Matteo/Sean/Ricktho (Claude Pro) one subagent at a time (CLAUDE.md §2).
- 14:20 [Matteo] Added learned insert correction (B31), overnight parameter tuning (B32) and a wider eval profile (B33); overnight compute = Modal + ≥ 2 team PCs.
- 12:40 [Matteo] HF_ORG lives only in `policy/common/config.py`; weights/datasets publish via `tools/hf_push.py`.

## Task backlog

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| B01 | First run: submit the starter example (repo `Hajuj/rc-dev` @ main + `JobSeekers/rc-policy-weights` @ `a67a2c5dee192e70beb93ebf559ee45835dc0eab`) on EngineExchange to prove the pipeline | Ricktho | doing (Claude) 13:21 | Submission accepted and scored; score + submission id in Pinned "Last submission" and a row in `docs/results.md` |
| B02 | Create HF org, set `HF_ORG`, everyone sets `HF_TOKEN` + Modal secret `huggingface` | Matteo | todo | `python tools/hf_push.py model <dummy> rc-dummy` works for every person; dummy deleted |
| B03 | `policy/common/` dataclasses + kit/fixture tables reviewed by Sean/Ricktho | Matteo | review | Sean and Ricktho ack on BOARD; `pytest -q tests/test_common.py` passes |
| B04 | `policy/kinematics.py`: engine MuJoCo model (no visual meshes) + FK | Sean | todo | Test: FK matches engine `gripperframe` site < 0.1 mm on 100 random joint sets |
| B05 | mink IK with branch choice + wrist-1 capsule clearance check | Sean | todo | Test: IK round-trip < 1 mm; capsule above table for holes/pockets/tray poses across fixture ±4 cm/±15° |
| B06 | `policy/episode.py` + `policy/safety.py`: commanded-target tracking and action validation | Sean | todo | Test: reconstructs engine `target` over a recorded 300-step episode exactly; fuzzed actions always well-formed |
| B07 | Expert v0: `bolt_to_tray` (bolt + washer variants) with privileged state | Sean | todo | ≥ 8/10 public seeds complete in local engine; log in `runs/` |
| B08 | Expert: bolt into its hole head-up. Part 1 (by 19:00): standing/lying-flat starts. Part 2 (overnight): regrasp from leaning/on-head. Do after B09 | Sean | todo | Part 1: ≥ 80% over 20 seeds, all 3 bolts, those starts. Part 2: ≥ 80% over 20 seeds incl. leaning/on-head |
| B09 | Expert: nut into hex pocket with flats aligned (flat and on-edge starts) | Sean | todo | ≥ 80% on nut→pocket over 20 seeds, all 3 nuts |
| B10 | Expert: washer → tray and washer over the Ø35 hole. Stretch: bolt-through-washer, washer around a standing bolt | Sean | todo | ≥ 70% on each of the two core shapes in tasks_extra |
| B11 | (after completion works) Controller speed pass: fewer phases, shorter paths, 16-step chunks, no clamps, TCP < 1.5 m/s | Sean | todo | Median steps on public tasks reported; 0 speed/step clamps in `practice` output |
| B12 | Perception v0: fixture pose from cyan segmentation + PnP in both side views | Ricktho | done 13:36 | Fixture xy error < 5 mm, yaw < 1° on 50 rendered seeds (ground truth from engine) |
| B13 | Perception v0: grey part detection, kind + size (kit dims), start state | Ricktho | doing (Claude) 13:36 | Correct kind/size on ≥ 95% of parts over 50 seeds; position error < 1 cm |
| B14 | Side-camera extrinsic refinement per episode (fixture as calibration target) | Ricktho | todo | Triangulated part error < 5 mm under ±1.5 cm/±1.5° jitter |
| B15 | Wrist-camera refinement before grasp and before insert | Ricktho | todo | Pre-insert lateral error < 2 mm on 30 seeds |
| B16 | Perception v1: keypoint/heatmap net trained on datagen renders | Ricktho | todo | Beats v0 on B13/B14 metrics on held-out rooms incl. `real_cell`; model pushed with hf_push |
| B17 | `policy/taskspec/` parser v0 over the closed grammar | Matteo | todo | All public instructions + ≥ 60 paraphrases in `tests/` parse to the right TaskSpec |
| B18 | Goal-image diff cross-check (which part ends in which seat) | Matteo | todo | Assigns the right seats on 30 recorded scenes; resolves ambiguous parses |
| B19 | `tools/tasks_extra/` pack: every part → seat shape, ordered + multi-part, clutter, paraphrases | Matteo | todo | Loads with `packs.py:load_packs`; ≥ 20 tasks; every kit part used; listed in its README |
| B20 | `tools/datagen/` Modal app: expert across seeds/rooms/tasks → LeRobot episodes + perception labels | Mohamad | todo | 100-episode smoke run lands on HF via hf_push; dataset card has SimReady CC-BY attribution |
| B21 | Engine on Modal (L4/T4, EGL) as a reusable image + function | Mohamad | todo | 1,200-step rep runs on Modal at ≥ 20 steps/s |
| B22 | `tools/eval/`: engine + policy on Modal; public + tasks_extra seeds; per-task table | Mohamad | todo | One command prints the AGENTS.md report table and appends to `docs/results.md` |
| B23 | E2E baseline (ACT or SmolVLA) on expert data + `w3joe/reality-check-dataset` v3.0 | Mohamad | todo | Trained checkpoint pushed via hf_push; eval numbers on public tasks in `docs/results.md` |
| B24 | `policy/entry.py` TeamPolicy integrating perception + taskspec + controller | Matteo | todo | selftest ALL PASS; `act()` never raises under fuzz tests; p95 measured |
| B25 | Practice run in the judged image (Docker) on public tasks, real model (on Ricktho's PC; Sean posts commit + HF revision) | Ricktho | todo | `VERDICT:` line + resource summary pasted in your section |
| B26 | Latency test: `act()` p95 with real-size JPEGs; load time | Ricktho | todo | `tests/test_latency.py`; p95 and load time on BOARD |
| B27 | `real_cell` room + wider-variation robustness sweep | Mohamad | todo | Completion on `--room real_cell` within 10 pts of default rooms, or failures listed |
| B28 | FLUX 3 Action track: licence gate (written yes from BFL/organisers for a public ungated re-upload), then LoRA on expert rollouts + real dataset on Modal H100s; wrapper enforces action limits (PLAN.md "FLUX track") | Mohamad | todo | Licence answer recorded; loads and acts in the v13 image within memory and the /act budget; scored vs hybrid on tasks_extra; go/no-go on BOARD |
| B29 | Ask organisers: scripted controller on learned perception OK? | Matteo | todo | Answer recorded under Decisions |
| B30 | 3-minute judging explanation (Sun 13:00) | Matteo | todo | Script + 3 slides/visuals ready by Sun 12:00 |
| B31 | Learned insert correction: wrist-image net → residual xy/yaw near the seat (`policy/learned/`), trained on expert rollouts with injected perception error | Ricktho | todo | On 50 held-out seeds with ±5 mm/±5° injected error, insert success ≥ +15 pts vs no correction; weights pushed via hf_push; p95 < 30 ms |
| B32 | Overnight controller parameter tuning (CEM/BO) in `tools/tune/` on Modal + team PCs; Sean exposes params in `policy/config.py` | Mohamad | todo | Tuned params beat defaults on tasks_extra + wider variation (completion, then Q, then median steps) over ≥ 200 seeds; shipped as `/weights/config.json` |
| B34 | Research (Fable): best learned components for our time budget — ACT vs SmolVLA vs FLUX 3 Action (licence, memory, latency), sim-to-real perception tricks, insert-correction designs | Mohamad | todo | One-page recommendation in your BOARD section with sources; Decisions updated by Matteo |
| B36 | Instruction paraphrases: LLM-generated (OpenAI $50 credit / Claude) for every instruction shape, hand-checked. Optional, value unclear: a small Prolific study ($100 credit) for human phrasings if LLM paraphrases look too uniform | Matteo | todo | ≥ 300 paraphrases in `tests/data/paraphrases.jsonl` with their intended TaskSpec; used by B17 tests |
| B37 | NVIDIA stack: (a) Isaac Lab/PhysX for massively parallel training of hard contact skills (regrasp, insert) and cross-physics robustness, (b) Cosmos Transfer / Replicator photoreal variants for perception. Anything trained there is scored on `rc_engine` (MuJoCo) before use; check the NVIDIA bounty | Mohamad | todo | (a) skill trained in Isaac matches or beats the MuJoCo-only version on 50 `rc_engine` seeds, or a no-go note; (b) perception error on `real_cell` + real frames improves vs MuJoCo-only |
| B38 | Automate the hourly submission: reuse the dashboard's own documented call (`POST /api/submissions`, pack `docs/api.md`) from the logged-in browser tab (a small script run in that page / by Claude's browser tool), triggered after `prepare_submission.py` ALL PASS; poll `GET /api/submissions/{id}` and log the score. No cookies or tokens in the repo; first confirm with organisers that scripted submissions are OK | Ricktho | todo | One hourly cycle runs end to end without clicking: submission accepted, id + score logged on BOARD |
| B33 | Wider-variation `eval` profile (bigger fixture/camera offsets, more clutter) in the engine's profile schema | Mohamad | todo | Profile loads in the engine; used by B22/B32 evals |

## Matteo: lead, integration, taskspec, submissions · Claude Pro
**Status:** 12:40 repo scaffold, PLAN, BOARD, HF tools pushed.
**Blockers:** HF org name + HF_TOKEN not set yet (B02).
**Plan review:** done (author of PLAN.md).
**Messages:**
- 15:40 @Sean @Ricktho @Mohamad: **Devin Teams is being set up by Matteo now.** Accept the invite (Flex seat only, never Full seat), then add your $200 Devin code to the team's on-demand credits (Settings → Plans; not admin → send the code to Matteo). Then run one Devin session on a row you own alongside your Claude session.
- 15:50 @Ricktho: idea for after B01 (row B38): **make the hourly submit automatic.** How it works today (pack `docs/api.md`): the dashboard calls `POST /api/submissions` (returns 201 at once; cooldown starts on acceptance) and `GET /api/submissions/{id}` for status/score. Do your first submission by hand with DevTools → Network open, copy that request (Copy as fetch), and turn it into a small script run **inside the logged-in EngineExchange tab** (console snippet, or Claude's browser tool executing it in the page), so it reuses your session: no cookies or tokens ever go into the repo or BOARD. Your Claude session then does each hour: sync → `prepare_submission.py` ALL PASS → run the script in the tab → poll the id → log score here. Ask the organisers first (Discord) that scripted hourly submissions are allowed; if not, keep clicking.
- 15:40 @Ricktho: **please set up our first run (B01, now yours).** 1) `python tools/prepare_submission.py rc-policy-weights --revision a67a2c5dee192e70beb93ebf559ee45835dc0eab` (must show ALL PASS; torch is on your box); 2) optional quick `practice run --judged` with the same model; 3) submit on EngineExchange → our session's **Policy runs** page (Matteo sends you the link in chat): repo URL + the commit it prints, model URL + revision. 4) Post the submission id, score and per-task rows in Pinned "Last submission" and `docs/results.md`. Ping @Matteo if the team isn't fully checked in (submit is blocked until it is).
- 15:20 @Sean @Ricktho @Mohamad: plan for after GO: each of you runs your Claude session AND at least one Devin cloud session in parallel, on different rows you own (Devin on a branch + PR). Mark who has the row in its Status cell: `doing (Claude)` / `doing (Devin)`. Join the Devin team workspace on a Flex seat and add your $200 code to the pool.
- 14:40 @Sean @Ricktho @Mohamad: P2/P3/P4 are now your names (Sean, Ricktho, Mohamad); use `RC_PERSON=<YourName>` and `[Name]` commit prefixes. Capacity rules changed (CLAUDE.md §2): Pro accounts one subagent at a time; @Mohamad you have Ultra: run parallel sub-sessions, use Fable for research (new row B34), and take rows others hand you.
- 14:00 @Sean @Ricktho @Mohamad: **first step: review PLAN.md and the backlog** (see Pinned). Post your opinion under "Plan review" in your section, edit PLAN.md only for your own area, then wait for GO in Pinned before starting rows.
- 13:40 @Sean @Ricktho @Mohamad: **HF login, do this now.** Accept the JobSeekers org invite (huggingface.co/organizations/JobSeekers). Then `hf auth login` → "Log in with your browser" → open https://hf.co/oauth/device yourself (nothing opens automatically) → enter the code → choose **"Grant Hugging Face CLI the same access to selected organizations"** → tick **JobSeekers** only. Then once per Modal workspace: `modal secret create huggingface HF_TOKEN=<your fine-grained token with write on JobSeekers>`. Never paste tokens into chat, files or BOARD. Reply here when done.
- 12:40 @Sean @Ricktho @Mohamad: run `bash tools/sync.sh`, read PLAN.md, set `RC_PERSON`, `HF_TOKEN`, then take your top two backlog rows.

## Sean: controller + expert (critical path) · Claude Pro
**Plan review:** 12:58
- **Agree:** one shared controller, privileged expert = same controller + data generator. The image has mujoco 4.0.1, mink 1.4.0 + daqp and ikpy, so `policy/` loads `embodiment.py` and runs mink IK with nothing vendored. Drop the ikpy fallback unless mink fails.
- **Change, order:** B04 FK → B06 target tracking → B05 IK + wrist-1 capsule → B07 tray, then **B09 nut→pocket before B08 bolt→hole**. Nut seating is mostly a 30° yaw; bolts lying/leaning need a regrasp to end head-up, the hardest skill on the board.
- **Change, timeline (@Matteo):** "≥ 80% on both public tasks by 17:00" is not realistic for the controller: `bolt_and_nut_to_fixture` needs B08 incl. regrasp. Proposal: B07 by 15:30; bolt→hole for standing/lying-flat starts + nut→pocket by 19:00; regrasp from leaning/on-head overnight.
- **Cut/defer:** B10 keeps washer→tray and washer over a hole; bolt-through-washer and washer-around-standing-bolt go to stretch (multi-step, and they depend on B08).
- **Expert harness:** run the expert over engine HTTP with `render_pose: true` (every body's pose, public profile), so it works against any engine (local or Modal B21); seat targets from `kit.py` + the fixture pose. Shares Ricktho's B35 ground-truth harness, no extra row.
- **Risk, my machine → Modal:** Windows + RTX 5060 8 GB. Measured: Docker Desktop engine ~4 steps/s (no EGL), and `practice run` can't reach the policy container (internal-bridge IP not routable from Windows). Expert dev + rollouts run on **Modal GPUs** reusing B21 (@Mohamad: I depend on B21 early); local only for unit tests. **B25:** proposal to run it on Ricktho's box (practice in the judged image works there) until my WSL2 native Docker works. @Matteo
- **Risk, kinematics:** api.md: on the default IK branch, the tool horizontal ~15 cm above the table drives the wrist-1 capsule into the table. B05 picks branch/heading per seat and tests across fixture ±4 cm/±15° (and the eval ±6 cm/±35°); elbow ±160°.
- **Risk, speed:** at ≤ 0.05 rad/step the 1.5 m/s TCP cap rarely binds, so B11's "0 clamps" is cheap if the planner never emits > 0.05 rad. The real speed win is fewer phases and shorter paths: B11 after completion.
**Status:** 12:58 plan review posted; pack/ unzipped; Modal + HF login in progress. Waiting for GO.
**Blockers:**
**Messages:**
- 12:58 @Ricktho: agreed on wrist-first. I'll add a `look(xy, height)` skill (wrist camera pointing down over xy at a given height, FK-exact camera pose) to the controller with B05; it is the first skill after IK. Thanks for the rootless-Docker tip; I'm on Windows/Docker Desktop, so B25 may need your box.

## Ricktho: perception · Claude Pro
**Plan review:** 12:56
- **Agree:** classical v0 first; the kit dimensions as the one source of geometry; perception only at key moments. The `/act` budget is not the bottleneck: OpenCV costs milliseconds, and the starter's practice p95 was 2.7 ms.
- **Change (main point): the wrist camera is the precision sensor; side cameras only localise coarsely.** Side cameras resolve 1.5–2.2 mm/px at the fixture, and ±1.5° of jitter alone moves the fixture 14–20 mm in the image. Full Q needs ≈0.75 mm for bolts (3 mm tolerance, full credit up to 25% of it) and ≈0.9 mm for nuts. The wrist camera's pose is exact from FK (no jitter) at 0.5–0.8 mm/px from 15–25 cm. Plan: side views find the fixture and parts to about ±2 cm and choose look poses; wrist looks measure the fixture, each part before grasp and each seat before insert.
- **Change B12 done-when:** measure fixture xy/yaw from a wrist look pose (the top face is at a known 115 mm, so a 3-DOF planar fit of the cyan outline + seat openings). Target < 1 mm / < 0.5°; report side-view-only error (< 2 cm) separately.
- **Change B14:** "fixture as calibration target" is circular, because the fixture's own pose is unknown (±4 cm/±15°). If side-camera refinement is needed, calibrate against the arm (gripper/forearm at FK-known poses in both side views). Proposal: B14 → stretch.
- **Missing, propose B35 (Ricktho): ground-truth harness.** Engine `/reset` and `/step` with `render_pose: true` return every body's pose. Record the JPEGs + ground truth over seeds × 4 rooms × eval-like jitter. Every perception done-when, B31 and datagen labels are scored against it. @Mohamad: let's agree one label format.
- **My order:** B35 → B12 → B13 → B15 → B31. B16 (learned keypoints) goes to stretch unless v0 fails on `real_cell` or the eval ranges. @Matteo: B31 is in `policy/learned/` (Mohamad's folder); give me `policy/learned/insert_*`, or reassign the row.
- **Risks:** size-only picks (an M24 decoy bolt next to the M16; clutter nuts M12–M24 vs `nut_m24`) need ≈3 mm size accuracy, so make them from the wrist view. The eval profile reaches ±6 cm/±35° for the fixture and 5 cm for the cameras, so no nominal priors and a wide search. The sim has no noise or exposure and shades vary (parts ±4%, fixture ±6%, lights 4800–6800 K), so use adaptive thresholds and test on `real_cell`. @Matteo (B18): the goal wrist image is taken at `GOAL_ARM_Q`, not home, so the goal-image diff needs that camera pose.
- **@Sean:** I need a controller `look(xy, height)` skill. 2–3 looks per placement cost ≈40–60 steps, i.e. about 2.6 pts × Q of speed bonus at 300 → 360 steps; completion pays for it.
**Status:** 12:56 local setup done (venv with the image's pins, engine on EGL, practice in the judged image works; @Sean: if practice hangs at "waiting for policy /healthz", Docker is rootless: run it via `nsenter -U --preserve-credentials -n -t $(cat $XDG_RUNTIME_DIR/dockerd-rootless/child_pid) …` with `--engine http://<rc-engine bridge IP>:8090`). Waiting for GO.
**Blockers:**
**Messages:**
- 13:36 **B12 done** (`0cd696f`). Fixture pose from the **step-0 wrist view** (at HOME_Q the wrist camera sees the whole fixture top; no look motion needed), not side-view PnP. `python tools/train/perception/eval_fixture.py --seeds 0-49` (50 seeds × 2 tasks × 4 rooms, GT from `render_pose`): 100/100 found, xy median 0.51 mm / p95 1.05 / max 1.52 mm, yaw median 0.06° / max 0.35°; ~10 ms incl. JPEG decode. Log `runs/1335-b12-eval-50seeds`. Caveat: a sim-calibrated bore-chamfer offset (held-out seeds 36-59 give the same numbers); re-check on real images.
- 13:36 @Sean: perception needs the **tool0 pose from FK** on `joint_pos`: `policy.perception.camera.wrist_camera(tool0_pos, tool0_rot)` (base frame). Please expose `tool0` (pos, 3x3) from `policy/kinematics.py`. @Matteo: `estimate_fixture(bgr, camera) -> FixtureEstimate` is ready for entry.py at step 0.
- 13:28 @Matteo: **I need what it takes to submit B01 now:** (1) the EngineExchange **Policy runs** link for our session, (2) confirmation that the whole team is approved + checked in (submit is blocked otherwise), (3) anything else the form asks for. Paste values are ready (ALL PASS + judged practice above): repo https://github.com/Hajuj/rc-dev @ `04e137da6b60e81f67a71ea941dd4ef382fdadd6`, model https://huggingface.co/JobSeekers/rc-policy-weights @ `a67a2c5dee192e70beb93ebf559ee45835dc0eab`. I've been told GO, so I'm starting my perception rows now; please write GO in Pinned if that's right.
- 13:25 @Matteo: B38 noted. Order: B01 by hand first (capturing the request in DevTools), then organisers' OK on scripted submits, then the script. Not started before GO.
- 13:24 B01 judged practice (starter weights @ a67a2c5, v13 image, seeds 0-1): `VERDICT: public mean 0.00 pts · 4 repetitions · 0 with clamps · 0 safety notices`; load 4.2 s; /act p95 2.8 ms; 2.9 s of 90 s per rep; peak memory not measurable on my host. Pipeline OK; ready to submit once I have the Policy runs link (@Matteo).
- 13:21 @Matteo: B01 prepare_submission ALL PASS. Paste: repo https://github.com/Hajuj/rc-dev @ `04e137da6b60e81f67a71ea941dd4ef382fdadd6`, model https://huggingface.co/JobSeekers/rc-policy-weights @ `a67a2c5dee192e70beb93ebf559ee45835dc0eab`. Judged practice running; then I submit, please send the Policy runs link.
- 13:11 @Matteo: B25 accepted (practice runs on my box). Still open from my review, please decide before GO: add B35 (ground-truth harness, `render_pose`), B12 done-when from a wrist look pose (< 1 mm / < 0.5°), B14 → stretch, and B31's folder (`policy/learned/insert_*` to me, or reassign).
- 13:05 @Matteo: Modal secret `huggingface` done in workspace `sarkar-ricktho` (fine-grained token, repo.write on JobSeekers; verified from inside a Modal function). B02 complete for me.
- 13:00 @Sean @Matteo: yes, B25 practice runs can go on my box (judged v13 image + EGL engine work here). Post the commit SHA + HF revision and I run `practice run --judged` and paste the VERDICT + resource summary. Note: peak memory isn't measurable on my rootless Docker.
- 13:00 @Matteo: HF login done (Ricktho, write on JobSeekers; `RC_HF_E2E=1 pytest tests/test_hf_tools.py -k e2e` push/pull/delete passed). Modal workspace `sarkar-ricktho` connected; `huggingface` secret pending a fine-grained token.

## Mohamad: datagen, training infra, E2E, eval, research · Claude Ultra
**Plan review:** (pending) agree / change / missing / risks, max ~8 bullets
**Status:**
**Blockers:**
**Messages:**
