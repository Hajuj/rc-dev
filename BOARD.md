# BOARD: the one live file (read after every `tools/sync.sh`)

**IDs are first names.** Matteo is set; P2–P4 replace their placeholder with their name (section header, backlog Owner cells, Review status) in one commit. **Rules.** Edit only your own section plus backlog rows you own. Keep entries short and timestamped
(`HH:MM`, London). Never delete other people's text (strike it through: `~~old~~`). Messages to others go
inside **your own** section as `@P3: ...`. Status values: `todo`, `doing`, `blocked`, `review`, `done`.
New backlog rows: propose them in your section; Matteo adds them.

## Pinned
- **Best score:** none yet
- **Last submission:** none yet
- **PLAN REVIEW ROUND (before any backlog work):** each person's session reviews PLAN.md + the backlog and posts its opinion in its own section under "Plan review". Edits to PLAN.md: only the parts about your own area (sync first, small commit `[Pn] PLAN: ...`); cross-cutting changes are proposals in your section. Nobody starts backlog rows until Matteo writes **GO** here.
  - Review status: Matteo done · P2 pending · P3 pending · P4 pending
  - GO: not yet
- **Team priority now:** expert v0 solves `bolt_to_tray` with privileged state (B07); starter example submitted (B01)
- **HF publishes** (tools/hf_push.py appends here: time, repo, revision, what):
  - Sat 12:38 [Matteo] model `JobSeekers/rc-policy-weights` @ `a67a2c5dee192e70beb93ebf559ee45835dc0eab`: starter example weights (pipeline check, B01) (https://huggingface.co/JobSeekers/rc-policy-weights/tree/a67a2c5dee192e70beb93ebf559ee45835dc0eab)

## Decisions
- 12:14 [Mohamad] One public repo; the starter is the repo root; `policy/` is the runtime package (commit 508f27f).
- 12:40 [Matteo] Runtime folders live under `policy/` (`common/`, `controller/`, `perception/`, `taskspec/`); dev-only under `tools/` (`expert/`, `tasks_extra/`, `datagen/`, `train/`, `eval/`). `policy/` never imports `tools/`.
- 12:40 [Matteo] `pack/` is unzipped locally and git-ignored (83 MB would eat the 200 MB repo limit).
- 12:40 [Matteo] SimReady Hardware kit (projectsim, rev 827f45cd, CC-BY-4.0) is our single source of part geometry (`policy/common/kit.py`).
- 13:30 [Matteo] HF org `JobSeekers` replaces `mhagog`: everyone pushes with their own fine-grained token (write on JobSeekers). Submission model repo `JobSeekers/rc-policy-weights`; `mhagog/rc-policy-weights` left as is, unused.
- ~~13:05 [Matteo] HF namespace `mhagog` (user account); submission model repo `mhagog/rc-policy-weights` (public, ungated; e5810d5 holds the starter example weights).~~
- 14:20 [Matteo] Added learned insert correction (B31), overnight parameter tuning (B32) and a wider eval profile (B33); overnight compute = Modal + ≥ 2 team PCs.
- 12:40 [Matteo] HF_ORG lives only in `policy/common/config.py`; weights/datasets publish via `tools/hf_push.py`.

## Task backlog

| ID | Task | Owner | Status | Done when |
|---|---|---|---|---|
| B01 | Submit the starter example (example weights on HF) to prove the pipeline | Matteo | todo | Submission accepted on EngineExchange; score row in `docs/results.md` |
| B02 | Create HF org, set `HF_ORG`, everyone sets `HF_TOKEN` + Modal secret `huggingface` | Matteo | todo | `python tools/hf_push.py model <dummy> rc-dummy` works for every person; dummy deleted |
| B03 | `policy/common/` dataclasses + kit/fixture tables reviewed by P2/P3 | Matteo | review | P2 and P3 ack on BOARD; `pytest -q tests/test_common.py` passes |
| B04 | `policy/kinematics.py`: engine MuJoCo model (no visual meshes) + FK | P2 | todo | Test: FK matches engine `gripperframe` site < 0.1 mm on 100 random joint sets |
| B05 | mink IK with branch choice + wrist-1 capsule clearance check | P2 | todo | Test: IK round-trip < 1 mm; capsule above table for holes/pockets/tray poses across fixture ±4 cm/±15° |
| B06 | `policy/episode.py` + `policy/safety.py`: commanded-target tracking and action validation | P2 | todo | Test: reconstructs engine `target` over a recorded 300-step episode exactly; fuzzed actions always well-formed |
| B07 | Expert v0: `bolt_to_tray` (bolt + washer variants) with privileged state | P2 | todo | ≥ 8/10 public seeds complete in local engine; log in `runs/` |
| B08 | Expert: bolt into its hole head-up (incl. regrasp from lying/leaning/on-head) | P2 | todo | ≥ 80% on bolt→hole over 20 seeds of `tools/tasks_extra` covering all 3 bolts and all start states |
| B09 | Expert: nut into hex pocket with flats aligned (flat and on-edge starts) | P2 | todo | ≥ 80% on nut→pocket over 20 seeds, all 3 nuts |
| B10 | Expert: washer shapes (tray, over Ø35 hole, around a standing bolt) and bolt-through-washer | P2 | todo | ≥ 70% on each shape in tasks_extra |
| B11 | Controller speed pass: 16-step chunks, no clamps, TCP < 1.5 m/s | P2 | todo | Median steps on public tasks reported; 0 speed/step clamps in `practice` output |
| B12 | Perception v0: fixture pose from cyan segmentation + PnP in both side views | P3 | todo | Fixture xy error < 5 mm, yaw < 1° on 50 rendered seeds (ground truth from engine) |
| B13 | Perception v0: grey part detection, kind + size (kit dims), start state | P3 | todo | Correct kind/size on ≥ 95% of parts over 50 seeds; position error < 1 cm |
| B14 | Side-camera extrinsic refinement per episode (fixture as calibration target) | P3 | todo | Triangulated part error < 5 mm under ±1.5 cm/±1.5° jitter |
| B15 | Wrist-camera refinement before grasp and before insert | P3 | todo | Pre-insert lateral error < 2 mm on 30 seeds |
| B16 | Perception v1: keypoint/heatmap net trained on datagen renders | P3 | todo | Beats v0 on B13/B14 metrics on held-out rooms incl. `real_cell`; model pushed with hf_push |
| B17 | `policy/taskspec/` parser v0 over the closed grammar | Matteo | todo | All public instructions + ≥ 60 paraphrases in `tests/` parse to the right TaskSpec |
| B18 | Goal-image diff cross-check (which part ends in which seat) | Matteo | todo | Assigns the right seats on 30 recorded scenes; resolves ambiguous parses |
| B19 | `tools/tasks_extra/` pack: every part → seat shape, ordered + multi-part, clutter, paraphrases | Matteo | todo | Loads with `packs.py:load_packs`; ≥ 20 tasks; every kit part used; listed in its README |
| B20 | `tools/datagen/` Modal app: expert across seeds/rooms/tasks → LeRobot episodes + perception labels | P4 | todo | 100-episode smoke run lands on HF via hf_push; dataset card has SimReady CC-BY attribution |
| B21 | Engine on Modal (L4/T4, EGL) as a reusable image + function | P4 | todo | 1,200-step rep runs on Modal at ≥ 20 steps/s |
| B22 | `tools/eval/`: engine + policy on Modal; public + tasks_extra seeds; per-task table | P4 | todo | One command prints the AGENTS.md report table and appends to `docs/results.md` |
| B23 | E2E baseline (ACT or SmolVLA) on expert data + `w3joe/reality-check-dataset` v3.0 | P4 | todo | Trained checkpoint pushed via hf_push; eval numbers on public tasks in `docs/results.md` |
| B24 | `policy/entry.py` TeamPolicy integrating perception + taskspec + controller | Matteo | todo | selftest ALL PASS; `act()` never raises under fuzz tests; p95 measured |
| B25 | Practice run in the judged image (Docker) on public tasks, real model | P2 | todo | `VERDICT:` line + resource summary pasted in your section |
| B26 | Latency test: `act()` p95 with real-size JPEGs; load time | P3 | todo | `tests/test_latency.py`; p95 and load time on BOARD |
| B27 | `real_cell` room + wider-variation robustness sweep | P4 | todo | Completion on `--room real_cell` within 10 pts of default rooms, or failures listed |
| B28 | Optional FLUX 3 Action LoRA side bet (NATTEN flex-fna, KSI-030) | P4 | todo | Loads and acts in the v13 image within memory; go/no-go note on BOARD |
| B29 | Ask organisers: scripted controller on learned perception OK? | Matteo | todo | Answer recorded under Decisions |
| B30 | 3-minute judging explanation (Sun 13:00) | Matteo | todo | Script + 3 slides/visuals ready by Sun 12:00 |
| B31 | Learned insert correction: wrist-image net → residual xy/yaw near the seat (`policy/learned/`), trained on expert rollouts with injected perception error | P3 | todo | On 50 held-out seeds with ±5 mm/±5° injected error, insert success ≥ +15 pts vs no correction; weights pushed via hf_push; p95 < 30 ms |
| B32 | Overnight controller parameter tuning (CEM/BO) in `tools/tune/` on Modal + team PCs; P2 exposes params in `policy/config.py` | P4 | todo | Tuned params beat defaults on tasks_extra + wider variation (completion, then Q, then median steps) over ≥ 200 seeds; shipped as `/weights/config.json` |
| B33 | Wider-variation `eval` profile (bigger fixture/camera offsets, more clutter) in the engine's profile schema | P4 | todo | Profile loads in the engine; used by B22/B32 evals |

## Matteo: lead, integration, taskspec, submissions
**Status:** 12:40 repo scaffold, PLAN, BOARD, HF tools pushed.
**Blockers:** HF org name + HF_TOKEN not set yet (B02).
**Plan review:** done (author of PLAN.md).
**Messages:**
- 14:00 @P2 @P3 @P4: **first step: review PLAN.md and the backlog** (see Pinned). Post your opinion under "Plan review" in your section, edit PLAN.md only for your own area, then wait for GO in Pinned before starting rows.
- 13:40 @P2 @P3 @P4: **HF login, do this now.** Accept the JobSeekers org invite (huggingface.co/organizations/JobSeekers). Then `hf auth login` → "Log in with your browser" → open https://hf.co/oauth/device yourself (nothing opens automatically) → enter the code → choose **"Grant Hugging Face CLI the same access to selected organizations"** → tick **JobSeekers** only. Then once per Modal workspace: `modal secret create huggingface HF_TOKEN=<your fine-grained token with write on JobSeekers>`. Never paste tokens into chat, files or BOARD. Reply here when done.
- 12:40 @P2 @P3 @P4: run `bash tools/sync.sh`, read PLAN.md, set `RC_PERSON`, `HF_TOKEN`, then take your top two backlog rows.

## P2: controller + expert (critical path)
**Plan review:** (pending) agree / change / missing / risks, max ~8 bullets
**Status:**
**Blockers:**
**Messages:**

## P3: perception
**Plan review:** (pending) agree / change / missing / risks, max ~8 bullets
**Status:**
**Blockers:**
**Messages:**

## P4: datagen, training infra, E2E, eval
**Plan review:** (pending) agree / change / missing / risks, max ~8 bullets
**Status:**
**Blockers:**
**Messages:**
