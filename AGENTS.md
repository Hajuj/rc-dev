# AGENTS.md — rules for every coding agent in this repo (Codex reads this; CLAUDE.md imports it)

We compete in AI Engine's Reality Check hackathon (London, 28–29 Nov 2026). The output of this repo is a **public GitHub repo with Python source** (a copy of the contestant pack's `starter/`) plus one **public, ungated Hugging Face model repo** holding everything the policy loads. Judging runs it offline in the image `ghcr.io/lucasucal/rc-policy:v13` on an RTX PRO 6000 (amd64). Submissions close **Sunday 12:30 London**; one accepted submission per hour.

**Read first:** the contestant pack's own `AGENTS.md`, `docs/api.md`, `contestants/RULES.md`, `contestants/SUBMIT.md` and `contestants/KNOWN-ISSUES.md` (`github.com/lucasucal/reality-check-contestants`, unzipped locally at `pack/`, git-ignored), then `docs/BRIEF.md` if present (the team brief; it may live only in the Claude project). If anything here conflicts with the pack, the pack wins; flag it in your report.

## What matters (scoring)
1. **Completion on hidden tasks** (75% of the total; completed = 70+ points, not completed < 15). Never special-case public part IDs, spawn regions, seeds, phrasings or the fixture's nominal pose.
2. **Precision** (mm tolerances; Q multiplies the speed bonus), then **speed** (+10 points per halving of steps).
3. **Real-arm safety:** the best sim submission runs on the real arm unchanged.

## Repo layout (one public repo; its root is what the judge mounts at `/submission`)
```
manifest.json           {"contract": "v0", "schema_version": 3, "entry_point": "policy.entry:TeamPolicy"} (starts as the example)
policy/                 RUNTIME. Clean, typed, tested. One purpose per module.
  entry.py                rc_sdk Policy subclass: load() and act() only; delegates
  episode.py              per-episode state; commanded-target tracking from HOME_Q; reset on new episode_id
  kinematics.py           the simulator's MuJoCo model (from engine/rc_engine/embodiment.py; drop visual meshes, ~15 MB otherwise, or load the model files from /weights) + mink IK, FK from joint_pos, collision primitives, speed limits
  safety.py               clamp, finite check, joint and elbow limits, chunk validation
  common/                 shared dataclasses (SceneEstimate, TaskSpec), kit + fixture dimensions, team config (HF_ORG). Imported by policy/ and tools/
  perception/             detection, triangulation with cell.json cameras, per-episode extrinsic refinement, part kind/size/start state → SceneEstimate
  taskspec/               instruction parser (closed grammar), goal-image diff, reconciliation → TaskSpec [(part, seat, pose, order)]
  controller/             state machine + skills: pick (by start state), reorient, insert, seat_nut, washer_place, tray_drop, retreat; each with a verify step
  learned/                FLUX 3 Action (or other model) wrapper: loads from /weights, outputs joint deltas through safety.py
  config.py               every tunable in one place (optimised skill parameters load from /weights/config.json)
rc_sdk/  scripts/  examples/   from the starter (selftest.py, sample_obs). Keep them
tools/                  dev only: expert/, tasks_extra/, datagen/, train/, eval/, Modal jobs, hf_push/hf_pull/prepare_submission, sync.sh. Never imported by policy/
tests/                  pytest; fast
PLAN.md  BOARD.md        strategy and the live team board (read first)
docs/                   API.md, ARCHITECTURE.md, results.md (append-only ledger), decisions.md (one line per decision)
pack/  runs/  data/  weights/  git-ignored
```
The repo is **public**, and the whole repo is what gets submitted and checked (200 MB, 2,000 files, 20 MB per file; no native binaries, archives or symlinks anywhere). So never commit weights, datasets, logs, tokens or `.env` files. `tools/` may be quick and scrappy, but must never break those limits. The official contestant pack is unzipped at `pack/` (git-ignored, never edited). Code in `policy/` must be clean, because it runs on the real arm.

## Hard runtime rules (`policy/`)
- Python only, using the image's packages (`runtime/locks/requirements.amd64.txt`). Nothing is installed; vendor pure-Python code under `policy/`. No `.so`, archives, symlinks or flash-attn (use SDPA).
- Offline: load everything by path from `RC_WEIGHTS_DIR` (`/weights`), including nested hub ids in configs. Write only to `/scratch`.
- `act()` never raises. It always returns a well-formed `joint_delta` (6 finite values, `type`/`values`/`gripper` only) or an `action_chunk` of 1–16 (`type`/`actions`/optional `chunk_len` only). On any internal error, log it with `flush=True` and return a hold (zeros, last gripper target).
- Track the commanded target exactly: start at `HOME_Q = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]` (pack `docs/api.md` and `engine/rc_engine/embodiment.py`; the old cell's values are wrong); add each applied increment after the same clamps the runner applies (±0.05 rad per step, ±2π, elbow ±2.792526803190927). Plan deltas against this target, never against `joint_pos`. Keep TCP and elbow speed under 1.5 m/s so the sum stays exact.
- Use `joint_pos` plus the embedded MuJoCo model for FK. Treat `ee_pos`/`ee_quat` only as a cross-check (the real runner's palm frame differs).
- Budget: 90 s of cumulative `/act` time per 1,200-step repetition. Heavy perception runs at a few key moments (episode start, pre-grasp, pre-place); free-space motion goes in chunks of up to 16. Measure p95.
- Load plus warmup counts 6 times per judged run (restart per task). Warm up in `load()`. Keep peak CPU + GPU memory under the dashboard limit (going over fails the whole run).
- Branching on `task_id` is allowed; trying to learn hidden task contents is not.

## Required tests (`pytest -q`, fast)
- Contract: well-formed replies under fuzzed observations (bad JPEG, missing view, extreme proprio), repeated `(episode_id, step)` returns the identical action, new `episode_id` resets state.
- Target tracking: reconstructs the engine's commanded target over a recorded episode (compare with an engine snapshot's `target`).
- Kinematics: FK of the embedded model matches the engine's `gripperframe` site for random joints; IK round-trip error < 1 mm; the chosen IK branch keeps the wrist-1 capsule above the table.
- Grounding: every public instruction plus our paraphrase set parses to the right program; the goal-diff assigns the right seats on recorded scenes.
- Latency: `act()` p95 with real-size JPEGs; load time.

## Evaluation discipline
- Report task list, pack, variation profile, seeds, N, completion rate, mean Q, median steps, the limiting measurements, clamps, `/act` p95 and peak memory. Never cherry-pick seeds. Append a row to `docs/results.md`.
- Before claiming an improvement, run the proxy pack and wider-variation profile, not only the public tasks.

## Style
- Clear names, small functions, type hints, one purpose per module. Comments only for the *why*. No magic numbers outside `config.py`.
- No new dependency outside the image. Never commit weights, datasets or tokens.

## How to work
- Stay inside the files your spec says you own; propose changes elsewhere in your report.
- Run the tests and the spec's acceptance command before reporting.
- If something fails twice, stop and diagnose (logs, saved frames, a rollout video) before a third attempt.

## Report format (end every task with this)
```
DONE / PARTIAL / BLOCKED
Changed: <files>
Verified by: <commands + key numbers>
Eval: <table or "n/a">
Risks for hidden tasks / precision / real arm / budgets: <bullets>
Next suggested step: <one line>
```
