# tools/eval (owner: Mohamad)

Engine + policy evals: public tasks + `tools/tasks_extra` seeds, default rooms, `real_cell` and our wider `eval`
profile. Every run prints the AGENTS.md report table (completion, mean points, mean Q, median steps, limiting
measurements, clamped reps, `/act` p95, max `/act` seconds per rep), saves `runs/<HHMM>-<label>/episodes.json` +
`report.md`, and `--record` appends a row to `docs/results.md`. Never cherry-pick seeds. Team cap $200.

| file | what |
|---|---|
| `run_eval.py` | one engine + our policy (`python -m rc_sdk`) through the pack's runner in judged mode (60 s `/act` budget) |
| `modal_eval.py` | the same on Modal, sharded: one L4 container per shard of (task, seed), N engine + policy pairs each |
| `modal_engine.py` | B21: engine image, `EngineProcesses` (one engine per port), `bench`, `serve` (tunnel URLs) |
| `packs.py` | one `--task-packs` dir = `tools/tasks_extra/*.json` + `profiles/eval.json` (B33) |
| `shards.py` | task lists, seed specs, shards, judged-image package pins (no Modal; tested) |
| `gate.py` | pre-submit gate: candidate vs last submission on the same tasks/seeds/profiles, PASS / FAIL / INCONCLUSIVE |
| `feature_gate.py` | paired feature-selection comparisons for small changes: task-clustered bootstrap CIs, completion losses, Q/steps, safety; plus the screening/final seed plan |

## Pre-submit gate (run before every hourly submission)

```sh
MODAL_PROFILE=<you> python -m tools.eval.gate --baseline-commit <last submitted sha> \
    --baseline-revision <its model sha> --candidate-revision <model sha to submit> \
    [--candidate-commit HEAD] [--tasks default] [--seeds 0-2] [--profiles public,eval] [--gpus 40]
```

Seeds: `0-2` for hourly gates (the default), `0-4` only for decisions that matter. `--gpus` (default 40, the `hajuj`
workspace limit) is split evenly over the arms that launch: 20 each when only the candidate's public + eval run, 10
when all four do. Arms start a few seconds apart (Modal's app-create rate limit) and retry if refused.

Runs every (arm, profile) as one `modal_eval` run at once (~$0.007 per episode: 31 tasks × 3 seeds × 2 profiles
= 186 episodes per arm, ~$1.3 per arm), reusing any earlier complete run with the same commit, weights, pack, tasks,
seeds and profile (so the last submission's arm is usually free). PASS = strictly better on mean points, then
completion, mean Q on completions, fewer median steps, **and** no more protective stops and no more reps over the real
arm's force/momentum/power limits than the last submission (a safety regression is a FAIL whatever the points),
and no candidate rep at the 60 s `/act` budget. The report adds the paired task-bootstrap 95% CI of the points
difference (whole tasks are resampled because seeds of one task are correlated). Exit code 0 only on PASS. Report:
`runs/<HHMM>-gate/report.md`.
`--dry-run` prints which arms are cached and which would launch (with the GPU split), without starting anything.

## Feature selection for small changes

Use `feature_gate.py` to compare one fixed baseline with independent small changes and later combinations, without
treating a single high arena rank as proof:

```sh
python -m tools.eval.feature_gate seed-plan
python -m tools.eval.feature_gate compare \
    --baseline runs/<base>/episodes.json \
    --candidate shorter-relook=runs/<change>/episodes.json \
    --candidate combined=runs/<combined>/episodes.json
```

The default seed plan is screening 200-209 and final 300-319; `seed-plan` scans local `runs/` metadata and warns if those
seeds have already been used. Screening is for feature selection; final seeds are used once per finalist. The comparison
pairs `(task, seed, profile)`, bootstraps whole tasks, and reports points, completion, jointly completed Q/steps, gained
and lost completions, protective stops, force/momentum/power peaks, `/act` overruns and per-task rows. Evidence labels are
not submission approval: positive small effects still need the agreed final seeds, arena, public, contact and pre-submit
checks on the exact commit and weights.

Use runs with the same pack, runtime, room and step limit (both default or both the same explicit override).
With a saved task/seed plan, missing or unplanned episodes are reported even when both arms returned the
same partial subset. Policy failures and `/act` overruns in either arm block positive evidence.

## Modal (the default for real numbers)

```sh
MODAL_PROFILE=<you> modal run -m tools.eval.modal_eval --revision <model sha> \
    [--tasks default|public|extra|a,b] [--seeds 0-3] [--profile public|eval] [--room real_cell] \
    [--pairs 4] [--shard-size 8] [--label nightly] [--record] [--note "..."]
```

- Policy = this working tree (`policy/`, `rc_sdk/`, `manifest.json`) on the judged image's package versions (pins
  read from `pack/runtime/locks/requirements.amd64.txt`); weights pulled from HF like the judged `/weights` mount
  (default repo `<HF_ORG>/rc-policy-weights`). `RC_EVAL_COMMIT=<sha> modal run ...` scores that commit's
  `policy/` + `rc_sdk/` + `manifest.json` instead (e.g. the last submission, for a pre-submit comparison); the
  harness code in `tools/` is always this checkout.
- `--tasks default` = the 2 public tasks + every tasks_extra task. `--room real_cell` is B27; not with `--profile eval`.
- Each container: `--pairs` engines + policy servers (the engine runs one episode at a time; the policy keeps one
  episode's state). `RC_EVAL_MAX_CONTAINERS` (default 10) caps containers (1 GPU each); raise it per run (e.g.
  `RC_EVAL_MAX_CONTAINERS=20 modal run ...`) within the workspace's 40-GPU limit, not as a new default.
  `RC_EVAL_GPUS` sets the GPU fallback order (default L4,A10G,L40S); `RC_ENGINE_GPU=none` runs on CPU.
- Infra errors (a shard or task group that crashed) are listed at the end and noted in the ledger row; they never
  count as failures in the table.
- `--budget-usd` (default 5) refuses a launch whose planned cost is over it: episodes × $0.008 (measured) × 1.5 margin,
  i.e. ~$0.012 per episode. Register anything above the default on BOARD first.
- Each episode row keeps the engine's `protective_stop` {limit, value, step} (pack `a4979fcf`+); the table's
  "ended by" column shows e.g. `protective_stop:speed:tcp ×3`.
- L4s can queue 10-13 min before the first container starts.

## Local

```sh
uv run --no-project --python 3.12 --with httpx==0.28.1 --with safetensors --with torch --with numpy \
    python -m tools.eval.run_eval --engine http://127.0.0.1:8091 --start-policy --weights <dir> \
    --tasks bolt_to_tray,ex_nut_m24_to_pocket --seeds 0-3 [--profile eval | --room real_cell] [--record]
```

Native engine: `cd pack/engine && MUJOCO_GL=cgl .venv/bin/python -m rc_engine --port 8091 --task-packs <dir from
python -m tools.eval.packs>`.

For comparable local artifacts, start the engine from the same contestant pack with matching task assets and
settings, add `--with huggingface_hub` to the `uv run` command, and replace `--weights <dir>` with
`--weights-ref OWNER/REPO@<40-character SHA>`. The evaluator snapshots the clean checkout's policy, SDK and
manifest at the recorded commit, pulls the immutable weights, and starts that policy on its own loopback port.
It records a native-runtime fingerprint from the evaluator's Python/platform/packages and the engine's `/readyz`
build. Compare local runs against the same native setup, not against Modal images. Existing
arbitrary `--weights <dir>` or external `--policy URL` smoke runs lack verifiable policy provenance and are not
feature-gate inputs.

Peak memory is not measured by either path: the judged-image check before every submission is the pack's practice
tool (`pack/contestants/PRACTICE.md`, B25).
