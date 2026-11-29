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
and no candidate rep at the 60 s `/act` budget. The report adds the paired bootstrap 95% CI of the points difference. Exit code 0 only on PASS. Report: `runs/<HHMM>-gate/report.md`.
`--dry-run` prints which arms are cached and which would launch (with the GPU split), without starting anything.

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

Peak memory is not measured by either path: the judged-image check before every submission is the pack's practice
tool (`pack/contestants/PRACTICE.md`, B25).

## Contact loads (real-arm check, docs/REAL_ARM_READINESS.md R3)

The engine's TCP-force peak is the net force on the gripper, so a pad pressing on a bolt head or a fingertip pushed into
the table by the grip does not show in it. `contact_probe.py` starts the unmodified engine with a wrapper that reads
MuJoCo's contact list every substep and adds per-rep peaks (control-step means, like the engine's own peaks) to
`info.safety_peaks`; `run_eval.py` keeps them per episode as `contact_peaks`; `contact_gate.py` checks them against
`contact_limits.json` (50 N on a bolt head, 50 N and 1 mm gripper on table; `pad_part_force_n`, the grip itself, and
`finger_part_force_n`, a finger link pressing on a part, are report-only until a run shows what normal looks like).

```sh
RC_CONTACT_PROBE=1 RC_EVAL_COMMIT=<sha> modal run -m tools.eval.modal_eval --revision <model sha> \
    --tasks public --seeds 0-49 --room real_cell --label contact-<name>
python -m tools.eval.contact_gate runs/<HHMM>-contact-<name>     # exit 0 PASS, 1 FAIL, 2 no contact data
```

Before a sweep, and after every pack update: `python -m tools.eval.contact_selfcheck` (seconds, CPU, no rendering). It
closes the gripper on a bolt head and lowers it onto the table in the pack's own engine and must end `ALL PASS`. On
the public pack `8eda78f` it reads 50.6 N on the head while `tcp_force_n` reads 2.1 N, and 73.8 N / 0.58 mm on the
table. So a full-force grip on a head sits at the 50 N limit, and the 1 mm depth limit is only reached far above
50 N (contacts are soft): the force limits do the work.

Local engine: `cd pack/engine && MUJOCO_GL=cgl .venv/bin/python <repo>/tools/eval/contact_probe.py --task-packs <dir>`.
`python -m tools.eval.arena gate <name>` runs the same check as `contact_loads` (SKIP when the suite ran without the
probe; `RC_CONTACT_GATE=warn` reports without failing). `RC_SAFETY_STOP` and `RC_CONTACT_PROBE` set where `modal run`
is typed now reach the engines in the container.
