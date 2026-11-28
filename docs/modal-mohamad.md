# Devin's Modal jobs on Mohamad's workspace (`hajuj`)

From 28 Nov 17:30, **Devin launches its Modal jobs in Mohamad's workspace `hajuj`**, not the team workspace
`matteo-marelli122`. The team workspace stays for Matteo, Sean and Ricktho. The orchestrator, arena and BOARD process
don't change.

## How the workspace is chosen

Nothing in the repo hardcodes a workspace. Modal's own environment selects it:

| Who | How | Workspace |
|---|---|---|
| Matteo, Sean, Ricktho (unchanged) | their active `~/.modal.toml` profile or `MODAL_PROFILE` | their own / team |
| Mohamad's laptop | `MODAL_PROFILE=hajuj` (the active profile) | `hajuj` |
| **Devin** | `bash tools/modal_mohamad.sh <cmd>` (maps `MODAL_TOKEN_*_MOHAMAD` of the `devin` service user) | `hajuj` |

`MODAL_TOKEN_*` take precedence over any profile, so a command run through the wrapper bills `hajuj` whatever
else is configured. If the variables are unset, behaviour is exactly as before.

## Devin secret settings (Devin → Settings → Secrets)

Mohamad's token is stored with a `_MOHAMAD` suffix, so it never replaces the team workspace's `MODAL_TOKEN_*`:

| Name | Value |
|---|---|
| `MODAL_TOKEN_ID_MOHAMAD` | token id of the `hajuj` service user `devin` |
| `MODAL_TOKEN_SECRET_MOHAMAD` | its secret (never in chat, the repo, logs or BOARD.md) |

**Every Modal command Devin runs for Mohamad's lanes goes through the wrapper**, which maps `MODAL_*_MOHAMAD` /
`RC_*_MOHAMAD` to the plain names for that one command and defaults `RC_MODAL_WORKSPACE=hajuj`,
`RC_MODAL_MAX_GPUS=40`, `RC_PERSON=Devin`:

```bash
bash tools/modal_mohamad.sh modal volume list        # check: must list rc-act and rc-goal-data (hajuj only)
bash tools/modal_mohamad.sh modal run -m tools.eval.modal_engine::bench
bash tools/modal_mohamad.sh python -m tools.eval.arena eval NAME
```

A plain `modal ...` without the wrapper still bills the team workspace. Secrets reach new sessions only.

## Concurrency: `RC_MODAL_MAX_GPUS`

`tools/run_meta.max_gpus(default)` returns `RC_MODAL_MAX_GPUS` if set, else the tool's previous default:

| Tool | Knob | Default unset |
|---|---|---|
| `tools/eval/modal_eval.py` | `max_containers` of `eval_shard` (`RC_EVAL_MAX_CONTAINERS` still wins per arm) | 10 |
| `tools/eval/gate.py` | `--gpus` default (split across arms) | 40 |
| `tools/eval/arena.py` | `eval` / `cycle --gpus` default | 20 |
| `tools/eval/modal_engine.py` | `bench_remote` `max_containers` (`fanout --containers N`) | 40 |
| `tools/datagen/modal_app.py` | `capture` / `scan_*` `max_containers` | 4 / 20 |

New Modal apps (including Devin's PRs #10 and #14): use `max_containers=max_gpus(<old default>)` and
`modal.App(name, tags=app_tags(name))` from `tools.run_meta`. Then `modal billing report --tag-names person,run`
splits the spend by person and run.

**Cap: at most 40 GPUs running at once in `hajuj`**, summed over every Devin session and Mohamad's own jobs.
Mohamad's lanes (arena, ACT, scene reader) also run there, so register each job in the BOARD Modal registry with its
GPU count first.

## Budget

- `hajuj` total for Devin jobs: **$250**. Any single job planned over **$40**: ask Mohamad on BOARD.md first.
- Every run logs `runs/<HHMM>-<name>/meta.json` (person, workspace, GPUs, wall time, estimated $) and one row in
  `runs/SPEND.md` (`tools/run_meta.record_run`). `runs/` is git-ignored, so post each job's total in the Devin
  section of BOARD.md.
- Actual spend (billing lags a few minutes): `modal billing report --for today -r h --tag-names person,run`.

## Kill switch

Devin stops only the apps it launched (note each `ap-...` id in the BOARD registry row):

```bash
modal app stop ap-XXXXXXXX
```

Emergency stop of every running `rc-*` app in `hajuj` (**Mohamad only**: it also stops his ACT and scene-reader lanes):

```bash
modal app list --json | python3 -c "import json,sys,subprocess as s;[s.run(['modal','app','stop',a['app_id']]) for a in json.load(sys.stdin) if a['state']!='stopped' and a['description'].startswith('rc-')]"
```

Mohamad can revoke Devin's access at once with `modal workspace service-users delete devin`.

## Secrets and volumes in `hajuj`

| Name | Kind | Status |
|---|---|---|
| `huggingface` | secret (`HF_TOKEN`) | present; **write** access to JobSeekers checked 28 Nov 17:30 (a read-only token caused B20's 403) |
| `rc-out` | volume | `create_if_missing` in `tools/modal_common.py` |
| `rc-judged-image-weights`, `rc-act`, `rc-act-hf-stage`, `rc-goal-data` | volumes | present |
| `rc-data` | volume | create it (PR #14 mounts it without `create_if_missing`); venue/practice pack zips go under `/packs/` |

## Verified (28 Nov, `hajuj`)

| Run | Result | Wall | Est. $ |
|---|---|---|---|
| `modal run -m tools.eval.modal_engine::bench` | NVIDIA L4, `MUJOCO_GL=egl`, renderer `NVIDIA L4/PCIe/SSE2` (not OSMesa), 43.4 steps/s | 42 s | 0.01 |
| `fanout --containers 8` with only L4 | 8/8 EGL, ~41 steps/s, but Modal gave **one** L4 container and ran the 8 one after another | 722 s | 0.09 |
| `RC_ENGINE_GPUS=L4,A10G,L40S fanout --containers 8` | **8 distinct A10 containers in parallel**, all EGL, 57-60 steps/s each | 30 s | 0.08 |

L4s are scarce: give every fan-out a GPU fallback list (`modal_eval` already uses `L4,A10G,L40S`).
`hajuj`'s `huggingface` secret has write access to JobSeekers (`push_act_demos::check_token`: ok).
