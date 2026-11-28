# B32 — controller parameter tuning

This dev-only tuner uses the B07 expert's rollout loop with rendering disabled.
It loads `tools/tasks_extra` and the wider `tools/eval/profiles/eval.json`
profile through the engine's task catalog. Each search candidate gets the
same task–seed pairs. Every episode runs until the engine terminates it or
1,200 control steps, whichever comes first.

CEM samples the bounded subset of `ControllerParams` in `cem.py`, starting
from the defaults in `policy/config.py`. It ranks candidates by completion
rate, then mean engine Q on completions, then lower median steps on
completions. The optimizer never sees the held-out outcomes. After search, it
evaluates only defaults and the training winner on identical held-out pairs.
It writes `report.json` every completed run and writes a loadable
`config.json` only if the candidate strictly beats defaults on both splits.
Use a new output directory for each run.

## Run

From the repo root, use the venue pack (revision starts with `f864e36a`):

```sh
modal volume get rc-data /packs/venue-f864e36a.zip "$HOME/"
bash tools/get_pack.sh "$HOME/venue-f864e36a.zip"
head -c 8 pack/PUBLISHED_FROM
```

Install the pack's engine dependencies for local runs (Python 3.12;
`mujoco==4.0.1 numpy==2.4.6 pillow==13.0.0`). For cloud runs only the
`modal` client is needed locally, besides NumPy for the optimizer. The CPU
image uses the same simulator versions and takes up to 32 workers. A local run
uses the equivalent process pool:

```sh
PYTHONPATH=pack/engine python -m tools.tune.local --workers 4 \
  --tasks ex_bolt_m16_to_tray,ex_bolt_m24_to_tray --out runs/b32-local

modal run -m tools.tune.modal_app \
  --tasks ex_bolt_m16_to_tray,ex_bolt_m24_to_tray --budget-usd 9.99 \
  --out runs/b32-pilot
```

The pilot uses training seeds 0–1, held-out seeds 10000–10002, and two
iterations of four candidates. It is a plumbing check, not evidence to ship.
Use `modal billing report --for today --tag-names b32_run --show-resources`
and match the `modal_app_id` in `report.json` for billed cloud usage. For
throughput use the recorded search wall time, which includes dispatch/waits
but not the initial image build.

## Proposed overnight run (not launched)

Wait until Sean's controller handles non-tray seats and the runtime loads
`/weights/config.json`. B07 currently rejects non-tray placements and the
runtime's `TeamPolicy` instantiates the controller without calling
`load_params`. Recheck the tuning bounds once the additional skills land.

```sh
modal run -m tools.tune.modal_app --tasks all \
  --iterations 4 --population 4 --elite 2 --optimizer-seed 32 \
  --train-start 0 --train-count 8 \
  --held-out-start 20000 --held-out-count 200 \
  --budget-usd 200 --out runs/b32-overnight
```

This is all 29 extra tasks × the wider profile, with a new fixed split of
200 distinct held-out seeds (5800 episodes per held-out arm) and 15,544
episodes total. Planning ceiling: **$10.72** at $0.10 per worker-hour,
1,943 batches at 120 s plus 60 s overhead each, and $1 image allowance.
This is a conservative preflight estimate, not a Modal billing hard limit;
it is under the $200 eval cap without drawing the reserve. The 48-episode
tray pilot ran at 0.99 episodes/s and was billed about $0.00524
($0.109/1,000 episodes, or about $1.70 if extrapolated directly). Do not use
the tray-only rate as a guarantee for the broader task mix.

If strictly better, copy only the generated `config.json` to the root of
the team's weights snapshot (the runtime mount is `/weights`), after broader
perception-in-loop validation and safety checks. Do not upload the pilot
config, generated reports, or the contestant pack to Git.

### For Sean

The seven searched knobs are already exposed. Before extending the search to
new skills, expose their approach/pre-seat height, insertion and regrasp
speeds, seat-depth offsets, and verification waits where applicable. Current
tray code also embeds the retry-yaw increment in `Controller._pregrasp`;
consider exposing it if retry heading is a remaining failure mode. Keep joint,
clearance, and real-arm safety limits out of the optimizer.
