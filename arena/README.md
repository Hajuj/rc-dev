# Arena: evaluate → select → submit (owner: Mohamad)

One pipeline and one leaderboard for every policy the team might submit: scripted hybrid, ACT, goal reader,
tuned configs, anything. Keep no separate leaderboards; register a candidate here instead.
Code: `tools/eval/arena.py` (wraps `tools.eval.modal_eval` and the gate's run cache). Leaderboard:
[`ARCH_LEADERBOARD.md`](ARCH_LEADERBOARD.md) (generated; never edit by hand).

## Register a candidate

One file per candidate, `arena/candidates/<name>.yaml`, flat `key: value` lines (no nesting). Commit it to `main`
(BOARD-style small commit `[Name] arena: register <name>`) or open a PR. Or let the tool write it:

```sh
python -m tools.eval.arena register --name act-v1 --owner Mohamad --branch arch/act \
    --weights-repo JobSeekers/rc-act-v1 --revision <hf sha or branch> --notes "ACT on 2k demos"
```

| key | meaning |
|---|---|
| `name` | lowercase `[a-z0-9._-]`, equal to the file name |
| `owner` | first name (or Devin) |
| `branch`, `sha` | the git commit to score; it must be pushed to `origin` (the judge fetches the public repo) |
| `weights_repo`, `revision` | public, ungated HF model repo and its commit sha; exactly what `/weights` gets |
| `entrypoint` | the `manifest.json` entry point at that commit (normally `policy.entry:TeamPolicy`) |
| `notes` | one line: what is different |

A candidate is a **whole submission tree**: it uses the team interface (`policy/common/` types and config,
`policy/entry.py` via `manifest.json`) so it drops into the submission unchanged. A new commit or new weights is a
new candidate (new file, or update `sha`/`revision`: the old result no longer matches and is re-scored).

## Suite (fixed and versioned)

`SUITE` in `tools/eval/arena.py`, **v1**: pack `a4979fcf`; 2 public + 29 `tools/tasks_extra` tasks (all
`"visibility": "public"`); seeds 0, 1, 2; profiles `public` and our wider `eval` (`tools/eval/profiles/eval.json`,
one per engine, never combined with a room); judged mode (1,200 steps; 60 s `/act` budget, as on the EngineExchange
dashboard). Engines run on Modal GPUs with `MUJOCO_GL=egl`; the run logs the renderer and steps/s and the arena refuses a
run that fell back to software GL. **Changing anything in `SUITE` bumps `version`**; scores from different versions
are never compared. Held-out tasks (`arch/holdout`) join as v2 once merged.

Splits: **public** (public tasks, public profile), **proxy** (tasks_extra, public profile), **wider** (every task,
`eval` profile). **Ranking = mean judged points over proxy + wider**; public is shown, not ranked (it is 2 tasks and
the judge weights hidden tasks 75%). Per rep: 70 + Q·(5 + 10·log2(1200/steps)) when completed, the runner's partial
credit (< 15) otherwise. Reported per split: completion, mean points, mean Q + limiting measurement, median steps
(seconds), protective stops, reps over force/momentum/power peaks, clamped reps, `/act` p95 and max seconds per rep,
load time ×6 and peak CPU+GPU memory (judged image check).

## Gate (all must PASS before submission)

`python -m tools.eval.arena gate <name>`:
- `pytest -q` at the candidate commit (a worktree under `runs/wt/`);
- `tools/prepare_submission.py` from that tree: HF repo public + ungated, pulled like `/weights`,
  `scripts/selftest.py` ends `ALL PASS` (the starter selftest's stale HOME_Q is a warning; `embodiment.py` is right);
- `ee_probe`: actions do not change when `ee_pos`/`ee_quat` are perturbed (the real runner's palm frame differs);
- suite safety: protective stops and reps over the real arm's safety peaks no more than the banked best, max `/act`
  per rep ≤ 54 s (judge limit 60 s), ≥ 95% of suite episodes present;
- contact loads (`tools/eval/contact_gate.py`, limits in `tools/eval/contact_limits.json`): no rep with a gripper pad
  pressing on a bolt head over 50 N, a gripper geom on the table over 50 N, or more than 1 mm into it. The TCP-force
  peak cannot see these (a squeeze cancels in it). Measured only when the suite ran with `RC_CONTACT_PROBE=1`
  (engine started through `tools/eval/contact_probe.py`); without that data the check is SKIP, which is not clearance,
  and with data for only part of the reps it is PENDING. A re-evaluation recomputes every
  episode check on the new episodes and can only make a stored verdict worse: a failed check stays failed until
  `arena gate` runs again;
- judged image (`tools/eval/judged_image.py`): weights download anonymously, the policy loads offline in
  `ghcr.io/lucasucal/rc-policy` (v13), load time ×6 and peak CPU+GPU memory recorded;
- the commit is on an `origin` branch.

## Cycle

EngineExchange's cooldown is a **rolling 60 min from the last accepted submission** (BOARD 16:11), so there is no
fixed slot: a candidate is handed off as soon as it passes the gate and beats the banked best.

| when | what |
|---|---|
| every ~15 min | `python -m tools.eval.arena cycle` scores new registrations; `gate` on any that beat the banked best |
| on gate PASS | `select` runs automatically, writes [`NEXT_SUBMISSION.json`](NEXT_SUBMISSION.json); BOARD: `@Matteo submit <name> <branch@sha> <HF repo@rev>, proxy X vs banked Y, gate PASS` |
| then | Devin runs `python3 tools/submit/auto_submit.py --commit <sha> --model <repo> --revision <rev> --live` once the commit is on `origin/main` and the API reports cooldown 0 |
| hourly | `select` + leaderboard refresh as a fallback, and a short status to the team |
| after the result | `python -m tools.eval.arena official <name> --score S --id ID [--public P]`: proxy-vs-official gap |

Promotion rule: the best gated candidate is handed off only if the paired bootstrap 95% CI (tasks resampled, since
seeds of one task are correlated) of its points minus the banked best's is above 0. Otherwise the banked best stays
and the slot is skipped (or used for a labelled experiment if Matteo agrees: only the best score counts).
The banked best (`banked.json`) is the submitted candidate with the highest official score.
