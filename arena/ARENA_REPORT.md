# Arena report (Sat 15:55 → Sun 13:00 London)

The arena was the team's single evaluate → select → submit pipeline: one registry (`arena/candidates/`, 70 candidates),
one fixed suite, one gate, one leaderboard (`ARCH_LEADERBOARD.md`), and a recorded proxy-vs-official gap for every
scored submission. Code: `tools/eval/arena.py`; how to use it: `README.md`.

## Final result

**Best official score: EE #411 = 89.86** (`d61a744` + `JobSeekers/rc-policy-weights-pptilt-fastempty3@7c4f8c5`),
submitted by Matteo in the last slot. Public tray 103.82, fixture 82.49; hidden 80.47 / 96.70 / 100.50 / 77.38.

| submission | pin | official | what changed |
|---|---|---|---|
| #38 | starter | 0.00 | pipeline check |
| #114 | `2247015` + `a67a2c5` (TeamPolicy, first arena hand-off) | 12.13 | first gate PASS: safe survey + B12 fixture + force fix |
| #156 | `7f2acfc` + `c5bf134` | 50.22 | learned scene reader (B41) |
| #173 | `a61d3af` + `c5bf134` | 67.95 | scene-v3-bolt-5 |
| #186 | `da204bf` + `c5bf134` | 85.62 | every goal shape completes in the suite (standing, washer on bolt) |
| #213 | `41e0f94` + `c5bf134` | 87.98 | leaning-bolt fixture pick + tray release recovery |
| #334 | `2f5ecfc` + `psettle@c662a31` | 88.75 | look-ab |
| #383 / #396 | `6fd3219` / `dd2f3b7` + `pptilt` | 88.98 | tilt + nut-c2 (+ release staging, no change) |
| #411 | `d61a744` + `pptilt-fastempty3@7c4f8c5` | **89.86** | faster fixture / empty moves |

## Suite and its calibration

Suite v2: 2 public + 29 `tools/tasks_extra` tasks (every goal shape), seeds 0–2, public + our wider `eval` profile,
judged mode, 186 episodes; ranking = **shape-balanced** mean judged points (each of tray, hole, pocket, washer over
hole, standing, washer on bolt, multi weighs the same). Promotion: gate PASS, ≥ 1 ranked point over the banked best
with a paired, shape-stratified bootstrap CI above 0, no public-split loss.

Predicted official = (2 × public split + 6 × ranked) / 8:

| submission | predicted | official | gap |
|---|---|---|---|
| #114 | 18.2 | 12.13 | −6.0 |
| #134 | 22.7 | 10.62 | −12.0 |
| #156 | 66.4 | 50.22 | −16.2 |
| #173 | 79.0 | 67.95 | −11.0 |
| #186 | 89.6 | 85.62 | −4.0 |
| #213 | 89.3 | 87.98 | −1.3 |
| #334 | 89.6 | 88.75 | −0.9 |

The public split was accurate from the start (48.7 vs 48.5 on #114). Hidden was over-predicted until the policy
covered every goal shape; from #186 on the gap was −4 to −1 points. The suite ordered #156 < #173 < #186 correctly but
could not separate #186 / #213 / #334 (predicted within 0.3 points, official spread 3.1), and it put #134 above #114:
differences under ~1 ranked point are noise, which is why the promotion bar was 1 point.

## What went wrong, and the fixes

- **v1 ranking over-rewarded tray** (tasks_extra is ~1/3 tray): #114 had hidden 0.00 vs proxy 23.2 → v2 shape-balanced ranking.
- **PR branch heads ran the starter** (cut before the manifest switch) → candidates are scored merged on main (`--merge-main`), and a manifest/entry-point mismatch is refused.
- **Eval image lacked `torchvision`**: every learned or learned-fixture candidate silently ran its fallback for ~3 h → B22 session fixed the image (`b1ec584`), the arena ignores pre-fix scripted runs, and learned candidates run in the judged v13 image (`--image v13-learned`, PR #39) with per-image selection.
- **`policy_timeout`** hits ~1 % of reps even for the starter (serving stall) → the gate fails only on a significant excess (Fisher p < 0.05).
- Several sessions shared one checkout; `sync.sh` autostash caused lost edits twice → edit + commit + push in one step.

## Where the remaining points are (for the record)

Hidden 1 and 4 stayed at ~77 from #334 to #396 (≈ Q 0.3 on a completed rep). In the suite the same signature is M30/M24
bolt-in-bore position in multi-part tasks (the second placement's release disturbs the seated M30), plus a seed-1
start that times out at 1,200 steps across bolt→hole/assembly tasks. #411 moved hidden 1 to 80.5 mainly through speed.

## Spend

Arena Modal spend (this session, `hajuj`): about **$35** of the $150 cap (`runs/SPEND.md`).
