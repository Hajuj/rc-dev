# B28: FLUX DROID benchmark and UR12e LoRA proposal

## Measure before training

Run the real-frame input check separately; it does not start GPUs or use the Modal HF secret:

```bash
modal run tools/train/flux/modal_bench.py::dataset_main --episode 0 --frames 4
```

Once the account behind the Modal `huggingface` secret is authorized for the [official DROID
repo](https://huggingface.co/black-forest-labs/flux-3-action-droid) and the [headless base
repo](https://huggingface.co/black-forest-labs/flux-3-action-base), run:

```bash
modal run tools/train/flux/modal_bench.py::stage_main
modal run tools/train/flux/modal_bench.py::main --gpu RTX-PRO-6000 --variant both --compile-model
modal run tools/train/flux/modal_bench.py::main --gpu RTX-PRO-6000 --variant base
# Other supported Modal SKUs: L40S, B200, H100
```

Both packages come from the pinned official repo, BF16 at the root and FP8r at `variants/fp8r/`.
The standalone [FLUX Action Python API](https://github.com/black-forest-labs/flux-action/blob/aea7863fbbbda1e282fa7bde2054e290bf09b3f8/docs/setup.md#python-api)
loads both: the root has `config.native.json` alongside LeRobot's `config.json`; the FP8r
subfolder has native `config.json`. The dev job installs only the pinned loader into v13 with no
dependency upgrades and uses NATTEN `flex-fna` (contestant pack KSI-030). Weights and public
dataset shards are cached only on the Modal volume; no weights are re-uploaded. The model and the
referenced encoders must be accessible through the official sources.

CPU staging downloads each variant and the shared encoders into the private volume before
allocating GPUs. Each GPU variant has a fresh, single-use container and is capped at 20 minutes
at 8 CPUs / 64 GiB. At Modal's November 28 rates, a single three-variant pass on L40S,
RTX PRO 6000, B200 and H100 plus CPU staging costs at most $18.88 at the compute timeouts,
excluding startup, image build and storage. Check current rates before launching; use `--offload-text` to
measure a separate diagnostic with the text encoder offloaded to CPU. Approval covers only
the 25-update organiser-only pilot; the full run still waits for Mohamad's go.
The benchmark does not establish rollout or submission viability.

The report separates staging, first load from the volume, warm reload from those same local paths,
and first inference warmup. It measures both a 16-target
return and a 32-target return. Both run full native 32-target inference; the 16-target case
slices the output rather than shortening the checkpoint horizon (the native FP8r backend
requires 32). It times host-to-device input, native prediction and a synchronized copy of
the selected targets to the host; varied decoded frames are preloaded and task text can be cached
after warmup. Measure base64/JPEG decode and RGB resize separately on three re-encoded demo views.
Project `/act` time over 38 hypothetical open-loop 32-target calls or 75 legal 16-action chunks,
excluding HTTP, safety logic and rate conversion. The practice pack budgets 90 s of cumulative
`/act`; compare against the team's 60 s target too. The pack does not state a combined memory
limit; pass the dashboard's limit with `--memory-limit-gib` when known. Sampled process RSS plus
GPU use is not the judge's memory watchdog. The headless BF16 base times the video/text encoders
and one video-only DiT step, not robot actions or a complete denoising loop.
## Measured benchmark matrix

| GPU / mode | Variant | First load / warm load / warmup (s) | JPEG p50/p95 (ms) | 16 return p50/p95 (ms) | 32 return p50/p95 (ms) | 16 `/act` p50/p95 (s) | 32 `/act` p50/p95 (s) | GPU / CPU RSS / sampled combined peak (GiB) | Base video forward p50/p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 compiled | DROID BF16 | 25.561 / 14.277 / 218.660 | 3.662/3.743 | 845.438/854.494 | 848.596/855.033 | 63.682/64.368 | 32.386/32.633 | 43.169 / 28.396 / 50.695 | — |
| RTX PRO 6000 compiled | DROID FP8r | 22.529 / 9.555 / 235.866 | 3.491/3.524 | 623.303/630.582 | 628.472/634.464 | 47.010/47.558 | 24.015/24.244 | 36.355 / 21.961 / 44.014 | — |
| RTX PRO 6000 eager | Base BF16 | 23.012 / 11.921 / 20.041 | 3.577/3.675 | — | — | — | — | 68.822 / 28.451 / 76.285 | 519.810/526.730 |
| H100 compiled | DROID BF16 | 38.060 / 20.201 / 257.134 | 5.730/6.660 | 534.011/542.937 | 535.796/560.495 | 40.481/41.220 | 20.578/21.552 | 43.032 / 28.393 / 50.595 | — |
| H100 compiled | DROID FP8r | 37.049 / 17.565 / 331.167 | 6.752/7.190 | 445.735/462.967 | 446.591/450.021 | 33.937/35.262 | 17.227/17.374 | 36.339 / 21.989 / 44.024 | — |
| H100 compiled | Base BF16 (warmup failed) | 45.368 / 10.952 / — | 6.399/7.613 | — | — | — | — | 24.388 / 28.463 / 39.982 | — |
| L40S compiled | DROID BF16 | 41.918 / 23.314 / 302.258 | 6.600/7.263 | 1519.354/1541.644 | 1548.577/1554.981 | 114.446/116.168 | 59.097/59.365 | 42.415 / 28.486 / 49.988 | — |
| L40S compiled | DROID FP8r | 33.245 / 16.179 / 332.009 | 6.886/7.667 | 1148.224/1155.147 | 1157.689/1164.590 | 86.633/87.211 | 44.254/44.546 | 36.064 / 21.938 / 43.701 | — |
| L40S compiled | Base BF16 (warmup failed) | 33.021 / 10.855 / — | 5.233/5.562 | — | — | — | — | 24.271 / 28.408 / 40.451 | — |
| B200 compiled | DROID BF16 | 47.227 / 24.589 / 332.516 | 7.897/8.676 | 392.887/404.509 | 386.104/397.912 | 30.059/30.989 | 14.972/15.450 | 43.446 / 28.421 / 51.038 | — |
| B200 eager | DROID BF16 | 22.914 / 13.565 / 20.802 | 3.083/3.247 | 611.973/621.062 | 612.455/620.602 | 46.129/46.823 | 23.390/23.706 | 77.315 / 28.448 / 84.889 | — |
| B200 eager | DROID FP8r | 30.817 / 14.693 / 21.269 | 5.696/6.244 | 839.731/844.792 | 840.466/850.460 | 63.407/63.828 | 32.154/32.555 | 66.527 / 22.121 / 74.062 | — |
| B200 eager | Base BF16 | 35.777 / 13.513 / 22.590 | 6.920/7.667 | — | — | — | — | 68.907 / 28.520 / 76.449 | 376.148/411.922 |

On the judge-match RTX PRO 6000, FP8r was faster than BF16 and was the only stock mode
to meet the 60 s team target at projected 16-action p95; both meet the 90 s pack budget
before transport or safety checks. L40S FP8r barely meets 90 s in projection, whereas BF16
exceeds it. Compiled warmup took minutes and must be accounted for on every restart. The
combined peaks exclude any separate runner overhead. Rows with warmup errors show only
partial peaks, not steady-state memory. Eager L40S failed all three variants with VAE OOM;
compiled base hit a VAE CUDA graph output-overwrite error on RTX PRO 6000, H100 and L40S.
No rollout was performed (protective stops, completion and precision: N/A).

CPU-stage time was 307.917 s total (DROID BF16 159.233 s, FP8r 56.440 s, base BF16
92.244 s). First load measures Volume I/O after CPU staging. Modal billing by app includes
all billed benchmark attempts, not per-variant charges within a shared app. The $6.31
benchmark/staging total excludes CPU-only dataset and LoRA smoke checks (about $0.01
combined). No GPU training or weight re-upload.

| Billed Modal app | USD |
|---|---:|
| [Stage (CPU)](https://modal.com/apps/matteo-marelli122/main/ap-92Z0TkL0F9Wib3v9Lr4W3u) | 0.0718 |
| [RTX PRO 6000 compiled, all](https://modal.com/apps/matteo-marelli122/main/ap-u2igLTdDM4niUFEfaw2zId) | 0.8847 |
| [RTX PRO 6000 eager, base](https://modal.com/apps/matteo-marelli122/main/ap-HRtx6qP6gkzZlqQuGeu1L0) | 0.0896 |
| [H100 compiled, all](https://modal.com/apps/matteo-marelli122/main/ap-XiJcoyBnHpnzddAcXxTTxM) | 1.3864 |
| [L40S compiled, all](https://modal.com/apps/matteo-marelli122/main/ap-X13kMx1ZguepucH8K1dOzc) | 0.8605 |
| [B200 eager, all](https://modal.com/apps/matteo-marelli122/main/ap-tqx7fx1W8qIaOQdcjG1YLl) | 0.6441 |
| [B200 compiled, BF16](https://modal.com/apps/matteo-marelli122/main/ap-ETlMfbpQ3MmgXnkW0XjtHe) | 0.8923 |
| [Early B200 DROID](https://modal.com/apps/matteo-marelli122/main/ap-NUDHpLcnZs6m2bXuBdIfXW) | 0.5215 |
| [Early B200 base](https://modal.com/apps/matteo-marelli122/main/ap-c9Ee9cs6YRqt5SyWBsFVoQ) | 0.1856 |
| [Early B200 compiled](https://modal.com/apps/matteo-marelli122/main/ap-svSKu1OxItIdeIltVUMOuM) | 0.5752 |
| [Early L40S BF16](https://modal.com/apps/matteo-marelli122/main/ap-QgoBwhDQTU5gyf4VrAr46W) | 0.0783 |
| [Early L40S FP8r](https://modal.com/apps/matteo-marelli122/main/ap-IKxZaqA31Nm8kJ8uxjbeGl) | 0.0588 |
| [Early L40S base](https://modal.com/apps/matteo-marelli122/main/ap-Nlpj8mHIAGv118qfDMbhIi) | 0.0602 |
| [Early RTX PRO 6000 BF16](https://modal.com/apps/matteo-marelli122/main/ap-Tm6njEPc1drWUtKkcfhg8n) | 0.0003 |
| **Benchmark and staging total** | **6.31** |

### Offline eager follow-up (RTX PRO 6000)

The staged Volume snapshot mirrors `/weights`; both the video VAE and text encoder
resolve by local path. Run `modal_bench.py::offline_stage_main`, then
`modal_bench.py --offline --gpu RTX-PRO-6000 --variant both`. Each variant uses a
fresh container, a read-only snapshot, blocked networking and Hub-call traps.
First load includes Volume I/O. Warmup is four calls and excluded from p50/p95.

| DROID variant | First / warm load / warmup (s) | 16 returned p50 / p95 (ms) | 32 returned p50 / p95 (ms) | Projected 16 / 32 `/act` p95 (s) | Combined peak (GiB) | Hub calls |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 26.58 / 14.11 / 22.46 | 1342.5 / 1371.5 | 1343.4 / 1353.8 | 103.11 / 51.57 | 84.31 | 0 |
| FP8r | 24.26 / 11.03 / 22.77 | 1578.2 / 1605.8 | 1579.3 / 1584.2 | 120.69 / 60.33 | 73.47 | 0 |

Both eager variants miss the pack's 90 s budget at the legal 16-action cap even
before transport and safety checks. FP8r warms up about 10× faster than the earlier
compiled FP8r run, but eager FP8r is not a drop-in budget fit. The 32-action projection
is diagnostic only.

Offline staging took 110.40 s and cost $0.00531. The two eager variants cost
$0.28429 together in [one Modal app](https://modal.com/apps/matteo-marelli122/main/ap-jKGRNgq9tquGJLZI7Vy3y0).
Both eager variants met the condition for a compile-cache trial. The diagnostic
`modal_bench.py::cache_main` warms a fresh offline container, stages only FX cache
entries and generated Python (no native binaries or Triton cache), and copies that
payload from a read-only snapshot into `/scratch` in another fresh offline container.
It reports cache hits and checks that the copied payload and observed scratch usage
fit 8 GB; this is not a rehearsal of the judge's tmpfs quota.

| DROID variant | Cold / replay warmup (s) | Cache copy (s) | Payload (MB) | Replay scratch (MB) | FX graph hits / misses on replay |
|---|---:|---:|---:|---:|---:|
| BF16 | 211.34 / 194.21 | 41.13 | 10.53 | 388.08 | 97 / 0 |
| FP8r | 242.10 / 207.09 | 26.61 | 14.11 | 393.54 | 97 / 0 |

Including the snapshot copy, BF16 was 24.00 s slower and FP8r was only 8.40 s
faster than their respective cold warmups. Both replays reported zero Hub calls
with networking blocked. Do not rely on this cache for a material startup
improvement. The [BF16 cache app](https://modal.com/apps/matteo-marelli122/main/ap-qTy60RkOYEIxCXGZ1ZYsrg)
cost $0.61626; the [FP8r cache app](https://modal.com/apps/matteo-marelli122/main/ap-Zw1vEfEirIMShqKYAs3Xl7)
cost $0.80586 including a preempted worker. Follow-up benchmark total: $1.71.

## Observation and action adapter

- Feed current `wrist`, `left`, `right` RGB at 640×360 to `images.wrist`, `images.left`,
  `images.right` in the native API, with the task caption. Use synchronized-by-grid dataset
  observations directly; verify camera identity (not just shape) before training across sim and
  real. The model composes its own camera canvas. The benchmark uses the demonstration's
  `task` string; training should use verified language instructions covering the observed task
  and retain the association with episode/source.
- Use the six UR12e joint readings in runner order (shoulder pan, shoulder lift, elbow, wrist
  1–3). The pack's frame caveat applies to raw `ee_pos`/`ee_quat`, which use an older palm frame:
  do not read those values or transform the provided joint angles. The released dataset also
  preserves some earlier J6 +2π corrections; keep those values in the benchmark, do not add
  another turn. For training, inspect both domains' wrap distributions and apply a single
  continuous equivalent-angle convention to both state and targets.
- The released BF16 and FP8r configs use `action_prediction_droid`, seven arm angles plus a
  **closed fraction**, absolute targets, `gripper_flip_dims=[-1]`, no absolute-dimension
  overrides, 32 targets at 15 Hz, and four Cosmos UniPC denoising steps. Both have the
  same `video` and `video_cond` streams; FP8r differs in quantization. For
  timing only, supply UR12e angles in the first six slots, a zero in the extra joint slot,
  and `1 - gripper_opening` last. The upstream policy handles its own internal gripper flips.
  Padding is not a kinematic correspondence and does not make a stock DROID checkpoint safe
  to execute on UR12e. Replace the DROID projections with a native seven-channel head:
  six arm joints in runner order and gripper closure last. The wrapper supplies closure
  at the API boundary, the upstream flip maps it back to opening for the model, and
  normalization uses that post-flip convention. Undo normalization and the upstream
  flip through the policy API, then convert closure to runner opening for execution.
- Keep 32 absolute targets but train at the native dataset rate of 20 Hz (1.6 s horizon,
  versus stock DROID's 2.13 s). Execute only the first 16 targets (0.8 s) and then reobserve;
  there is no interpolation in the adapted 20 Hz path. A stock 15 Hz prediction is useful
  for timing only. For each executable target, choose the
  continuous legal joint equivalent, subtract the tracked **commanded** joint target (initialized
  from `HOME_Q`, not measured `joint_pos`), and send no more than 16 deltas. Advance a working
  target through the same per-step joint, elbow-range and TCP/elbow speed limits as the runner
  (`policy/episode.py::TargetTracker`); validate the full chunk via `policy/safety.py` and commit
  applied increments through episode tracking. Reject non-finite or implausible plans and
  hold/fall back to the scripted controller. Compare target tracking with engine snapshots
  and validate collision clearance before real-arm trials.
- For Sean's controller: check each proposed chunk against the always-on SafetyBox
  (`pack/contestants/SAFETY.md`, practice pack `a4979fcf`). Keep the shoulder-through-tool0
  joint origins (not the gripper) in the base-frame box: x ∈ [−0.50, 0.95] m,
  y ∈ [−0.60, 0.45] m, z ≥ −0.20 m. Keep J1 within HOME ±90° and J3 within
  [−160°, −30°]. Cap flange (tool0) linear speed below 0.6 m/s with margin;
  the runner's 1.5 m/s cap is not sufficient. A breach ends the repetition
  unsuccessfully rather than scaling the move. Check the path, not just its endpoint,
  before executing FLUX deltas. The latency benchmark does not execute actions, so
  protective-stop counts are not applicable.

## Organiser-only pilot and proposed full run

**Start from DROID BF16, not base BF16 or FP8r.** B200 BF16 returned finite robot actions;
its compiled 16-return p95 was 405 ms, with a 31.0 s p95 projection over 75 calls.
The raw base BF16 contains the VAE, text encoder and video trunk but no robot action head;
its B200 412 ms p95 is a single video-only diagnostic, not comparable action inference.
DROID supplies a trained action stream to transfer, even though its embodiment-specific
projections must be replaced. The stock prepared inference backend and its memory/timing
are not assurances for the new geometry. FP8r is serving-only here.

**Data gate.** The organiser-only pilot uses only `w3joe/reality-check-dataset` at
`v3.0` with at most 25 updates. For the separately approved full run, pair it with B20 expert episodes
regenerated on practice pack `a4979fcf`, pinned by dataset commit. Only verified successful
episodes enter training. For B20 require the engine's `done` result; for organiser takes
without an outcome field, verify completion from the trajectory, otherwise exclude it.
Keep held-out validation/test episode IDs separate (80/10/10 by grouped seed or source take,
stratified by source and skill where feasible). Include only train IDs in `b20_done` and
`real_done`; the manifest also requires `b20_pack_revision`, `b20_repo` and `b20_revision`.
Keep privileged B20 labels out of inputs. Use three B20 windows per organiser window.
Each draws 33 frames at 20 Hz and the 32 actions aligned to the preceding observations,
with no crossing episode boundaries or padding. Organiser labels are next **measured** arm
positions plus gripper command, not controller targets. B20 labels must be **commanded**
absolute joint targets after applied clamps, reconstructed from applied deltas if necessary.
Audit camera identity, ordering, joint wraps and timestamp alignment before signing the manifest;
the job expects pre-audited coordinates and does not silently unwrap or reconstruct targets.
Fit per-channel state and action 1st/99th percentiles on approved training rows only;
map the bounds to −1/+1 and use the checkpoint clip setting.

**Job.** `tools/train/flux/modal_lora.py::launch` requires the relayed approval plus the
pinned manifest and a unique run ID. Use one B200 (one H100 per replica
would not reduce per-replica VRAM by adding replicas), v13 with the same pinned
`flux-action` package and no dependency upgrades, BF16 forward/backward with activation
checkpointing, and no full-trunk optimizer. Freeze the encoders and trunk; apply rank-16
LoRA (alpha 16) to `q_proj`, `v_proj`, and `attn_out` in the action double-stream and
shared single-stream blocks. Train the new action/state input projections and action
output projection in full, with AdamW at 1e−4 (LoRA) and 5e−4 (heads) and grad norm capped
at 1. Microbatch one, accumulate four (effective four). The first approved run is
25 updates/100 windows; if it fits memory and passes loss/throughput checks, approve
up to 400 updates/1,600 windows. Save adapter, head, optimizer and provenance at step 25,
every 100 updates and at the end to the private Modal Volume; no auto-publish.

**Estimate, not a training measurement.** Start from the B200 eager BF16 p50 at 0.612 s
per stock forward call and budget 3× for forward/backward: 1.84 s per microbatch, or
about 49 min for 1,600 microbatches. This proxy uses a four-step inference call whereas
training uses one forward over the complete 33-frame video window; memory, decoding,
checkpoint recomputation and training kernels are different. With 15 min for setup,
decode slack and checkpointing, budget ~64 min / **~$7.60** at $7.1404/h
(B200 $6.25, eight CPUs $0.0473 each, 64 GiB $0.008/GiB-h). A 25-update pilot
is ~18 min / ~$2.15 with the same allowance. The pilot has a 1,400-second timeout
(~$2.78 listed compute); the full run's two-hour timeout caps listed compute at ~$14.29,
excluding storage and image build. Before approving
400 updates, use measured pilot steps and peak VRAM; stop if the extrapolation exceeds
two hours, loss is non-finite or shows no learning, or VRAM has less than 10% headroom.
Do not reserve 8×H100 unless a later sharded run is demonstrably needed and re-costed.

**Pilot outcome.** Both B200 attempts used only organiser v3.0 episodes 0–3, selected
using the published conversion provenance and sampled success labels. Neither
reached an optimizer update. The [first attempt](https://modal.com/apps/matteo-marelli122/main/ap-sQ2Wy9d3i4oNJfKR4UPTpl)
failed in NATTEN because Q/K were FP32 and V was BF16. Disabling autocast for the
frozen VAE got the [second attempt](https://modal.com/apps/matteo-marelli122/main/ap-iHkfloJ8sAHkLZq8YCCfWm)
past that error; the full-window VAE's FlexAttention mask construction then tried
to allocate **1,180.97 GiB** on the 178.36 GiB B200, including with encoder compilation
enabled. The v13 image ships no native NATTEN kernels (pack KSI-030). The two apps cost
`$0.15569` and `$0.21576`. The earlier `No module named 'tools'` failure was
fixed by including `tools` in the Modal image; the subsequent data smoke and GPU
attempts reached the remote job.

A [third attempt](https://modal.com/apps/matteo-marelli122/main/ap-F08IinYuPvxwFal9XIusaP)
tested bounded temporal windows using the upstream halo-aware Swin blocks. The
trace reached the windowed encoder on B200, but Torch hit its mask recompile
limit (64); NATTEN's FlexAttention mask construction then requested another
**116.64 GiB** with only **20.81 GiB** free. The process was already using
**157.53 GiB GPU** at that point; that's not a sampled CPU+GPU peak. The
experimental change was not retained. Across the three attempts, **0/25 updates**
completed: there is no per-update loss or throughput, CPU+GPU peak, checkpoint,
or eager checkpoint benchmark. The third app's compute cost is estimated at
~$0.35 from its three-minute lifetime and listed rates, pending posted billing.
Before retrying, validate one complete training window with a compatible native
NATTEN training image; the single-frame serving benchmark does not exercise
this mask path.

**Rollout go/no-go.** On pack `a4979fcf`, run paired scripted vs hybrid policies on
at least ten seeds per task per profile across public, held-out task compositions
and wider variation. Report per-task completion, mean Q/placement error, median steps,
fallback and clamp counts, and protective stops by limit. Start with coarse transport;
keep precision/contact scripted. No-go for any protective stop, fewer completions or
lower mean Q on held-out or wider variation, or no median-step improvement on completed
pairs. On the RTX PRO 6000 in v13 require real 16-action `/act` p95 ≤1 s, cumulative
`/act` ≤90 s with 60 s as the team target, and combined measured peak below the dashboard
limit with headroom; no go if that limit is still unknown. Check cold start plus warmup
and a full offline repetition with the SafetyBox enabled before considering real-arm use.

**After separate export approval.** BFL Sam cleared a public ungated Reality Check
judging re-upload at 15:23 via Ricktho. Build an offline-loadable snapshot by merging the
approved adapter into the adapted BF16 trunk (or including the pinned base-of-adapter
files and loader), including both encoders, tokenizer, v13-compatible config, normalization,
and `ORIGIN.txt` identifying upstream revisions. Keep the original **`LICENSE.md` and `NOTICE` beside
the redistributed weights**, not only in the source repo. Run the offline self-test from
that layout; publish through `tools/hf_push.py` with board recording disabled for B28.
Pin the returned public ungated commit, pull it with `tools/prepare_submission.py`, and
verify `ALL PASS` offline before handing it to the submitter. No publishing is part of this job.

### SimReady Hardware augmentation

Use [SimReady Hardware by projectsim](https://huggingface.co/datasets/projectsim/simready-hardware)
at `827f45cdffe63ae699351fdba58c50de73e4d40a`, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
`policy/common/kit.py` is the source of part dimensions and the `SIMREADY_*` pins and
attribution. Include `SIMREADY_ATTRIBUTION` with generated data and note any modifications.

- Use the pinned USD visual geometry and material metadata for extra B20 renders. Vary PLA
  shade, roughness, lighting and background within realistic bounds while preserving shape;
  keep a real-like grey PLA subset for validation.
- Read the pinned `catalog.json` and per-package sidecars for mass, inertia, friction,
  restitution and material baselines. Randomize bounded, physically consistent properties in
  MuJoCo, record seed and overrides, and rerun the expert to generate labels for each changed
  contact trajectory rather than reusing commands from another physics setting.
- Expand B20 coverage with underrepresented kit geometries and clutter combinations using
  the provided MuJoCo collision variants, with part sizes and fit taken from `kit.py`.
  Keep the judged kit as the evaluation target and hold out shape/size combinations and room
  profiles to measure generalization.
