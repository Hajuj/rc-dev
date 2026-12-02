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

The native FP8r backend only accepts the released 8-channel DROID geometry.
The checkpoint benchmark merges LoRA into the corresponding BF16 projections
before rowwise quantization, keeps unmodified released FP8r weights, and inserts
a zero-weight placeholder at channel 6 in the learned heads. The six joints
remain at channels 0–5 and gripper at channel 7. Runner-facing code must discard
the placeholder and still convert absolute joints to safe commanded-target
deltas; this benchmark does not move a robot or implement a runner policy.

**Data gate.** The organiser-only pilot uses only `w3joe/reality-check-dataset` at
`v3.0` with at most 25 updates. For the separately approved full run, pair it with
expert demonstrations on practice pack `a4979fcf`. Only verified successful
episodes enter training. For expert takes require the engine's `done` result; for organiser takes
without an outcome field, verify completion from the trajectory, otherwise exclude it.
Keep held-out validation/test episode IDs separate (80/10/10 by grouped seed or source take,
stratified by source and skill where feasible). Include only training IDs. For the
existing Hub-based B20 input the manifest uses `b20_done`, `real_done`,
`b20_pack_revision`, `b20_repo` and `b20_revision`.
Keep privileged labels out of inputs. Use three expert windows per organiser window.
Each draws 33 frames at 20 Hz and the 32 actions aligned to the preceding observations,
with no crossing episode boundaries or padding. Organiser labels are next **measured** arm
positions plus gripper command, not controller targets. Expert labels must be **commanded**
absolute joint targets after applied clamps, reconstructed from applied deltas if necessary.
Audit camera identity, ordering, joint wraps and timestamp alignment before signing the manifest;
the job expects pre-audited coordinates and does not silently unwrap or reconstruct targets.
For the resumed run, prefer B23's successful, stop-free `rc-act` demonstrations on
pack `a4979fcf`. The `matteo-marelli122` token cannot see that volume in `hajuj`.
The replacement source is the private Hub dataset `JobSeekers/rc-act-demos`.
The complete private revision `4919faa268753e6f1a2c8f84499737e42c5a643e` became
readable by 17:11 London: 2,067 success/stop-free episodes with matching NPZ
files and 10,498,321,340 total bytes. The encoder attaches the workspace
`huggingface` secret and passes the token to the pinned B23 downloader.
At runner step t, the state is observed `joint_pos[t], gripper[t]`; the
absolute action label is the next commanded joint `target[t+1]` with
`action_gripper[t]`. In the audited shard the recorded next target minus
current target matched `delta[t]` within 2.3e−7 rad, and shifted gripper
commands matched `prev_gripper` exactly. The pack specifies gripper opening
and 20 Hz actions. B23 records three 320×180 JPEG views every other step;
we decode via per-view byte offsets and resize to 640×360 RGB. The frames
needed by the cache occur at steps 0, 4, …, 32, so no intermediate frame
is invented. Goal images are not used by the video encoder.
Fit per-channel state and action 1st/99th percentiles on approved training rows only;
map the bounds to −1/+1 and use the checkpoint clip setting.

**Job.** `tools/train/flux/modal_lora.py::encode` produces one safetensors shard per
window on `rc-data`. `::launch` reads those shards and requires the relayed approval,
pinned manifest, cache ID and a unique run ID. Use one B200 (one H100 per replica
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

**Frozen conditioning.** Precompute the text context and 9 video latents from
frames 0, 4, …, 32 under no-grad with VAE autocast off. Each latent uses the
released single-frame encoder on the unchanged DROID camera canvas. This avoids
45-frame padding and the 3-D FlexAttention mask entirely; it preserves the
conditioning frame and DiT token timeline but approximates future clip latents
with independent frames. Training consumes cached `PreparedWindows` with neither
encoder loaded. It preserves action targets and activation checkpointing, but
does not apply visual augmentation or caption dropout in this pilot.

**Resumed pilot.** [One cached window](https://modal.com/apps/matteo-marelli122/main/ap-CDwWvJ4H2WbgxA1hAz7lg4)
produced finite latents `[1,96,9,17,20]`, text `[1,80,20480]`, and targets
`[1,32,7]`; [one update](https://modal.com/apps/matteo-marelli122/main/ap-twiIQH2Jrs9HYmp1AEz7Cm)
then completed on B200. A [32-window cache](https://modal.com/apps/matteo-marelli122/main/ap-XQOcfpImfoqXSGhsIJrVTm)
took 101.24 s after encoder setup, peaking at 63.88 GiB sampled CPU+GPU.
The [25-update pilot](https://modal.com/apps/matteo-marelli122/main/ap-ezS0t6u9ethxYrGcuUQr4U)
reused those 32 cached windows from organiser v3.0 episodes 0–3 (seed 42). It
completed 25/25 updates in 61.16 s after model setup, including the final
checkpoint write. The median of updates 2–25 was 1.330 s/update (3.009
windows/s). Sampled peak was 30.14 GiB CPU+GPU, 15.88 GiB GPU; CUDA allocator
peak was 14.50 GiB. Mean training loss fell from 1.40981 (first five updates)
to 1.24690 (last five, −11.6%), with substantial update-to-update variance.
This is evidence of learning on a small training cache, not held-out accuracy.
The private checkpoint is `b28-cached-pilot-v1/step-0025` on
`rc-b28-flux-lora-checkpoints`.

The [offline compiled FP8r checkpoint check](https://modal.com/apps/matteo-marelli122/main/ap-PlCODgfwhjmTf2mEuoR0xG)
produced finite 32×7 plans on RTX PRO 6000 in v13. Across 20 warmed calls the
16-return model time was 632/641 ms p50/p95; 75 calls plus JPEG decode project
to **47.70/48.44 s** p50/p95 per 1,200 steps (60 s target, no runner overhead).
Sampled CPU+GPU peaked at **42.02 GiB**, with **31.13 s load and 233.00 s cold
compile/warmup**. Network was blocked and the Hub call count was zero. Cold
startup and end-to-end robot safety/success remain unqualified.

Update losses: 1.53757, 1.38562, 1.57791, 1.35062, 1.19735, 1.33481,
1.27699, 1.10420, 1.55982, 1.38645, 1.38515, 1.41889, 1.53817, 1.35420,
1.11984, 1.00069, 1.42513, 1.72487, 1.21827, 1.33678, 1.22322, 1.30881,
1.23671, 1.31814, 1.14763.

**Public pilot artifact.** The organiser-only step-25 adapter and head were
[published to JobSeekers](https://huggingface.co/JobSeekers/flux-droid-ur12e-lora/tree/52e938bc020c01774c09069e742eb096bffe929a)
with `LICENSE.md`, the license's attribution in `NOTICE`, `ORIGIN.txt`, and
training provenance. The 73.3 MiB artifact requires the pinned upstream DROID
base and encoders and is not a standalone submission. Optimizer state is only
on the private checkpoint volume.

**Mixed B23 pilot.** The one-window B23 cache smoke passed (62.44 GiB
sampled combined peak). The 32-window cache (24 B23 and eight organiser windows)
took 106.34 s after encoder setup and peaked at 63.25 GiB. The one-B200
25-update mixed pilot completed with first-/last-five mean loss
**1.50998 → 1.15171** (−23.7%), **1.176 s** median steady update,
**3.401 windows/s**, and **28.61 GiB** combined sampled peak. This is a
training-cache result, not held-out evaluation. The step-25 adapter was
[published](https://huggingface.co/JobSeekers/flux-droid-ur12e-lora/tree/052f2424b8d75f220fb5d13677908f9dc1f4ddbe).

**Full-run estimate from this pilot.** On one B200 at $7.14/h, 512 cached
windows at ~2.57 s/window (384 B23, 128 organiser) plus encoder setup would take
~23–25 min / ~$2.75–$3.00; 400 updates at the pilot's 1.36 s steady mean plus
setup/checkpoint margin would take ~11–15 min / ~$1.30–$1.80. Budget
~$5 compute plus data transfer, storage and evaluation. This sizing is provisional
until B23 access, label mapping, split and cache throughput are verified. No
full run launched.

**Overnight plan (not launched).** Split B23 by episode before sampling windows;
hold out seeds across task/profile groups and do not use the held-out episodes
to fit normalization. Use three B23 microbatches per organiser microbatch.
Cache holdout windows once with raw state/action labels: no `--stats-cache`
is needed. Each checkpoint is scored with its own saved normalization on
those same windows. The normalized losses are directly comparable only
when normalization matches; the evaluation output records the bounds.
After the mixed 25-update pilot (24 B23 training episodes and four organiser
episodes), use one B200 for a 400-update B23-only gate (160 training episodes,
384 cached windows), and a
$10 compute/staging/eval allocation. Record loss across the run, peak sampled
CPU+GPU memory and the HF checkpoint revision, then post them on BOARD and stop.
Do not scale past two GPUs until that gate passes and the row owner approves.
Compare held-out loss and offline FP8r finite plans, 16-action p95,
projected repetition time, and combined memory against the pilot before extending.
No robot safety or task-completion claim follows from that check.

If the first run merits an overnight continuation, reserve $10 for staging and
final evaluation and limit continuation to **5 B200-hours (~$35.70)** under the
remaining ~$50 allowance (total planned spend up to **~$45.70**). Use one GPU,
not 16, and stop earlier if held-out loss stalls. This allocation is separate
from the $500 total FLUX cap. Any approved scale-up must keep workspace-wide
GPU use at or below 30, including other jobs. Resume with the same cache,
manifest, seed and world size from the latest committed Volume checkpoint,
including private optimizer, sampler and per-rank RNG state. For a change
in world size, do not claim exact resume. Segment the run
into at most 90 training minutes each so checkpoint upload and retry fit within
a two-hour cadence. Keep optimizer state private; publish public adapter/head
revisions using `::publish`, with upstream revision, license and attribution.
An adapter revision is not a standalone judged snapshot. Freeze a candidate by
10:30 Sunday London and publish and evaluate it by 11:30, so it is usable if the
12:30 cutoff holds. Plan a final segment ending by 15:00 only if Matteo confirms
the extension that morning. This is a horizon, not a commitment to keep a GPU
allocated until 15:00; schedule segments within the five-hour allowance and keep
the pre-12:30 candidate available. Run a judged-style rollout only if the safety
integration is ready. None of the overnight stages are authorized by this plan
alone.

**Completed B23 gate.** The one-B200, 400-update gate on the pinned B23
dataset saved checkpoints at steps 25, 100, 200, 300 and 400. Average training
loss over the first and final 25 updates was 1.24647 and 0.14780 respectively.
Median steady throughput was 0.994 s/update, 4.026 windows/s, with sampled
combined peak 28.44 GiB (15.92 GiB GPU). The pre-existing training cache
predates the global seed partition. For holdout selection, additionally
exclude the actual training cache's seeds with `b23_exclude_seeds`. The 64
holdout episodes contain seeds 1000, 1030, 1040 and 1060, with no training
overlap by seed or file. Mean holdout losses at the five checkpoints were
1.22886, 0.45761, 0.23930, 0.17911 and 0.16805. The
[step-400 adapter](https://huggingface.co/JobSeekers/flux-droid-ur12e-lora/tree/d6bd92e33d3ecda4644b1cbc95f5624e0e34cb8f)
is public. No robot rollout or step-400 FP8r latency check was run.

**Two-GPU organiser resume smoke.** Two B200s ran v13 torchrun DDP steps
1–2 on the organiser cache, then a separate two-B200 app restored the
Volume checkpoint and emitted only steps 3–4. Both checkpoints are on the
Volume. Losses were 1.45783, 1.28595, 1.51138 and 1.26022; combined sampled
peaks were 62.99 GiB and 67.12 GiB across the two apps. This proves
same-width continuation, not a bitwise comparison to uninterrupted training.

**$500 continuation option (not launched).** After the gate is posted on
BOARD, budget up to 21 hours at two B200s (~$300 at $7.14/GPU-hour before
overhead), plus $50 for setup, cache expansion and evaluation. Keep the
held-out seeds out of any broadened training cache. The current launcher
allows at most two GPUs, and exact resume requires the same world size and
cache. Implement and validate an explicit adapter-only warm start from the
one-GPU gate at any new width, then use exact Volume resume between segments
of that same width. No 16-GPU continuous run fits the cap (about $2,400 for
21 hours), and any larger burst also needs a launcher change and a registry
capacity check. Publish and evaluate every 90–110 minutes through 15:00
London; keep a published, evaluated candidate before 12:30. Before each
segment, reserve its worst-case cost in addition to posted and in-flight
charges and do not start if the total would exceed $500.

**Approved full-cache continuation.** Encode one sampled window per
episode: 1,859 B23 training episodes at the pinned revision and 90
organiser v3.0 episodes audited as successful (47 tray, 25 nut fixture,
18 bolt fixture). The full B23 selection excludes all seven globally
reserved seeds (208 episodes). Re-encode the 154 eligible episodes
listed by the legacy gate cache because that cache did not guarantee
one window per episode or store per-window episode IDs. The 12 B23
partitions and one organiser partition use B200 with H200/H100 fallbacks.
Finalize only after every part commits and filenames and seeds pass the
held-out overlap check. Keep the gate's normalization and 3:1
B23-to-organiser sampling ratio.

Use `::launch --warm-run b23-gate400-v1 --warm-step 400` on a new run:
load the trainable LoRA and head tensors only, initialize AdamW and RNG
fresh, and start at step 401. Thereafter use exact same-width resume
with `tools.train.flux.continue_lora`. It reserves the entire two-B200
timeout at $8/GPU-hour plus publish/evaluation for each segment, checks
workspace capacity before each job, logs under `runs/`, and stops if
the next reservation could exceed $500. Normal segments train for
95 minutes before evaluation/publication; shorter segments are used
near scheduled deadlines. No unattended scaling beyond two GPUs.

**Run limits.** The pilot has a 1,400-second timeout (~$2.78 listed compute).
The full run's two-hour training timeout caps listed training compute at ~$14.29,
excluding cache generation, storage and image build. Before approving 400 updates,
use measured pilot steps and peak VRAM; stop if the extrapolation exceeds
two hours, loss is non-finite or shows no learning, or VRAM has less than 10% headroom.
Do not reserve 8×H100 unless a later sharded run is demonstrably needed and re-costed.

**Earlier attempts.** The first two B200 attempts used only organiser v3.0 episodes 0–3, selected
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
The resumed pilot bypasses the mask path using the framewise encoder cache above;
it does not resolve the original full-clip FlexAttention memory limit.

**Rollout go/no-go.** On pack `a4979fcf`, run paired scripted vs hybrid policies on
at least ten seeds per task per profile across public, held-out task compositions
and wider variation. Report per-task completion, mean Q/placement error, median steps,
fallback and clamp counts, and protective stops by limit. Start with coarse transport;
keep precision/contact scripted. No-go for any protective stop, fewer completions or
lower mean Q on held-out or wider variation, or no median-step improvement on completed
pairs. On the RTX PRO 6000 in v13 require cumulative `/act` ≤60 s with legal
16-action returns, and combined measured peak below the dashboard limit with
headroom (64 GiB is a demonstrated lower bound, not a published limit). Check cold start plus warmup
and a full offline repetition with the SafetyBox enabled before considering real-arm use.

**Re-run the public waypoint trial.** From the repo root with the Modal training/eval
environment authenticated to `matteo-marelli122`, pass any published FLUX adapter's full HF
revision (the example is step 4900) and a new output directory:

```sh
python -m tools.train.flux.waypoint_eval 103abe0bd60d740c0f760bfcb3df09ddca4a8d08 \
  --output runs/b28-waypoint-4900 --logs ~/.local/rc-b28-continuation/contact-watcher \
  --billing-start 2026-11-28 --phase-start 2026-11-28T19:59:00+00:00 --baseline 36.88918 --budget 150
```

The command stages `arch/scene-cand@da204bf` and reader weights from
`JobSeekers/rc-policy-weights@c5bf134`, and compares waypoint-then-FLUX with the same
ScenePolicy scripted-only controller on `bolt_to_tray` and `bolt_and_nut_to_fixture`.
Both variants use seeds 0–9 and enforced safety, with the same 60 mm handoff and 250 mm
learned-approach guards, two denoising steps, and 32-action plans in legal 16-action
replies. The output includes raw per-repetition metrics and trajectories and a
`gate.json` with paired point differences and seed-blocked 95% confidence interval.
A public-simulation pass requires zero hybrid protective stops, zero hybrid reps
at or above 150 N, and a positive lower confidence bound versus scripted-only.
It is not a judged or real-arm readiness decision. Use the corresponding accounting
arguments and shared log directory for another phase. The trial reserves $3 against
posted spend and outstanding commitments before launching. Pass
`--confirmed-zero-charge APP_ID` for each stopped app verified to have incurred no charge.
For an input-only smoke test, pass just the revision and `--stage-only`.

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
