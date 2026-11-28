# B28: FLUX DROID benchmark and UR12e LoRA sketch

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
modal run tools/train/flux/modal_bench.py::main --gpu RTX-PRO-6000 --variant all
# Other supported Modal SKUs: L40S, B200, H100
```

Both packages come from the pinned official repo, BF16 at the root and FP8r at `variants/fp8r/`.
The standalone [FLUX Action Python API](https://github.com/black-forest-labs/flux-action/blob/aea7863fbbbda1e282fa7bde2054e290bf09b3f8/docs/setup.md#python-api)
loads both: the root has `config.native.json` alongside LeRobot's `config.json`; the FP8r
subfolder has native `config.json`. The dev job installs only the pinned loader into v13 with no
dependency upgrades and uses NATTEN `flex-fna` (contestant pack KSI-030). Weights and public
dataset shards are cached only on the Modal volume; no weights are re-uploaded. The model and the
referenced encoders must be accessible through the official sources. Neither the native loader with
v13's package versions nor FP8r on L40S has been verified by this CPU check.

CPU staging downloads each variant and the shared encoders into the private volume before
allocating GPUs. Each GPU variant has a fresh, single-use container and is capped at 20 minutes
at 8 CPUs / 64 GiB. At Modal's November 28 rates, all three variants on L40S, RTX PRO 6000
and B200 plus CPU staging cost at most $14.03 at the compute timeouts, excluding startup,
image build and storage. Check current rates before launching; use `--offload-text` to
measure a separate diagnostic with the text encoder offloaded to CPU. **No training spend until Mohamad
has accepted the HF terms and obtained a licence answer.** This benchmark is not evidence of
redistribution rights or of suitability for submission.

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
- The documented DROID boundary expects seven arm angles plus a **closed fraction**. For
  timing only, supply UR12e angles in the first six slots, a zero in the extra joint slot,
  and `1 - gripper_opening` last. The upstream policy handles its own internal gripper flips.
  Padding is not a kinematic correspondence and does not make a stock DROID checkpoint safe
  to execute on UR12e. For training, start with a padded, loss-masked seventh arm channel and
  train the state/action projections alongside LoRA. Compare against a six-arm-plus-gripper
  native head if the adapter or normalization makes padded training unsuitable.
- The public DROID API returns absolute targets at 15 Hz with a closed-fraction gripper.
  For a validated UR12e head, discard the padded output and map closure back to runner
  opening. Resample continuous arm targets to 20 Hz using the observation/target timestamps
  and use step/hold interpolation for the gripper. For each executable target, choose the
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
- **Pending gated config:** verify the actual packages' camera keys, widths, normalization,
  gripper flip settings, action parameterization, time horizon, sampler and encoder revisions.
  Derive training windows, loss masks and statistics from those settings, not guessed config
  literals. Verify that the training loader exposes a loss mask or implement one before
  using padded targets. Using the full 32×15 Hz plan to evaluate a 16×20 Hz serving chunk
  does not mean those horizons are interchangeable.

## Training mix and validation

Use successful B20 expert LeRobot episodes as the main source: 20 Hz camera/proprio/action
trajectories across seeds, rooms, wide variation and public/extra task compositions. B20 is
expected to also emit perception labels; keep privileged data out of model inputs. Oversample
curated human demonstrations from the official v3.0 release (90 episodes in Hub metadata;
the pack describes the initial 93), and admit policy rollouts only after quality checks. Start
with a 3:1 sim:real window sampler, stratify by skill, and compare with a sim-only ablation.
Split by episode, seed and source take before windowing to avoid leakage.

Real labels are next **measured** arm positions plus gripper command, not recorded controller
targets. Audit that distinction: preserve provenance, align label timestamps and action units,
and use B20 commanded absolute targets reconstructed from applied deltas where available.
Never substitute measured positions silently. Generate training windows consistently at the
checkpoint's verified rate, without crossing episode boundaries; use rejected expert attempts
for failure evaluation, not positive imitation labels. Freeze the video/text encoders initially,
fit LoRA in the trunk plus the UR12e state/action projections in BF16, and validate in the
judged engine on held-out proxy and wider-variation tasks against the scripted baseline. Start
with coarse transport only; the precision/contact skills stay scripted unless the learned
alternative proves better and meets safety, latency and memory limits.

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
