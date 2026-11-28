# B34 research: learned components for the time we have (Sat 28 Nov, ~14:30 London)

## One-page recommendation

**FLUX 3 Action (B28): licence is no longer the blocker; latency and precision are. Side bet only.**
- The FLUX Kommunity License v1.0 §3 lets us distribute the model and our derivatives (LoRA or merged) for Non-Commercial Purposes if we ship `LICENSE.md`, a `NOTICE` with the attribution text, and a statement that we modified it. Nothing in it requires gating. Ungated mirrors exist, one from another Reality Check team today.
- Open risk: "Non-Commercial Purpose" excludes any "direct or indirect payment arising from the use". Ask BFL/organisers in writing: *"Under FLUX Kommunity License v1.0 §1.c/§3, may we publish flux-3-action-droid plus our fine-tune in a public, ungated HF repo with LICENSE.md and NOTICE, and is entering Reality Check (prizes, real-arm final) a Non-Commercial Purpose?"*
- Go only if all hold by 19:00: (1) written yes; (2) in the v13 image (NATTEN flex-fna) one 32-action plan takes ≤ 1.0 s warm and peak memory is under the dashboard limit; (3) the config's hub ids for VAE/text encoder are rewritten to `/weights` paths and it loads offline.
- Even on go: coarse transport only, scripted insert finishes. BFL marks DROID LoRA experimental. Never distil FLUX outputs into ACT (§4.b).

**E2E baseline (B23): ACT, not SmolVLA or Diffusion Policy.** ACT trains from scratch in 2–4 GPU hours on 500–2,000 episodes, runs in ~10 ms, needs < 2 GB, and has no licence question. Train on absolute joint targets (convert to clamped deltas at runtime), chunk 16–32, all three cameras plus goal images. Expect coarse success on seen combinations, poor mm precision and weak hidden-task generalisation: a comparison, not the submission.

**Insert correction (B31): direct residual regression, InsertionNet style.** Wrist crop centred on the FK-predicted seat, small ResNet-18/ConvNeXt-tiny, outputs (dx, dy, sin/cos dyaw) plus a log-variance for gating; apply iteratively 2–3 times, clamp each step to ±3 mm. Labels come free from injected offsets (±8 mm, ±10°), sampled along the descent. 20–50k images, under 1 h training. Target ≤ 1 mm median after two iterations, against 2.5–5 mm clearance.

**Residual RL (B39): only for one skill, state-based, small.** PPO residual (≤ 2–3 mm, ≤ 3° per step) on top of the scripted skill, privileged state with noise matched to perception error, sparse success plus Q reward, render off, 64–256 CPU envs. Feasible overnight for insert, not for image distillation. Run CEM tuning (B32) first.

**Perception sim-to-real (hours):** segment on hue/chroma (cyan fixture) rather than brightness, with grey-world or fixture-referenced white balance; fit known geometry (plane at 115 mm, hole circles) instead of trusting pixels; augment any learned net with colour jitter, gamma, blur, JPEG, noise, cut-paste distractors; validate on the 90 real episodes' wrist frames today. Cosmos Transfer only if `real_cell` plus real frames fail.

## Sources

FLUX 3 Action
- Model card (gated; card text readable): https://huggingface.co/black-forest-labs/flux-3-action-droid
- HF API metadata (gated "auto", licence "other"/flux-kommunity-license, file list): https://huggingface.co/api/models/black-forest-labs/flux-3-action-droid and https://huggingface.co/api/models/black-forest-labs/flux-3-action-base
- Licence text, read from an ungated mirror whose `LICENSE.md` has the same size (19,593 bytes) as the official file; I did not accept the gate: https://huggingface.co/ml-resources/flux-3-action-base/blob/main/LICENSE.md
- Another Reality Check team's ungated re-upload (created 28 Nov 13:30 UTC, with LICENSE.md, NOTICE.txt, text_encoder/LICENSE.txt): https://huggingface.co/shng2025/reality-check-hackathon__flux-3-action-base
- Other ungated mirrors/derivatives: https://huggingface.co/fal/Flux-3-Action-DROID-BF16-FlashPack , https://huggingface.co/Zstan123/flux-3-action-base , https://huggingface.co/Oskrt/flux-3-action-so101-haller-pen-lora
- BFL inference docs: https://docs.bfl.ai/flux_3/flux3_action_inference
- BFL fine-tuning docs (full fine-tune, new embodiments): https://docs.bfl.ai/flux_3/flux3_action_finetuning
- LeRobot FLUX 3 docs (LoRA recipe): https://huggingface.co/docs/lerobot/flux3
- Code and setup: https://github.com/black-forest-labs/flux-action , https://github.com/black-forest-labs/flux-action/blob/main/docs/setup.md
- RTX 5090 latency report (community): https://huggingface.co/spaces/hp-l33/flux3-action-rtx5090-report
- Pack: `pack/contestants/KNOWN-ISSUES.md` KSI-030, `SUBMIT.md` "Your model", `pack/runtime/locks/requirements.amd64.txt`

Organisers' data
- Dataset card: https://huggingface.co/datasets/w3joe/reality-check-dataset
- `w3joe/rc-flux-droid-lora-ema`: https://huggingface.co/w3joe/rc-flux-droid-lora-ema returns HTTP 401 (private, gated-hidden or removed). Not verified.

E2E policies
- ACT: https://arxiv.org/abs/2304.13705
- Diffusion Policy: https://arxiv.org/abs/2303.04137
- SmolVLA: https://arxiv.org/abs/2506.01844 , https://huggingface.co/blog/smolvla
- "From 12 to 200 Demonstrations" (ACT, DP, SmolVLA, pi0.5 on SO-101): https://arxiv.org/abs/2610.37170
- LeRobot library paper: https://arxiv.org/abs/2602.22818 (latency table not readable through my fetch)

Insertion and residual RL
- InsertionNet: https://arxiv.org/abs/2104.14223 ; InsertionNet 2.0: https://arxiv.org/abs/2203.01153
- Residual Policy Learning (Silver et al.): https://arxiv.org/abs/1812.06298
- Residual RL for Robot Control (Johannink et al.): https://arxiv.org/abs/1812.03201
- ResiP, From Imitation to Refinement: https://arxiv.org/abs/2407.16677
- IndustReal (sim-to-real insertion with RL): https://arxiv.org/abs/2305.17110
- Learning by Cheating (privileged teacher, student distillation): https://arxiv.org/abs/1912.12294

Sim-to-real
- Domain randomisation (Tobin et al.): https://arxiv.org/abs/1703.06907
- Cosmos Transfer: https://arxiv.org/abs/2503.14492

The last ten arXiv entries (ACT, DP, SmolVLA, InsertionNet, RPL, Johannink, IndustReal, LbC, DR, Cosmos) are cited from memory; only InsertionNet, ResiP and 2610.37170 were re-checked by search today.

## Appendix: facts with numbers

### FLUX 3 Action

Licence (FLUX Kommunity License v1.0)
- §2.a grants a right to "access, use, create Derivatives of, and Distribute the FLUX Model and Derivatives" for Non-Commercial Purposes, "including non-commercial Robotics Uses".
- §3 Distribution conditions: (a) give recipients a copy of the licence and state that rights come directly from BFL; (b) show the Attribution Notice, for example in a Notice file; (c) for derivatives, add a statement that you modified the model, and do not imply BFL endorsement.
- §1.c Non-Commercial Purpose: only "so far as you do not receive any direct or indirect payment arising from the use". Prize money is the unclear point. "Robotics Uses" is defined around production systems; non-commercial robotics is allowed.
- §4.b: no using the model, derivatives or outputs "to improve any other artificial intelligence model that performs any function similar". Do not train ACT on FLUX rollouts.
- §6: high-risk use (machinery damage) is at our own risk and needs our own safety layer. We have one (`policy/safety.py`).
- §8.b: BFL may terminate at any time on notice.
- Gating on the official repos is "auto" (click-through, shares account info with BFL). The licence itself imposes no gating duty on redistributors.
- The Qwen3-VL-4B-Instruct text encoder is Apache-2.0; keep its licence file in `text_encoder/`.
- Code (`flux-action`) is Apache-2.0 per news summaries; not checked in the repo itself.

Model
- 7B parameters, BF16 safetensors. Roughly 28% of DiT parameters (image/audio streams) are filtered at load.
- Sizes: base DiT 13.97 GB, video VAE 2.51 GB, text encoder 8.88 GB (25.4 GB total). DROID checkpoint 13.9 GB; the official DROID repo is ~63 GB with variants (fp8r, gd, gd-fp8r, sd, sd-fp8r).
- Memory: about 32 GB GPU in BF16 on an H200; fits 24 GB with `--quantize fp8 --offload-text-encoder`. Moving Qwen to CPU frees about 8.3 GiB of VRAM, but the contest limit is CPU + GPU combined, so that does not help us.
- DROID inputs: task string; three cameras `images.wrist`, `images.left`, `images.right` at 3x360x640 composed on a 544x736 canvas (same resolution as ours); state of 7 joints (rad) plus gripper closed fraction.
- DROID outputs: `(1, 32, 8)` absolute joint targets plus gripper, 32 actions at 15 Hz (2.13 s). Not end-effector. No real-time chunking or async support.
- Sampling: 4 Cosmos UniPC steps, shift 5, video guidance 4, action guidance 1. The step-distilled variant uses 1 step with guidance 1.
- The fp8r/gd/sd variants "are not drop-in LeRobot policies"; they need the native `flux_action` loader, which is not in the image lock file and would have to be vendored under `policy/`.
- `config.json` holds hub ids (`video_vae_id`, `text_encoder_id` = `black-forest-labs/flux-3-action-base:...@62878e29`). These fail offline and must be rewritten to local paths.
- LeRobot: `from lerobot.policies.flux3 import Flux3Policy`. Whether lerobot 0.7.0 in the image ships `flux3` is not verified; KSI-030 says an SO-101 checkpoint loaded in v13.

Latency
- BFL: 76–79 ms per 32-action plan on an H200, BF16, 512x512 single-camera game config.
- Community, RTX 5090, DROID: 1,396–1,409 ms warm `predict_action_chunk` in BF16; 685 ms with FP8 projections plus SageAttention2. Excludes text encoding and warmup.
- RTX PRO 6000 with the non-compiled NATTEN flex-fna backend: unknown; must be measured (B28).
- Budget arithmetic: 1,200 sim steps at 20 Hz = 60 s; one 32-action plan at 15 Hz covers ~43 sim steps, so 28 plans per rep if executed fully (2.1 s open loop), or 56 if we replan every 16 actions. At 1.4 s per plan that is 39 s or 79 s. With the 60 s dashboard budget, only the open-loop or the distilled/fp8 path fits.
- Resampling 15 Hz targets to 20 Hz joint deltas clamped to 0.05 rad/step is our job.

LoRA recipe (LeRobot `examples/flux3/lora.json`)
- Rank 32, alpha 32, lr 1e-4 (heads 5e-4), EMA 0.999, bf16, gradient checkpointing, batch 2 x accumulation 4, 10,000 microsteps (2,500 updates) on 1 GPU; larger budget 4 GPUs x batch 8, 14,000 microsteps.
- LoRA adapts the trunk; action and conditioning heads train in full. Adapters are not merged automatically; SUBMIT.md wants merged, or base plus adapter as subfolders.
- BFL marks DROID task adaptation "Experimental": end-to-end DROID PEFT "not yet validated".
- A new embodiment (6 joints, not 7) officially goes through the standalone `flux-action` trainer from the base: 3,000 updates took ~5 h on 7 H200s or 1 h 45 min on 32 H200s. That is out of our budget; the cheap route is padding to 8 channels on the DROID heads, which is untested.
- Reference point from another hackathon (SO-101 pen insertion, 84 demos, LoRA 10k microsteps): 3 of 5 and 2 of 3 real inserts, 3.15° held-out arm MAE. That is far from mm precision.
- Adapter size: ~472 MB.

Organisers' artefacts
- `w3joe/reality-check-dataset` v3.0: LeRobot v3, 90 episodes (was 93), 22,410 frames, 11.2 GB, 20 fps, cameras left/right/wrist at 640x360, UR12e + Robotiq 2F-140.
- Tasks: `bolt_to_tray` 47, `bolt_to_fixture` 18, `nut_to_fixture` 25; 59 human demos and 31 policy rollouts mixed.
- `observation.state` 7 (6 joints + gripper opening), `observation.velocity` 6, `action` 7 = next measured absolute joint positions + gripper command. Gripper 0 = closed, 1 = open (opposite of FLUX DROID).
- Some episodes have J6 offset by +2π. Not hardware-synchronised. No licence stated. Footage includes people. PLAN.md says 93 episodes; it is 90 now.
- `w3joe/rc-flux-droid-lora-ema`: inaccessible (401). The BRIEF's description (1,300 scripted demos, end-effector heads, scripted finisher and vision-IK fallback) could not be confirmed.

### E2E baseline

| | ACT | Diffusion Policy | SmolVLA |
|---|---|---|---|
| Parameters | ~80M | ~260M (CNN/UNet) | ~450M |
| Pretrained weights to re-upload | ResNet-18 only (BSD) | ResNet-18 only | SmolVLM2 base (Apache-2.0) |
| Training, 1 GPU, 1k episodes | 2–4 h | 6–12 h | 4–8 h fine-tune |
| Inference | ~5–15 ms per chunk | 50–150 ms (10 DDIM steps) | 50–100 ms (10 flow steps) |
| Memory | < 2 GB | 2–4 GB | 2–4 GB |
| Language / goal images | None natively; add task id or goal image as an extra camera | Same | Language yes |

- Evidence: on one SO-101 pick-and-place, ACT went from 1/40 at 12 demos to 37/40 at 100 demos; SmolVLA and Diffusion Policy peaked near 50%, and SmolVLA failed to start moving in 47% of episodes (arXiv 2610.37170, one task, one arm).
- ACT's own paper reports 80–90% on fine bimanual tasks from 50 demos at about 1 mm scale, on a fixed scene.
- Scripted-expert data is unimodal, which suits ACT's L1/CVAE loss; diffusion's multimodality advantage is not needed.
- Timing figures in the table are my estimates from the papers and common experience, not measured in the v13 image.
- Hidden tasks recombine part and seat. BC interpolates poorly to unseen combinations unless the goal images are an input; without them expect near zero on hidden tasks.

### Insert correction

- InsertionNet: residual regression from a wrist camera (plus force), active only near the hole, with labels from "backward learning" (start inserted, move out by a known offset, the label is the way back). InsertionNet 2.0: two cameras, > 97.5% over 200 trials on 16 real insertion tasks. We get the same labels for free in sim by injecting a known offset.
- Design choices: regression is one forward pass and the simplest; keypoints (hole centre, part tip) add an interpretable check and work with our known geometry, at the cost of labelling code; classical visual servoing on the hole ellipse is the no-training baseline and should be the fallback when confidence is low.
- Monocular wrist views are ambiguous in depth; we know the height from FK and the 115 mm fixture top, so feed height as an input.
- Typical accuracy: 0.5–1.5 mm at 0.5–0.8 mm/px after 2–3 iterations (my estimate; the InsertionNet papers report success rates, not mm error).
- The held part hides the seat from the wrist camera at the end; measure before the last 2–3 cm and include the occlusion in the training images.

### Residual RL

- Residual Policy Learning and Residual RL for Robot Control: learn a small additive correction on a hand-written controller; contact-rich insertion is their main example; learning starts from the controller's success rate rather than zero.
- ResiP: PPO residual on a frozen chunked BC policy reached ~98% on a furniture assembly step from 50 demos, in a GPU-parallel simulator with thousands of envs, then distilled to images. IndustReal: PPO with privileged state for sub-mm insertion, also in thousands of GPU envs.
- Our case: CPU MuJoCo, one episode per engine process. With 128 workers at roughly real time or better, an insert-only episode of ~100 steps gives on the order of 1–3M steps overnight. Enough for a low-dimensional state residual on one skill; not enough for image-based RL.
- Recipe: observation = controller phase, TCP pose relative to the estimated seat, joint torque/tracking error, gripper state; action = bounded Cartesian residual mapped through IK; zero-initialised last layer; perception noise added to the seat estimate from the first step; accept only on the B39 done-when.
- Teacher–student distillation to images (Learning by Cheating) is a second overnight job on its own. Skip it; B31 already supplies the image-based correction.
- stable-baselines3 and torchrl are not in the image lock, which matters only for inference: export the actor as plain torch weights.

### Perception sim-to-real, in hours

- Colour: cyan is far from grey PLA and the table in hue and in Lab a*/b*; threshold in chroma space and normalise white balance (grey world, or scale so the fixture's median hue matches the reference). Grey parts have near-zero chroma: segment them as "not table, not fixture" plus shape, not by an absolute grey value.
- Geometry over appearance: plane fit at the known top height, circle/hex fits to known seat dimensions, RANSAC, and reprojection residual as the confidence.
- Randomise in sim: light direction and intensity, exposure, colour temperature, texture and colour of table, fixture cyan ±15° hue, part grey level and specularity, camera pose within the engine's jitter bounds.
- Image augmentation for any learned net (albumentations and kornia are in the image): brightness, contrast, gamma, hue, Gaussian and motion blur, JPEG quality 40–90, sensor noise, random shadows, cut-paste of real backgrounds from the 90 real episodes.
- Real check today: run perception v0 on wrist and side frames of `w3joe/reality-check-dataset` (real UR12e, same cameras and resolution) and count fixture and part detections. This is the cheapest sim-to-real signal we have.
- Cosmos Transfer: generation takes minutes per clip on an H100 and labels survive only approximately (edges move by pixels), which hurts mm-level keypoint labels. Use it only for detector-level robustness, and only if the real-frame check fails (B37 b).
