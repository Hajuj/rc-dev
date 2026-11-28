# tools/train (owner: Mohamad infra + E2E; Ricktho perception)

- `train_perception.py` (Ricktho, B16): keypoint/heatmap net on datagen renders; writes `perception/model.safetensors`
  + `perception/config.json`.
- E2E baseline (Mohamad, B23): ACT or SmolVLA on expert data + `w3joe/reality-check-dataset` (revision `v3.0`; its actions
  are absolute next joint positions, convert them to deltas for our contract).
- Optional FLUX 3 Action LoRA (B28): ship merged, or base + adapter as subfolders; NATTEN flex-fna (KSI-030).

Every training script calls `tools.hf_push.push("model", out_dir, repo_name, ...)` at the end and every
`--push-every` epochs, so overnight runs publish without a human. The submission model repo (`JobSeekers/rc-policy-weights`, `SUBMISSION_MODEL_REPO`)
assembles the components as subfolders. A100/H100 only for large training.
