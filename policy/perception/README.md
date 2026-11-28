# policy/perception (owner: Ricktho)

`Perception.estimate(obs) -> SceneEstimate` (`policy/common/types.py`).

- **Fixture (B12, done):** `fixture.estimate_fixture(bgr, camera)`, from the **step-0 wrist view** (at HOME_Q the
  wrist camera looks down at the whole fixture top from ~0.5 m). Lit cyan top face (hue + Otsu on V) → the three
  bore holes → fixed-radius near-rim circle fits on the 115 mm top plane, minus a calibrated mouth-chamfer offset
  (`config.BORE_RIM_BIAS_TOWARDS_CAMERA_M`) → rigid 2-D fit to `kit.py`. 100/100 found on 50 seeds × 2 tasks × 4
  rooms: xy median 0.51 mm / p95 1.05 mm / max 1.52 mm, yaw median 0.06° / max 0.35°; ~10 ms incl. JPEG decode.
  Needs the wrist camera pose: `camera.wrist_camera(tool0_position, tool0_rotation)` with tool0 from FK on `joint_pos`.
  Eval: `python tools/train/perception/eval_fixture.py --seeds 0-49 --out runs/<HHMM>-b12`.
- **Parts (B13):** grey part detection, kind and size from the SimReady kit dimensions (`policy/common/kit.py`),
  start state from the footprint/height.
- **Extrinsics (B14):** side cameras jitter ±1.5 cm/±1.5° per episode (more in some judged reps); refine them
  per episode using the fixture as the calibration target. Nominal intrinsics/extrinsics: `pack/engine/rc_engine/assets/cell/cell.json`.
- **Wrist refinement (B15):** before grasp and before insert.
- **v1 learned (B16):** keypoint/heatmap net trained on datagen renders (labels free from the engine), weights in
  the HF model repo under `perception/`, loaded from `RC_WEIGHTS_DIR`.

Runs only at key moments (episode start, pre-grasp, pre-place) to stay inside the 90 s `/act` budget.
