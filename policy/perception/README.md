# policy/perception (owner: Ricktho)

`Perception.estimate(obs) -> SceneEstimate` (`policy/common/types.py`).

- **v0 classical (B12–B13):** cyan fixture by colour, pose by PnP against `fixture_v3.json` geometry in both side
  views; grey parts by segmentation; kind and size from the SimReady kit dimensions (`policy/common/kit.py`);
  start state from the footprint/height.
- **Extrinsics (B14):** side cameras jitter ±1.5 cm/±1.5° per episode (more in some judged reps); refine them
  per episode using the fixture as the calibration target. Nominal intrinsics/extrinsics: `pack/engine/rc_engine/assets/cell/cell.json`.
- **Wrist refinement (B15):** before grasp and before insert.
- **v1 learned (B16):** keypoint/heatmap net trained on datagen renders (labels free from the engine), weights in
  the HF model repo under `perception/`, loaded from `RC_WEIGHTS_DIR`.

Runs only at key moments (episode start, pre-grasp, pre-place) to stay inside the 90 s `/act` budget.
