# policy/controller (owner: Sean)

One shared controller for the submission **and** the expert (`tools/expert/` feeds it privileged state).

- Input: `SceneEstimate` + `TaskSpec` (`policy/common/types.py`) and the commanded joint target.
- Output: `joint_delta` actions, ≤ 0.05 rad per joint per step, grouped into chunks of ≤ 16.
- Per placement: pregrasp → align → descend → grasp → lift → reorient → over seat → insert → release → retreat.
  Each phase has an exit test; grasp and insert have a verify step (re-perceive, retry or regrasp).
- IK: mink on the engine's MuJoCo model (`policy/kinematics.py`, B04/B05); ikpy fallback. Pick the IK branch
  that keeps the wrist-1 capsule above the table (api.md "Robot model notes").
- Grasp by start state: lying bolt (side grasp, then regrasp to head-up), bolt on head, leaning bolt,
  nut flat / on edge (flats aligned to the pocket yaw), washer flat (rim grasp).

Done-when for each piece is in BOARD.md (B04–B11).
