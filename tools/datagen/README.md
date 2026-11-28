# tools/datagen (owner: Mohamad)

Modal jobs that run the expert across seeds x rooms x tasks (public + `tools/tasks_extra`) and write
LeRobot v3 episodes (20 Hz, wrist/left/right 640x360, 6 joints + gripper) and perception labels
(part/fixture poses, keypoints, masks) from engine ground truth.

Each job pushes its own output with `push("dataset", out, name, board=False)` (HF secret attached); the local
entrypoint pins it on BOARD.md. Dataset cards carry the SimReady attribution (`policy.common.kit.SIMREADY_ATTRIBUTION`,
CC BY 4.0). L4/T4 for rendering; team cap $500.

    modal run tools/datagen/modal_app.py --task bolt_to_tray --seeds 0-99 --repo-name datagen-smoke
