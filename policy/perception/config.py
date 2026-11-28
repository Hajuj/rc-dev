"""Perception constants: camera geometry (from the pack's cell.json / embodiment.py) and fit thresholds.

Lengths in metres, angles in degrees unless the name says otherwise. Frames: UR `base_link` (z up,
tabletop at z = -0.187), the same frame as `policy/common/types.py`.
"""
from __future__ import annotations

IMAGE_WIDTH: int = 640
IMAGE_HEIGHT: int = 360

# Wrist camera (Gemini 335Lg on the bracket): pinhole, 61.1° vertical FOV, rigidly mounted in `tool_mount`
# = tool0 · Rz(7π/8) (the bracket's dowel pin clocks the tool assembly; venue pack f864e36 embodiment.py).
# Pose = MuJoCo camera `pos` + `xyaxes` in tool_mount (embodiment.py WRIST_CAMERA_*).
WRIST_FOVY_DEG: float = 61.1
TOOL_MOUNT_YAW_RAD: float = 7.0 * 3.141592653589793 / 8.0
WRIST_POS_IN_MOUNT: tuple[float, float, float] = (0.0140, 0.1103, 0.0649)
WRIST_XYAXES_IN_MOUNT: tuple[float, ...] = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)

# Side cameras (Gemini 336 on tripods): nominal poses in base_link (pack assets/cell/cell.json).
# Each episode jitters them by up to ±1.5 cm / ±1.5° (more in judged eval reps), so they are coarse only.
SIDE_FOVY_DEG: float = 54.9

# Fixture top face height above the tabletop (fixture_v3.json block height; kit.FIXTURE_TOP_Z in mm).
FIXTURE_TOP_ABOVE_TABLE_M: float = 0.115

# Cyan segmentation (OpenCV HSV: H in 0..180). Fixture rgba (0.27, 0.79, 0.95) is H ≈ 98; shade varies ±6%.
CYAN_HUE_MIN: int = 85
CYAN_HUE_MAX: int = 110
CYAN_SAT_MIN: int = 90
CYAN_VAL_MIN: int = 60

# Fixture registration (B12): fixture_v3.json geometry, fixture-local mm.
FIXTURE_BLOCK_X_MM: tuple[float, float] = (-26.0, 125.0)
FIXTURE_BLOCK_Y_MM: tuple[float, float] = (-115.0, 115.0)
BORE_MOUTH_CHAMFER_MM: float = 8.0
HEX_MOUTH_CHAMFER_MM: float = 4.0
# Fewer cyan pixels than this: no fixture in view.
FIXTURE_MIN_FACE_PX: int = 400
# Opening (px) that cuts the thin tray rim off the block's top face.
FIXTURE_OPEN_PX: int = 5
# Edge points this close to the image border are where the fixture leaves the frame, not real edges.
FIXTURE_BORDER_MARGIN_PX: int = 3
FIXTURE_MAX_EDGE_POINTS: int = 1500
FIXTURE_MAX_FACE_POINTS: int = 3000
FIXTURE_MIN_EDGE_POINTS: int = 60
# Robust loss scale and inlier threshold on the top plane (metres).
FIXTURE_EDGE_SCALE_M: float = 0.001
FIXTURE_INLIER_M: float = 0.003
# Edge-inlier share that counts as full confidence (partly visible fixtures sit near 0.25).
FIXTURE_FULL_CONFIDENCE_INLIERS: float = 0.25
# Keep the edge refinement only if it loses < this much coarse score and moves < this far (m).
FIXTURE_REFINE_TOLERANCE: float = 0.01
FIXTURE_REFINE_MAX_MOVE_M: float = 0.006
FIXTURE_MAX_EVALS: int = 200
FIXTURE_YAW_GRID_DEG: int = 10
# Region alignment: model grid step (mm), fewest model points in view, Nelder-Mead starts kept.
FIXTURE_MODEL_GRID_MM: float = 4.0
FIXTURE_MIN_MODEL_IN_VIEW: int = 200
# Brute-force coarse grid: ±half (m) around the face centroid at step (m), then a fine step; model stride.
FIXTURE_COARSE_HALF_M: float = 0.1
FIXTURE_COARSE_STEP_M: float = 0.01
FIXTURE_FINE_STEP_M: float = 0.002
FIXTURE_COARSE_MODEL_STRIDE: int = 4
# Weight of the bore-hole layout check against the region overlap in the coarse search.
FIXTURE_BORE_WEIGHT: float = 1.0
# Edge refinement gates (m): outline points this close to the coarse outline are kept, twice.
FIXTURE_EDGE_GATES_M: tuple[float, ...] = (0.006, 0.003)
# The block-top edge in the lit-face mask sits this far inside the true edge (2 mm edge chamfer + mask inset).
FIXTURE_EDGE_INSET_MM: float = 2.0
# At least this fraction of the visible seat centres must fall in holes of the face (resolves the 180° flip).
FIXTURE_MIN_SEAT_SCORE: float = 0.5

# Step-0 part detection (B13a). Grey PLA (0.60, 0.61, 0.62) ±4% under 0.85–1.15 light: unsaturated and bright.
PART_SAT_MAX: int = 45
PART_VAL_MIN: int = 100
# Brighter than the local background (median over this odd kernel) by at least this much (V units).
PART_BACKGROUND_KERNEL_PX: int = 41
PART_CONTRAST_MIN: int = 35
PART_MIN_AREA_PX: int = 10
# Parts lie 1–60 mm high; back-projecting at 12 mm keeps the height error under ~1 cm from the home view.
PART_ASSUMED_HEIGHT_M: float = 0.012
# Highlights split one part into several blobs; blobs closer than this on the table are one part.
PART_MERGE_RADIUS_M: float = 0.03
PART_STEP0_CONFIDENCE: float = 0.5
# Gripper fingers in the wrist view: near-black regions touching the bottom edge, widened by this margin.
GRIPPER_VAL_MAX: int = 50
GRIPPER_MIN_AREA_PX: int = 400
GRIPPER_MARGIN_PX: int = 22
