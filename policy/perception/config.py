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

# A bore opening seen from the home wrist pose spans ~10–25 px across; smaller holes are noise.
BORE_MIN_AREA_PX: float = 12.0
# Bore holes are solid blobs (area / convex-hull area near 1); hex-pocket outlines are thin rings (< 0.65).
BORE_MIN_SOLIDITY: float = 0.8
# Candidate holes considered when matching the three bores (spurious dark blobs can add a few).
BORE_MAX_CANDIDATES: int = 6
# A bore fit worse than this RMS (metres) is rejected (wrong holes or bad segmentation).
FIT_RMS_REJECT_M: float = 0.006
# Fixed-radius rim fit: Gauss-Newton iterations, and the fewest near-side points before using the whole rim.
RIM_FIT_ITERATIONS: int = 20
RIM_MIN_POINTS: int = 6
# Each bore has an 8 mm mouth chamfer; its shading moves the visible near-side rim towards the camera.
# Measured offset (towards the camera, metres) from the home wrist view, sim seeds 24-35 x 2 tasks x 4 rooms
# (std 0.3 / 0.3 / 0.9 mm for m30 / m24 / m16). Valid for top-down views ~0.5 m away; re-check on real images.
BORE_RIM_BIAS_TOWARDS_CAMERA_M: dict[str, float] = {"bore_m16": 0.0041, "bore_m24": 0.0037, "bore_m30": 0.0012}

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
