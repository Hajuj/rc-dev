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
SIDE_CAMERA_POSES: dict[str, tuple[tuple[float, float, float], tuple[float, ...]]] = {
    "left": (
        (1.0258, 0.3027, 0.0043),
        (-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419),
    ),
    "right": (
        (1.1212, -0.1976, 0.3731),
        (0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777),
    ),
}

# Fixture v3 geometry (pack assets/fixture/fixture_v3.json, fixture-local metres).
FIXTURE_TOP_ABOVE_TABLE_M: float = 0.115
FIXTURE_BLOCK_X_M: tuple[float, float] = (-0.026, 0.125)
FIXTURE_BLOCK_Y_M: tuple[float, float] = (-0.115, 0.115)
FIXTURE_TRAY_X_M: tuple[float, float] = (-0.125, -0.026)
FIXTURE_TRAY_Y_M: tuple[float, float] = (-0.115, 0.115)
FIXTURE_TRAY_WALL_Z_M: float = 0.022

# Cyan segmentation (OpenCV HSV: H in 0..180). Fixture rgba (0.27, 0.79, 0.95) is H ≈ 98; shade varies ±10%
# and arm shadows drop V to ~60-160 while preserving hue and saturation.
CYAN_HUE_MIN: int = 85
CYAN_HUE_MAX: int = 110
CYAN_SAT_MIN: int = 90
CYAN_VAL_MIN: int = 45

# 3-D silhouette registration + local-contrast bore verification (B12).
FIXTURE_MIN_AREA_PX: float = 300.0
FIXTURE_BORDER_MARGIN_PX: int = 3
FIXTURE_MIN_BOUNDARY_PTS: int = 30
FIXTURE_MAX_BOUNDARY_PTS: int = 64
FIXTURE_SNAP_BOUNDARY_PTS: int = 32
FIXTURE_SNAP_ITERATIONS: int = 2
FIXTURE_COARSE_YAW_STEP_DEG: int = 15
FIXTURE_COARSE_HALF_M: float = 0.08
FIXTURE_SIDE_COARSE_HALF_M: float = 0.12
FIXTURE_COARSE_GRID_N: int = 5
FIXTURE_STAGE2_HALF_M: float = 0.04
FIXTURE_CENTROID_Z_M: float = 0.065
FIXTURE_MIN_IN_VIEW_SAMPLES: int = 16
FIXTURE_OUTSIDE_PENALTY: float = 0.85
FIXTURE_GN_ITERATIONS: int = 7
FIXTURE_GN_HUBER_PX: float = 2.0
FIXTURE_GN_DAMPING: float = 1e-3
FIXTURE_GN_MAX_STEP_M: float = 0.025
FIXTURE_GN_MAX_STEP_RAD: float = 0.20
FIXTURE_INLIER_PX: float = 2.0
FIXTURE_EARLY_EXIT_IOU: float = 0.94
FIXTURE_EARLY_EXIT_INLIER: float = 0.90
FIXTURE_BORE_CONTRAST_MIN: float = 25.0
FIXTURE_BORE_RING_PAD_PX: int = 6
FIXTURE_MIN_CONFIDENCE: float = 0.35
FIXTURE_IOU_FLOOR: float = 0.80
FIXTURE_INLIER_FLOOR: float = 0.50
# Side views have ±1.5-5 cm camera jitter, so their fallback confidence stays below 0.5 (never confidently wrong).
FIXTURE_SIDE_MAX_CONFIDENCE: float = 0.45

# Legacy bore-rim constants kept for compatibility with existing callers/tests.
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
