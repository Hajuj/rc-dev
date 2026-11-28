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
FIXTURE_MAX_BOUNDARY_PTS: int = 48
FIXTURE_SNAP_BOUNDARY_PTS: int = 16
FIXTURE_SNAP_ITERATIONS: int = 2
FIXTURE_COARSE_YAW_STEP_DEG: int = 15
FIXTURE_COARSE_HALF_M: float = 0.08
FIXTURE_SIDE_COARSE_HALF_M: float = 0.12
FIXTURE_COARSE_GRID_N: int = 5
FIXTURE_STAGE2_HALF_M: float = 0.04
FIXTURE_CENTROID_Z_M: float = 0.065
FIXTURE_MIN_IN_VIEW_SAMPLES: int = 16
FIXTURE_OUTSIDE_PENALTY: float = 0.85
FIXTURE_GN_ITERATIONS: int = 6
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

# Step-0 part detection (B13a). Grey PLA (0.60, 0.61, 0.62) ±4% (up to ±8% in eval) under 4000-7500 K light.
PART_SAT_MAX: int = 58
PART_VAL_MIN: int = 75
# Brighter than the local background (median over this odd kernel) by at least this much (V units).
PART_BACKGROUND_KERNEL_PX: int = 41
PART_CONTRAST_MIN: int = 34
PART_CONTRAST_RATIO_MIN: float = 1.28
# Every candidate blob must contain a bright grey-PLA core (p90 of V and V - max(bg, shadow_floor)) to reject wood scuffs & shadow edges.
PART_BG_SHADOW_FLOOR: int = 65
PART_PEAK_CONTRAST_MIN: int = 72
PART_PEAK_VAL_MIN: int = 136
PART_CLOSE_KERNEL_PX: int = 5
PART_MIN_AREA_PX: int = 35
PART_SIDE_MIN_AREA_PX: int = 12
PART_BORDER_MARGIN_PX: int = 4
# Elongated blobs (lying bolts) use minAreaRect centre so the wider head does not bias the midpoint.
PART_ELONGATED_ASPECT: float = 1.65
# Parts lie 1–60 mm high; back-projecting at 12 mm keeps single-view height error small (6 mm for grazing left view).
PART_ASSUMED_HEIGHT_M: float = 0.012
PART_LEFT_ASSUMED_HEIGHT_M: float = 0.006
PART_HEIGHT_BOUNDS_M: tuple[float, float] = (0.001, 0.072)
# Max ray skew (metres) to use (wrist, right) triangulated z instead of PART_ASSUMED_HEIGHT_M.
PART_TRIANGULATE_Z_SKEW_M: float = 0.012
# Max XY shift (metres) allowed when adjusting wrist height via triangulation (guards against bad side matches).
PART_TRIANGULATE_MAX_XY_SHIFT_M: float = 0.020
# Minimum triangulated height above table to override an elongated blob's z (catches leaning/standing bolts).
PART_TALL_ELONGATED_HEIGHT_M: float = 0.032
# Highlights can split one part into blobs; blobs closer than this on the table are one part.
PART_MERGE_RADIUS_M: float = 0.026
# Cross-view association gate (metres on table plane or 3D ray skew) and triangulation consistency limit (metres).
PART_CROSS_VIEW_MATCH_M: float = 0.032
PART_TRIANGULATE_MAX_RAY_DIST_M: float = 0.022
PART_STEP0_CONFIDENCE: float = 0.5
# Workspace bounds strictly inside the physical table (cell.json: x in [0.089, 1.153], y in [-1.238, 1.310]).
PART_TABLE_X_BOUNDS_M: tuple[float, float] = (0.16, 1.08)
PART_TABLE_Y_BOUNDS_M: tuple[float, float] = (-0.85, 0.85)
# Nominal side-camera poses in base_link (pack assets/cell/cell.json); calibrated per episode against the fixture.
PART_SIDE_CAMERAS: dict[str, dict[str, object]] = {
    "left": {
        "pos": (1.0258, 0.3027, 0.0043),
        "xyaxes": (-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419),
        "fovy": SIDE_FOVY_DEG,
    },
    "right": {
        "pos": (1.1212, -0.1976, 0.3731),
        "xyaxes": (0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777),
        "fovy": SIDE_FOVY_DEG,
    },
}
# Fixture outer geometry (fixture_v3.json, metres) for cyan masking and side-camera silhouette calibration.
PART_FIXTURE_BLOCK_X_M: tuple[float, float] = (-0.026, 0.125)
PART_FIXTURE_BLOCK_Y_M: tuple[float, float] = (-0.115, 0.115)
PART_FIXTURE_BLOCK_Z_M: tuple[float, float] = (0.0, 0.115)
PART_FIXTURE_TRAY_X_M: tuple[float, float] = (-0.125, -0.026)
PART_FIXTURE_TRAY_Z_M: tuple[float, float] = (0.0, 0.022)
PART_CYAN_HUE_MIN: int = 80
PART_CYAN_HUE_MAX: int = 115
PART_CYAN_SAT_MIN: int = 70
PART_CYAN_VAL_MIN: int = 50
PART_FIXTURE_MASK_DILATE_PX: int = 5
PART_FIXTURE_MIN_AREA_PX: float = 400.0
# Side-camera 6-DOF silhouette calibration: prior stds (rad, m), Gauss-Newton steps and damping.
PART_SIDE_CAL_ROT_PRIOR_RAD: float = 0.06
PART_SIDE_CAL_POS_PRIOR_M: float = 0.06
PART_SIDE_CAL_ITERS: int = 6
PART_SIDE_CAL_DAMPING: float = 1e-2
# Minimum minor dimension (pixels) of a part blob; rejects 1-px wood-grain scratches.
PART_MIN_SHORT_SIDE_PX: float = 1.8
# Gripper fingers in the wrist view: dark/neutral regions connected to the bottom edge, widened by margin.
GRIPPER_VAL_MAX: int = 70
GRIPPER_PAD_VAL_MAX: int = 165
GRIPPER_PAD_SAT_MAX: int = 30
GRIPPER_MIN_AREA_PX: int = 250
GRIPPER_MARGIN_PX: int = 26

# Close-look rims on the fixture top plane (fixture_v3.json and fixture.py in the venue engine).
REFINE_BORE_CHAMFER_M: float = 0.008
REFINE_HEX_CHAMFER_M: float = 0.004
REFINE_BORE_FACETS: int = 24
# The coarse fixture prior shifts the seat by translation plus yaw times its lever arm.
REFINE_SEAT_SEARCH_M: float = 0.014
REFINE_SEAT_YAW_SEARCH_DEG: float = 4.0
REFINE_SEAT_COARSE_YAW_SAMPLES: int = 5
REFINE_SEAT_FINE_YAW_SEARCH_DEG: float = 1.5
REFINE_SEAT_FINE_YAW_SAMPLES: int = 7
# The shaded floor usually gives a stronger edge than the top rim.
REFINE_SEAT_PLANE_WEIGHTS: tuple[float, float] = (0.8, 0.2)
REFINE_SEAT_COARSE_STEP_M: float = 0.001
REFINE_SEAT_FINE_STEP_M: float = 0.00025
REFINE_SEAT_EDGE_PROBE_M: float = 0.00065
REFINE_SEAT_EDGE_MIN_CONTRAST: float = 4.0
REFINE_SEAT_EDGE_CONTRAST_CAP: float = 20.0
REFINE_SEAT_MIN_PEAK_SHARPNESS: float = 1.0  # Contrast units above the coarse grid median.
REFINE_SEAT_EDGE_MIN_SUPPORT: float = 0.45
REFINE_SEAT_WARP_M_PER_PX: float = 0.00045
REFINE_PART_SHORTLIST: int = 2
REFINE_PART_METAL_MASKS: tuple[tuple[int, int], ...] = ((35, 100), (45, 85))
REFINE_PART_METAL_CONFIDENCE: float = 0.80
