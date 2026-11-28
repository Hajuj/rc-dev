"""Fixture pose (xy + yaw on the table) from a calibrated wrist view, with side-view fallback (B12).

Method:
1. Segment the fixture by cyan hue/saturation (shadow-invariant: arm shadows lower V but keep cyan
   hue and saturation). Take the largest outer contour and fill internal holes (bores/shadows).
2. Coarse 3-D silhouette search over all 360° around the back-projected centroid using the known
   3-D fixture geometry (block + tray from `fixture_v3.json`), then evaluate all four 90° cardinal
   rotations ranked by silhouette IoU + shadow-invariant local contrast at visible bore centres.
3. Fine Huber-weighted Gauss-Newton on the exact continuous 2-D signed distance from observed outer
   boundary pixels (excluding image borders) to the projected 3-D silhouette (`BLOCK ∪ TRAY`).
4. If the tray is absent (close-up or block-top-only view), fall back to the block-top silhouette
   disambiguated by bore local contrast. If the wrist view fails and `side_views` are provided,
   fall back to the nominal `cell.json` side cameras (confidence capped below 0.5).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import cv2
import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.kit import SEATS, FixtureSeat, SeatKind
from policy.common.types import FixtureEstimate

from . import config
from .camera import Camera, rotation_from_xyaxes

_BORES: list[FixtureSeat] = sorted((s for s in SEATS.values() if s.kind is SeatKind.HOLE), key=lambda s: s.size)
_PIXEL_CENTRE = 0.5


def _box_corners(
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z0: float,
    z1: float,
) -> np.ndarray:
    return np.array(
        [[x, y, z] for x in x_bounds for y in y_bounds for z in (z0, z1)],
        dtype=np.float32,
    )


_BLOCK_CORNERS = _box_corners(
    config.FIXTURE_BLOCK_X_M,
    config.FIXTURE_BLOCK_Y_M,
    0.0,
    config.FIXTURE_TOP_ABOVE_TABLE_M,
)
_TRAY_CORNERS = _box_corners(
    config.FIXTURE_TRAY_X_M,
    config.FIXTURE_TRAY_Y_M,
    0.0,
    config.FIXTURE_TRAY_WALL_Z_M,
)
_BLOCK_TOP_CORNERS = np.array(
    [
        [config.FIXTURE_BLOCK_X_M[0], config.FIXTURE_BLOCK_Y_M[0], config.FIXTURE_TOP_ABOVE_TABLE_M],
        [config.FIXTURE_BLOCK_X_M[1], config.FIXTURE_BLOCK_Y_M[0], config.FIXTURE_TOP_ABOVE_TABLE_M],
        [config.FIXTURE_BLOCK_X_M[1], config.FIXTURE_BLOCK_Y_M[1], config.FIXTURE_TOP_ABOVE_TABLE_M],
        [config.FIXTURE_BLOCK_X_M[0], config.FIXTURE_BLOCK_Y_M[1], config.FIXTURE_TOP_ABOVE_TABLE_M],
    ],
    dtype=np.float32,
)


def _make_coarse_templates(with_tray: bool) -> tuple[np.ndarray, int, np.ndarray]:
    """Precompute rotated 3-D sample points (interior + outside ring) for every coarse yaw."""
    bx0, bx1 = config.FIXTURE_BLOCK_X_M
    by0, by1 = config.FIXTURE_BLOCK_Y_M
    bx = np.linspace(bx0 + 0.008, bx1 - 0.008, 6)
    by = np.linspace(by0 + 0.010, by1 - 0.010, 7)
    bxx, byy = np.meshgrid(bx, by)
    block_top = np.column_stack([bxx.ravel(), byy.ravel(), np.full(bxx.size, config.FIXTURE_TOP_ABOVE_TABLE_M)])

    out_pts: list[list[float]] = []
    if with_tray:
        tx0, tx1 = config.FIXTURE_TRAY_X_M
        tx = np.linspace(tx0 + 0.008, tx1 - 0.008, 4)
        ty = np.linspace(by0 + 0.010, by1 - 0.010, 6)
        txx, tyy = np.meshgrid(tx, ty)
        tray_top = np.column_stack([txx.ravel(), tyy.ravel(), np.full(txx.size, config.FIXTURE_TRAY_WALL_Z_M)])
        interior = np.vstack([block_top, tray_top])
        for y in np.linspace(by0 + 0.010, by1 - 0.010, 7):
            out_pts.append([bx1 + 0.017, float(y), config.FIXTURE_TOP_ABOVE_TABLE_M])
            out_pts.append([tx0 - 0.017, float(y), 0.010])
        for x in np.linspace(bx0 + 0.006, bx1 - 0.005, 5):
            out_pts.append([float(x), by0 - 0.017, config.FIXTURE_TOP_ABOVE_TABLE_M])
            out_pts.append([float(x), by1 + 0.017, config.FIXTURE_TOP_ABOVE_TABLE_M])
        for x in np.linspace(tx0 + 0.005, tx1 - 0.004, 4):
            out_pts.append([float(x), by0 - 0.017, 0.010])
            out_pts.append([float(x), by1 + 0.017, 0.010])
    else:
        interior = block_top
        for y in np.linspace(by0 + 0.010, by1 - 0.010, 7):
            out_pts.append([bx1 + 0.017, float(y), config.FIXTURE_TOP_ABOVE_TABLE_M])
            out_pts.append([bx0 - 0.017, float(y), config.FIXTURE_TOP_ABOVE_TABLE_M])
        for x in np.linspace(bx0 + 0.006, bx1 - 0.005, 5):
            out_pts.append([float(x), by0 - 0.017, config.FIXTURE_TOP_ABOVE_TABLE_M])
            out_pts.append([float(x), by1 + 0.017, config.FIXTURE_TOP_ABOVE_TABLE_M])

    pts = np.vstack([interior, np.array(out_pts, dtype=float)]).astype(np.float32)
    yaws = np.radians(np.arange(0, 360, config.FIXTURE_COARSE_YAW_STEP_DEG, dtype=np.float32))
    rot_stack = []
    for yaw in yaws:
        c, s = math.cos(float(yaw)), math.sin(float(yaw))
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rot_stack.append(pts @ rot.T)
    return np.stack(rot_stack, axis=0), len(interior), yaws


_ROT_COARSE_FULL, _N_IN_FULL, _COARSE_YAWS = _make_coarse_templates(with_tray=True)
_ROT_COARSE_BLOCK, _N_IN_BLOCK, _ = _make_coarse_templates(with_tray=False)


def cyan_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of fixture-coloured pixels, robust to arm shadows."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([config.CYAN_HUE_MIN, config.CYAN_SAT_MIN, config.CYAN_VAL_MIN], np.uint8)
    hi = np.array([config.CYAN_HUE_MAX, 255, 255], np.uint8)
    mask = cv2.inRange(hsv, lo, hi)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _cyan_and_value(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw cyan mask (no erosion, preserves subpixel silhouette edge) plus HSV value channel."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([config.CYAN_HUE_MIN, config.CYAN_SAT_MIN, config.CYAN_VAL_MIN], np.uint8)
    hi = np.array([config.CYAN_HUE_MAX, 255, 255], np.uint8)
    return cv2.inRange(hsv, lo, hi), hsv[..., 2]


def _largest_filled(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Largest connected cyan silhouette (holes filled) and its outer contour (N, 2) float32."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros_like(mask), np.zeros((0, 2), np.float32)
    outer = max(contours, key=cv2.contourArea)
    if cv2.contourArea(outer) < config.FIXTURE_MIN_AREA_PX:
        return np.zeros_like(mask), np.zeros((0, 2), np.float32)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [outer], -1, 255, thickness=cv2.FILLED)
    return filled, outer.reshape(-1, 2).astype(np.float32)


def bright_top_face(bgr: np.ndarray) -> np.ndarray:
    """Shadow-robust mask of the fixture region (used by recovery look-pose targeting)."""
    filled, _ = _largest_filled(cyan_mask(bgr))
    return filled


def fit_rigid_2d(local_xy: np.ndarray, observed_xy: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares rotation + translation mapping local points onto observed ones.

    Returns (translation (2,), yaw rad, RMS residual m)."""
    lc, oc = local_xy.mean(axis=0), observed_xy.mean(axis=0)
    h = (local_xy - lc).T @ (observed_xy - oc)
    yaw = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    translation = oc - rot @ lc
    residual = observed_xy - (local_xy @ rot.T + translation)
    return translation, yaw, float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def nominal_side_cameras() -> dict[str, Camera]:
    """Nominal `cell.json` left and right side cameras in `base_link`."""
    return {
        name: Camera.from_fovy(
            config.SIDE_FOVY_DEG,
            rotation_from_xyaxes(xyaxes),
            np.asarray(pos, dtype=float),
        )
        for name, (pos, xyaxes) in config.SIDE_CAMERA_POSES.items()
    }


def _poly_signed_dist(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Signed distance (px) from pts (N, 2) to a convex polygon (M, 2): negative inside, positive outside."""
    a = poly
    b = np.empty_like(poly)
    b[:-1] = poly[1:]
    b[-1] = poly[0]
    ab = b - a
    ab_len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    ap = pts[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :], 0.0, 1.0)
    diff = pts[:, None, :] - (a[None, :, :] + t[:, :, None] * ab[None, :, :])
    min_d = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
    area2 = float(np.sum(a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]))
    cross = ab[None, :, 0] * ap[:, :, 1] - ab[None, :, 1] * ap[:, :, 0]
    inside = np.all(cross >= 0.0, axis=1) if area2 > 0 else np.all(cross <= 0.0, axis=1)
    return np.where(inside, -min_d, min_d)


def _project_box_hull(
    corners: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    cam_rot: np.ndarray,
    cam_pos: np.ndarray,
    fx: float,
    cx: float,
    cy: float,
) -> np.ndarray | None:
    cp = (corners @ rot.T + trans - cam_pos) @ cam_rot
    depth = -cp[:, 2]
    if np.any(depth <= 1e-4):
        return None
    uv = np.column_stack([cx + fx * cp[:, 0] / depth, cy - fx * cp[:, 1] / depth])
    return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)


def _union_signed_dist(pts: np.ndarray, camera: Camera, pose: np.ndarray, with_tray: bool) -> np.ndarray:
    c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    trans = np.array([float(pose[0]), float(pose[1]), TABLE_Z_M], dtype=np.float32)
    cam_rot = camera.rotation.astype(np.float32)
    cam_pos = camera.position.astype(np.float32)
    fx = float(camera.focal_px)
    cx, cy = camera.width * 0.5, camera.height * 0.5

    block_corners = _BLOCK_CORNERS if with_tray else _BLOCK_TOP_CORNERS
    h1 = _project_box_hull(block_corners, rot, trans, cam_rot, cam_pos, fx, cx, cy)
    if h1 is None:
        return np.full(len(pts), 100.0, dtype=np.float32)
    sd1 = _poly_signed_dist(pts, h1)
    if not with_tray:
        return sd1
    h2 = _project_box_hull(_TRAY_CORNERS, rot, trans, cam_rot, cam_pos, fx, cx, cy)
    if h2 is None:
        return sd1
    return np.minimum(sd1, _poly_signed_dist(pts, h2))


def _silhouette_iou(filled: np.ndarray, camera: Camera, pose: np.ndarray, with_tray: bool) -> float:
    h, w = filled.shape
    c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    trans = np.array([float(pose[0]), float(pose[1]), TABLE_Z_M], dtype=np.float32)
    cam_rot = camera.rotation.astype(np.float32)
    cam_pos = camera.position.astype(np.float32)
    fx = float(camera.focal_px)
    cx, cy = w * 0.5, h * 0.5

    half = filled[::2, ::2]
    pred = np.zeros(half.shape, np.uint8)
    boxes = (_BLOCK_CORNERS, _TRAY_CORNERS) if with_tray else (_BLOCK_TOP_CORNERS,)
    for corners in boxes:
        hull = _project_box_hull(corners, rot, trans, cam_rot, cam_pos, fx, cx, cy)
        if hull is None:
            return 0.0
        cv2.fillConvexPoly(pred, np.round(hull * 0.5).astype(np.int32), 255)
    inter = int(np.count_nonzero(cv2.bitwise_and(half, pred)))
    union = int(np.count_nonzero(cv2.bitwise_or(half, pred)))
    return inter / max(union, 1)


def _bore_local_contrast(value: np.ndarray, camera: Camera, pose: np.ndarray) -> tuple[float, int]:
    """Shadow-invariant local contrast at visible bore openings (ring p70 V minus bore p20 V)."""
    h, w = value.shape
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = math.cos(yaw), math.sin(yaw)
    rot2 = np.array([[c, -s], [s, c]])
    top_z = TABLE_Z_M + config.FIXTURE_TOP_ABOVE_TABLE_M
    confirmed, visible = 0, 0
    for bore in _BORES:
        centre_xy = rot2 @ (np.array(bore.xy) / 1000.0) + np.array([x, y])
        uv = camera.project(np.array([[centre_xy[0], centre_xy[1], top_z]]))[0]
        if not np.all(np.isfinite(uv)):
            continue
        u, v = int(round(uv[0])), int(round(uv[1]))
        if not (6 <= u < w - 6 and 6 <= v < h - 6):
            continue
        visible += 1
        r_m = bore.size / 2000.0
        edge_xy = centre_xy + rot2 @ np.array([r_m, 0.0])
        uv_e = camera.project(np.array([[edge_xy[0], edge_xy[1], top_z]]))[0]
        r_px = max(3, int(round(math.hypot(uv_e[0] - uv[0], uv_e[1] - uv[1]))))
        r_out = r_px + config.FIXTURE_BORE_RING_PAD_PX
        y0, y1 = max(0, v - r_out), min(h, v + r_out + 1)
        x0, x1 = max(0, u - r_out), min(w, u + r_out + 1)
        patch = value[y0:y1, x0:x1]
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dist2 = (xx - u) ** 2 + (yy - v) ** 2
        inner = patch[dist2 <= r_px * r_px]
        ring = patch[(dist2 > (r_px + 2) ** 2) & (dist2 <= r_out * r_out)]
        if len(inner) >= 5 and len(ring) >= 10:
            ri = int(0.7 * (len(ring) - 1))
            ii = int(0.2 * (len(inner) - 1))
            ring_p70 = float(np.partition(ring, ri)[ri])
            inner_p20 = float(np.partition(inner, ii)[ii])
            if ring_p70 - inner_p20 >= config.FIXTURE_BORE_CONTRAST_MIN:
                confirmed += 1
    return (confirmed / visible if visible > 0 else 0.0), visible


def _eval_coarse_grid(
    filled: np.ndarray,
    cam_rot: np.ndarray,
    cam_pos: np.ndarray,
    fx: np.float32,
    rot_cam_pts: np.ndarray,
    n_in: int,
    tx: np.ndarray,
    ty: np.ndarray,
) -> np.ndarray:
    h, w = filled.shape
    hw, hh = np.float32(w * 0.5), np.float32(h * 0.5)
    t_world = np.stack([tx, ty, np.full(len(tx), TABLE_Z_M, dtype=np.float32)], axis=-1)
    t_cam = (t_world - cam_pos) @ cam_rot
    cp = rot_cam_pts[None, :, :] + t_cam[:, None, :]
    depth = -cp[:, :, 2]
    valid = depth > 1e-3
    inv_d = np.where(valid, fx / np.where(valid, depth, 1.0), 0.0)
    u = (hw + cp[:, :, 0] * inv_d).astype(np.int32)
    v = (hh - cp[:, :, 1] * inv_d).astype(np.int32)
    ok = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    on = (filled[np.where(ok, v, 0), np.where(ok, u, 0)] > 0) & ok
    in_cnt = ok[:, :n_in].sum(axis=1)
    in_sc = np.where(in_cnt >= config.FIXTURE_MIN_IN_VIEW_SAMPLES, on[:, :n_in].sum(axis=1) / np.maximum(in_cnt, 1), 0.0)
    out_pen = on[:, n_in:].sum(axis=1) / np.maximum(ok[:, n_in:].sum(axis=1), 1)
    return in_sc - config.FIXTURE_OUTSIDE_PENALTY * out_pen


def _coarse_candidates(
    filled: np.ndarray,
    outer: np.ndarray,
    value: np.ndarray,
    camera: Camera,
    with_tray: bool,
    half_m: float,
) -> list[np.ndarray]:
    """Two-stage full-360° search guaranteeing all four 90° cardinal orientations are ranked."""
    moments = cv2.moments(outer)
    if moments["m00"] <= 0.0:
        return []
    cx_img = moments["m10"] / moments["m00"] + _PIXEL_CENTRE
    cy_img = moments["m01"] / moments["m00"] + _PIXEL_CENTRE
    plane_z = TABLE_Z_M + (config.FIXTURE_CENTROID_Z_M if with_tray else config.FIXTURE_TOP_ABOVE_TABLE_M)
    c_world = camera.backproject_to_plane(np.array([[cx_img, cy_img]]), plane_z)[0, :2]
    if not np.all(np.isfinite(c_world)):
        return []

    cam_rot = camera.rotation.astype(np.float32)
    cam_pos = camera.position.astype(np.float32)
    fx = np.float32(camera.focal_px)
    rot_templates = _ROT_COARSE_FULL if with_tray else _ROT_COARSE_BLOCK
    n_in = _N_IN_FULL if with_tray else _N_IN_BLOCK
    rot_cam = rot_templates @ cam_rot

    offs1 = np.linspace(-half_m, half_m, config.FIXTURE_COARSE_GRID_N, dtype=np.float32)
    gx1, gy1 = np.meshgrid(np.float32(c_world[0]) + offs1, np.float32(c_world[1]) + offs1, indexing="ij")
    tx1, ty1 = gx1.ravel(), gy1.ravel()

    best_yi, best_sc, best_xy = 0, -1e9, c_world
    n_yaws = len(_COARSE_YAWS)
    for yi in range(n_yaws):
        sc = _eval_coarse_grid(filled, cam_rot, cam_pos, fx, rot_cam[yi], n_in, tx1, ty1)
        idx = int(np.argmax(sc))
        if float(sc[idx]) > best_sc:
            best_sc = float(sc[idx])
            best_yi = yi
            best_xy = np.array([float(tx1[idx]), float(ty1[idx])])

    if best_sc < 0.25:
        return []

    # Evaluate all four 90° cardinal rotations (guaranteed even on a nearly-square 250x230 mm footprint)
    offs2 = np.linspace(-config.FIXTURE_STAGE2_HALF_M, config.FIXTURE_STAGE2_HALF_M, config.FIXTURE_COARSE_GRID_N, dtype=np.float32)
    gx2, gy2 = np.meshgrid(np.float32(best_xy[0]) + offs2, np.float32(best_xy[1]) + offs2, indexing="ij")
    tx2, ty2 = gx2.ravel(), gy2.ravel()
    quarter = n_yaws // 4

    seeds: list[np.ndarray] = []
    for k in range(4):
        yi = (best_yi + k * quarter) % n_yaws
        sc = _eval_coarse_grid(filled, cam_rot, cam_pos, fx, rot_cam[yi], n_in, tx2, ty2)
        idx = int(np.argmax(sc))
        seeds.append(np.array([float(tx2[idx]), float(ty2[idx]), float(_COARSE_YAWS[yi])]))
    return seeds


def _refine_gauss_newton(
    pose: np.ndarray,
    bnd_pts: np.ndarray,
    camera: Camera,
    with_tray: bool,
    iterations: int = config.FIXTURE_GN_ITERATIONS,
) -> tuple[np.ndarray, float]:
    """Huber-reweighted Gauss-Newton on continuous 2-D silhouette signed distance."""
    p = pose.astype(np.float64).copy()
    eps = np.array([1e-4, 1e-4, 1e-3])
    delta = config.FIXTURE_GN_HUBER_PX
    damp = np.diag([config.FIXTURE_GN_DAMPING] * 3)
    for _ in range(iterations):
        r0 = _union_signed_dist(bnd_pts, camera, p, with_tray=with_tray).astype(np.float64)
        abs_r = np.abs(r0)
        weights = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
        jac = np.empty((len(bnd_pts), 3), dtype=np.float64)
        for k in range(3):
            pk = p.copy()
            pk[k] += eps[k]
            jac[:, k] = (_union_signed_dist(bnd_pts, camera, pk, with_tray=with_tray) - r0) / eps[k]
        jw = jac * weights[:, None]
        try:
            step = -np.linalg.solve(jw.T @ jac + damp, jw.T @ r0)
        except np.linalg.LinAlgError:
            break
        step[:2] = np.clip(step[:2], -config.FIXTURE_GN_MAX_STEP_M, config.FIXTURE_GN_MAX_STEP_M)
        step[2] = float(np.clip(step[2], -config.FIXTURE_GN_MAX_STEP_RAD, config.FIXTURE_GN_MAX_STEP_RAD))
        p += step
        if float(np.hypot(step[0], step[1])) < 5e-5 and abs(step[2]) < 2e-4:
            break
    final_err = np.abs(_union_signed_dist(bnd_pts, camera, p, with_tray=with_tray))
    return p, float(np.mean(final_err < config.FIXTURE_INLIER_PX))


def _refine_gauss_newton_multiview(
    pose: np.ndarray,
    views_bnd: Sequence[tuple[np.ndarray, Camera]],
    with_tray: bool,
    iterations: int = config.FIXTURE_GN_ITERATIONS,
) -> tuple[np.ndarray, float]:
    """Joint multi-view Huber-reweighted Gauss-Newton across calibrated camera views."""
    p = pose.astype(np.float64).copy()
    eps = np.array([1e-4, 1e-4, 1e-3])
    delta = config.FIXTURE_GN_HUBER_PX
    damp = np.diag([config.FIXTURE_GN_DAMPING] * 3)
    for _ in range(iterations):
        jtj = damp.copy()
        jtr = np.zeros(3, dtype=np.float64)
        for bnd_pts, cam in views_bnd:
            r0 = _union_signed_dist(bnd_pts, cam, p, with_tray=with_tray).astype(np.float64)
            abs_r = np.abs(r0)
            weights = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
            jac = np.empty((len(bnd_pts), 3), dtype=np.float64)
            for k in range(3):
                pk = p.copy()
                pk[k] += eps[k]
                jac[:, k] = (_union_signed_dist(bnd_pts, cam, pk, with_tray=with_tray) - r0) / eps[k]
            jw = jac * weights[:, None]
            jtj += jw.T @ jac
            jtr += jw.T @ r0
        try:
            step = -np.linalg.solve(jtj, jtr)
        except np.linalg.LinAlgError:
            break
        step[:2] = np.clip(step[:2], -config.FIXTURE_GN_MAX_STEP_M, config.FIXTURE_GN_MAX_STEP_M)
        step[2] = float(np.clip(step[2], -config.FIXTURE_GN_MAX_STEP_RAD, config.FIXTURE_GN_MAX_STEP_RAD))
        p += step
        if float(np.hypot(step[0], step[1])) < 5e-5 and abs(step[2]) < 2e-4:
            break
    inliers = 0
    total = 0
    for bnd_pts, cam in views_bnd:
        err = np.abs(_union_signed_dist(bnd_pts, cam, p, with_tray=with_tray))
        inliers += int(np.count_nonzero(err < config.FIXTURE_INLIER_PX))
        total += len(bnd_pts)
    return p, (inliers / max(total, 1))


def _in_table_bounds(pose: np.ndarray) -> bool:
    """Reject physically impossible off-table fixture poses without assuming a nominal pose."""
    x_min, x_max = config.PART_TABLE_X_BOUNDS_M
    y_min, y_max = config.PART_TABLE_Y_BOUNDS_M
    return x_min <= float(pose[0]) <= x_max and y_min <= float(pose[1]) <= y_max


def _score_confidence(iou: float, inlier: float, bore_sc: float, n_vis: int, with_tray: bool) -> float:
    """Calibrated confidence: requires high IoU, high boundary inliers, and bore contrast confirmation."""
    iou_term = max(0.0, (iou - config.FIXTURE_IOU_FLOOR) / (0.98 - config.FIXTURE_IOU_FLOOR))
    inl_term = max(0.0, (inlier - config.FIXTURE_INLIER_FLOOR) / (0.95 - config.FIXTURE_INLIER_FLOOR))
    if n_vis > 0:
        # Without the tray, bores are the only cue that breaks 180° rectangle symmetry.
        bore_term = bore_sc if not with_tray else (0.4 + 0.6 * bore_sc)
    else:
        bore_term = 0.0 if not with_tray else 0.7
    return float(min(1.0, iou_term * inl_term * bore_term))


def _fit_single_view(
    bgr: np.ndarray,
    camera: Camera,
    *,
    with_tray: bool,
    half_m: float,
    precomputed: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray | None, float, float]:
    """Fit fixture pose in one view; returns `(pose, confidence, best_iou)`."""
    if precomputed is None:
        cm, value = _cyan_and_value(bgr)
        filled, outer = _largest_filled(cm)
    else:
        filled, outer, value = precomputed
    if len(outer) < config.FIXTURE_MIN_BOUNDARY_PTS:
        return None, 0.0, 0.0
    h, w = filled.shape
    m = config.FIXTURE_BORDER_MARGIN_PX
    keep = (outer[:, 0] >= m) & (outer[:, 0] < w - m) & (outer[:, 1] >= m) & (outer[:, 1] < h - m)
    bnd = outer[keep] + _PIXEL_CENTRE
    if len(bnd) < config.FIXTURE_MIN_BOUNDARY_PTS:
        return None, 0.0, 0.0
    step = max(1, len(bnd) // config.FIXTURE_MAX_BOUNDARY_PTS)
    bnd_sub = bnd[::step].astype(np.float32)
    snap_step = max(1, len(bnd_sub) // config.FIXTURE_SNAP_BOUNDARY_PTS)
    bnd_snap = bnd_sub[::snap_step]

    seeds = _coarse_candidates(filled, outer, value, camera, with_tray=with_tray, half_m=half_m)
    if not seeds:
        return None, 0.0, 0.0

    # Snap each of the 4 cardinal hypotheses in cheap iterations, then fully refine the winner(s).
    snapped: list[tuple[float, float, np.ndarray]] = []
    for seed in seeds:
        sp, _ = _refine_gauss_newton(
            seed, bnd_snap, camera, with_tray=with_tray, iterations=config.FIXTURE_SNAP_ITERATIONS
        )
        iou = _silhouette_iou(filled, camera, sp, with_tray=with_tray)
        if iou >= 0.50:
            bore_sc, n_vis = _bore_local_contrast(value, camera, sp)
            score_s = iou + (0.35 * bore_sc if n_vis > 0 else 0.0)
        else:
            score_s = iou
        snapped.append((score_s, iou, sp))
    snapped.sort(key=lambda item: item[0], reverse=True)
    best_iou = snapped[0][1]
    if best_iou < 0.55:
        return None, 0.0, best_iou

    best_pose: np.ndarray | None = None
    best_conf = 0.0
    for idx_s, (score_s, iou_s, sp) in enumerate(snapped[:2]):
        if idx_s > 0 and (iou_s < 0.72 or score_s < snapped[0][0] - 0.12):
            break
        pose, inlier = _refine_gauss_newton(sp, bnd_sub, camera, with_tray=with_tray)
        iou = _silhouette_iou(filled, camera, pose, with_tray=with_tray)
        best_iou = max(best_iou, iou)
        bore_sc, n_vis = _bore_local_contrast(value, camera, pose)
        conf = _score_confidence(iou, inlier, bore_sc, n_vis, with_tray=with_tray)
        if conf > best_conf:
            best_conf = conf
            best_pose = pose
        if (
            iou >= config.FIXTURE_EARLY_EXIT_IOU
            and inlier >= config.FIXTURE_EARLY_EXIT_INLIER
            and (n_vis == 0 or bore_sc >= 0.99)
        ):
            break

    if best_pose is None or best_conf < config.FIXTURE_MIN_CONFIDENCE or not _in_table_bounds(best_pose):
        return None, 0.0, best_iou
    return best_pose, best_conf, best_iou


def estimate_fixture_multiview(
    views: Sequence[tuple[np.ndarray, Camera]],
    *,
    with_tray: bool = True,
    half_m: float = config.FIXTURE_COARSE_HALF_M,
) -> FixtureEstimate | None:
    """Fuse fixture silhouette + bore contrast jointly across multiple calibrated views."""
    prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Camera]] = []
    for bgr, cam in views:
        cm, value = _cyan_and_value(bgr)
        filled, outer = _largest_filled(cm)
        if len(outer) < config.FIXTURE_MIN_BOUNDARY_PTS:
            continue
        h, w = filled.shape
        m = config.FIXTURE_BORDER_MARGIN_PX
        keep = (outer[:, 0] >= m) & (outer[:, 0] < w - m) & (outer[:, 1] >= m) & (outer[:, 1] < h - m)
        bnd = outer[keep] + _PIXEL_CENTRE
        if len(bnd) < config.FIXTURE_MIN_BOUNDARY_PTS:
            continue
        step = max(1, len(bnd) // config.FIXTURE_MAX_BOUNDARY_PTS)
        bnd_sub = bnd[::step].astype(np.float32)
        snap_step = max(1, len(bnd_sub) // config.FIXTURE_SNAP_BOUNDARY_PTS)
        bnd_snap = bnd_sub[::snap_step]
        prepared.append((filled, outer, value, bnd_sub, bnd_snap, cam))
    if not prepared:
        return None
    if len(prepared) == 1:
        filled, outer, value, _, _, cam = prepared[0]
        pose, conf, _ = _fit_single_view(
            views[0][0], cam, with_tray=with_tray, half_m=half_m, precomputed=(filled, outer, value)
        )
        if pose is None:
            return None
        yaw = (float(pose[2]) + math.pi) % (2.0 * math.pi) - math.pi
        return FixtureEstimate(position=(float(pose[0]), float(pose[1]), TABLE_Z_M), yaw=yaw, confidence=conf)

    # Gather and deduplicate coarse 4-cardinal seeds across all valid views.
    raw_seeds: list[np.ndarray] = []
    for filled, outer, value, _, _, cam in prepared:
        raw_seeds.extend(_coarse_candidates(filled, outer, value, cam, with_tray=with_tray, half_m=half_m))
    seeds: list[np.ndarray] = []
    for s in raw_seeds:
        if not any(
            math.hypot(float(s[0] - u[0]), float(s[1] - u[1])) < 0.025
            and abs(((float(s[2] - u[2]) + math.pi) % (2.0 * math.pi)) - math.pi) < 0.35
            for u in seeds
        ):
            seeds.append(s)
    if not seeds:
        return None

    views_snap = [(bnd_snap, cam) for _, _, _, _, bnd_snap, cam in prepared]
    views_sub = [(bnd_sub, cam) for _, _, _, bnd_sub, _, cam in prepared]

    def _multiview_metrics(pose_vec: np.ndarray) -> tuple[float, float, int]:
        ious = [_silhouette_iou(f, c, pose_vec, with_tray=with_tray) for f, _, _, _, _, c in prepared]
        mean_iou = float(np.mean(ious))
        conf_tot, vis_tot = 0.0, 0
        for _, _, val, _, _, c in prepared:
            sc, nv = _bore_local_contrast(val, c, pose_vec)
            conf_tot += sc * nv
            vis_tot += nv
        return mean_iou, (conf_tot / vis_tot if vis_tot > 0 else 0.0), vis_tot

    snapped: list[tuple[float, float, np.ndarray]] = []
    for seed in seeds:
        sp, _ = _refine_gauss_newton_multiview(
            seed, views_snap, with_tray=with_tray, iterations=config.FIXTURE_SNAP_ITERATIONS
        )
        mean_iou, bore_sc, n_vis = _multiview_metrics(sp)
        score_s = mean_iou + (0.35 * bore_sc if n_vis > 0 else 0.0)
        snapped.append((score_s, mean_iou, sp))
    snapped.sort(key=lambda item: item[0], reverse=True)
    if snapped[0][1] < 0.55:
        return None

    best_pose: np.ndarray | None = None
    best_conf = 0.0
    for idx_s, (score_s, iou_s, sp) in enumerate(snapped[:2]):
        if idx_s > 0 and (iou_s < 0.72 or score_s < snapped[0][0] - 0.12):
            break
        pose, inlier = _refine_gauss_newton_multiview(sp, views_sub, with_tray=with_tray)
        mean_iou, bore_sc, n_vis = _multiview_metrics(pose)
        conf = _score_confidence(mean_iou, inlier, bore_sc, n_vis, with_tray=with_tray)
        if conf > best_conf:
            best_conf = conf
            best_pose = pose
        if (
            mean_iou >= config.FIXTURE_EARLY_EXIT_IOU
            and inlier >= config.FIXTURE_EARLY_EXIT_INLIER
            and (n_vis == 0 or bore_sc >= 0.99)
        ):
            break

    if best_pose is None or best_conf < config.FIXTURE_MIN_CONFIDENCE or not _in_table_bounds(best_pose):
        return None
    yaw = (float(best_pose[2]) + math.pi) % (2.0 * math.pi) - math.pi
    return FixtureEstimate(
        position=(float(best_pose[0]), float(best_pose[1]), TABLE_Z_M),
        yaw=yaw,
        confidence=best_conf,
    )


def _estimate_from_side_views(
    side_views: Mapping[str, np.ndarray],
    side_cameras: Mapping[str, Camera] | None = None,
) -> FixtureEstimate | None:
    """Coarse fallback from nominal `cell.json` side cameras (`right` preferred over `left`)."""
    cams = side_cameras if side_cameras is not None else nominal_side_cameras()
    best: tuple[np.ndarray, float] | None = None
    for name in ("right", "left"):
        img = side_views.get(name)
        cam = cams.get(name)
        if img is None or cam is None:
            continue
        pose, conf, _ = _fit_single_view(img, cam, with_tray=True, half_m=config.FIXTURE_SIDE_COARSE_HALF_M)
        if pose is not None and (best is None or conf > best[1]):
            best = (pose, conf)
    if best is None:
        return None
    pose, conf = best
    yaw = (float(pose[2]) + math.pi) % (2.0 * math.pi) - math.pi
    return FixtureEstimate(
        position=(float(pose[0]), float(pose[1]), TABLE_Z_M),
        yaw=yaw,
        confidence=min(config.FIXTURE_SIDE_MAX_CONFIDENCE, conf),
    )


def estimate_fixture(
    bgr: np.ndarray,
    camera: Camera,
    *,
    extra_views: Sequence[tuple[np.ndarray, Camera]] | None = None,
    side_views: Mapping[str, np.ndarray] | None = None,
    side_cameras: Mapping[str, Camera] | None = None,
) -> FixtureEstimate | None:
    """Fixture pose from a calibrated wrist view, optional `extra_views` fusion, and `side_views` fallback."""
    if extra_views:
        fused = estimate_fixture_multiview([(bgr, camera), *extra_views])
        if fused is not None:
            return fused
    cm, value = _cyan_and_value(bgr)
    filled, outer = _largest_filled(cm)
    pre = (filled, outer, value)
    pose, conf, full_iou = _fit_single_view(
        bgr, camera, with_tray=True, half_m=config.FIXTURE_COARSE_HALF_M, precomputed=pre
    )
    if pose is None and 0.35 <= full_iou < 0.70:
        # Block-top-only fallback (e.g. close-up views where the tray is out of frame, or synthetic top-face renders).
        pose, conf, _ = _fit_single_view(
            bgr, camera, with_tray=False, half_m=config.FIXTURE_COARSE_HALF_M, precomputed=pre
        )
    if pose is not None:
        yaw = (float(pose[2]) + math.pi) % (2.0 * math.pi) - math.pi
        return FixtureEstimate(
            position=(float(pose[0]), float(pose[1]), TABLE_Z_M),
            yaw=yaw,
            confidence=conf,
        )
    if side_views:
        return _estimate_from_side_views(side_views, side_cameras)
    return None
