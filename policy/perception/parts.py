"""Step-0 part detection: every grey part on the table, as a coarse base-frame position (B13a).

Parts are grey PLA (one shade per episode): low saturation and brighter than the wood table, the
dark gripper fingers and the shadows. On the venue pack the wrist camera is clocked 157.5°, so far
parts (x > ~0.72 m) fall off the top of the wrist frame and near-edge clutter can leave the right
frame as well. When side views (`left_bgr`, `right_bgr`) are supplied, each side camera is calibrated
against the cyan fixture's 3D silhouette (known from the wrist view or `fixture`) to cancel per-episode
±1.5 cm/±1.5° (eval: ±5 cm/±3°) tripod jitter, then detections are fused across views with 2-view
triangulation for tall leaning/standing parts.

Kind/size/start state need a close look (B13b), so `part_id` stays "" and `start_state` UNKNOWN here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from policy.common.config import TABLE_Z_M
from policy.common.types import FixtureEstimate, PartEstimate, StartState

from . import config
from .camera import Camera, rotation_from_xyaxes

_FIXTURE_LOCAL_VERTS: np.ndarray = np.array(
    [
        [x, y, z]
        for x in config.PART_FIXTURE_BLOCK_X_M
        for y in config.PART_FIXTURE_BLOCK_Y_M
        for z in config.PART_FIXTURE_BLOCK_Z_M
    ]
    + [
        [x, y, z]
        for x in config.PART_FIXTURE_TRAY_X_M
        for y in config.PART_FIXTURE_BLOCK_Y_M
        for z in config.PART_FIXTURE_TRAY_Z_M
    ],
    dtype=float,
)


@dataclass(frozen=True)
class _Blob:
    view: str
    xy: np.ndarray          # (2,) on back-projection plane z
    uv: np.ndarray          # (2,) pixel centre
    origin: np.ndarray      # (3,) camera centre
    direction: np.ndarray   # (3,) unit ray in base frame
    area: float
    clipped: bool
    elongated: bool = False
    z: float = TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M


def side_camera(name: str) -> Camera:
    """Nominal side camera (`left` or `right`) from cell.json constants."""
    spec = config.PART_SIDE_CAMERAS[name]
    return Camera.from_fovy(
        float(spec["fovy"]),  # type: ignore[arg-type]
        rotation_from_xyaxes(spec["xyaxes"]),  # type: ignore[arg-type]
        np.asarray(spec["pos"], dtype=float),
    )


def _rodrigues(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3)
    k = rotvec / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def _fixture_world_verts(xy: tuple[float, float], yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return _FIXTURE_LOCAL_VERTS @ rot.T + np.array([xy[0], xy[1], TABLE_Z_M])


def _cyan_fixture(hsv: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Return (convex hull (N, 2) or None, filled+dilated fixture mask uint8 0/255)."""
    cyan = cv2.inRange(
        hsv,
        (config.PART_CYAN_HUE_MIN, config.PART_CYAN_SAT_MIN, config.PART_CYAN_VAL_MIN),
        (config.PART_CYAN_HUE_MAX, 255, 255),
    )
    cyan = cv2.morphologyEx(cyan, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(cyan)
    if not contours:
        return None, filled
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < config.PART_FIXTURE_MIN_AREA_PX:
        return None, filled
    cv2.drawContours(filled, [best], -1, 255, thickness=cv2.FILLED)
    k = 2 * config.PART_FIXTURE_MASK_DILATE_PX + 1
    filled = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    hull = cv2.convexHull(best).reshape(-1, 2).astype(float)
    return hull, filled


def _sample_polygon(pts: np.ndarray, n_per_edge: int = 4) -> np.ndarray:
    m = len(pts)
    if m < 2:
        return pts
    ts = np.linspace(0.0, 1.0, n_per_edge, endpoint=False)[:, None]
    out = [pts[i][None, :] + ts * (pts[(i + 1) % m] - pts[i])[None, :] for i in range(m)]
    return np.vstack(out)


def _hull_distance_transform(hull: np.ndarray, width: int, height: int, scale: float = 0.5) -> np.ndarray:
    sw, sh = int(round(width * scale)), int(round(height * scale))
    edge = np.zeros((sh, sw), np.uint8)
    pts = np.round(hull * scale).astype(np.int32)
    cv2.polylines(edge, [pts], True, 255, 1)
    return cv2.distanceTransform(255 - edge, cv2.DIST_L2, 3)


def _sample_dt(dt: np.ndarray, uv: np.ndarray, scale: float = 0.5) -> np.ndarray:
    h, w = dt.shape
    u = np.clip(uv[:, 0] * scale, 0.0, w - 1.001)
    v = np.clip(uv[:, 1] * scale, 0.0, h - 1.001)
    ui, vi = u.astype(np.int32), v.astype(np.int32)
    du, dv = u - ui, v - vi
    return (
        dt[vi, ui] * (1.0 - du) * (1.0 - dv)
        + dt[vi, ui + 1] * du * (1.0 - dv)
        + dt[vi + 1, ui] * (1.0 - du) * dv
        + dt[vi + 1, ui + 1] * du * dv
    )


def _estimate_fixture_from_wrist(
    hsv: np.ndarray, camera: Camera, hull: np.ndarray | None = None
) -> tuple[tuple[float, float], float] | None:
    """Fast 3-DOF silhouette fit of fixture (xy, yaw) from the wrist cyan hull when no FixtureEstimate is passed."""
    if hull is None:
        hull, _ = _cyan_fixture(hsv)
    if hull is None:
        return None
    dt = _hull_distance_transform(hull, camera.width, camera.height, scale=0.5)
    c_px = hull.mean(axis=0, keepdims=True)
    xy0 = camera.backproject_to_plane(c_px, TABLE_Z_M + 0.070)[0, :2]
    if not np.all(np.isfinite(xy0)):
        return None
    hull_xy = camera.backproject_to_plane(hull, TABLE_Z_M + 0.080)[:, :2]
    if not np.all(np.isfinite(hull_xy)):
        return None
    rect = cv2.minAreaRect(hull_xy.astype(np.float32))
    (_, _), (rw, rh), ang_deg = rect
    yaw_base = math.radians(ang_deg) if rw >= rh else math.radians(ang_deg + 90.0)

    def fit_from(init_p: np.ndarray, iters: int, n_edge: int) -> tuple[float, np.ndarray]:
        p = init_p.copy()
        eps = np.array([1e-3, 1e-3, 5e-3])
        for _ in range(iters):
            wv = _fixture_world_verts((p[0], p[1]), p[2])
            uv = camera.project(wv)
            if not np.all(np.isfinite(uv)):
                return 1e9, p
            idx = cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
            pts_local = _sample_polygon(_FIXTURE_LOCAL_VERTS[idx], n_per_edge=n_edge)
            c, s = math.cos(p[2]), math.sin(p[2])
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            r0 = _sample_dt(dt, camera.project(pts_local @ rot.T + np.array([p[0], p[1], TABLE_Z_M])))
            J = np.empty((len(r0), 3), dtype=float)
            for j in range(3):
                pj = p.copy()
                pj[j] += eps[j]
                cj, sj = math.cos(pj[2]), math.sin(pj[2])
                rj = np.array([[cj, -sj, 0.0], [sj, cj, 0.0], [0.0, 0.0, 1.0]])
                J[:, j] = (_sample_dt(dt, camera.project(pts_local @ rj.T + np.array([pj[0], pj[1], TABLE_Z_M]))) - r0) / eps[j]
            H = J.T @ J + np.diag([1e-1, 1e-1, 1e-1])
            step = -np.linalg.solve(H, J.T @ r0)
            step = np.clip(step, [-0.04, -0.04, -0.35], [0.04, 0.04, 0.35])
            p += step
            if np.linalg.norm(step) < 1e-4:
                break
        wv = _fixture_world_verts((p[0], p[1]), p[2])
        uv = camera.project(wv)
        idx = cv2.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
        cost = float(np.mean(_sample_dt(dt, _sample_polygon(uv[idx], n_edge)) ** 2))
        return cost, p

    # Fixture footprint is nearly square (250 x 230 mm): 3 coarse iters on all four 90-degree orientations, then refine winner.
    coarse = [
        fit_from(np.array([float(xy0[0]), float(xy0[1]), yaw_base + k * (math.pi / 2.0)], dtype=float), 3, 2)
        for k in range(4)
    ]
    _, best_init = min(coarse, key=lambda item: item[0])
    best_cost, best_p = fit_from(best_init, 3, 3)
    if best_cost > 25.0:
        return None
    return (float(best_p[0]), float(best_p[1])), float(best_p[2])


def _calibrate_side_camera(
    cam: Camera,
    hsv: np.ndarray,
    fix_xy: tuple[float, float],
    fix_yaw: float,
    hull: np.ndarray | None = None,
) -> Camera:
    """Refine a jittered side camera's 6-DOF pose against the known 3D cyan fixture silhouette."""
    if hull is None:
        hull, _ = _cyan_fixture(hsv)
    if hull is None:
        return cam
    wverts = _fixture_world_verts(fix_xy, fix_yaw)
    uv0 = cam.project(wverts)
    if not np.all(np.isfinite(uv0)):
        return cam
    hull0_idx = cv2.convexHull(uv0.astype(np.float32), returnPoints=False).ravel()
    pts_3d = _sample_polygon(wverts[hull0_idx], n_per_edge=3)
    dt = _hull_distance_transform(hull, cam.width, cam.height, scale=0.5)

    prior_scale = np.array(
        [1.0 / config.PART_SIDE_CAL_ROT_PRIOR_RAD] * 3 + [1.0 / config.PART_SIDE_CAL_POS_PRIOR_M] * 3,
        dtype=float,
    )
    eps = np.array([1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3], dtype=float)
    p = np.zeros(6, dtype=float)

    def make_cam(vec: np.ndarray) -> Camera:
        return Camera(cam.focal_px, cam.width, cam.height, _rodrigues(vec[:3]) @ cam.rotation, cam.position + vec[3:6])

    def residual(vec: np.ndarray) -> np.ndarray:
        uv = make_cam(vec).project(pts_3d)
        if not np.all(np.isfinite(uv)):
            return np.full(len(pts_3d) + 6, 100.0)
        return np.concatenate([_sample_dt(dt, uv, scale=0.5), vec * prior_scale])

    lam = config.PART_SIDE_CAL_DAMPING
    r0 = residual(p)
    cost0 = float(r0 @ r0)
    for _ in range(config.PART_SIDE_CAL_ITERS):
        J = np.empty((len(r0), 6), dtype=float)
        for j in range(6):
            pj = p.copy()
            pj[j] += eps[j]
            J[:, j] = (residual(pj) - r0) / eps[j]
        H = J.T @ J + lam * np.eye(6)
        try:
            step = -np.linalg.solve(H, J.T @ r0)
        except np.linalg.LinAlgError:
            break
        p_new = p + np.clip(step, -0.08, 0.08)
        r_new = residual(p_new)
        cost_new = float(r_new @ r_new)
        if cost_new < cost0:
            p, r0, cost0 = p_new, r_new, cost_new
            lam = max(lam * 0.5, 1e-4)
            if float(np.linalg.norm(step)) < 1e-4:
                break
        else:
            lam *= 4.0
    return make_cam(p)


def _table_workspace_mask(camera: Camera, pad_m: float = 0.0) -> np.ndarray:
    """Binary mask (uint8 0/255) of pixels whose rays hit the reachable table surface."""
    x0, x1 = config.PART_TABLE_X_BOUNDS_M[0] - pad_m, config.PART_TABLE_X_BOUNDS_M[1] + pad_m
    y0, y1 = config.PART_TABLE_Y_BOUNDS_M[0] - pad_m, config.PART_TABLE_Y_BOUNDS_M[1] + pad_m
    corners = np.array(
        [[x0, y0, TABLE_Z_M], [x1, y0, TABLE_Z_M], [x1, y1, TABLE_Z_M], [x0, y1, TABLE_Z_M]],
        dtype=float,
    )
    uv = camera.project(corners)
    mask = np.zeros((camera.height, camera.width), np.uint8)
    if np.all(np.isfinite(uv)):
        cv2.fillConvexPoly(mask, np.round(uv).astype(np.int32), 255)
    else:
        mask[:] = 255
    return mask


def _fast_background(value: np.ndarray) -> np.ndarray:
    """Fast local median background (~4x downsampled medianBlur) in < 0.3 ms."""
    h, w = value.shape
    scale = 4
    sw, sh = max(w // scale, 16), max(h // scale, 16)
    small = cv2.resize(value, (sw, sh), interpolation=cv2.INTER_AREA)
    k = max(3, (config.PART_BACKGROUND_KERNEL_PX // scale) | 1)
    bg_small = cv2.medianBlur(small, k)
    return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)


def gripper_mask(value: np.ndarray, sat: np.ndarray | None = None) -> np.ndarray:
    """The gripper in the wrist view: dark linkage touching the bottom edge (lower frame only)
    plus neutral-grey finger pads within a bounded halo, widened by margin (4x downsampled)."""
    h, w = value.shape
    scale = 4
    sw, sh = max(w // scale, 16), max(h // scale, 16)
    v_s = cv2.resize(value, (sw, sh), interpolation=cv2.INTER_AREA)
    dark = (v_s <= config.GRIPPER_VAL_MAX).astype(np.uint8)
    dark[: int(sh * config.GRIPPER_TOP_FRAC), :] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    bottom = set(np.unique(labels[-1, :]).tolist()) - {0}
    min_a = max(1, config.GRIPPER_MIN_AREA_PX // (scale * scale))
    keep = np.isin(labels, [i for i in bottom if stats[i, cv2.CC_STAT_AREA] >= min_a]).astype(np.uint8) * 255
    if sat is not None and np.any(keep):
        s_s = cv2.resize(sat, (sw, sh), interpolation=cv2.INTER_AREA)
        halo_r = max(1, int(round(config.GRIPPER_PAD_HALO_PX / scale)))
        halo = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1)))
        pad_union = (
            (keep > 0)
            | ((v_s <= config.GRIPPER_PAD_VAL_MAX) & (s_s <= config.GRIPPER_PAD_SAT_MAX) & (halo > 0))
        ).astype(np.uint8)
        _, p_labels = cv2.connectedComponents(pad_union, connectivity=8)
        attached = set(np.unique(p_labels[keep > 0]).tolist()) - {0}
        keep = np.isin(p_labels, list(attached)).astype(np.uint8) * 255
    r = max(1, int(round(config.GRIPPER_MARGIN_PX / scale)))
    dil = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return cv2.resize(dil, (w, h), interpolation=cv2.INTER_NEAREST)


def _brightness_scale(
    background: np.ndarray,
    workspace_mask: np.ndarray | None = None,
    fixture_mask: np.ndarray | None = None,
    grip_mask: np.ndarray | None = None,
) -> float:
    """Scale factor in [PART_ADAPTIVE_MIN_SCALE, 1.0] from the visible table's median V."""
    valid = np.ones(background.shape, dtype=bool)
    if workspace_mask is not None:
        valid &= workspace_mask > 0
    if fixture_mask is not None:
        valid &= fixture_mask == 0
    if grip_mask is not None:
        valid &= grip_mask == 0
    sample = background[valid]
    if sample.size < 64:
        sample = background.ravel()
    table_v = float(np.median(sample))
    return float(np.clip(table_v / config.PART_ADAPTIVE_REF_VAL, config.PART_ADAPTIVE_MIN_SCALE, 1.0))


def _projected_fixture_mask(
    cam: Camera,
    fix_xy: tuple[float, float],
    fix_yaw: float,
    margin_m: float = 0.012,
) -> np.ndarray:
    """Convex hull of the 3D fixture model projected into `cam` (masks fixture shadows & dark walls)."""
    wverts = _fixture_world_verts(fix_xy, fix_yaw)
    centre = wverts.mean(axis=0)
    inflated = centre + (wverts - centre) * (1.0 + margin_m / 0.10)
    uv = cam.project(inflated)
    mask = np.zeros((cam.height, cam.width), np.uint8)
    valid = np.all(np.isfinite(uv), axis=1)
    if np.count_nonzero(valid) >= 3:
        hull = cv2.convexHull(uv[valid].astype(np.float32))
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 255)
    return mask


def _grey_mask_from_hsv(
    hsv: np.ndarray,
    *,
    exclude_gripper: bool = True,
    fixture_mask: np.ndarray | None = None,
    workspace_mask: np.ndarray | None = None,
    background: np.ndarray | None = None,
    v_scale: float | None = None,
    grip_mask: np.ndarray | None = None,
) -> np.ndarray:
    value = hsv[..., 2]
    if background is None:
        background = _fast_background(value)
    if exclude_gripper and grip_mask is None:
        grip_mask = gripper_mask(value, hsv[..., 1])
    if v_scale is None:
        v_scale = _brightness_scale(background, workspace_mask, fixture_mask, grip_mask if exclude_gripper else None)
    val_min = int(round(config.PART_VAL_MIN * v_scale))
    contrast_min = int(round(config.PART_CONTRAST_MIN * v_scale))
    val16 = value.astype(np.int16)
    bg16 = background.astype(np.int16)
    ratio_num = int(round(config.PART_CONTRAST_RATIO_MIN * 100))
    mask = (
        (hsv[..., 1] <= config.PART_SAT_MAX)
        & (value >= val_min)
        & ((val16 - bg16) >= contrast_min)
        & (val16 * 100 >= np.maximum(bg16, 10) * ratio_num)
    ).astype(np.uint8) * 255
    k = config.PART_CLOSE_KERNEL_PX
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    if exclude_gripper and grip_mask is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(grip_mask))
    if fixture_mask is not None:
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(fixture_mask))
    if workspace_mask is not None:
        mask = cv2.bitwise_and(mask, workspace_mask)
    return mask


def grey_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of unsaturated pixels clearly brighter than their local background.

    Local contrast (V minus a wide median of V) rejects wood-grain highlights, which are only slightly
    brighter than the table around them; grey PLA parts stand well above it under any room light."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    _, fmask = _cyan_fixture(hsv)
    return _grey_mask_from_hsv(hsv, exclude_gripper=True, fixture_mask=fmask)


def _extract_blobs(
    view: str,
    hsv: np.ndarray,
    camera: Camera,
    *,
    exclude_gripper: bool,
    min_area: int,
    extra_exclude: np.ndarray | None = None,
    fmask: np.ndarray | None = None,
) -> tuple[list[_Blob], np.ndarray]:
    """Detect grey-part blobs in one calibrated view and back-project to the nominal part plane."""
    if fmask is None:
        _, fmask = _cyan_fixture(hsv)
    if extra_exclude is not None:
        fmask = cv2.bitwise_or(fmask, extra_exclude)
    val = hsv[..., 2]
    bg = _fast_background(val)
    wmask = _table_workspace_mask(camera)
    gmask = gripper_mask(val, hsv[..., 1]) if exclude_gripper else None
    v_scale = _brightness_scale(bg, wmask, fmask, gmask)
    mask = _grey_mask_from_hsv(
        hsv,
        exclude_gripper=exclude_gripper,
        fixture_mask=fmask,
        workspace_mask=wmask,
        background=bg,
        v_scale=v_scale,
        grip_mask=gmask,
    )

    bg_shadow_floor = int(round(config.PART_BG_SHADOW_FLOOR * v_scale))
    peak_contrast_min = int(round(config.PART_PEAK_CONTRAST_MIN * v_scale))
    peak_val_min = int(round(config.PART_PEAK_VAL_MIN * v_scale))
    bg_floor = np.maximum(bg.astype(np.int16), bg_shadow_floor)
    clean_contrast = val.astype(np.int16) - bg_floor

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    plane_z = TABLE_Z_M + (
        config.PART_LEFT_ASSUMED_HEIGHT_M if view == "left" else config.PART_ASSUMED_HEIGHT_M
    )
    margin = config.PART_BORDER_MARGIN_PX
    h, w = mask.shape
    raw_blobs: list[_Blob] = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0, y0, bw, bh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        comp = labels[y0 : y0 + bh, x0 : x0 + bw] == i
        ys, xs = np.where(comp)
        if len(xs) == 0:
            continue
        # Reject faint wood scuffs and shadow edges that lack a bright grey-PLA core.
        c_vals = clean_contrast[y0 : y0 + bh, x0 : x0 + bw][comp]
        v_vals = val[y0 : y0 + bh, x0 : x0 + bw][comp]
        k90 = max(0, int(0.9 * (len(c_vals) - 1)))
        if (
            int(np.partition(c_vals, k90)[k90]) < peak_contrast_min
            or int(np.partition(v_vals, k90)[k90]) < peak_val_min
        ):
            continue
        clipped = x0 <= margin or y0 <= margin or (x0 + bw) >= (w - margin) or (y0 + bh) >= (h - margin)
        uv = np.asarray(centroids[i], dtype=float) + 0.5
        elongated = False
        blob_z = plane_z
        # Elongated blobs (lying bolts): use minAreaRect centre so the wider head does not bias midpoint,
        # and estimate lying height (radius) from the blob's projected minor width via pinhole geometry.
        if len(xs) >= 5:
            pts = np.column_stack([xs + x0, ys + y0]).astype(np.float32)
            (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(pts)
            short_side = min(rw, rh)
            if short_side < config.PART_MIN_SHORT_SIDE_PX:
                continue
            if max(rw, rh) / max(short_side, 1.0) >= config.PART_ELONGATED_ASPECT:
                uv = np.array([float(rcx), float(rcy)], dtype=float)
                elongated = True
                if view == "wrist":
                    approx = camera.backproject_to_plane(uv[None, :], plane_z)[0]
                    if np.all(np.isfinite(approx)):
                        dist_m = float(np.linalg.norm(approx - camera.position))
                        est_r = 0.5 * short_side * dist_m / float(camera.focal_px)
                        blob_z = TABLE_Z_M + float(np.clip(est_r, 0.008, 0.030))
        pt = camera.backproject_to_plane(uv[None, :], blob_z)[0]
        if not np.all(np.isfinite(pt)):
            continue
        if not (
            config.PART_TABLE_X_BOUNDS_M[0] <= pt[0] <= config.PART_TABLE_X_BOUNDS_M[1]
            and config.PART_TABLE_Y_BOUNDS_M[0] <= pt[1] <= config.PART_TABLE_Y_BOUNDS_M[1]
        ):
            continue
        ray = camera.rays(uv[None, :])[0]
        raw_blobs.append(_Blob(view, pt[:2], uv, camera.position, ray, area, clipped, elongated, blob_z))

    return _merge_view_blobs(raw_blobs, camera, plane_z), fmask


def _merge_view_blobs(blobs: list[_Blob], camera: Camera, plane_z: float) -> list[_Blob]:
    """Greedy area-weighted merge of split blobs from the same part within one view."""
    if len(blobs) <= 1:
        return blobs
    pts = np.array([b.xy for b in blobs])
    weights = np.array([b.area for b in blobs])
    order = np.argsort(-weights)
    used = np.zeros(len(blobs), bool)
    merged: list[_Blob] = []
    for i in order:
        if used[i]:
            continue
        near = (~used) & (np.linalg.norm(pts - pts[i], axis=1) < config.PART_MERGE_RADIUS_M)
        used |= near
        idxs = np.where(near)[0]
        if len(idxs) == 1:
            merged.append(blobs[i])
            continue
        w = weights[idxs]
        uv = np.average(np.array([blobs[k].uv for k in idxs]), axis=0, weights=w)
        xy = camera.backproject_to_plane(uv[None, :], plane_z)[0, :2]
        ray = camera.rays(uv[None, :])[0]
        clipped = any(blobs[k].clipped for k in idxs)
        merged.append(_Blob(blobs[i].view, xy, uv, camera.position, ray, float(w.sum()), clipped, False, plane_z))
    return merged


def _triangulate_two_rays(b1: _Blob, b2: _Blob) -> tuple[np.ndarray, float] | None:
    """Closest midpoint between two 3D rays and the skew distance between them."""
    o1, d1 = b1.origin, b1.direction
    o2, d2 = b2.origin, b2.direction
    r = o1 - o2
    b = float(d1 @ d2)
    denom = 1.0 - b * b
    if denom < 1e-4:
        return None
    d = float(d1 @ r)
    e = float(d2 @ r)
    t1 = (b * e - d) / denom
    t2 = (e - b * d) / denom
    if t1 <= 0.05 or t2 <= 0.05:
        return None
    p1 = o1 + t1 * d1
    p2 = o2 + t2 * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))


def _visible_and_unmasked_in_view(xy: np.ndarray, camera: Camera, mask_exclude: np.ndarray, margin: int = 12) -> bool:
    """True when base-frame `xy` on the table projects cleanly inside `camera` and not onto `mask_exclude`."""
    pt = np.array([[float(xy[0]), float(xy[1]), TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M]])
    uv = camera.project(pt)[0]
    if not np.all(np.isfinite(uv)):
        return False
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (margin <= u < camera.width - margin and margin <= v < camera.height - margin):
        return False
    return bool(mask_exclude[v, u] == 0)


def _fuse_views(
    wrist_blobs: list[_Blob],
    right_blobs: list[_Blob],
    left_blobs: list[_Blob],
    wrist_cam: Camera,
    wrist_exclude: np.ndarray,
    right_cam: Camera | None,
    right_exclude: np.ndarray | None,
) -> list[np.ndarray]:
    """Associate detections across wrist, right and left views using 3D ray skew; triangulate tall parts."""
    plane_z = TABLE_Z_M + config.PART_ASSUMED_HEIGHT_M
    z_lo = TABLE_Z_M + config.PART_HEIGHT_BOUNDS_M[0]
    z_hi = TABLE_Z_M + config.PART_HEIGHT_BOUNDS_M[1]
    groups: list[dict[str, _Blob]] = [{"wrist": b} for b in wrist_blobs]

    def attach(blobs: list[_Blob], view_name: str, xy_gate: float, skew_gate: float) -> None:
        if not blobs:
            return
        if groups:
            # Prefer in-plane XY matches (tier 0) over ray-only parallax matches (tier 1) so two
            # coplanar parts near the epipolar plane cannot cross-match on a slightly smaller ray skew.
            pairs: list[tuple[int, float, int, int]] = []
            for bi, b in enumerate(blobs):
                for gi, g in enumerate(groups):
                    if view_name in g:
                        continue
                    ref = g["wrist"] if "wrist" in g else g["right"]
                    d_xy = float(np.linalg.norm(b.xy - ref.xy))
                    if d_xy <= xy_gate:
                        pairs.append((0, d_xy, bi, gi))
                    elif skew_gate > 0.0:
                        tri = _triangulate_two_rays(ref, b)
                        if (
                            tri is not None
                            and (TABLE_Z_M - 0.015) <= tri[0][2] <= (z_hi + 0.015)
                            and tri[1] <= skew_gate
                        ):
                            pairs.append((1, tri[1], bi, gi))
            pairs.sort()
            used_b, used_g = set(), set()
            for _, _, bi, gi in pairs:
                if bi in used_b or gi in used_g:
                    continue
                used_b.add(bi)
                used_g.add(gi)
                groups[gi][view_name] = blobs[bi]
            for bi, b in enumerate(blobs):
                if bi not in used_b:
                    groups.append({view_name: b})
        else:
            for b in blobs:
                groups.append({view_name: b})

    attach(right_blobs, "right", config.PART_CROSS_VIEW_MATCH_M, config.PART_TRIANGULATE_MAX_RAY_DIST_M)
    attach(left_blobs, "left", config.PART_CROSS_VIEW_MATCH_M * 1.4, -1.0)

    out: list[np.ndarray] = []
    for g in groups:
        wb, rb, lb = g.get("wrist"), g.get("right"), g.get("left")
        if wb is not None and not wb.clipped:
            # Wrist is exact FK; refine height z using (wrist, right) triangulation for compact parts
            # (washers, nuts, upright bolts) and tall leaning/standing bolts.
            if rb is not None and not rb.clipped:
                tri = _triangulate_two_rays(wb, rb)
                if tri is not None and tri[1] <= config.PART_TRIANGULATE_Z_SKEW_M:
                    if (not wb.elongated) or (tri[0][2] >= TABLE_Z_M + config.PART_TALL_ELONGATED_HEIGHT_M):
                        z_clamped = float(np.clip(tri[0][2], z_lo, z_hi))
                        xy_at_z = wrist_cam.backproject_to_plane(wb.uv[None, :], z_clamped)[0, :2]
                        if (
                            np.all(np.isfinite(xy_at_z))
                            and float(np.linalg.norm(xy_at_z - wb.xy)) <= config.PART_TRIANGULATE_MAX_XY_SHIFT_M
                        ):
                            out.append(np.array([xy_at_z[0], xy_at_z[1], z_clamped]))
                            continue
            out.append(np.array([wb.xy[0], wb.xy[1], wb.z]))
        elif rb is not None and not rb.clipped:
            # Seen in calibrated right (outside wrist FOV or wrist clipped it).
            if wb is None and lb is None and _visible_and_unmasked_in_view(rb.xy, wrist_cam, wrist_exclude):
                continue
            out.append(np.array([rb.xy[0], rb.xy[1], rb.z]))
        elif wb is not None:
            out.append(np.array([wb.xy[0], wb.xy[1], wb.z]))
        elif lb is not None:
            # Left-only: keep only when outside wrist and right FOV (e.g. far-corner clutter).
            if _visible_and_unmasked_in_view(lb.xy, wrist_cam, wrist_exclude):
                continue
            if right_cam is not None and right_exclude is not None and _visible_and_unmasked_in_view(lb.xy, right_cam, right_exclude):
                continue
            out.append(np.array([lb.xy[0], lb.xy[1], lb.z]))
        elif rb is not None:
            if not _visible_and_unmasked_in_view(rb.xy, wrist_cam, wrist_exclude):
                out.append(np.array([rb.xy[0], rb.xy[1], rb.z]))
    return out


def detect_parts(
    bgr: np.ndarray,
    camera: Camera,
    step: int = 0,
    *,
    left_bgr: np.ndarray | None = None,
    right_bgr: np.ndarray | None = None,
    left_camera: Camera | None = None,
    right_camera: Camera | None = None,
    fixture: FixtureEstimate | None = None,
) -> list[PartEstimate]:
    """Coarse base-frame positions of grey parts at step 0.

    For the same wrist frame, wrist-origin tracks retain their IDs with or without side views.
    Side-only tracks follow the wrist-origin tracks.
    """
    del step
    wrist_hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    wrist_hull, wrist_fmask = _cyan_fixture(wrist_hsv)
    wrist_blobs, wrist_fmask = _extract_blobs(
        "wrist", wrist_hsv, camera, exclude_gripper=True, min_area=config.PART_MIN_AREA_PX, fmask=wrist_fmask
    )
    wrist_exclude = cv2.bitwise_or(wrist_fmask, gripper_mask(wrist_hsv[..., 2], wrist_hsv[..., 1]))

    if left_bgr is None and right_bgr is None:
        return [
            PartEstimate(
                track_id=f"p{i}",
                part_id="",
                position=(float(b.xy[0]), float(b.xy[1]), float(b.z)),
                orientation=(1.0, 0.0, 0.0, 0.0),
                start_state=StartState.UNKNOWN,
                confidence=config.PART_STEP0_CONFIDENCE,
            )
            for i, b in enumerate(wrist_blobs)
        ]

    fix_pose: tuple[tuple[float, float], float] | None = None
    if fixture is not None:
        fix_pose = ((float(fixture.position[0]), float(fixture.position[1])), float(fixture.yaw))
    else:
        fix_pose = _estimate_fixture_from_wrist(wrist_hsv, camera, hull=wrist_hull)

    right_blobs: list[_Blob] = []
    rcam_cal: Camera | None = None
    right_exclude: np.ndarray | None = None
    if right_bgr is not None:
        right_hsv = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2HSV)
        r_hull, r_fmask = _cyan_fixture(right_hsv)
        rcam = right_camera if right_camera is not None else side_camera("right")
        rcam_cal = _calibrate_side_camera(rcam, right_hsv, *fix_pose, hull=r_hull) if fix_pose is not None else rcam
        r_proj_fix = _projected_fixture_mask(rcam_cal, *fix_pose) if fix_pose is not None else None
        right_blobs, right_exclude = _extract_blobs(
            "right",
            right_hsv,
            rcam_cal,
            exclude_gripper=False,
            min_area=config.PART_SIDE_MIN_AREA_PX,
            extra_exclude=r_proj_fix,
            fmask=r_fmask,
        )

    left_blobs: list[_Blob] = []
    if left_bgr is not None:
        left_hsv = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2HSV)
        l_hull, l_fmask = _cyan_fixture(left_hsv)
        lcam = left_camera if left_camera is not None else side_camera("left")
        lcam_cal = _calibrate_side_camera(lcam, left_hsv, *fix_pose, hull=l_hull) if fix_pose is not None else lcam
        l_proj_fix = _projected_fixture_mask(lcam_cal, *fix_pose) if fix_pose is not None else None
        left_blobs, _ = _extract_blobs(
            "left",
            left_hsv,
            lcam_cal,
            exclude_gripper=False,
            min_area=config.PART_SIDE_MIN_AREA_PX,
            extra_exclude=l_proj_fix,
            fmask=l_fmask,
        )

    fused = _fuse_views(wrist_blobs, right_blobs, left_blobs, camera, wrist_exclude, rcam_cal, right_exclude)
    return [
        PartEstimate(
            track_id=f"p{i}",
            part_id="",
            position=(float(p[0]), float(p[1]), float(p[2])),
            orientation=(1.0, 0.0, 0.0, 0.0),
            start_state=StartState.UNKNOWN,
            confidence=config.PART_STEP0_CONFIDENCE,
        )
        for i, p in enumerate(fused)
    ]
