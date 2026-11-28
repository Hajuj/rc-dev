"""Fixture pose (xy + yaw on the table) from one calibrated view of its top face (B12).

Method: model registration on the 115 mm top-face plane.
1. Segment the lit cyan top face (cyan hue, then the brighter Otsu class; an opening cuts the thin tray
   rim so the tray does not join the block).
2. Take every boundary point of that mask (outline, bore and hex-pocket rims), drop points on the image
   border (where the fixture leaves the frame), and back-project them onto the top-face plane.
3. Fit x, y, yaw with robust least squares so the points lie on the known top-face edges
   (fixture_v3.json: block rectangle, bore rims with their mouth chamfer, hex-pocket rims). Several
   starts (mask centroid and principal axis, both 180° flips, shifts along the long axis) cover a
   fixture that is partly out of frame; the asymmetric seat layout picks the right flip.
Shadows or occluders only remove or add a few edge points, which the robust loss down-weights.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from policy.common.config import TABLE_Z_M
from policy.common.kit import SEATS, SeatKind
from policy.common.types import FixtureEstimate

from . import config
from .camera import Camera

_MM = 1.0 / 1000.0
_BLOCK_X = (config.FIXTURE_BLOCK_X_MM[0] * _MM, config.FIXTURE_BLOCK_X_MM[1] * _MM)
_BLOCK_Y = (config.FIXTURE_BLOCK_Y_MM[0] * _MM, config.FIXTURE_BLOCK_Y_MM[1] * _MM)
# Bore rims (centre, top radius incl. mouth chamfer) and hex-pocket rims (centre, top apothem).
_BORE_RIMS = [(np.array(s.xy) * _MM, (s.size / 2.0 + config.BORE_MOUTH_CHAMFER_MM) * _MM)
              for s in SEATS.values() if s.kind is SeatKind.HOLE]
_HEX_RIMS = [(np.array(s.xy) * _MM, (s.size / 2.0 + config.HEX_MOUTH_CHAMFER_MM) * _MM)
             for s in SEATS.values() if s.kind is SeatKind.HEX_POCKET]
# Flats face ±y, so the six edge normals sit at 30° + k·60°.
_HEX_NORMALS = np.array([[math.cos(math.radians(30 + 60 * k)), math.sin(math.radians(30 + 60 * k))]
                         for k in range(6)])


def cyan_mask(bgr: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/255) of fixture-coloured pixels."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = np.array([config.CYAN_HUE_MIN, config.CYAN_SAT_MIN, config.CYAN_VAL_MIN], np.uint8)
    hi = np.array([config.CYAN_HUE_MAX, 255, 255], np.uint8)
    mask = cv2.inRange(hsv, lo, hi)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == biggest, 255, 0).astype(np.uint8)


def bright_top_face(bgr: np.ndarray) -> np.ndarray:
    """The lit top face: the brighter part (Otsu on V) of the cyan pixels, thin links (tray rim) cut."""
    cyan = cyan_mask(bgr) > 0
    if cyan.sum() < config.FIXTURE_MIN_FACE_PX:
        return np.zeros(bgr.shape[:2], np.uint8)
    value = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    threshold, _ = cv2.threshold(value[cyan].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = ((value > threshold) & cyan).astype(np.uint8) * 255
    size = config.FIXTURE_OPEN_PX
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return _largest_component(bright)


def boundary_pixels(face: np.ndarray) -> np.ndarray:
    """(N, 2) camera-model pixel coordinates of the face mask's boundaries, away from the image border."""
    contours, _ = cv2.findContours(face, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2))
    pts = np.concatenate([c.reshape(-1, 2) for c in contours]).astype(float)
    h, w = face.shape
    m = config.FIXTURE_BORDER_MARGIN_PX
    keep = (pts[:, 0] >= m) & (pts[:, 0] < w - m) & (pts[:, 1] >= m) & (pts[:, 1] < h - m)
    pts = pts[keep]
    step = max(1, len(pts) // config.FIXTURE_MAX_EDGE_POINTS)
    return pts[::step] + 0.5


def _rect_edge_distance(p: np.ndarray, inset: float = 0.0) -> np.ndarray:
    x0, x1 = _BLOCK_X[0] + inset, _BLOCK_X[1] - inset
    y0, y1 = _BLOCK_Y[0] + inset, _BLOCK_Y[1] - inset
    dx = np.maximum.reduce([x0 - p[:, 0], np.zeros(len(p)), p[:, 0] - x1])
    dy = np.maximum.reduce([y0 - p[:, 1], np.zeros(len(p)), p[:, 1] - y1])
    outside = np.hypot(dx, dy)
    inside = np.minimum.reduce([p[:, 0] - x0, x1 - p[:, 0], p[:, 1] - y0, y1 - p[:, 1]])
    return np.where(outside > 0, outside, inside)


def model_edge_distance(local: np.ndarray) -> np.ndarray:
    """Distance (m) from fixture-local points on the top plane to the block-top outline as it appears in the
    lit-face mask (inset by the 2 mm edge chamfer and the mask's half-pixel). Seat rims are left out: their
    mask edges follow chamfer and wall shading, not the rim."""
    return _rect_edge_distance(local, config.FIXTURE_EDGE_INSET_MM * _MM)


def seat_hole_score(face: np.ndarray, camera: Camera, pose: np.ndarray, plane_z: float) -> float:
    """Fraction of the visible bore centres that fall in holes of the lit-face mask (1 = layout agrees).

    Bores show as holes; hex-pocket floors are lit cyan, so they are not used."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    centres = np.array([rot @ (np.array(seat.xy) * _MM) + [x, y] for seat in SEATS.values() if seat.kind is SeatKind.HOLE])
    pix = camera.project(np.column_stack([centres, np.full(len(centres), plane_z)]))
    h, w = face.shape
    votes = []
    for u, v in pix:
        if np.isfinite(u) and 0 <= u < w and 0 <= v < h:
            votes.append(face[int(v), int(u)] == 0)
    return float(np.mean(votes)) if votes else 0.0


def _to_local(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (points - np.array([x, y])) @ np.array([[c, -s], [s, c]])


def _model_face_points() -> np.ndarray:
    """Fixture-local grid over the block top, without the bore openings (they are holes in the lit face)."""
    step = config.FIXTURE_MODEL_GRID_MM * _MM
    xs = np.arange(_BLOCK_X[0] + step / 2, _BLOCK_X[1], step)
    ys = np.arange(_BLOCK_Y[0] + step / 2, _BLOCK_Y[1], step)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    keep = np.ones(len(grid), bool)
    for centre, radius in _BORE_RIMS:
        keep &= np.linalg.norm(grid - centre, axis=1) > radius
    return grid[keep]


_MODEL_FACE = _model_face_points()


def _to_world(local: np.ndarray, pose: np.ndarray) -> np.ndarray:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + np.array([x, y])


def region_score(pose: np.ndarray, face_points: np.ndarray, face: np.ndarray, camera: Camera, plane_z: float) -> float:
    """F1 overlap between the lit face (back-projected) and the predicted block top (projected into the image)."""
    local = _to_local(face_points, pose)
    precision = float(np.mean((local[:, 0] > _BLOCK_X[0]) & (local[:, 0] < _BLOCK_X[1])
                              & (local[:, 1] > _BLOCK_Y[0]) & (local[:, 1] < _BLOCK_Y[1])))
    world = _to_world(_MODEL_FACE, pose)
    pix = camera.project(np.column_stack([world, np.full(len(world), plane_z)]))
    h, w = face.shape
    ok = np.all(np.isfinite(pix), axis=1) & (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
    if ok.sum() < config.FIXTURE_MIN_MODEL_IN_VIEW:
        return 0.0
    recall = float(np.mean(face[pix[ok, 1].astype(int), pix[ok, 0].astype(int)] > 0))
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _bore_samples() -> np.ndarray:
    """Fixture-local points inside the three bore openings (centre plus a ring at half the bore radius)."""
    pts = []
    for centre, rim in _BORE_RIMS:
        r = rim - config.BORE_MOUTH_CHAMFER_MM * _MM
        pts.append(centre)
        pts.extend(centre + 0.5 * r * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False))
    return np.array(pts)


_BORE_SAMPLES = _bore_samples()


def bore_hole_score(face: np.ndarray, camera: Camera, pose: np.ndarray, plane_z: float) -> float:
    """Smooth layout check: share of in-view sample points inside the bores that are holes in the lit face."""
    world = _to_world(_BORE_SAMPLES, pose)
    pix = camera.project(np.column_stack([world, np.full(len(world), plane_z)]))
    h, w = face.shape
    ok = np.all(np.isfinite(pix), axis=1) & (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
    if not ok.any():
        return 0.0
    rows, cols = pix[ok, 1].astype(int), pix[ok, 0].astype(int)
    return float(np.mean((face[rows, cols] == 0) & (_filled(face)[rows, cols] > 0)))


_FILL_CACHE: dict[int, np.ndarray] = {}


def _filled(face: np.ndarray) -> np.ndarray:
    """The face with its holes filled (outer contours only), cached per mask."""
    key = id(face)
    if key not in _FILL_CACHE:
        _FILL_CACHE.clear()
        contours, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = np.zeros_like(face)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        _FILL_CACHE[key] = filled
    return _FILL_CACHE[key]


def _coarse_objective(pose, face_points, face, camera, plane_z) -> float:
    return region_score(pose, face_points, face, camera, plane_z) + config.FIXTURE_BORE_WEIGHT * bore_hole_score(face, camera, pose, plane_z)


def _scores_for_poses(poses: np.ndarray, face_points: np.ndarray, face: np.ndarray, camera: Camera,
                      plane_z: float) -> np.ndarray:
    """Vectorised coarse objective (region F1 + weighted bore-hole share) for an (K, 3) array of poses."""
    filled = _filled(face)
    h, w = face.shape
    out = np.empty(len(poses))
    model = _MODEL_FACE[:: config.FIXTURE_COARSE_MODEL_STRIDE]
    for i, (x, y, yaw) in enumerate(poses):
        c, s_ = math.cos(yaw), math.sin(yaw)
        local = (face_points - [x, y]) @ np.array([[c, -s_], [s_, c]])
        precision = np.mean((local[:, 0] > _BLOCK_X[0]) & (local[:, 0] < _BLOCK_X[1])
                            & (local[:, 1] > _BLOCK_Y[0]) & (local[:, 1] < _BLOCK_Y[1]))
        pts = np.vstack([model, _BORE_SAMPLES]) @ np.array([[c, s_], [-s_, c]]) + [x, y]
        pix = camera.project(np.column_stack([pts, np.full(len(pts), plane_z)]))
        ok = np.all(np.isfinite(pix), axis=1) & (pix[:, 0] >= 0) & (pix[:, 0] < w) & (pix[:, 1] >= 0) & (pix[:, 1] < h)
        rows = np.where(ok, pix[:, 1], 0).astype(int)
        cols = np.where(ok, pix[:, 0], 0).astype(int)
        on_face = face[rows, cols] > 0
        m = len(model)
        model_ok = ok[:m]
        recall = np.mean(on_face[:m][model_ok]) if model_ok.sum() >= config.FIXTURE_MIN_MODEL_IN_VIEW // config.FIXTURE_COARSE_MODEL_STRIDE else 0.0
        region = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        bore_ok = ok[m:]
        bore = np.mean((~on_face[m:] & (filled[rows[m:], cols[m:]] > 0))[bore_ok]) if bore_ok.any() else 0.0
        out[i] = region + config.FIXTURE_BORE_WEIGHT * bore
    return out


def _grid_poses(centre: np.ndarray, yaws: np.ndarray, half: float, step: float) -> np.ndarray:
    offsets = np.arange(-half, half + 1e-9, step)
    gx, gy, gyaw = np.meshgrid(centre[0] + offsets, centre[1] + offsets, yaws, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gyaw.ravel()])


def _coarse_pose(face_points: np.ndarray, face: np.ndarray, camera: Camera, plane_z: float) -> np.ndarray:
    """Brute-force region + bore alignment (no local optima), then a finer grid around the winner."""
    block_centre = np.array([sum(_BLOCK_X) / 2, sum(_BLOCK_Y) / 2])
    centroid = face_points.mean(axis=0)
    candidates = []
    for yaw in np.radians(np.arange(0, 360, config.FIXTURE_YAW_GRID_DEG)):
        c, s_ = math.cos(yaw), math.sin(yaw)
        origin = centroid - np.array([[c, -s_], [s_, c]]) @ block_centre
        candidates.append(_grid_poses(origin, np.array([yaw]), config.FIXTURE_COARSE_HALF_M, config.FIXTURE_COARSE_STEP_M))
    poses = np.vstack(candidates)
    best = poses[int(np.argmax(_scores_for_poses(poses, face_points, face, camera, plane_z)))]
    fine_yaws = best[2] + np.radians(np.arange(-config.FIXTURE_YAW_GRID_DEG, config.FIXTURE_YAW_GRID_DEG + 1, 2))
    fine = _grid_poses(best[:2], fine_yaws, config.FIXTURE_COARSE_STEP_M, config.FIXTURE_FINE_STEP_M)
    return fine[int(np.argmax(_scores_for_poses(fine, face_points, face, camera, plane_z)))]


def _refine_on_edges(pose: np.ndarray, edge_points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least squares on the outline edge points near the coarse pose (gated twice); returns pose, inlier share."""
    for gate in config.FIXTURE_EDGE_GATES_M:
        near = edge_points[model_edge_distance(_to_local(edge_points, pose)) < gate]
        if len(near) < config.FIXTURE_MIN_EDGE_POINTS:
            break
        pose = least_squares(lambda p: model_edge_distance(_to_local(near, p)), pose,
                             loss="soft_l1", f_scale=config.FIXTURE_EDGE_SCALE_M, max_nfev=config.FIXTURE_MAX_EVALS).x
    residual = model_edge_distance(_to_local(edge_points, pose))
    return pose, float(np.mean(residual < config.FIXTURE_INLIER_M))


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


def estimate_fixture(bgr: np.ndarray, camera: Camera) -> FixtureEstimate | None:
    """Fixture pose from a calibrated view that sees (part of) the top face, or None."""
    face = bright_top_face(bgr)
    top_z = TABLE_Z_M + config.FIXTURE_TOP_ABOVE_TABLE_M
    edges = camera.backproject_to_plane(boundary_pixels(face), top_z)[:, :2]
    ys, xs = np.nonzero(face)
    if len(xs) == 0:
        return None
    step = max(1, len(xs) // config.FIXTURE_MAX_FACE_POINTS)
    face_pts = camera.backproject_to_plane(np.column_stack([xs[::step], ys[::step]]) + 0.5, top_z)[:, :2]
    edges, face_pts = edges[np.all(np.isfinite(edges), axis=1)], face_pts[np.all(np.isfinite(face_pts), axis=1)]
    if len(face_pts) < 3 or len(edges) < config.FIXTURE_MIN_EDGE_POINTS:
        return None
    coarse = _coarse_pose(face_pts, face, camera, top_z)
    refined, inliers = _refine_on_edges(coarse, edges)
    # Edges cannot pin the long axis when one end of the block is out of frame; keep the refinement only
    # when it does not lose region/bore agreement and stays near the coarse fit.
    scores = _scores_for_poses(np.vstack([coarse, refined]), face_pts, face, camera, top_z)
    moved = float(np.hypot(*(refined[:2] - coarse[:2])))
    pose = refined if scores[1] >= scores[0] - config.FIXTURE_REFINE_TOLERANCE and moved < config.FIXTURE_REFINE_MAX_MOVE_M else coarse
    score = bore_hole_score(face, camera, pose, top_z)
    if score < config.FIXTURE_MIN_SEAT_SCORE:
        return None
    yaw = (pose[2] + math.pi) % (2.0 * math.pi) - math.pi
    return FixtureEstimate(position=(float(pose[0]), float(pose[1]), TABLE_Z_M), yaw=float(yaw),
                           confidence=float(score * min(1.0, inliers / config.FIXTURE_FULL_CONFIDENCE_INLIERS)))
