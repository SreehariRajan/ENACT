#!/usr/bin/env python3
"""
floor_planner.py
================
Floor plane fitting and walkable region computation for trajectory planning.

Owns what was previously split between contact_fitter.py (fit_floor_plane,
compute_walkable_floor_points, save_floor_plane) and run_contact_fit.py.
The contact fitter no longer needs to run these — trajectory planning does.

Coordinate convention
---------------------
Scene space (from run_lift_mask * [1,-1,-1]):
  X right, Y inverted (floor = MAX Y), Z backward

Floor plane equation:  normal · p + d = 0
  normal[1] > 0  (points toward max Y = toward floor surface)
  signed_dist = normal · p + d
    ≈  0  → on the floor
    < 0   → INTO the room (furniture, walls, ceiling)
    > 0   → below the floor (geometry artefacts)

Ceiling fix
-----------
The original compute_walkable_floor_points marked ANY point with
signed_dist < -(clearance/4) as an obstacle — this includes the ceiling,
which in Y-inverted space has a very large negative signed_dist and spans
the entire XZ footprint, incorrectly blocking all floor cells.

This module adds a `max_obstacle_depth` parameter: only points with
  -(max_obstacle_depth) < signed_dist < -(clearance / 4)
are treated as obstacles. Points deeper than max_obstacle_depth
(i.e. ceiling, far walls) are ignored.

max_obstacle_depth is estimated automatically from the scene as
  floor_to_ceiling ≈ percentile of |signed_dist| for deep negative points.
"""

import json
import math
import struct
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# ── defaults (metric) — scaled at runtime by metres_per_moge_unit ────────────

DEFAULT_PLANE_DIST_THRESH  = 0.01   # m — floor candidate band
DEFAULT_CLEARANCE          = 1.80   # m — min headroom above floor (person height)
DEFAULT_WALKABLE_RADIUS    = 0.10   # m — XZ neighbourhood for obstacle check
DEFAULT_CEILING_PERCENTILE = 85     # % — used to estimate floor→ceiling height
DEFAULT_CEILING_MARGIN     = 0.50   # m — margin below ceiling estimate


def _m(metres: float, metres_per_moge_unit: float) -> float:
    """Convert a metric value to MoGe scene units."""
    return metres / metres_per_moge_unit


# ── floor plane fitting ───────────────────────────────────────────────────────

def fit_floor_plane(
    floor_points: np.ndarray,
    metres_per_moge_unit: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """
    RANSAC plane fit on floor points.
    Returns (normal [3], d float) for plane equation: normal · x + d = 0

    normal[1] > 0 by convention (points toward max Y = toward floor surface).
    """
    from sklearn.linear_model import RANSACRegressor

    xy = floor_points[:, [0, 2]]
    y  = floor_points[:, 1]

    ransac = RANSACRegressor(
        min_samples=0.5,
        residual_threshold=_m(0.02, metres_per_moge_unit),
        max_trials=200, random_state=42,
    )
    ransac.fit(xy, y)
    a, b = ransac.estimator_.coef_
    c    = ransac.estimator_.intercept_

    # Plane: a*x - y + b*z + c = 0  →  normal = [a, -1, b] (unnorm)
    normal = np.array([a, -1.0, b], dtype=np.float32)
    normal /= np.linalg.norm(normal)

    # Ensure normal[1] > 0 (points toward floor surface = max Y)
    if normal[1] < 0:
        normal = -normal
        c      = -c

    return normal, float(c)


def save_floor_plane(
    save_dir:     Path,
    normal:       np.ndarray,
    d:            float,
    floor_points: np.ndarray,
) -> Path:
    """
    Save floor plane params to <save_dir>/floor_plane.json and a PLY quad
    for visual inspection.

    Returns path to floor_plane.json.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "normal":              normal.tolist(),
        "d":                   float(d),
        "mean_dist_floor_pts": float(np.abs(floor_points @ normal + d).mean()),
        "n_floor_pts":         int(len(floor_points)),
    }
    json_path = save_dir / "floor_plane.json"
    with open(json_path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"  [floor plane] → {json_path}")

    # PLY quad for MeshLab inspection
    centre = floor_points.mean(axis=0)
    centre = centre - (np.dot(centre, normal) + d) * normal
    span   = np.max(np.linalg.norm(floor_points - centre, axis=1)) * 1.2

    up_hint = np.array([0., 0., 1.]) if abs(normal[1]) > 0.9 else np.array([0., 1., 0.])
    t1 = np.cross(normal, up_hint);  t1 /= np.linalg.norm(t1)
    t2 = np.cross(normal, t1);       t2 /= np.linalg.norm(t2)

    corners = np.array([
        centre + span * ( t1 + t2),
        centre + span * (-t1 + t2),
        centre + span * (-t1 - t2),
        centre + span * ( t1 - t2),
    ], dtype=np.float32)

    ply_path = save_dir / "floor_plane.ply"
    with open(ply_path, "wb") as f:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            "element vertex 4\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "element face 2\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
        )
        f.write(header.encode())
        for v in corners:
            f.write(struct.pack("fff", *v))
            f.write(struct.pack("BBB", 180, 180, 180))
        for tri in [(0, 1, 2), (0, 2, 3)]:
            f.write(struct.pack("B", 3))
            f.write(struct.pack("iii", *tri))
    print(f"  [floor plane] PLY → {ply_path}")
    return json_path


def load_floor_plane(
    save_dir: Path,
) -> "Optional[Tuple[np.ndarray, float]]":
    """
    Load cached floor plane from <save_dir>/floor_plane.json.
    Returns (normal [3], d) or None if not found.
    """
    json_path = Path(save_dir) / "floor_plane.json"
    if not json_path.exists():
        return None
    with open(json_path) as f:
        p = json.load(f)
    normal = np.array(p["normal"], dtype=np.float32)
    d      = float(p["d"])
    print(f"  [floor plane] loaded: normal={normal.round(3)}  d={d:.4f}  "
          f"n_pts={p.get('n_floor_pts','?')}")
    return normal, d


# ── ceiling height estimation ─────────────────────────────────────────────────

def estimate_ceiling_depth(
    scene_pts:            np.ndarray,
    normal:               np.ndarray,
    d:                    float,
    metres_per_moge_unit: float = 1.0,
    percentile:           float = DEFAULT_CEILING_PERCENTILE,
    margin:               float = DEFAULT_CEILING_MARGIN,
) -> float:
    """
    Estimate the floor-to-ceiling depth so we can exclude ceiling points
    from the obstacle set. All thresholds converted from metres to MoGe units.
    Returns max_obstacle_depth in MoGe units.
    """
    min_ceiling_depth = _m(1.8, metres_per_moge_unit)
    margin_moge       = _m(margin, metres_per_moge_unit)
    default           = _m(3.0, metres_per_moge_unit)

    signed_dist = scene_pts @ normal + d
    deep_mask   = signed_dist < -min_ceiling_depth
    deep_pts    = signed_dist[deep_mask]

    if len(deep_pts) < 50:
        print(f"  [ceiling]  too few deep points ({len(deep_pts)}) — "
              f"using default max_obstacle_depth={default:.4f} (MoGe units)")
        return default

    abs_depths  = np.abs(deep_pts)
    ceiling_est = float(np.percentile(abs_depths, percentile))
    max_depth   = ceiling_est - margin_moge
    max_depth   = max(max_depth, min_ceiling_depth + _m(0.2, metres_per_moge_unit))

    print(f"  [ceiling]  deep pts: {len(deep_pts):,}  "
          f"ceiling est: {ceiling_est:.4f}  "
          f"max_obstacle_depth: {max_depth:.4f}  (MoGe units)")
    return float(max_depth)


# ── walkable floor computation ────────────────────────────────────────────────

def compute_walkable_floor_points(
    scene_moge_points:    np.ndarray,
    floor_points:         np.ndarray,
    normal:               np.ndarray,
    d:                    float,
    radius:               float = DEFAULT_WALKABLE_RADIUS,
    clearance:            float = DEFAULT_CLEARANCE,
    plane_dist_thresh:    float = DEFAULT_PLANE_DIST_THRESH,
    max_obstacle_depth:   "float | None" = None,
    moge_valid_mask:      "np.ndarray | None" = None,
    metres_per_moge_unit: float = 1.0,
    include_camera_origin: bool = False,
) -> np.ndarray:
    """
    Compute walkable floor points from the full scene MoGe point map.

    Obstacle window:  min_obstacle_height (0.25m) < depth < clearance (1.8m)
      - Ignores floor noise / thin thresholds below 0.25m
      - Ignores ceiling / door frame tops above clearance (person height)
      - Blocks sofa seats, table tops, low walls in the middle band

    moge_valid_mask: mask_with_edge.npy from MoGe — removes unreliable edge
      pixels before any floor/obstacle analysis.
    """
    from scipy.spatial import cKDTree

    # ── Flatten and apply validity masks ─────────────────────────────────────
    pts_flat = scene_moge_points.reshape(-1, 3)

    # Basic validity: finite, non-zero Z
    valid = np.all(np.isfinite(pts_flat), axis=1) & (pts_flat[:, 2] != 0)

    # MoGe edge mask
    if moge_valid_mask is not None:
        moge_flat = moge_valid_mask.reshape(-1).astype(bool)
        if moge_flat.shape[0] == valid.shape[0]:
            valid = valid & moge_flat
            print(f"  [walkable]  MoGe mask applied: {valid.sum():,} valid pts")
        else:
            print(f"  [walkable]  ⚠  mask size mismatch "
                  f"({moge_flat.shape[0]} vs {valid.shape[0]}) — ignoring")

    scene_pts   = pts_flat[valid]
    signed_dist = scene_pts @ normal + d

    print(f"  [walkable]  signed_dist range=[{signed_dist.min():.3f}, {signed_dist.max():.3f}]")

    # ── Auto-estimate ceiling depth ───────────────────────────────────────────
    if max_obstacle_depth is None:
        max_obstacle_depth = estimate_ceiling_depth(scene_pts, normal, d,
                                                    metres_per_moge_unit)

    # ── Floor candidates ──────────────────────────────────────────────────────
    floor_mask    = np.abs(signed_dist) < plane_dist_thresh
    candidate_pts = scene_pts[floor_mask]
    print(f"  [walkable]  floor candidates: {floor_mask.sum():,}  "
          f"(|dist| < {plane_dist_thresh:.4f})")

    if len(candidate_pts) == 0:
        print(f"  [walkable]  ⚠  no candidates — using GSAM floor pts")
        candidate_pts = floor_points.copy()

    # ── Obstacle points ───────────────────────────────────────────────────────
    min_obstacle_height = _m(0.1, metres_per_moge_unit)
    obstacle_mask = (
        (signed_dist < -min_obstacle_height) &
        (signed_dist > -clearance) &
        (signed_dist > -max_obstacle_depth)
    )
    obstacle_pts = scene_pts[obstacle_mask]

    n_below   = int((signed_dist >= -min_obstacle_height).sum())
    n_above_c = int((signed_dist <= -clearance).sum())
    n_ceiling = int((signed_dist <= -max_obstacle_depth).sum())
    print(f"  [walkable]  obstacle pts: {len(obstacle_pts):,}  "
          f"(ignored: {n_below:,} below {min_obstacle_height:.4f}, "
          f"{n_above_c:,} above {clearance:.4f}, "
          f"{n_ceiling:,} ceiling)")

    if len(obstacle_pts) == 0:
        print(f"  [walkable]  no obstacles — all candidates walkable.")
        return candidate_pts

    # ── Voxelise candidates ───────────────────────────────────────────────────
    voxel_size = radius / 16.0
    
    print(f"  [walkable]  voxelising candidates with voxel_size={voxel_size:.4f} ...")

    def voxelise(pts):
        keys = np.floor(pts[:, [0, 2]] / voxel_size).astype(np.int32)
        _, first = np.unique(keys, axis=0, return_index=True)
        return pts[first]

    candidate_pts = voxelise(candidate_pts)
    print(f"  [walkable]  after voxelise ({voxel_size:.2f}m): "
          f"candidates={len(candidate_pts):,}  obstacles={len(obstacle_pts):,}")

    # ── Nearest-neighbour walkability check ───────────────────────────────────
    tree = cKDTree(obstacle_pts[:, [0, 2]])
    near_dists, _ = tree.query(candidate_pts[:, [0, 2]], k=1, workers=-1)
    walkable_mask = near_dists > radius

    walkable_pts = candidate_pts[walkable_mask]
    n_total      = len(candidate_pts)
    n_walkable   = int(walkable_mask.sum())
    print(f"  [walkable]  {n_walkable:,}/{n_total:,} walkable "
          f"({100*n_walkable/max(n_total,1):.1f}%)  "
          f"r={radius:.4f}  clearance={clearance:.4f}  (MoGe units)")

    # ── Floor plane grid infill ──────────────────────────────────────────────
    # MoGe only reconstructs visible surfaces — floor behind/under furniture
    # has gaps but is still physically walkable.  Fill these gaps by sampling
    # a dense grid on the fitted floor plane and keeping cells that pass ALL
    # walkability constraints:
    #   1. On the floor plane (by construction — projected via plane equation)
    #   2. Far enough from obstacles in XZ (same radius check as visible pts)
    #   3. Inside the room boundary (convex hull of visible floor + camera origin)
    #   4. Not directly under dense obstacle coverage (occupied column check)
    #
    # The camera origin [0,0,0] is always included in the hull so the walkable
    # region extends from the camera to the visible floor.  The person starts
    # at the camera and walks into the scene — the floor between camera and
    # scene is always open approach space (no obstacles behind the image plane).
    if len(candidate_pts) > 0 and abs(normal[1]) > 1e-6:
        from scipy.spatial import ConvexHull, Delaunay

        # XZ of all visible floor candidates
        floor_xz = candidate_pts[:, [0, 2]]

        # When include_camera_origin=True (snap_start=False), extend the hull
        # to the camera position [0,0] so the walkable region covers the
        # approach path from camera into the scene.
        # When False (snap_start=True), the hull only covers the visible scene
        # floor — the person starts from inside the scene.
        if include_camera_origin:
            cam_floor_xz = np.array([[0.0, 0.0]], dtype=np.float32)
            hull_pts = np.concatenate([floor_xz, cam_floor_xz], axis=0)
            print(f"  [infill]  including camera origin [0,0] in hull")
        else:
            hull_pts = floor_xz

        # ── Constraint 3: convex hull of visible floor + camera ──────────
        try:
            hull       = ConvexHull(hull_pts)
            hull_del   = Delaunay(hull_pts[hull.vertices])
            has_hull   = True
            print(f"  [infill]  convex hull: {len(hull.vertices)} vertices"
                  f"{' (includes camera origin)' if include_camera_origin else ''}")
        except Exception as e:
            print(f"  [infill]  ⚠  convex hull failed ({e}) — using bbox only")
            has_hull = False

        # XZ extent — includes camera origin so grid covers the approach path
        xz_min = hull_pts.min(axis=0)
        xz_max = hull_pts.max(axis=0)

        # Dense grid at voxel_size spacing
        grid_x = np.arange(xz_min[0], xz_max[0], voxel_size)
        grid_z = np.arange(xz_min[1], xz_max[1], voxel_size)
        gx, gz = np.meshgrid(grid_x, grid_z)
        grid_xz = np.stack([gx.ravel(), gz.ravel()], axis=1)  # [G, 2]
        n_grid_total = len(grid_xz)

        # --- Constraint 3: inside room boundary (convex hull) ---
        if has_hull:
            inside_hull = hull_del.find_simplex(grid_xz) >= 0
            grid_xz = grid_xz[inside_hull]
            print(f"  [infill]  inside hull: {len(grid_xz):,}/{n_grid_total:,}")

        if len(grid_xz) == 0:
            print(f"  [infill]  no grid pts inside hull — skipping infill")
            return walkable_pts

        # --- Constraint 2: far enough from obstacles in XZ ---
        grid_obs_dists, _ = tree.query(grid_xz, k=1, workers=-1)
        far_from_obs = grid_obs_dists > radius
        grid_xz = grid_xz[far_from_obs]
        print(f"  [infill]  far from obstacles: {len(grid_xz):,}")

        if len(grid_xz) == 0:
            print(f"  [infill]  all grid pts within obstacle radius — skipping infill")
            return walkable_pts

        # --- Constraint 4: not under dense obstacle coverage ---
        # A grid cell is "under an obstacle" if there are many obstacle pts
        # directly above it in the Y column.  Check: count obstacle pts within
        # a small XZ radius of each grid point.  If count > threshold, the
        # floor there is fully covered (e.g. under a solid cabinet) and not
        # reachable even though it's on the plane.
        obs_xz = obstacle_pts[:, [0, 2]]
        obs_tree_xz = cKDTree(obs_xz)
        # Count obstacles within half the walkable radius
        obs_counts = obs_tree_xz.query_ball_point(grid_xz, r=radius,
                                                   return_length=True)
        # Threshold: if more obstacle pts than expected for a solid surface
        # at this voxel density, the cell is blocked
        obs_density_thresh = max(3, int(len(obstacle_pts) / max(len(candidate_pts), 1) * 2))
        not_under_obstacle = obs_counts < obs_density_thresh
        grid_xz = grid_xz[not_under_obstacle]
        print(f"  [infill]  not under obstacle: {len(grid_xz):,}  "
              f"(density_thresh={obs_density_thresh})")

        if len(grid_xz) == 0:
            print(f"  [infill]  all grid pts under obstacles — skipping infill")
            return walkable_pts

        # --- Constraint 1: project onto floor plane (by construction) ---
        grid_y = (-d - normal[0] * grid_xz[:, 0] - normal[2] * grid_xz[:, 1]) / normal[1]
        grid_pts = np.stack([grid_xz[:, 0], grid_y, grid_xz[:, 1]], axis=1).astype(np.float32)

        # Merge with existing walkable points, deduplicate via voxelisation
        merged = np.concatenate([walkable_pts, grid_pts], axis=0)
        merged = voxelise(merged)
        n_infilled = len(merged) - len(walkable_pts)
        print(f"  [infill]  +{max(0, n_infilled):,} new pts  "
              f"(grid {len(grid_x)}x{len(grid_z)}={n_grid_total:,} → "
              f"{len(grid_pts):,} passed all constraints → "
              f"{len(merged):,} total after dedup)")
        walkable_pts = merged
    else:
        print(f"  [infill]  skipped (no candidates or degenerate plane)")

    return walkable_pts



def save_walkable(
    walkable_pts: np.ndarray,
    save_dir:     Path,
) -> Path:
    """
    Save walkable_floor.npy + walkable_floor.ply to save_dir.
    Returns path to walkable_floor.npy.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    npy_path = save_dir / "walkable_floor.npy"
    np.save(npy_path, walkable_pts)

    # PLY — uniform green color
    ply_path = save_dir / "walkable_floor.ply"
    N = len(walkable_pts)
    with open(ply_path, "wb") as f:
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {N}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "end_header\n"
        )
        f.write(header.encode())
        for pt in walkable_pts:
            f.write(struct.pack("fff", *pt))
            f.write(struct.pack("BBB", 80, 200, 80))

    print(f"  [walkable]  {N:,} pts → {npy_path}")
    return npy_path


# ── high-level entry point ────────────────────────────────────────────────────

def build_floor_and_walkable(
    scene_moge_dir:       "str | Path",
    floor_gsam_mask:      "str | Path",
    save_dir:             "str | Path",
    radius:               float = DEFAULT_WALKABLE_RADIUS,
    clearance:            float = DEFAULT_CLEARANCE,
    plane_dist_thresh:    float = DEFAULT_PLANE_DIST_THRESH,
    max_obstacle_depth:   "float | None" = None,
    force_recompute:      bool = False,
    metres_per_moge_unit: float = 1.0,
    include_camera_origin: bool = False,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    High-level function: fit floor plane + compute walkable region.
    radius/clearance/plane_dist_thresh are in metres, converted internally
    to MoGe scene units via metres_per_moge_unit from constants.json.
    """
    import cv2

    radius_moge            = _m(radius,           metres_per_moge_unit)
    clearance_moge         = _m(clearance,         metres_per_moge_unit)
    plane_dist_thresh_moge = _m(plane_dist_thresh, metres_per_moge_unit)
    max_obstacle_depth_moge = _m(max_obstacle_depth, metres_per_moge_unit) \
        if max_obstacle_depth is not None else None

    print(f"\n=== Building floor plane and walkable region ===")
    print(f"  metres_per_moge_unit: {metres_per_moge_unit:.4f}")
    print(f"  radius:    {radius}m → {radius_moge:.4f}")
    print(f"  clearance: {clearance}m → {clearance_moge:.4f}")

    save_dir       = Path(save_dir)
    scene_moge_dir = Path(scene_moge_dir)

    # ── Try cache first ───────────────────────────────────────────────────────
    npy_path = save_dir / "walkable_floor.npy"
    if not force_recompute:
        cached_plane = load_floor_plane(save_dir)
        if cached_plane is not None and npy_path.exists():
            normal, d = cached_plane
            walkable  = np.load(npy_path)
            print(f"  [floor] Loaded from cache: "
                  f"normal={normal.round(3)}  walkable={len(walkable):,} pts")
            return normal, d, walkable

    # ── Load MoGe scene points ────────────────────────────────────────────────
    pts_path  = scene_moge_dir / "points.npy"
    mask_path = scene_moge_dir / "mask_with_edge.npy"

    if not pts_path.exists():
        raise FileNotFoundError(f"MoGe points not found: {pts_path}")

    scene_pts_raw = np.load(pts_path)
    mask          = np.load(mask_path) if mask_path.exists() else None

    print(f"  [floor] MoGe points: {scene_pts_raw.shape}")

    # ── Load GSAM floor mask → floor points ──────────────────────────────────
    gsam_mask_img = cv2.imread(str(floor_gsam_mask), cv2.IMREAD_GRAYSCALE)
    if gsam_mask_img is None:
        raise FileNotFoundError(f"GSAM floor mask not found: {floor_gsam_mask}")

    gsam_bool = gsam_mask_img > 127   # [H, W]

    # Reshape scene points to [H, W, 3] if needed
    H, W = gsam_bool.shape
    if scene_pts_raw.ndim == 2:
        scene_pts_hw = scene_pts_raw.reshape(H, W, 3)
    else:
        scene_pts_hw = scene_pts_raw   # already [H, W, 3]

    # Apply MoGe validity mask
    valid_hw = np.ones((H, W), dtype=bool)
    if mask is not None:
        valid_hw = mask.reshape(H, W).astype(bool)

    floor_valid = gsam_bool & valid_hw
    floor_pts   = scene_pts_hw[floor_valid]   # [N, 3]

    # Filter out invalid 3D points
    finite_mask = np.all(np.isfinite(floor_pts), axis=1) & (floor_pts[:, 2] != 0)
    floor_pts   = floor_pts[finite_mask]

    print(f"  [floor] GSAM floor points: {len(floor_pts):,}")
    if len(floor_pts) < 10:
        raise ValueError(f"Too few floor points ({len(floor_pts)}) — "
                         f"check GSAM mask: {floor_gsam_mask}")

    # ── Fit floor plane ───────────────────────────────────────────────────────
    print(f"  [floor] Fitting RANSAC plane on {len(floor_pts):,} pts ...")
    normal, d = fit_floor_plane(floor_pts, metres_per_moge_unit)
    print(f"  [floor] normal={normal.round(3)}  d={d:.4f}")
    save_floor_plane(save_dir, normal, d, floor_pts)

    # ── Compute walkable region ───────────────────────────────────────────────
    print(f"  [floor] Computing walkable region ...")
    walkable = compute_walkable_floor_points(
        scene_moge_points=scene_pts_hw,
        floor_points=floor_pts,
        normal=normal,
        d=d,
        radius=radius_moge,
        clearance=clearance_moge,
        plane_dist_thresh=plane_dist_thresh_moge,
        max_obstacle_depth=max_obstacle_depth_moge,
        moge_valid_mask=valid_hw,
        metres_per_moge_unit=metres_per_moge_unit,
        include_camera_origin=include_camera_origin,
    )

    save_walkable(walkable, save_dir)
    return normal, d, walkable