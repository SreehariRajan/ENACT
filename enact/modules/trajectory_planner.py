#!/usr/bin/env python3
"""
trajectory_planner.py
=====================
Generates the 2D floor-plane trajectory (smooth_root_2d) that Kimodo needs
to drive a character from a start position to the interaction keyframe.

The planner works entirely in the MoGe coordinate space (X-right, Y-inverted,
Z-backward — same as contact_fitter.py and run_lift_mask.py).

Input
-----
  interaction_pose_npz : optimized_human_pose.npz from contact fitting
                         Fields: body_pose [1,63], global_orient [1,3],
                                 transl [1,3], betas [1,10]
  walkable_pts         : [M, 3]  walkable floor points (walkable_floor.npy)
  orientation_angle    : float   yaw of character at interaction frame (degrees)
  fps                  : int     frames per second (default 30)
  approach_speed       : float   walking speed in m/s (default 1.2)

Output
------
  trajectory.json  —  Kimodo-compatible constraint list:
    [
      {
        "type": "fullbody",
        "frame_indices": [N],
        "local_joints_rot": [...],   # [22, 3] axis-angle
        "root_positions": [[x, y, z]],
        "smooth_root_2d": [[x, z]]
      },
      {
        "type": "root2d",
        "frame_indices": [0, 1, ..., N+tail],
        "smooth_root_2d": [[x, z], ...]
      }
    ]

Coordinate convention
---------------------
  MoGe / scene space:  X right, Y inverted (floor = max Y), Z backward
  Kimodo root2d:       [x, z]  i.e. horizontal plane, ignoring Y

The planner:
  1. Reads the interaction root [x, z] from transl (the contact-fitted position).
  2. Back-projects a start position along the approach vector derived from
     orientation_angle, clipped to the walkable floor region.
  3. Interpolates a smooth curved path from start → goal using a spline,
     respecting the walkable floor mask (simple A* on a KD-tree grid).
  4. Appends a short post-interaction tail (character stays seated / standing).
  5. Packs everything into the Kimodo constraints JSON.
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


# ── constants ─────────────────────────────────────────────────────────────────

# SMPL-X joint count Kimodo expects in local_joints_rot
KIMODO_N_JOINTS = 22

# Post-interaction tail: hold final pose for this many frames
DEFAULT_TAIL_FRAMES = 30

# Approach speed in m/s (average human walking pace)
DEFAULT_APPROACH_SPEED = 1.2

# Frames per second
DEFAULT_FPS = 30

# How far behind the goal to place the start (metres) if no walkable
# region is available (degenerate fallback)
FALLBACK_APPROACH_DIST = 3.0


# ── data classes ──────────────────────────────────────────────────────────────

@dataclass
class TrajectoryConfig:
    fps:              int   = DEFAULT_FPS
    approach_speed:   float = DEFAULT_APPROACH_SPEED
    spline_tension:   float = 0.5
    approach_angle_offset: float = 0.0
    human_mesh_scale: float = 1.0
    astar_cell_size:  float = 0.10
    tail_frames:      int   = DEFAULT_TAIL_FRAMES  # frames reserved for interaction phase (phase 2)
    snap_start:       bool  = True  # snap camera-projected start to nearest walkable point.
                                    # False: use raw camera-floor position; path walks straight
                                    # until entering the walkable region, then A* takes over.


@dataclass
class TrajectoryResult:
    """Everything the caller needs to write constraints.json and visualize."""
    # ── scene space (for visualization + floor Y computation) ─────────────────
    waypoints_2d:      np.ndarray   # [T, 2]  floor-plane path [x, z]  — scene space
    global_root_heading: np.ndarray   # [T, 2]
    interaction_frame: int          # index of the interaction keyframe
    root_3d:           np.ndarray   # [3]     3D root at interaction frame — scene space
    floor_y:           float        # floor Y at interaction point (from plane equation)
    floor_ys:          np.ndarray   # [T]     per-waypoint floor Y along the plane
    floor_normal:      np.ndarray   # [3]     floor plane normal
    floor_d:           float        # floor plane offset
    # ── SMPL-X space (for Kimodo constraints) ─────────────────────────────────
    root_smplx:        np.ndarray   # [3]     raw SMPL-X transl — for Kimodo root_positions
    waypoints_2d_smplx: np.ndarray  # [T, 2]  path in SMPL-X XZ — for Kimodo smooth_root_2d
    # ── pose ──────────────────────────────────────────────────────────────────
    local_joints_rot:  np.ndarray   # [22, 3] body pose as axis-angle
    human_mesh_scale:  float        # scale used for SMPL-X → scene conversion
    total_frames:      int
    tail_frames:       int          # frames reserved for interaction phase (phase 2)


# ── helpers ───────────────────────────────────────────────────────────────────

def _body_pose_to_joints(body_pose: np.ndarray,
                         global_orient: np.ndarray) -> np.ndarray:
    """
    Convert SMPL-X params to the 30-joint axis-angle array Kimodo expects.

    SMPL-X body_pose [1, 63] = 21 joints × 3  (pelvis children)
    global_orient    [1,  3] = root joint

    Kimodo local_joints_rot is [22, 3].  We fill:
      joint 0      = global_orient  (root)
      joints 1-21  = body_pose joints  (21 × 3 = 63 values)
    """
    go = global_orient.reshape(3)
    bp = body_pose.reshape(21, 3)

    joints = np.zeros((KIMODO_N_JOINTS, 3), dtype=np.float32)
    joints[0]     = go
    joints[1:22]  = bp
    return joints


def _orientation_to_approach_vec(orientation_angle_deg: float) -> np.ndarray:
    """
    Return the XZ unit vector the character faces at the interaction frame.
    Convention matches contact_fitter.initialize_human_pose:
      facing = [sin(angle_rad), 0, cos(angle_rad)]
    We want the approach vector = direction FROM which the character comes
    = opposite of facing direction.
    """
    rad = math.radians(orientation_angle_deg)
    facing = np.array([math.sin(rad), math.cos(rad)])   # [x, z]
    return -facing   # approach from behind

def _compute_global_root_heading_from_path(waypoints):
    """Compute [cos(θ), sin(θ)] where θ = atan2(dz, dx) matching path tangent."""
    delta = np.zeros_like(waypoints, dtype=np.float32)
    delta[:-1, :] = waypoints[1:] - waypoints[:-1]
    if len(delta) > 1:
        delta[-1, :] = delta[-2, :]  # Last frame copies previous
    
    # Convert path tangent [dx, dz] → unit circle [cos(θ), sin(θ)]
    dx = delta[:, 0]
    dz = delta[:, 1]
    theta = np.arctan2(dz, dx)
    heading = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    
    print("Frame | path_delta | heading | dot_product")
    for i in range(min(3, len(waypoints)-1)):
        delta = waypoints[i+1] - waypoints[i]
        delta_norm = delta / np.linalg.norm(delta)
        dot = np.dot(delta_norm, heading[i])
        print(f"{i:4d} | {delta_norm.round(3)} | {heading[i].round(3)} | {dot:.3f}")
    
    return heading.astype(np.float32)
    
def _project_camera_origin_to_floor(
    floor_normal: np.ndarray,   # [3]  floor plane normal  (normal[1] > 0, scene space)
    floor_d:      float,        # plane offset: normal · x + d = 0
) -> np.ndarray:
    """
    Project the camera origin [0, 0, 0] onto the floor plane.

    MoGe outputs points in OpenCV camera space (x right, y down, z forward).
    run_lift_mask applies [1, -1, -1] → scene space (x right, y up, z backward).
    The camera itself is always at the origin in its own frame, so in scene
    space it is also [0, 0, 0] — the flip is a pure sign change, not a
    translation.

    Floor plane equation (scene space):  normal · p + d = 0
    Projection of origin onto plane:
        p = origin - (normal · origin + d) * normal
          = -d * normal
    """
    origin = np.zeros(3, dtype=np.float32)
    dist   = float(np.dot(origin, floor_normal) + floor_d)
    proj   = origin - dist * floor_normal          # [3]  on the floor plane
    return proj[[0, 2]]                            # [2]  XZ only


def _snap_to_walkable(
    point_xz:    np.ndarray,    # [2]  candidate XZ position
    walkable_pts: np.ndarray,   # [M, 3]  walkable floor pts (scene space)
    snap_radius:  float = 0.5,  # warn if snapped more than this (m)
) -> np.ndarray:
    """
    Snap point_xz to the nearest walkable floor point in XZ.
    Returns the snapped [x, z].
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(walkable_pts[:, [0, 2]])
    near_dist, near_idx = tree.query(point_xz)
    snapped = walkable_pts[near_idx, [0, 2]]
    if near_dist > snap_radius:
        print(f"  [trajectory] ⚠  Start snapped {near_dist:.2f}m to nearest "
              f"walkable (radius={snap_radius}m). Scene may have limited floor.")
    return snapped


def _catmull_rom_spline(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    n:  int,
    tension: float = 0.5,
) -> np.ndarray:
    """Catmull-Rom spline segment from p1 to p2, n sample points."""
    t_vals = np.linspace(0, 1, n)
    pts = []
    for t in t_vals:
        t2, t3 = t * t, t * t * t
        q = (
            tension * (-t3 + 2*t2 - t) * p0
            + (2*t3 - 3*t2 + 1) * p1
            + tension * (t3 - 2*t2 + t) * p2   # ← note: Catmull-Rom coeff
            + (-2*t3 + 3*t2) * p2
            + tension * (t3 - t2) * p3
        )
        # Correct Catmull-Rom formula:
        h00 =  2*t3 - 3*t2 + 1
        h10 =    t3 - 2*t2 + t
        h01 = -2*t3 + 3*t2
        h11 =    t3 -   t2
        m1  = tension * (p2 - p0)
        m2  = tension * (p3 - p1)
        q   = h00*p1 + h10*m1 + h01*p2 + h11*m2
        pts.append(q)
    return np.array(pts)


from pathlib import Path
import numpy as np
import struct

def save_walkable_grid_ply(
    grid: np.ndarray,
    xz_min: np.ndarray,
    cell_size: float,
    save_path: str = "walkable_grid.ply",
    floor_y: float = 0.0,
):
    rows, cols = np.nonzero(grid)  # walkable cells only

    pts = np.stack([
        xz_min[0] + cols * cell_size,                # X
        np.full(len(rows), floor_y, dtype=np.float32),  # Y
        xz_min[1] + rows * cell_size,                # Z
    ], axis=1).astype(np.float32)

    cols_rgb = np.tile(np.array([[0, 255, 0]], dtype=np.uint8), (len(pts), 1))

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "wb") as f:
        header = (
            f"ply\n"
            f"format binary_little_endian 1.0\n"
            f"element vertex {len(pts)}\n"
            f"property float x\n"
            f"property float y\n"
            f"property float z\n"
            f"property uchar red\n"
            f"property uchar green\n"
            f"property uchar blue\n"
            f"end_header\n"
        )
        f.write(header.encode())
        for p, c in zip(pts, cols_rgb):
            f.write(struct.pack("fffBBB", p[0], p[1], p[2], c[0], c[1], c[2]))

    print(f"Saved {len(pts):,} walkable grid cells to {save_path}")
    
# ── A* path planner ──────────────────────────────────────────────────────────

def _build_walkable_grid(
    walkable_pts: np.ndarray,   # [M, 3]  walkable floor points (scene space)
    cell_size:    float = 0.10, # grid resolution in metres
) -> "tuple[np.ndarray, np.ndarray, np.ndarray, float, float]":
    """
    Rasterise the walkable floor point cloud into a 2D occupancy grid.

    Returns
    -------
    grid      : [H, W] bool   True = walkable cell
    xz_min    : [2]           world XZ of grid origin (cell [0,0])
    cell_size : float         metres per cell (same as input)
    """
    xz = walkable_pts[:, [0, 2]]   # [M, 2]
    xz_min = xz.min(axis=0) - cell_size
    xz_max = xz.max(axis=0) + cell_size

    W = int(np.ceil((xz_max[0] - xz_min[0]) / cell_size)) + 1
    H = int(np.ceil((xz_max[1] - xz_min[1]) / cell_size)) + 1

    grid = np.zeros((H, W), dtype=bool)

    # Mark walkable cells
    cols = ((xz[:, 0] - xz_min[0]) / cell_size).astype(int).clip(0, W - 1)
    rows = ((xz[:, 1] - xz_min[1]) / cell_size).astype(int).clip(0, H - 1)
    grid[rows, cols] = True

    print(f"  [A*] grid {W}×{H}  cell={cell_size}m  "
          f"walkable={grid.sum():,}/{grid.size:,} cells")
    return grid, xz_min, cell_size


def _world_to_grid(xz: np.ndarray, xz_min: np.ndarray,
                   cell_size: float, grid_shape: tuple) -> "tuple[int,int]":
    H, W = grid_shape
    col = int(round((xz[0] - xz_min[0]) / cell_size))
    row = int(round((xz[1] - xz_min[1]) / cell_size))
    return (np.clip(row, 0, H - 1), np.clip(col, 0, W - 1))


def _grid_to_world(rc: "tuple[int,int]", xz_min: np.ndarray,
                   cell_size: float) -> np.ndarray:
    row, col = rc
    return np.array([
        xz_min[0] + col * cell_size,
        xz_min[1] + row * cell_size,
    ], dtype=np.float32)


def _astar(
    grid:      np.ndarray,         # [H, W] bool  True = walkable
    start_rc:  "tuple[int,int]",
    goal_rc:   "tuple[int,int]",
) -> "list[tuple[int,int]] | None":
    """
    A* on a 2D walkable grid with 8-connected neighbours.
    Returns list of (row, col) from start to goal, or None if unreachable.
    """
    import heapq

    H, W = grid.shape

    def heuristic(a, b):
        # Octile distance (consistent heuristic for 8-connectivity)
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)

    # 8-connected neighbours with costs
    NEIGHBOURS = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1,-1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        ( 1,-1, math.sqrt(2)), ( 1, 1, math.sqrt(2)),
    ]

    open_heap = []
    heapq.heappush(open_heap, (0.0, start_rc))
    came_from  = {start_rc: None}
    g_score    = {start_rc: 0.0}

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current == goal_rc:
            # Reconstruct path
            path = []
            while current is not None:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path

        for dr, dc, cost in NEIGHBOURS:
            nr, nc = current[0] + dr, current[1] + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if not grid[nr, nc]:
                continue
            neighbour = (nr, nc)
            tentative_g = g_score[current] + cost
            if tentative_g < g_score.get(neighbour, float("inf")):
                came_from[neighbour]  = current
                g_score[neighbour]    = tentative_g
                f = tentative_g + heuristic(neighbour, goal_rc)
                heapq.heappush(open_heap, (f, neighbour))

    return None   # no path found


def _smooth_path_spline(
    waypoints: np.ndarray,   # [K, 2]  coarse XZ waypoints (e.g. A* path)
    n_frames:  int,
    tension:   float = 0.5,
) -> np.ndarray:
    """
    Fit a Catmull-Rom spline through a sequence of waypoints and
    resample to exactly n_frames points.

    The spline respects the waypoint order but smooths the sharp
    grid-aligned turns that A* produces.
    """
    K = len(waypoints)
    if K == 1:
        return np.tile(waypoints[0], (n_frames, 1))
    if K == 2:
        # Just linear interpolation between two points
        t = np.linspace(0, 1, n_frames)
        return (waypoints[0] + np.outer(t, waypoints[1] - waypoints[0])
                ).astype(np.float32)

    # Pad with ghost points at each end
    ghost_start = waypoints[0]  + (waypoints[0]  - waypoints[1])  * 0.2
    ghost_end   = waypoints[-1] + (waypoints[-1] - waypoints[-2]) * 0.2
    ctrl = np.concatenate([ghost_start[None], waypoints, ghost_end[None]], axis=0)

    # Number of segments = K - 1, distribute n_frames across them
    n_seg   = K - 1
    pts_per = max(2, n_frames // n_seg)
    segments = []
    for i in range(1, len(ctrl) - 2):
        seg = _catmull_rom_spline(
            ctrl[i - 1], ctrl[i], ctrl[i + 1], ctrl[i + 2],
            n=pts_per, tension=tension,
        )
        segments.append(seg)

    path = np.concatenate(segments, axis=0)

    # Resample to exactly n_frames using linear interpolation along arc length
    dists = np.concatenate([[0], np.linalg.norm(np.diff(path, axis=0), axis=1)])
    arc   = np.cumsum(dists)
    if arc[-1] < 1e-6:
        return np.tile(waypoints[-1], (n_frames, 1))
    arc  /= arc[-1]
    t_out = np.linspace(0, 1, n_frames)
    out   = np.stack([
        np.interp(t_out, arc, path[:, 0]),
        np.interp(t_out, arc, path[:, 1]),
    ], axis=1).astype(np.float32)

    # Guarantee exact endpoints
    out[0]  = waypoints[0]
    out[-1] = waypoints[-1]
    return out


def _find_walkable_entry_point(
    start_xz:    np.ndarray,   # [2]  outside walkable (camera position)
    goal_xz:     np.ndarray,   # [2]  inside walkable (interaction goal)
    walkable_pts: np.ndarray,  # [M, 3]  walkable floor (scene space)
    step_size:   float = 0.05, # metres per sample along the line
) -> np.ndarray:
    """
    Walk along the straight line from start_xz toward goal_xz and return the
    first point that is within one step_size of any walkable point.

    Used when snap_start=False: the character starts at the raw camera-floor
    position (which may be outside the scene's walkable region) and walks in a
    straight line until they reach the edge of the walkable floor, after which
    A* takes over for obstacle-aware navigation.

    Returns entry_xz [2] in scene space.  Falls back to the nearest walkable
    point to start_xz if no entry is found along the line.
    """
    from scipy.spatial import cKDTree

    wk_xz = walkable_pts[:, [0, 2]]
    tree  = cKDTree(wk_xz)

    direction = goal_xz - start_xz
    total_dist = np.linalg.norm(direction)
    if total_dist < 1e-6:
        return start_xz.copy()
    unit = direction / total_dist

    # Sample along the line at step_size intervals
    n_steps = int(np.ceil(total_dist / step_size))
    for i in range(n_steps + 1):
        t = min(i * step_size, total_dist)
        pt = start_xz + unit * t
        dist_to_nearest, _ = tree.query(pt)
        if dist_to_nearest <= step_size * 1.5:   # within 1.5 steps = entered walkable
            print(f"  [trajectory] Walkable entry at t={t:.2f}m along approach line  "
                  f"pt={pt.round(3)}  dist_to_walkable={dist_to_nearest:.3f}m")
            return pt

    # Fallback: snap start to nearest walkable
    _, idx = tree.query(start_xz)
    print(f"  [trajectory] ⚠  No walkable entry found along line — "
          f"snapping start to nearest walkable")
    return wk_xz[idx].astype(np.float32)


def _plan_astar_path(
    start_xz:    np.ndarray,   # [2]  scene XZ
    goal_xz:     np.ndarray,   # [2]  scene XZ
    walkable_pts: np.ndarray,  # [M, 3]  walkable floor (scene space)
    n_frames:    int,
    cell_size:   float = 0.10,
    tension:     float = 0.5,
) -> np.ndarray:
    """
    Plan an obstacle-aware path from start_xz to goal_xz using A* on the
    walkable floor grid, then smooth with a Catmull-Rom spline.

    Falls back to a straight spline if A* fails (no path found).

    Returns [n_frames, 2] array of XZ waypoints in scene space.
    """
    dist = np.linalg.norm(goal_xz - start_xz)
    if dist < 1e-6:
        return np.tile(goal_xz, (n_frames, 1)).astype(np.float32)

    # Build grid
    grid, xz_min, cs = _build_walkable_grid(walkable_pts, cell_size)
    
    # save_walkable_grid_ply(
    #     grid=grid,
    #     xz_min=xz_min,
    #     cell_size=cell_size,
    #     save_path="./walkable_grid.ply",
    #     floor_y=np.median(walkable_pts[:, 1]),
    # )

    start_rc = _world_to_grid(start_xz, xz_min, cs, grid.shape)
    goal_rc  = _world_to_grid(goal_xz,  xz_min, cs, grid.shape)

    # Ensure start and goal cells are walkable (snap to nearest if not)
    def _ensure_walkable(rc, label):
        if grid[rc]:
            return rc
        # BFS to find nearest walkable cell
        from collections import deque
        visited = {rc}
        q = deque([rc])
        while q:
            r, c = q.popleft()
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                nr, nc = r+dr, c+dc
                if 0<=nr<grid.shape[0] and 0<=nc<grid.shape[1] and (nr,nc) not in visited:
                    if grid[nr, nc]:
                        print(f"  [A*] {label} snapped to nearest walkable cell")
                        return (nr, nc)
                    visited.add((nr, nc))
                    q.append((nr, nc))
        return rc   # give up

    start_rc = _ensure_walkable(start_rc, "start")
    goal_rc  = _ensure_walkable(goal_rc,  "goal")

    print(f"  [A*] start cell={start_rc}  goal cell={goal_rc}")

    # Run A*
    path_rc = _astar(grid, start_rc, goal_rc)

    if path_rc is None:
        print(f"  [A*] ⚠  No path found — falling back to straight spline.")
        return _smooth_path_spline(
            np.stack([start_xz, goal_xz]), n_frames, tension
        )

    print(f"  [A*] Path found: {len(path_rc)} cells")

    # Convert grid path → world XZ
    path_world = np.array([
        _grid_to_world(rc, xz_min, cs) for rc in path_rc
    ], dtype=np.float32)   # [K, 2]

    # Arc-length resample the raw A* path to exactly n_frames.
    # Linear interpolation between grid cells — stays close to walkable cells
    # but interpolated points between cells can drift slightly off-grid near
    # narrow passages (doorways etc.).  We snap every point back to the nearest
    # walkable cell centre to guarantee the full path stays on the walkable floor.
    dists = np.concatenate([[0], np.linalg.norm(np.diff(path_world, axis=0), axis=1)])
    arc   = np.cumsum(dists)
    if arc[-1] < 1e-6:
        return np.tile(goal_xz, (n_frames, 1)).astype(np.float32)
    arc  /= arc[-1]
    t_out = np.linspace(0, 1, n_frames)
    smooth = np.stack([
        np.interp(t_out, arc, path_world[:, 0]),
        np.interp(t_out, arc, path_world[:, 1]),
    ], axis=1).astype(np.float32)

    # Snap every interpolated point to the nearest walkable cell centre.
    # This prevents the path from cutting corners into non-walkable areas
    # (e.g. through doorway walls) that linear interpolation can cause.
    from scipy.spatial import cKDTree
    wk_xz  = walkable_pts[:, [0, 2]]
    tree   = cKDTree(wk_xz)
    _, idx = tree.query(smooth)
    smooth = wk_xz[idx].astype(np.float32)

    # Restore exact endpoints (snapping may shift them slightly)
    smooth[0]  = start_xz
    smooth[-1] = goal_xz
    return smooth


def _scene_xz_to_smplx_xz(
    xz_scene: np.ndarray,   # [T, 2] or [2]  X, Z in scene space
    human_mesh_scale: float,
) -> np.ndarray:
    """
    Inverse of _smplx_transl_to_scene for the XZ plane only.
    Scene X = smplx_X * scale  →  smplx_X = scene_X / scale
    Scene Z = smplx_Z * scale * -1  →  smplx_Z = -scene_Z / scale
    """
    xz = np.array(xz_scene, dtype=np.float32)
    result = xz.copy()
    result[..., 0] =  xz[..., 0] / human_mesh_scale   # X: just rescale
    result[..., 1] = -xz[..., 1] / human_mesh_scale   # Z: rescale + negate
    return result



def _smplx_transl_to_scene(
    transl:           np.ndarray,   # [3]  raw SMPL-X transl
    human_mesh_scale: float,        # from contact_fitter.generate_template_human_mesh
) -> np.ndarray:
    """
    Convert SMPL-X root translation to scene (MoGe) coordinate space.

    Mirrors contact_fitter._to_scene_coords:
        v = verts * human_mesh_scale
        v[:, 1] *= -1   # Y flip
        v[:, 2] *= -1   # Z flip

    transl is a single point so we apply the same transform.
    """
    p = transl.copy().astype(np.float32)
    p *= human_mesh_scale
    p[1] *= -1
    p[2] *= -1
    return p


def load_scene_constants(stage_dir: "str | Path", smplx_model_path: str = "",
                         device: str = "cpu") -> dict:
    """
    Load scene-level constants (human_mesh_scale, metres_per_moge_unit) from
    <stage_dir>/constants.json written by contact_fitter.set_scene_scale().

    Falls back to computing human_mesh_scale = 1.70 / T-pose height (old
    behaviour) if constants.json is not found, so the planner can still run
    before Stage 3c has been executed.

    Returns dict with at minimum:
        "human_mesh_scale"     float
        "metres_per_moge_unit" float
    """
    import json as _json
    from pathlib import Path as _Path

    constants_path = _Path(stage_dir) / "constants.json"
    if constants_path.exists():
        with open(constants_path) as f:
            constants = _json.load(f)
        print(f"  [scale] Loaded from constants.json: "
              f"human_mesh_scale={constants.get('human_mesh_scale', '?')}  "
              f"metres_per_moge_unit={constants.get('metres_per_moge_unit', '?')}")
        return constants

    # Fallback: compute from T-pose (no scene scale info available)
    print(f"  [scale] constants.json not found — computing from T-pose height")
    scale = 1.0
    if smplx_model_path:
        try:
            import torch, smplx as _smplx
            model = _smplx.create(
                smplx_model_path, model_type="smplx", gender="neutral",
                num_betas=10, batch_size=1, use_pca=False,
            ).to(device)
            with torch.no_grad():
                v = model(
                    betas=torch.zeros(1, 10),
                    global_orient=torch.zeros(1, 3),
                    body_pose=torch.zeros(1, 63),
                    transl=torch.zeros(1, 3),
                ).vertices[0].cpu().numpy()
            h = float(v[:, 1].max() - v[:, 1].min())
            scale = 1.70 / h
            print(f"  [scale] Fallback human_mesh_scale={scale:.4f} from T-pose height={h:.4f}")
        except Exception as e:
            print(f"  [scale] ⚠ Could not compute scale ({e}) — using 1.0")
    return {"human_mesh_scale": scale, "metres_per_moge_unit": 1.0}


# ── main planner class ────────────────────────────────────────────────────────

class TrajectoryPlanner:
    """
    Generates a Kimodo-compatible trajectory from contact fitting output.

    Usage
    -----
        planner = TrajectoryPlanner(config)
        result  = planner.plan(
            pose_npz_path      = "optimized_human_pose.npz",
            walkable_pts       = np.load("walkable_floor.npy"),
            orientation_angle  = 0.0,
        )
        planner.export(result, "trajectory.json")
    """

    def __init__(self, config: Optional[TrajectoryConfig] = None, stage_dir: "str | Path" = ""):
        self.cfg = config or TrajectoryConfig()
        from world_align import load_T
        self._T_scene_to_world = load_T(stage_dir / "scene" / "world_align")
        

    # ── public API ────────────────────────────────────────────────────────────

    def plan(
        self,
        pose_npz_path:     "str | Path",
        walkable_pts:      np.ndarray,
        orientation_angle: float,
        floor_normal:      "np.ndarray | None" = None,
        floor_d:           "float | None"       = None,
        start_xz_override: "np.ndarray | None" = None,
    ) -> TrajectoryResult:
        """
        Plan a trajectory for one scene.

        Parameters
        ----------
        pose_npz_path     : path to optimized_human_pose.npz (contact fitter output)
        walkable_pts      : [M, 3] walkable floor points (scene space)
        orientation_angle : character yaw at interaction frame (degrees, from VLM)
        floor_normal      : [3] floor plane normal (from floor_plane.json).
                            When provided, start = camera origin [0,0,0]
                            projected onto the floor plane, then snapped to
                            nearest walkable point. This is the preferred mode.
        floor_d           : float  plane offset d (floor_plane.json "d")
        start_xz_override : [2] optional explicit start XZ in scene space.
                            When provided, overrides the camera-origin
                            derivation. Used for chaining keyframes — the
                            second keyframe starts from the first keyframe's
                            end XZ, the third from the second's end, etc.

        Returns
        -------
        TrajectoryResult
        """
        from world_align import is_identity, apply_T_points, apply_T_plane
        T_s2w = self._T_scene_to_world  # set via planner.set_transform(T) or auto
        print("[trajectory] Transforming the points to world space using world_align.T")
        walkable_pts     = apply_T_points(T_s2w, walkable_pts)
        floor_normal, floor_d   = apply_T_plane(T_s2w, floor_normal, floor_d)

        scale = self.cfg.human_mesh_scale

        # ── 1. Load interaction pose and convert to scene space ───────────────
        npz = np.load(str(pose_npz_path))
        body_pose     = npz["body_pose"]      # [1, 63]
        global_orient = npz["global_orient"]  # [1,  3]
        transl        = npz["transl"]         # [1,  3]  SMPL-X space

        # Convert root translation to scene space — same transform contact_fitter
        # uses in _to_scene_coords: multiply by scale, flip Y and Z.
        # All planning (distances, snapping, spline) happens in scene space
        # because walkable_pts and floor_plane are in scene space.
        root_smplx = transl[0]                              # [3] SMPL-X space
        root_scene = _smplx_transl_to_scene(root_smplx, scale)  # [3] scene space
        goal_xz    = root_scene[[0, 2]]                     # [2] scene XZ

        print(f"  [trajectory] root SMPL-X:  {root_smplx.round(3)}")
        print(f"  [trajectory] root scene:   {root_scene.round(3)}  (scale={scale:.4f})")
        print(f"  [trajectory] Goal XZ (scene): {goal_xz.round(3)}")

        # ── 2. Derive start position ──────────────────────────────────────────
        approach_vec = _orientation_to_approach_vec(orientation_angle)
        print(f"  [trajectory] Orientation angle: {orientation_angle}°  "
              f"approach vec XZ: {approach_vec.round(3)}")

        if start_xz_override is not None:
            # Chained keyframe: start where previous trajectory ended.
            # Apply the same scene→world transform used for walkable_pts so
            # all coordinates remain consistent.
            override_xz = np.asarray(start_xz_override, dtype=np.float32).reshape(2)
            # Lift to 3D (Y from floor plane), apply T_s2w, drop back to XZ
            if floor_normal is not None and floor_d is not None and abs(floor_normal[1]) > 1e-6:
                y_at = (-floor_d - floor_normal[0] * override_xz[0]
                        - floor_normal[2] * override_xz[1]) / floor_normal[1]
            else:
                y_at = 0.0
            override_3d = np.array([override_xz[0], y_at, override_xz[1]], dtype=np.float32)
            # apply_T_points expects [N, 3] — it was already applied to walkable_pts
            # above via T_s2w. The override comes from the previous trajectory's
            # output which is ALREADY in world space, so do not re-transform.
            start_xz = override_xz
            print(f"  [trajectory] Start XZ (chained from previous keyframe): "
                  f"{start_xz.round(3)}")
        elif floor_normal is not None and floor_d is not None:
            cam_floor_xz = _project_camera_origin_to_floor(floor_normal, floor_d)
            print(f"  [trajectory] Camera->floor XZ (scene): {cam_floor_xz.round(3)}")
            if self.cfg.snap_start:
                start_xz = _snap_to_walkable(cam_floor_xz, walkable_pts)
                print(f"  [trajectory] Start XZ (snapped to walkable): {start_xz.round(3)}")
            else:
                start_xz = cam_floor_xz
                print(f"  [trajectory] Start XZ (raw camera, no snap): {start_xz.round(3)}")
        else:
            print(f"  [trajectory] No floor plane — using fixed offset start.")
            start_xz = goal_xz + approach_vec * FALLBACK_APPROACH_DIST
            print(f"  [trajectory] Start XZ (fallback):      {start_xz.round(3)}")

        # ── 3. Compute frame counts ───────────────────────────────────────────
        approach_dist   = np.linalg.norm(goal_xz - start_xz)
        approach_time   = approach_dist / self.cfg.approach_speed
        approach_frames = max(self.cfg.tail_frames + 2,
                              int(round(approach_time * self.cfg.fps)))

        # Walk phase ends tail_frames before the interaction point.
        # Those tail_frames are reserved for phase 2 (sit/grab transition).
        walk_frames       = approach_frames - self.cfg.tail_frames
        interaction_frame = walk_frames - 1
        total_frames      = walk_frames
        print(f"  [trajectory] Walking frames count: {total_frames}  ")
        print(f"  [trajectory] ⚠ EXCEEDS 9s ({total_frames/self.cfg.fps:.1f}s)")
        
        # Check if exceeds Kimodo 10s limit (300 frames @30fps)
        max_frames = int(9.0 * self.cfg.fps)  # 300 @ 30fps
        if total_frames > max_frames:
            # Auto-adjust speed to fit 10s limit
            target_time = (max_frames + self.cfg.tail_frames) / self.cfg.fps
            adjusted_speed = approach_dist / target_time
            original_speed = self.cfg.approach_speed
            
            # Update config (non-destructive - just for this run)
            self.cfg.approach_speed = adjusted_speed
            approach_time = target_time
            approach_frames = max_frames + 2
            walk_frames = approach_frames - self.cfg.tail_frames
            total_frames = walk_frames
            interaction_frame = walk_frames - 1
            
            print(f"  [trajectory] ✓ Auto-adjusted speed: {original_speed:.2f}→{adjusted_speed:.2f} m/s")
            print(f"  [trajectory] ✓ Now fits: {total_frames} frames ({total_frames/self.cfg.fps:.1f}s)")

            print(f"  [trajectory] Approach: {approach_dist:.2f}m  "
                f"{approach_time:.2f}s  {approach_frames} frames total")
            print(f"  [trajectory] Walk frames (phase 1): {walk_frames}  "
                f"Tail/interaction frames (phase 2): {self.cfg.tail_frames}")
            print(f"  [trajectory] Interaction frame: {interaction_frame}  "
                f"Total frames: {total_frames}")

        # ── 4. A* obstacle-aware path in scene space ─────────────────────────
        # Walk path stops tail_frames short of the interaction goal.
        tail_dist    = (self.cfg.tail_frames / self.cfg.fps) * self.cfg.approach_speed
        walk_dir     = (goal_xz - start_xz) / (np.linalg.norm(goal_xz - start_xz) + 1e-8)
        walk_goal_xz = goal_xz - walk_dir * tail_dist
        walk_goal_xz = _snap_to_walkable(walk_goal_xz, walkable_pts)
        print(f"  [trajectory] Walk goal XZ (snapped): {walk_goal_xz.round(3)}")

        if not self.cfg.snap_start:
            # Start is outside the walkable region (raw camera position).
            # Find where the straight approach line enters the walkable region,
            # then split:  straight segment (camera → entry) + A* (entry → goal).
            entry_xz = _find_walkable_entry_point(
                start_xz, walk_goal_xz, walkable_pts,
                step_size=self.cfg.astar_cell_size,
            )
            pre_dist   = np.linalg.norm(entry_xz - start_xz)
            astar_dist = np.linalg.norm(walk_goal_xz - entry_xz)
            total_dist_path = pre_dist + astar_dist + 1e-8
            # Allocate frames proportionally between the two segments
            pre_frames   = max(2, int(round(walk_frames * pre_dist / total_dist_path)))
            astar_frames = max(2, walk_frames - pre_frames)

            print(f"  [trajectory] Pre-walkable segment: {pre_dist:.2f}m  "
                  f"{pre_frames} frames  (straight line)")
            print(f"  [trajectory] A* segment:           {astar_dist:.2f}m  "
                  f"{astar_frames} frames")

            # Straight line from camera to walkable entry
            t_pre = np.linspace(0, 1, pre_frames)
            pre_path = (start_xz + np.outer(t_pre, entry_xz - start_xz)).astype(np.float32)

            # A* from entry to walk goal
            if astar_dist > 1e-4:
                astar_path = _plan_astar_path(
                    start_xz=entry_xz,
                    goal_xz=walk_goal_xz,
                    walkable_pts=walkable_pts,
                    n_frames=astar_frames,
                    cell_size=self.cfg.astar_cell_size,
                    tension=self.cfg.spline_tension,
                ).astype(np.float32)
            else:
                astar_path = np.tile(walk_goal_xz, (astar_frames, 1)).astype(np.float32)

            full_path_scene = np.concatenate([pre_path, astar_path], axis=0)
            # Trim or pad to exactly walk_frames
            if len(full_path_scene) > walk_frames:
                full_path_scene = full_path_scene[:walk_frames]
            elif len(full_path_scene) < walk_frames:
                pad = np.tile(full_path_scene[-1], (walk_frames - len(full_path_scene), 1))
                full_path_scene = np.concatenate([full_path_scene, pad], axis=0)
        else:
            # snap_start=True: start is already inside walkable, run A* for full path
            full_path_scene = _plan_astar_path(
                start_xz=start_xz,
                goal_xz=walk_goal_xz,
                walkable_pts=walkable_pts,
                n_frames=walk_frames,
                cell_size=self.cfg.astar_cell_size,
                tension=self.cfg.spline_tension,
            ).astype(np.float32)

        # ── 7. Pack joints ────────────────────────────────────────────────────
        local_joints_rot = _body_pose_to_joints(body_pose, global_orient)

        # ── 8. Compute per-waypoint floor Y from plane equation ──────────────
        # The floor may be tilted (normal has X/Z components), so a single median Y
        # is wrong — Y varies with XZ position along the plane.
        # Plane equation: normal·p + d = 0  →  Y = (-d - n_x*X - n_z*Z) / n_y
        def plane_y(xz: np.ndarray) -> np.ndarray:
            """Compute floor Y for each [x,z] position from plane equation."""
            if floor_normal is None or floor_d is None:
                return np.full(len(xz), float(np.median(walkable_pts[:, 1])))
            n = floor_normal
            return (-floor_d - n[0] * xz[:, 0] - n[2] * xz[:, 1]) / (n[1] + 1e-8)

        floor_ys = plane_y(full_path_scene)   # [T] Y for each waypoint
        floor_y  = float(np.median(floor_ys)) # scalar for visualization fallback
        print(f"  [trajectory] Floor Y at goal: {plane_y(goal_xz[None])[0]:.4f}  "
              f"median: {floor_y:.4f}")

        # ── 9. Convert path back to SMPL-X XZ for Kimodo ────────────────────
        # Kimodo accepts SMPL-X space directly (same as optimized_human_pose.npz transl).
        # No coordinate conversion needed.
        waypoints_smplx = _scene_xz_to_smplx_xz(full_path_scene, scale)
        
        global_root_heading = _compute_global_root_heading_from_path(
            waypoints_smplx
        )

        return TrajectoryResult(
            waypoints_2d=full_path_scene,
            interaction_frame=interaction_frame,
            root_3d=root_scene,
            floor_y=floor_y,
            floor_ys=floor_ys,
            floor_normal=floor_normal if floor_normal is not None else np.array([0.,1.,0.]),
            floor_d=floor_d if floor_d is not None else -floor_y,
            root_smplx=root_smplx,
            waypoints_2d_smplx=waypoints_smplx,
            global_root_heading=global_root_heading,
            local_joints_rot=local_joints_rot,
            human_mesh_scale=scale,
            total_frames=total_frames,
            tail_frames=self.cfg.tail_frames,
        )

    def export(self, result: TrajectoryResult, output_path: "str | Path",interaction_frames = 0):
        """
        Write two Kimodo constraint files plus a legacy combined file.

        constraints_walk.json
            root2d only — walk trajectory, frames 0 → total_frames-1
            No fullbody: Kimodo generates pure walking motion.

        constraints_interaction.json
            fullbody at frame 0      — placeholder (zeros), filled at runtime by
                                       run_constraints_to_motion from last frame
                                       of output_walk.npz
            fullbody at frame tf-1   — contact-fitted interaction pose
            No root2d: Kimodo generates transition between two fullbody poses.

        constraints.json — legacy combined (reference only, not used in 2-phase)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fi         = result.interaction_frame
        tf         = result.tail_frames
        root_smplx = result.root_smplx   # [3]  interaction root in SMPL-X space

        # ── Walk constraints (phase 1) ─────────────────────────────────────
        walk_root2d = {
            "type":           "root2d",
            "frame_indices":  list(range(result.total_frames)),
            "smooth_root_2d": result.waypoints_2d_smplx.tolist(),
        }
        walk_path = output_path.parent / "constraints_walk.json"
        with open(walk_path, "w") as f:
            json.dump([walk_root2d], f, indent=2)
        print(f"  [trajectory] ✓ constraints_walk.json  "
              f"({result.total_frames} frames, root2d only)")

        # ── Interaction constraints (phase 2) ──────────────────────────────
        zero_joints = np.zeros((22, 3), dtype=np.float32)
        walk_end_xz = result.waypoints_2d_smplx[-1].tolist()

        interaction_fullbody = {
            "type":             "fullbody",
            "frame_indices":    [0, tf+interaction_frames - 1],
            "local_joints_rot": [
                zero_joints.tolist(),               # frame 0: filled at runtime
                result.local_joints_rot.tolist(),   # frame tf-1: interaction pose
            ],
            "root_positions": [
                [walk_end_xz[0], float(root_smplx[1]), walk_end_xz[1]],
                root_smplx.tolist(),
            ],
            "smooth_root_2d": [
                walk_end_xz,
                result.waypoints_2d_smplx[fi].tolist(),
            ],
        }
        interaction_path = output_path.parent / "constraints_interaction.json"
        with open(interaction_path, "w") as f:
            json.dump([interaction_fullbody], f, indent=2)
        print(f"  [trajectory] ✓ constraints_interaction.json  "
              f"({tf} frames, fullbody frame 0 + frame {tf-1})")

        # ── Legacy combined (reference) ────────────────────────────────────
        combined = [
            {
                "type":             "fullbody",
                "frame_indices":    [fi],
                "local_joints_rot": [result.local_joints_rot.tolist()],
                "root_positions":   [root_smplx.tolist()],
                "smooth_root_2d":   [result.waypoints_2d_smplx[fi].tolist()],
            },
            walk_root2d,
        ]
        with open(output_path, "w") as f:
            json.dump(combined, f, indent=2)
        print(f"  [trajectory] ✓ constraints.json  (legacy combined)")

        return walk_path, interaction_path

    def visualize(self, result: TrajectoryResult, save_path: "str | Path | None" = None):
        """Print ASCII top-down trajectory map (scene space) and optionally save a PLY."""
        wp = result.waypoints_2d   # scene space
        fi = result.interaction_frame

        x_min, x_max = wp[:, 0].min(), wp[:, 0].max()
        z_min, z_max = wp[:, 1].min(), wp[:, 1].max()

        print(f"\n  {'='*50}")
        print(f"  Trajectory  ({result.total_frames} frames, "
              f"interaction @ frame {fi})")
        print(f"  XZ range:  x=[{x_min:.2f}, {x_max:.2f}]  "
              f"z=[{z_min:.2f}, {z_max:.2f}]")
        print(f"  {'='*50}")

        # Simple ASCII map (40×20)
        W, H = 40, 12
        canvas = [['·'] * W for _ in range(H)]
        for i, (x, z) in enumerate(wp):
            col = int((x - x_min) / (x_max - x_min + 1e-6) * (W - 1))
            row = int((z - z_min) / (z_max - z_min + 1e-6) * (H - 1))
            col, row = np.clip(col, 0, W-1), np.clip(row, 0, H-1)
            if i == 0:
                canvas[row][col] = 'S'
            elif i == fi:
                canvas[row][col] = 'X'
            elif i == result.total_frames - 1:
                canvas[row][col] = 'E'
            else:
                canvas[row][col] = '·' if canvas[row][col] == '·' else canvas[row][col]
                if canvas[row][col] == '·':
                    canvas[row][col] = '.'

        for row in canvas:
            print("    " + "".join(row))
        print(f"\n  S=start  X=interaction(frame {fi})  E=end")
        print(f"  {'='*50}\n")

        if save_path is not None:
            self._save_trajectory_ply(result, Path(save_path))

    def _save_trajectory_ply(self, result: TrajectoryResult, save_path: Path):
        """Save trajectory-only PLY (colored waypoints, no scene)."""
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_ply(
            save_path,
            self._trajectory_points_colors(result),
        )
        print(f"  [trajectory] PLY → {save_path}")

    def save_scene_with_trajectory(
        self,
        result:           TrajectoryResult,
        scene_pts_path:   "str | Path",   # points.npy  [H, W, 3] or [N, 3]
        scene_cols_path:  "str | Path",   # colors.npy  [H, W, 3] or [N, 3]  uint8
        save_path:        "str | Path",
        scene_mask_path:  "str | Path | None" = None,  # mask_with_edge.npy
        max_scene_pts:    int = 200_000,
        trajectory_tube_radius: float = 0.04,
        subsample_traj:   int = 3,
    ):
        """
        Merge the scene point cloud with the trajectory and write a single PLY.

        Scene points keep their original RGB colors (dimmed slightly so the
        trajectory stands out).  Trajectory waypoints are rendered as small
        clusters of points (fake spheres) with color encoding:

          green  → start
          cyan→blue gradient  → approach path
          red    → interaction keyframe
          orange → tail (post-interaction)

        The Y coordinate for trajectory points uses the floor Y from the
        interaction root so they sit on the floor plane, not floating.

        Parameters
        ----------
        scene_pts_path  : points.npy from MoGe (scene/moge/<name>/points.npy)
        scene_cols_path : colors.npy from MoGe (scene/moge/<name>/colors.npy)
        save_path       : output .ply path
        max_scene_pts   : subsample scene to this many points for file size
        trajectory_tube_radius : radius of sphere cluster around each waypoint
        subsample_traj  : plot every Nth waypoint (reduces clutter)
        """
        
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # ── Load and prepare scene point cloud ────────────────────────────────
        pts  = np.load(str(scene_pts_path)).reshape(-1, 3).astype(np.float32)
        cols = np.load(str(scene_cols_path)).reshape(-1, 3)
        
        from world_align import is_identity, apply_T_points, apply_T_plane
        T_s2w = self._T_scene_to_world  # set via planner.set_transform(T) or auto
        print("[scene viz] Transforming the points to world space using world_align.T")
        pts = apply_T_points(T_s2w, pts)

        # Normalise colors to uint8
        if cols.dtype != np.uint8:
            cols = (cols / cols.max() * 255).clip(0, 255).astype(np.uint8)                    if cols.max() > 1.5 else (cols * 255).clip(0, 255).astype(np.uint8)

        # Remove invalid points + apply MoGe validity mask
        valid = np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 1e-6)
        if scene_mask_path is not None:
            mask_path = Path(scene_mask_path)
            if mask_path.exists():
                moge_mask = np.load(str(mask_path)).reshape(-1).astype(bool)
                if moge_mask.shape[0] == valid.shape[0]:
                    valid = valid & moge_mask
                    print(f"  [scene viz]  MoGe mask applied")
                else:
                    print(f"  [scene viz]  ⚠  mask shape mismatch — ignoring")
        pts, cols = pts[valid], cols[valid]

        # Subsample if needed
        if len(pts) > max_scene_pts:
            idx  = np.random.choice(len(pts), max_scene_pts, replace=False)
            pts, cols = pts[idx], cols[idx]

        # Dim scene slightly so trajectory pops
        scene_cols_f = (cols.astype(np.float32) * 0.55).clip(0, 255).astype(np.uint8)

        print(f"  [scene viz]  {len(pts):,} scene points loaded")

        # ── Build trajectory point clusters ───────────────────────────────────
        traj_pts_list  = []
        traj_cols_list = []

        wp  = result.waypoints_2d   # scene space
        fi  = result.interaction_frame
        N   = len(wp)
        # Use per-waypoint Y from plane equation — handles tilted floors
        floor_ys = result.floor_ys   # [T]
        y_floor  = result.floor_y
        print(f"  [scene viz]  Floor Y at interaction: {y_floor:.4f}")

        # Sphere offsets: small random cloud to make waypoints visible
        rng = np.random.default_rng(0)
        n_sphere = 12
        offsets = rng.standard_normal((n_sphere, 3)).astype(np.float32)
        offsets /= np.linalg.norm(offsets, axis=1, keepdims=True) + 1e-8
        offsets *= trajectory_tube_radius * rng.uniform(0.3, 1.0, (n_sphere, 1))

        for i in range(0, fi + 1, subsample_traj):   # stop at interaction frame
            x, z = wp[i]
            center = np.array([x, float(floor_ys[i]), z], dtype=np.float32)

            # Color scheme
            if i == 0:
                r, g, b = 50, 255, 80       # bright green = start
            elif i == fi:
                r, g, b = 255, 230, 0       # bright yellow = interaction
            else:
                t = i / max(fi, 1)
                r = int(40  + 60  * t)
                g = int(220 - 70  * t)
                b = int(255 - 30  * t)       # cyan → blue = approach

            cluster = center + offsets       # [n_sphere, 3]
            traj_pts_list.append(cluster)
            traj_cols_list.append(
                np.full((n_sphere, 3), [r, g, b], dtype=np.uint8)
            )

        traj_pts  = np.concatenate(traj_pts_list,  axis=0)
        traj_cols = np.concatenate(traj_cols_list, axis=0)
        print(f"  [scene viz]  {len(traj_pts):,} trajectory points "
              f"({N // subsample_traj} waypoints × {n_sphere} sphere pts)")

        # ── Merge and write PLY ───────────────────────────────────────────────
        all_pts  = np.concatenate([pts,         traj_pts],  axis=0)
        all_cols = np.concatenate([scene_cols_f, traj_cols], axis=0)

        self._write_ply(save_path, (all_pts, all_cols))
        print(f"  [scene viz]  ✓ Saved → {save_path}  "
              f"({len(all_pts):,} total points)")
        print(f"               Green=start  Cyan→Blue=approach  Yellow=interaction")

    @staticmethod
    def _trajectory_points_colors(
        result: TrajectoryResult,
    ) -> "tuple[np.ndarray, np.ndarray]":
        """Return (pts [N,3], cols [N,3] uint8) for the trajectory alone."""
        wp  = result.waypoints_2d   # scene space
        fi  = result.interaction_frame
        N   = len(wp)

        # Per-waypoint Y from plane equation — correct for tilted floors
        pts = np.column_stack([
            wp[:, 0],
            result.floor_ys.astype(np.float32),
            wp[:, 1],
        ]).astype(np.float32)
        cols = np.zeros((N, 3), dtype=np.uint8)
        for i in range(N):
            if i > fi:
                cols[i] = [0, 0, 0]          # tail — invisible (black, not rendered)
            elif i == 0:
                cols[i] = [50, 255, 80]
            elif i == fi:
                cols[i] = [255, 230, 0]       # bright yellow = interaction
            else:
                t = i / max(fi, 1)
                cols[i] = [int(40 + 60*t), int(220 - 70*t), int(255 - 30*t)]
        return pts, cols
    
    @staticmethod
    def _write_ply(
        save_path: Path,
        data:      "tuple[np.ndarray, np.ndarray]",
    ):
        """Write (pts [N,3] float32, cols [N,3] uint8) to a binary PLY."""
        import struct
        pts, cols = data
        N = len(pts)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {N}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "end_header\n"
            )
            f.write(header.encode())
            for i in range(N):
                f.write(struct.pack("fff", *pts[i]))
                f.write(struct.pack("BBB", *cols[i]))