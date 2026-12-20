"""
world_align.py — Scene→World rigid alignment for Kimodo
========================================================
Computes a single rigid transform T (4x4) that maps MoGe scene coordinates
into Kimodo's world frame, where:
    - the floor is the plane y = 0
    - the up direction is +Y
    - the scene is centered at the origin in XZ (optional)

Provides:
    compute_scene_to_world_transform()  — builds T from floor plane + options
    apply_T_points()                    — transform Nx3 points
    apply_T_normals()                   — transform Nx3 normals (rotation only)
    apply_T_pose()                      — transform SMPL-X (global_orient, transl)
    invert_T()                          — world→scene (for debugging / re-projection)
    save_T(), load_T()                  — JSON-serialisable persistence

Convention
----------
T is a 4x4 homogeneous matrix.  p_world = T @ [p_scene; 1]
Equivalently:
    R = T[:3, :3]   (rotation)
    t = T[:3,  3]   (translation)
    p_world = R @ p_scene + t

Gravity alignment
-----------------
In MoGe scene frame, the floor plane is  n · x + d = 0  with some tilted n.
In Kimodo world frame, the floor must be  y = 0  with normal  +Y = [0, 1, 0].

Step 1: Rotation R that maps floor_normal -> +Y
    Uses minimal rotation (axis = n × +Y, angle = arccos(n · +Y)).
    Rodrigues formula; robust to n ~ +Y (identity) and n ~ -Y (180° rotation).

Step 2: Translation that puts floor at y = 0
    After rotation, any point on the floor satisfies y_new = R_y · p_scene + t_y = 0.
    Pick an anchor point p0 on the scene floor (e.g. centroid of walkable points),
    compute R @ p0, then set t_y = -(R @ p0).y so y = 0 there.

Step 3 (optional): Centering in XZ
    Translate so the walkable centroid lies at (0, 0, 0).  Kimodo doesn't care
    where things are in XZ, but small scene-origin coordinates are easier to
    debug and match Kimodo's default scale assumptions.

Step 4 (optional): Yaw alignment
    After gravity + centering, we still have one free rotation around +Y.
    Default: align camera forward (projected to floor) with +Z so "looking
    into the scene" matches Kimodo's default character-facing direction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Core transform construction
# ─────────────────────────────────────────────────────────────────────────────

def _rotation_between_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Minimal rotation matrix R such that R @ a = b (both unit vectors).
    Handles the anti-parallel case (a ≈ -b) with a stable fallback.
    """
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    d = float(np.dot(a, b))

    # Already aligned
    if d > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)

    # Anti-parallel: rotate 180° around any axis perpendicular to a
    if d < -1.0 + 1e-8:
        # Pick the axis with smallest |a_i| to avoid degeneracy
        axis = np.zeros(3)
        axis[int(np.argmin(np.abs(a)))] = 1.0
        axis = axis - np.dot(axis, a) * a
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        K = _skew(axis)
        return np.eye(3) + 2.0 * (K @ K)  # Rodrigues at θ=π

    # General case: Rodrigues
    v = np.cross(a, b)
    K = _skew(v)
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + d))


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [    0, -v[2],  v[1]],
        [ v[2],     0, -v[0]],
        [-v[1],  v[0],     0],
    ], dtype=np.float64)


def _yaw_rotation(angle_rad: float) -> np.ndarray:
    """Rotation around +Y axis by `angle_rad` radians."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [ c, 0, s],
        [ 0, 1, 0],
        [-s, 0, c],
    ], dtype=np.float64)


@dataclass
class WorldAlignConfig:
    """Options for scene→world alignment."""
    center_xz: bool = True          # translate walkable centroid to (0, *, 0)
    align_yaw: bool = True          # rotate camera-forward to +Z
    yaw_axis: str = "camera_forward"  # "camera_forward" or "walkable_principal"
    world_up: Tuple[float, float, float] = (0.0, 1.0, 0.0)  # Kimodo up


def compute_scene_to_world_transform(
    floor_normal: np.ndarray,          # [3] unit normal in scene frame
    floor_d: float,                    # plane offset: n·x + d = 0
    walkable_pts: np.ndarray,          # [M, 3] scene-frame walkable points
    camera_forward_scene: Optional[np.ndarray] = None,  # [3] or None
    config: Optional[WorldAlignConfig] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Build T_scene_to_world (4x4) and return diagnostic metadata.

    Args:
        floor_normal: unit plane normal, pointing AWAY from scene volume
                      (i.e. "up" in scene frame).  If yours points down,
                      flip it before passing.
        floor_d: plane offset.  Plane: floor_normal · x + floor_d = 0.
        walkable_pts: floor points used for centering + sanity checks.
        camera_forward_scene: camera +Z axis in scene coords (default: scene +Z).
                              Used to choose yaw so that "into scene" maps to +Z.
        config: alignment options.

    Returns:
        T: [4, 4] float64 homogeneous transform.
        info: dict with normal_angle_deg, floor_y_residual, bounds, etc.
    """
    if config is None:
        config = WorldAlignConfig()

    world_up = np.asarray(config.world_up, dtype=np.float64)
    world_up /= np.linalg.norm(world_up)

    n = np.asarray(floor_normal, dtype=np.float64).copy()
    n /= np.linalg.norm(n)

    # ── Step 1: gravity-align rotation (n → world_up) ────────────────────────
    R_grav = _rotation_between_vectors(n, world_up)

    # ── Step 2: put floor at y = 0 ──────────────────────────────────────────
    # Anchor on the walkable centroid (most reliable floor sample).
    if walkable_pts is None or len(walkable_pts) == 0:
        # Fallback: use floor plane's foot of perpendicular from origin.
        # Plane n·x + d = 0 → closest point to origin is -d * n.
        anchor_scene = -floor_d * n
    else:
        anchor_scene = np.mean(walkable_pts, axis=0)

    anchor_rot = R_grav @ anchor_scene
    t_y = -anchor_rot[1]

    # Initial translation: zero in XZ, lift so anchor lands at y=0.
    t = np.array([0.0, t_y, 0.0], dtype=np.float64)

    # ── Step 3 (optional): yaw alignment around +Y ──────────────────────────
    R_yaw = np.eye(3)
    if config.align_yaw:
        if config.yaw_axis == "camera_forward":
            cam_fwd = (
                np.asarray(camera_forward_scene, dtype=np.float64)
                if camera_forward_scene is not None
                else np.array([0.0, 0.0, 1.0])
            )
            cam_fwd_world = R_grav @ cam_fwd
            # Project to XZ and compute yaw to +Z
            fx, fz = cam_fwd_world[0], cam_fwd_world[2]
            if abs(fx) + abs(fz) > 1e-6:
                # Angle between (fx, fz) and (0, 1) around +Y
                yaw = np.arctan2(fx, fz)  # rotates by -yaw to land on +Z
                R_yaw = _yaw_rotation(-yaw)
        elif config.yaw_axis == "walkable_principal":
            if walkable_pts is not None and len(walkable_pts) >= 3:
                pts_world_pre = (R_grav @ walkable_pts.T).T + t
                xz = pts_world_pre[:, [0, 2]] - pts_world_pre[:, [0, 2]].mean(0)
                cov = xz.T @ xz
                _, vecs = np.linalg.eigh(cov)
                principal = vecs[:, -1]  # largest eigenvector → long axis
                yaw = np.arctan2(principal[0], principal[1])
                R_yaw = _yaw_rotation(-yaw)

    R_full = R_yaw @ R_grav
    # Re-anchor Y after yaw (yaw doesn't change Y, but recompute for cleanliness)
    anchor_rot_full = R_full @ anchor_scene
    t = np.array([0.0, -anchor_rot_full[1], 0.0], dtype=np.float64)

    # ── Step 4 (optional): center walkable centroid in XZ ──────────────────
    if config.center_xz and walkable_pts is not None and len(walkable_pts) > 0:
        centroid_world_pre = (R_full @ walkable_pts.T).T + t
        cx, _, cz = centroid_world_pre.mean(axis=0)
        t[0] -= cx
        t[2] -= cz

    # ── Assemble T ──────────────────────────────────────────────────────────
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_full
    T[:3,  3] = t

    # ── Diagnostics ─────────────────────────────────────────────────────────
    n_world = R_full @ n
    angle_to_up = np.degrees(np.arccos(np.clip(np.dot(n_world, world_up), -1, 1)))

    if walkable_pts is not None and len(walkable_pts) > 0:
        walk_world = apply_T_points(T, walkable_pts)
        y_residual = float(np.abs(walk_world[:, 1]).mean())
        bounds = {
            "x": [float(walk_world[:, 0].min()), float(walk_world[:, 0].max())],
            "y": [float(walk_world[:, 1].min()), float(walk_world[:, 1].max())],
            "z": [float(walk_world[:, 2].min()), float(walk_world[:, 2].max())],
        }
    else:
        y_residual = float("nan")
        bounds = None

    info = {
        "floor_normal_scene": n.tolist(),
        "floor_d_scene": float(floor_d),
        "floor_normal_world": n_world.tolist(),
        "normal_angle_to_up_deg": float(angle_to_up),
        "floor_y_residual_m": y_residual,
        "walkable_bounds_world": bounds,
        "config": {
            "center_xz": config.center_xz,
            "align_yaw": config.align_yaw,
            "yaw_axis": config.yaw_axis,
            "world_up": list(config.world_up),
        },
    }
    return T, info


# ─────────────────────────────────────────────────────────────────────────────
# Apply transform to various data types
# ─────────────────────────────────────────────────────────────────────────────

def apply_T_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Transform Nx3 points.  Returns float64 Nx3."""
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected [N,3] points, got {pts.shape}")
    R = T[:3, :3]
    t = T[:3,  3]
    return (R @ pts.T).T + t


def apply_T_normals(T: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Transform Nx3 normals (rotation only, no translation). Re-normalises."""
    normals = np.asarray(normals, dtype=np.float64)
    R = T[:3, :3]
    out = (R @ normals.T).T
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.clip(norms, 1e-12, None)


def apply_T_plane(
    T: np.ndarray, normal: np.ndarray, d: float
) -> Tuple[np.ndarray, float]:
    """
    Transform a plane (n, d) defined by n·x + d = 0.
    Returns (n_world, d_world).
    """
    R = T[:3, :3]
    t = T[:3,  3]
    n = np.asarray(normal, dtype=np.float64)
    n_world = R @ n
    # If p satisfies n·p + d = 0, then p_w = R p + t satisfies
    # n_w · p_w + d_w = 0  with  d_w = d - n_w · t
    d_world = float(d) - float(n_world @ t)
    return n_world, d_world


def apply_T_pose(
    T: np.ndarray,
    global_orient: np.ndarray,     # [3] axis-angle or [3,3] rotation matrix
    transl: np.ndarray,            # [3] pelvis translation in scene frame
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform an SMPL-X root pose (global_orient, transl) from scene to world.

    SMPL-X semantics:
        p_world_vertex = R_go @ v_template_vertex + transl
    After applying T = (R, t):
        p_new_vertex = R @ (R_go @ v + transl) + t
                     = (R @ R_go) @ v + (R @ transl + t)

    So:
        global_orient_new = R @ global_orient
        transl_new        = R @ transl + t

    Returns the new (global_orient, transl) in the SAME input format:
    if input was axis-angle, output is axis-angle; if matrix, matrix.
    """
    R = T[:3, :3]
    t = T[:3,  3]

    go = np.asarray(global_orient, dtype=np.float64)
    tr = np.asarray(transl,        dtype=np.float64).reshape(3)

    # Compose rotation
    if go.shape == (3,):
        R_go = _axis_angle_to_matrix(go)
        R_new = R @ R_go
        go_new = _matrix_to_axis_angle(R_new)
    elif go.shape == (3, 3):
        go_new = R @ go
    else:
        raise ValueError(
            f"global_orient must be [3] axis-angle or [3,3] matrix, got {go.shape}"
        )

    tr_new = R @ tr + t
    return go_new, tr_new


def _axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Rodrigues formula — no scipy dependency."""
    aa = np.asarray(aa, dtype=np.float64).reshape(3)
    theta = np.linalg.norm(aa)
    if theta < 1e-12:
        return np.eye(3)
    axis = aa / theta
    K = _skew(axis)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def _matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Inverse of Rodrigues. Numerically stable for all θ."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = (np.trace(R) - 1.0) * 0.5
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    theta = np.arccos(cos_theta)

    if theta < 1e-8:
        return np.zeros(3)

    if np.pi - theta < 1e-6:
        # Near θ=π: extract axis from diagonal of R + I
        M = 0.5 * (R + np.eye(3))
        # Diagonal entries are axis[i]^2; pick the largest for stability
        diag = np.diag(M).clip(min=0.0)
        i = int(np.argmax(diag))
        axis = np.zeros(3)
        axis[i] = np.sqrt(diag[i])
        # Resolve signs from off-diagonal
        for j in range(3):
            if j != i:
                axis[j] = M[i, j] / (axis[i] + 1e-12)
        axis /= np.linalg.norm(axis) + 1e-12
        return theta * axis

    sin_theta = np.sin(theta)
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2.0 * sin_theta)
    return theta * axis


# ─────────────────────────────────────────────────────────────────────────────
# Inverse + persistence
# ─────────────────────────────────────────────────────────────────────────────

def invert_T(T: np.ndarray) -> np.ndarray:
    """Invert a rigid transform (R, t) → (Rᵀ, -Rᵀt)."""
    T_inv = np.eye(4, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3,  3]
    T_inv[:3, :3] = R.T
    T_inv[:3,  3] = -R.T @ t
    return T_inv


def save_T(T: np.ndarray, info: dict, save_dir: Path):
    """Write T as both .npy (for fast loading) and .json (for inspection)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    np.save(str(save_dir / "T_scene_to_world.npy"), T.astype(np.float64))

    payload = {
        "T": T.tolist(),
        "T_inv": invert_T(T).tolist(),
        **info,
    }
    with open(save_dir / "T_scene_to_world.json", "w") as f:
        json.dump(payload, f, indent=2)


def load_T(save_dir: Path) -> np.ndarray:
    """Load T_scene_to_world.npy. Returns identity if missing (no-op fallback)."""
    save_dir = Path(save_dir)
    npy = save_dir / "T_scene_to_world.npy"
    if not npy.exists():
        # Sentinel: identity means "no alignment done yet"
        return np.eye(4, dtype=np.float64)
    return np.load(str(npy)).astype(np.float64)


def is_identity(T: np.ndarray, eps: float = 1e-9) -> bool:
    """Check whether T is (numerically) the identity — useful for skip guards."""
    return bool(np.allclose(T, np.eye(4), atol=eps))
