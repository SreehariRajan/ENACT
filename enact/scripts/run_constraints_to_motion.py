#!/usr/bin/env python3
"""
run_constraints_to_motion.py  —  Stage 5 (trajectory variant)
==============================================================
Trajectory constraints → dense motion via Kimodo (NVIDIA, 2026).

Reads trajectory/constraints.json and passes whatever constraints are present
to Kimodo. Both "fullbody" and "root2d" are optional — the script works with
any combination present in the file.

Normalisation
-------------
  1. XZ offset  — subtract start XZ (root2d[0] if present, else fullbody[0])
  2. Z flip     — flip Z sign so world +Z → Kimodo -Z
  3. Y offset   — SMPL-X forward pass on fullbody pose to get foot height
                  (skipped if no fullbody constraint)
  4. Y rotate   — rotate around Y axis so walk direction (from first 2 root2d
                  waypoints) faces +Z after the flip

After Kimodo
------------
  4. De-normalise — add back XZ offset, subtract Y offset to output.npz
  5. Convert local_rot_mats [T,22,3,3] → axis-angle, save to output.npz

Usage
-----
    python run_constraints_to_motion.py \\
        --output-root  outputs/demo \\
        --image-name   scene \\
        --prompt       "a person walks to the sofa and sits down" \\
        --smpl-model   deps/body_models \\
        --fps          30 \\
        --gpu          0

    # Visualise constraints only (skip Kimodo, write PLY debug files)
    python run_constraints_to_motion.py \\
        --output-root outputs/demo --image-name scene \\
        --prompt "..." --smpl-model deps/body_models \\
        --vis-only

    # Always write PLY files alongside the normal run
    python run_constraints_to_motion.py \\
        --output-root outputs/demo --image-name scene \\
        --prompt "..." --smpl-model deps/body_models \\
        --save-vis

Visualisation outputs  (motion/world_space/vis/)
-------------------------------------------------
    world_trajectory.ply     root2d path in world/MoGe space  (blue gradient)
    world_keyframe.ply       fullbody root + joint stubs       (red / green)
    world_combined.ply       both merged
    norm_trajectory.ply      root2d path post-normalisation    (blue gradient)
    norm_keyframe.ply        fullbody root + joint stubs       (red / green)
    norm_ground_grid.ply     Y=0 reference grid                (grey)
    norm_combined.ply        all normalised elements merged
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

# ── chumpy / smplx compat patch ───────────────────────────────────────────────

def _patch_chumpy():
    import importlib.util
    spec = importlib.util.find_spec("chumpy")
    if not spec:
        return
    init = Path(spec.origin)
    src  = init.read_text()
    bad  = "from numpy import bool, int, float, complex, object, unicode, str, nan, inf"
    if bad not in src:
        return
    good = (
        "from numpy import nan, inf\n"
        "import builtins as _builtins\n"
        "bool=_builtins.bool; int=_builtins.int; float=_builtins.float\n"
        "complex=_builtins.complex; object=_builtins.object; str=_builtins.str\n"
        "unicode=_builtins.str"
    )
    init.write_text(src.replace(bad, good))
    print("  [patch] chumpy/__init__.py patched for numpy >= 1.24")


# ── normalisation helpers ─────────────────────────────────────────────────────

def get_foot_y(
    body_pose:       np.ndarray,
    global_orient:   np.ndarray,
    transl:          np.ndarray,
    smpl_model_path: str,
    device:          str = "cuda",
) -> float:
    """SMPL-X forward pass → min Y of ankle joints [10, 11]."""
    _patch_chumpy()
    import smplx as _smplx

    _path = Path(smpl_model_path)
    _mdir = str(_path.parent) if _path.suffix == ".pkl" else str(_path)
    model = _smplx.create(
        _mdir, model_type="smplx", gender="neutral",
        num_betas=10, batch_size=1, use_pca=False,
    ).to(device)
    model.eval()

    def _t(x):
        return torch.tensor(
            np.array(x).reshape(1, -1), dtype=torch.float32, device=device
        )

    with torch.no_grad():
        out = model(
            body_pose     = _t(body_pose),
            global_orient = _t(global_orient),
            transl        = _t(transl),
            betas         = torch.zeros(1, 10, device=device),
        )
    joints = out.joints[0, :22, :].cpu().numpy()
    return float(joints[[10, 11], 1].min())


def _rot_y_matrix(angle_rad: float) -> np.ndarray:
    """3x3 rotation matrix around Y axis."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[ c, 0, s],
                     [ 0, 1, 0],
                     [-s, 0, c]], dtype=np.float32)


def _rotate_aa_around_y(aa: np.ndarray, angle_rad: float) -> np.ndarray:
    """
    Compose a pure Y rotation with an existing axis-angle rotation.
    aa [3] → R_y @ R_aa, returned as axis-angle [3].
    Uses scipy for numerical stability — avoids the ry += angle shortcut
    which is only valid for pure-Y rotations.
    """
    from scipy.spatial.transform import Rotation
    R_aa  = Rotation.from_rotvec(aa).as_matrix()
    R_y   = _rot_y_matrix(angle_rad)
    R_new = R_y @ R_aa
    return Rotation.from_matrix(R_new).as_rotvec().astype(np.float32)


def _floor_tilt_rotation(floor_normal_scene: np.ndarray) -> np.ndarray:
    """
    Compute rotation matrix R that maps the scene floor normal → Y-up [0,1,0].

    floor_plane.json stores the normal in scene space with convention normal[1] > 0
    (pointing toward ceiling in scene's Y-inverted coords).

    To get the upward-pointing normal in SMPL-X space (Y-up, real-world):
      n_smplx = [-nx, ny, -nz]  — negate X and Z because scene Z is also flipped,
      but the dominant correction is Y: scene Y-up → SMPL-X Y-down, so we just
      use the scene normal directly with Y sign preserved:
      n_smplx = [nx, -ny, nz]  gives Y<0 (wrong), so instead:
      The floor normal in scene space (Y-inverted) pointing up (ny>0) corresponds
      to pointing DOWN in world/SMPL-X space. We want it pointing UP, so take -n:
      n_smplx = -[nx, -ny, nz] = [-nx, ny, -nz]

    Returns [3,3] float32 rotation matrix — identity if floor is already Y-up.
    """
    from scipy.spatial.transform import Rotation

    n = floor_normal_scene.copy().astype(np.float32)
    # Convert scene normal → SMPL-X upward normal:
    # scene space: Y-inverted, Z-backward
    # scene normal (ny>0) = points toward scene ceiling = points DOWN in SMPL-X
    # So flip all signs to get upward-pointing normal in SMPL-X space
    n = np.array([-n[0], n[1], -n[2]], dtype=np.float32)
    n /= np.linalg.norm(n) + 1e-8

    y_up = np.array([0., 1., 0.], dtype=np.float32)
    dot  = float(np.clip(np.dot(n, y_up), -1.0, 1.0))

    if abs(dot - 1.0) < 1e-6:
        print(f"  [floor-tilt] floor is Y-up — no tilt correction needed")
        return np.eye(3, dtype=np.float32)   # floor already Y-up

    axis  = np.cross(n, y_up).astype(np.float32)
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-8:
        print(f"  [floor-tilt] floor normal anti-parallel to Y-up — no correction applied")
        return np.eye(3, dtype=np.float32)
    axis /= axis_norm
    angle = math.acos(dot)
    R = Rotation.from_rotvec(axis * angle).as_matrix().astype(np.float32)
    print(f"  [floor-tilt] floor normal(smplx)={n.round(3)}  "
          f"tilt={math.degrees(angle):.2f}°  aligning to Y-up")
    return R


def _apply_floor_tilt_to_last_frame(constraints: list, R: np.ndarray) -> list:
    """
    Rotate only the LAST fullbody frame (the interaction pose from contact
    fitting) by R so the scene floor plane aligns with Kimodo's XZ ground
    plane (Y=0).

    Frame 0 is the walk-end pose from Kimodo output — already in Y-up world
    space, so it is left untouched. root2d entries are XZ-only and also
    do not need this correction.
    """
    if np.allclose(R, np.eye(3), atol=1e-6):
        return constraints

    from scipy.spatial.transform import Rotation as _Rot
    out = copy.deepcopy(constraints)
    for entry in out:
        if entry["type"] != "fullbody":
            continue

        rp = np.array(entry["root_positions"], dtype=np.float32)   # [N, 3]
        rp[-1] = R @ rp[-1]
        entry["root_positions"] = rp.tolist()

        joints = [list(map(list, frame)) for frame in entry["local_joints_rot"]]
        go_aa         = np.array(joints[-1][0], dtype=np.float32)
        R_go          = _Rot.from_rotvec(go_aa).as_matrix()
        joints[-1][0] = _Rot.from_matrix(R @ R_go).as_rotvec().astype(np.float32).tolist()
        entry["local_joints_rot"] = joints

    return out


def _walk_direction_angle(constraints_after_translate: list) -> float:
    """
    Compute the Y-rotation needed to make the walk direction face +Z,
    called after XZ translation (step 1) so wp0 is at the origin.

    walk_vec = wp1 - wp0 = [dx, dz]
    angle    = atan2(dx, dz)   ← angle from +Z to the current walk direction
    Returns -angle so that applying it rotates the walk direction onto +Z.
    """
    MIN_STEP   = 1e-3
    LOOK_AHEAD = 30
    for entry in constraints_after_translate:
        if entry["type"] == "root2d":
            r2d = np.array(entry["smooth_root_2d"], dtype=np.float32)
            for j in range(10, min(LOOK_AHEAD, len(r2d))):
                dx = float(r2d[j, 0] - r2d[0, 0])
                dz = float(r2d[j, 1] - r2d[0, 1])
                if math.sqrt(dx*dx + dz*dz) >= MIN_STEP:
                    angle = math.atan2(dx, dz)
                    print(f"  [rotate] walk dir (frames 0→{j}): "
                          f"[dx={dx:.4f}, dz={dz:.4f}]  "
                          f"→ rotate by {-math.degrees(angle):.2f}° to face +Z")
                    return -angle
            print(f"  [rotate] ⚠ no displacement in first {LOOK_AHEAD} frames — rot=0")
    return 0.0

def _apply_y_rotation(constraints: list, angle_rad: float) -> list:
    """
    Rotate all positions and orientations around Y by angle_rad.

    root2d  [x, z]:     rotate in XZ plane
    root_positions XZ:  rotate in XZ plane (Y unchanged)
    local_joints_rot[0] (global_orient): compose with R_y
    """
    if abs(angle_rad) < 1e-6:
        return constraints

    out = copy.deepcopy(constraints)
    c, s = math.cos(angle_rad), math.sin(angle_rad)

    def _rot_xz(x, z):
        return c * x + s * z, -s * x + c * z

    for entry in out:
        if entry["type"] == "root2d":
            r2d = np.array(entry["smooth_root_2d"], dtype=np.float32)
            rx, rz = _rot_xz(r2d[:, 0], r2d[:, 1])
            r2d[:, 0], r2d[:, 1] = rx, rz
            entry["smooth_root_2d"] = r2d.tolist()

        elif entry["type"] == "fullbody":
            # Rotate root_positions XZ
            rp = np.array(entry["root_positions"], dtype=np.float32)
            rx, rz = _rot_xz(rp[:, 0], rp[:, 2])
            rp[:, 0], rp[:, 2] = rx, rz
            entry["root_positions"] = rp.tolist()

            # Rotate smooth_root_2d XZ
            r2d = np.array(entry["smooth_root_2d"], dtype=np.float32)
            rx, rz = _rot_xz(r2d[:, 0], r2d[:, 1])
            r2d[:, 0], r2d[:, 1] = rx, rz
            entry["smooth_root_2d"] = r2d.tolist()

            # Rotate global_orient (joint index 0) of every constrained frame
            joints = [list(map(list, frame)) for frame in entry["local_joints_rot"]]
            for frame in joints:
                frame[0] = _rotate_aa_around_y(
                    np.array(frame[0], dtype=np.float32), angle_rad
                ).tolist()
            entry["local_joints_rot"] = joints

    return out


def normalise_constraints(
    constraints: list,
    xz_offset:   np.ndarray,
    y_offset:    float,
    rot_angle:   float = None,   # if provided, skip auto-detection and use this
):
    """
    Normalise all constraint entries. Returns (constraints_norm, rot_angle).

      1. XZ translate — subtract xz_offset so trajectory starts at origin
      2. Y lift       — add y_offset to root Y so feet land at Kimodo ground
      3. Y rotate     — rotate around Y so walk direction faces +Z.
                        If rot_angle is given (e.g. from phase 1), it is used
                        directly — important for phase 2 which has no root2d
                        to derive the angle from.

    No Z flip — the rotation handles the world→Kimodo direction alignment.
    """
    out = copy.deepcopy(constraints)

    # ── Steps 1-2: translate + lift ──────────────────────────────────────────
    for entry in out:
        if entry["type"] == "fullbody":
            rp = np.array(entry["root_positions"], dtype=np.float32)
            rp[:, 0] -= xz_offset[0]
            rp[:, 2] -= xz_offset[1]
            rp[:, 1] += y_offset
            entry["root_positions"] = rp.tolist()

            r2d = np.array(entry["smooth_root_2d"], dtype=np.float32)
            r2d[:, 0] -= xz_offset[0]
            r2d[:, 1] -= xz_offset[1]
            entry["smooth_root_2d"] = r2d.tolist()

        elif entry["type"] == "root2d":
            r2d = np.array(entry["smooth_root_2d"], dtype=np.float32)
            r2d[:, 0] -= xz_offset[0]
            r2d[:, 1] -= xz_offset[1]
            entry["smooth_root_2d"] = r2d.tolist()

    # ── Step 3: rotate around Y so walk direction faces +Z ───────────────────
    if rot_angle is None:
        rot_angle = _walk_direction_angle(out)
    else:
        print(f"  [rotate] using provided rot_angle: {math.degrees(rot_angle):.2f}°")
    out = _apply_y_rotation(out, rot_angle)

    return out, rot_angle


def prepend_frame0(
    constraints:  list,
    xz_start:     np.ndarray,   # [2]  normalised start XZ (typically [0,0])
    root_y:       float,         # normalised root Y at frame 0
) -> list:
    """
    If frame 0 is not already constrained, prepend a standing pose at frame 0.

    The standing pose faces the walking direction derived from root2d[0→1]:
      global_orient Y-angle = atan2(dx, -dz)
    where [dx, dz] is the normalised step from waypoint 0 to waypoint 1.
    """
    all_frames = []
    for entry in constraints:
        all_frames.extend(entry.get("frame_indices", []))

    if 0 in all_frames:
        return constraints
    # fullbody_entry = next((e for e in constraints if e["type"] == "fullbody"), None)

    # # Only skip if fullbody already has frame 0
    # if fullbody_entry is not None and 0 in fullbody_entry["frame_indices"]:
    #     return constraints

    out = copy.deepcopy(constraints)

    # Derive walk direction from root2d waypoints.
    # After normalise_constraints the walk direction faces +Z, so the standing
    # pose should face +Z too.  walk_angle = atan2(dx, dz) gives the Y rotation
    # needed to face the actual walk direction from +Z (will be ~0 post-rotation).
    walk_angle = 0.0
    for entry in out:
        if entry["type"] == "root2d" and len(entry["smooth_root_2d"]) >= 2:
            wp = np.array(entry["smooth_root_2d"][:2], dtype=np.float32)
            dx, dz = wp[1] - wp[0]
            walk_angle = math.atan2(float(dx), float(dz))  # angle from +Z
            print(f"  [frame0] walk dir [dx={dx:.3f}, dz={dz:.3f}] "
                  f"→ Y-angle={math.degrees(walk_angle):.1f}°")
            break

    # Standing pose: Y-rotation only to face walk direction, zero body pose
    standing_go     = np.array([0.0, walk_angle, 0.0], dtype=np.float32)
    standing_joints = np.zeros((22, 3), dtype=np.float32)
    standing_joints[0] = standing_go

    rp0 = [float(xz_start[0]), float(root_y), float(xz_start[1])]

    for entry in out:
        if entry["type"] == "fullbody":
            entry["frame_indices"]    = [0] + entry["frame_indices"]
            entry["local_joints_rot"] = [standing_joints.tolist()] + entry["local_joints_rot"]
            entry["root_positions"]   = [rp0] + entry["root_positions"]
            entry["smooth_root_2d"]   = [[rp0[0], rp0[2]]] + entry["smooth_root_2d"]
            print(f"  [frame0] prepended standing fullbody  "
                  f"orient_y={math.degrees(walk_angle):.1f}°")

        elif entry["type"] == "root2d":
            if entry["frame_indices"][0] != 0:
                entry["frame_indices"]  = [0] + entry["frame_indices"]
                entry["smooth_root_2d"] = [[rp0[0], rp0[2]]] + entry["smooth_root_2d"]
                print(f"  [frame0] prepended root2d at frame 0")

    return out


def denormalise_output(
    out_npz_path: Path,
    xz_offset:    np.ndarray,
    y_offset:     float,
    rot_angle:    float,
):
    """
    Reverse normalisation on Kimodo output.npz.
      1. Inverse Y rotate  — rotate root_positions and global_orient by -rot_angle
      2. XZ translate back — add xz_offset to root XZ
      3. Y lower           — subtract y_offset from root Y
      4. Convert local_rot_mats [T,22,3,3] → axis-angle, save to output.npz
    """
    from scipy.spatial.transform import Rotation

    npz      = np.load(out_npz_path)
    npz_data = {k: npz[k] for k in npz.files}
    npz.close()

    local_rots     = npz_data["local_rot_mats"].astype(np.float32)
    root_positions = npz_data["root_positions"].astype(np.float32)
    T_mot          = local_rots.shape[0]

    # Convert rot_mats → axis-angle
    aa = Rotation.from_matrix(
        local_rots.reshape(-1, 3, 3)
    ).as_rotvec().astype(np.float32).reshape(T_mot, 22, 3)

    # ── Inverse Y rotation ────────────────────────────────────────────────────
    if abs(rot_angle) > 1e-6:
        inv_angle = -rot_angle
        c, s = math.cos(inv_angle), math.sin(inv_angle)

        rx = c * root_positions[:, 0] + s * root_positions[:, 2]
        rz = -s * root_positions[:, 0] + c * root_positions[:, 2]
        root_positions[:, 0] = rx
        root_positions[:, 2] = rz

        for t in range(T_mot):
            aa[t, 0] = _rotate_aa_around_y(aa[t, 0], inv_angle)

    # ── XZ translate back + Y lower ───────────────────────────────────────────
    root_positions[:, 0] += xz_offset[0]
    root_positions[:, 2] += xz_offset[1]
    root_positions[:, 1] -= y_offset

    npz_data["global_orient"] = aa[:, 0, :]
    npz_data["body_pose"]     = aa[:, 1:, :].reshape(T_mot, 63)
    npz_data["trans"]         = root_positions

    np.savez(out_npz_path, **npz_data)
    print(f"  [denorm] saved global_orient, body_pose, trans → {out_npz_path.name}")


# ── PLY visualisation ────────────────────────────────────────────────────────

def _write_ply(path: Path, verts: np.ndarray, cols: np.ndarray):
    """Write a minimal ASCII PLY.  verts [N,3] float32, cols [N,3] uint8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for v, c in zip(verts, cols):
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} "
                    f"{int(c[0])} {int(c[1])} {int(c[2])}\n")
    print(f"    ✓ {path.name}  ({len(verts)} pts)")


def _smplx_verts_from_fullbody_entry(
    fb_entry:        dict,
    pose_idx:        int,   # which entry in frame_indices to use (-1 = last)
    smpl_model_path: str,
    device:          str,
) -> np.ndarray:
    """
    Run a single SMPL-X forward pass for one frame in a fullbody constraint entry.

    fb_entry fields used:
      local_joints_rot[pose_idx] : [22, 3] axis-angle
                                   index 0 = global_orient, 1-21 = body_pose
      root_positions[pose_idx]   : [3]  transl

    Returns vertices [N_verts, 3] in the same coordinate space as root_positions.
    """
    _patch_chumpy()
    import smplx as _smplx

    joints_rot   = np.array(fb_entry["local_joints_rot"][pose_idx], dtype=np.float32)  # [22,3]
    root_pos     = np.array(fb_entry["root_positions"][pose_idx],   dtype=np.float32)  # [3]

    global_orient = joints_rot[0]           # [3]
    body_pose     = joints_rot[1:22].reshape(1, 63)  # [1, 63]

    _path = Path(smpl_model_path)
    _mdir = str(_path.parent) if _path.suffix == ".pkl" else str(_path)

    model = _smplx.create(
        _mdir, model_type="smplx", gender="neutral",
        num_betas=10, batch_size=1, use_pca=False,
    ).to(device)
    model.eval()

    def _t(x):
        return torch.tensor(np.array(x).reshape(1, -1), dtype=torch.float32, device=device)

    with torch.no_grad():
        out = model(
            global_orient = _t(global_orient),
            body_pose     = _t(body_pose),
            transl        = _t(root_pos),
            betas         = torch.zeros(1, 10, device=device),
        )

    return out.vertices[0].cpu().numpy().astype(np.float32)   # [N_verts, 3]


def visualise_constraints_ply(
    constraints_world: list,
    constraints_norm:  list,
    out_dir:           Path,
    smpl_model_path:   str  = None,
    device:            str  = "cuda",
):
    """
    Write PLY files directly from the two constraint dicts — no re-computation.

    All constrained frames in a fullbody entry are visualised:
      frame 0    → green  (walk-end / start of phase)
      last frame → red    (interaction pose)
      middle     → yellow

    Files written to out_dir/
      world_trajectory.ply         root2d waypoints           (blue gradient)
      world_keyframe.ply           all fullbody root positions (green/red/yellow)
      world_pose_frame<N>.ply      SMPL-X mesh per frame       *
      world_combined.ply           all world elements merged
      norm_trajectory.ply          root2d post-normalisation   (blue gradient)
      norm_keyframe.ply            all fullbody roots normalised
      norm_pose_frame<N>.ply       SMPL-X mesh per frame       *
      norm_ground_grid.ply         Y=0 reference grid          (grey)
      norm_combined.ply            all normalised elements merged

    * only written when smpl_model_path is provided
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    def _traj_pts_cols(root2d: np.ndarray, floor_y: float = 0.0):
        T    = len(root2d)
        pts  = np.zeros((T, 3), dtype=np.float32)
        pts[:, 0] = root2d[:, 0]
        pts[:, 1] = floor_y
        pts[:, 2] = root2d[:, 1]
        cols = np.zeros((T, 3), dtype=np.uint8)
        for i in range(T):
            t = i / max(T - 1, 1)
            cols[i] = [int(40 + 80*t), int(100 + 40*t), int(220 - 80*t)]
        return pts, cols

    def _frame_color(idx: int, n_frames: int) -> list:
        """green=frame0, red=last, yellow=middle."""
        if idx == 0:            return [50,  220, 50]
        if idx == n_frames - 1: return [220, 40,  40]
        return [220, 220, 40]

    def _ground_grid(spacing=0.5, extent=3.0):
        xs = np.arange(-extent, extent + 1e-6, spacing)
        pts  = np.array([[x, 0.0, z] for x in xs for z in xs], dtype=np.float32)
        cols = np.full((len(pts), 3), 80, dtype=np.uint8)
        return pts, cols

    def _write_fullbody_frames(fb_entry, prefix, all_list, write_mesh):
        """Write root keypoints and optionally SMPL-X meshes for every frame."""
        rps     = np.array(fb_entry["root_positions"], dtype=np.float32)  # [N,3]
        n       = len(rps)
        kf_cols = np.array([_frame_color(i, n) for i in range(n)], dtype=np.uint8)
        _write_ply(out_dir / f"{prefix}_keyframe.ply", rps, kf_cols)
        all_list.append((rps, kf_cols))

        if write_mesh and smpl_model_path:
            for i in range(n):
                print(f"    [smplx] {prefix} pose forward pass (frame {i}) ...")
                verts = _smplx_verts_from_fullbody_entry(
                    fb_entry, pose_idx=i,
                    smpl_model_path=smpl_model_path, device=device)
                col   = _frame_color(i, n)
                pcols = np.full((len(verts), 3), col, dtype=np.uint8)
                _write_ply(out_dir / f"{prefix}_pose_frame{i}.ply", verts, pcols)
                all_list.append((verts, pcols))

    all_world, all_norm = [], []

    # ── world space ───────────────────────────────────────────────────────────
    fb_w  = next((e for e in constraints_world if e["type"] == "fullbody"), None)
    r2d_w = next((e for e in constraints_world if e["type"] == "root2d"),   None)

    floor_y_world = 0.0
    if fb_w is not None:
        floor_y_world = float(np.array(fb_w["root_positions"])[0, 1])

    if r2d_w is not None:
        r2d = np.array(r2d_w["smooth_root_2d"], dtype=np.float32)
        pts, cols = _traj_pts_cols(r2d, floor_y=floor_y_world)
        _write_ply(out_dir / "world_trajectory.ply", pts, cols)
        all_world.append((pts, cols))

    if fb_w is not None:
        _write_fullbody_frames(fb_w, "world", all_world, write_mesh=True)

    if all_world:
        v = np.concatenate([p for p, _ in all_world])
        c = np.concatenate([c for _, c in all_world])
        _write_ply(out_dir / "world_combined.ply", v, c)

    # ── normalised (Kimodo) space ─────────────────────────────────────────────
    fb_n  = next((e for e in constraints_norm if e["type"] == "fullbody"), None)
    r2d_n = next((e for e in constraints_norm if e["type"] == "root2d"),   None)

    if r2d_n is not None:
        r2d = np.array(r2d_n["smooth_root_2d"], dtype=np.float32)
        pts, cols = _traj_pts_cols(r2d, floor_y=0.0)
        _write_ply(out_dir / "norm_trajectory.ply", pts, cols)
        all_norm.append((pts, cols))

    if fb_n is not None:
        _write_fullbody_frames(fb_n, "norm", all_norm, write_mesh=True)

    grid_pts, grid_cols = _ground_grid()
    _write_ply(out_dir / "norm_ground_grid.ply", grid_pts, grid_cols)
    all_norm.append((grid_pts, grid_cols))

    if all_norm:
        v = np.concatenate([p for p, _ in all_norm])
        c = np.concatenate([c for _, c in all_norm])
        _write_ply(out_dir / "norm_combined.ply", v, c)


def _rot_angle_from_global_orient(global_orient_aa: np.ndarray) -> float:
    """
    Derive the Y-rotation needed to make the person face +Z from their
    world-space global_orient axis-angle [3].

    In Kimodo's canonical space a character facing +Z has global_orient ≈ identity.
    After denormalisation, global_orient encodes the rotation from that canonical
    pose back to world space.  So the world facing direction is R @ [0, 0, 1].

    angle    = atan2(fx, fz)   ← angle from +Z to world forward direction
    rot_angle = -angle          ← rotation needed to bring it back to +Z
    """
    from scipy.spatial.transform import Rotation
    R             = Rotation.from_rotvec(global_orient_aa).as_matrix()  # [3,3]
    forward_world = R @ np.array([0., 0., 1.], dtype=np.float32)        # Kimodo +Z forward
    fx, fz        = float(forward_world[0]), float(forward_world[2])
    angle         = math.atan2(fx, fz)
    print(f"  [rotate p2] world forward: [{fx:.4f}, {fz:.4f}]  "
          f"→ rotate by {-math.degrees(angle):.2f}° to face +Z")
    return -angle


# ── run kimodo ────────────────────────────────────────────────────────────────

def run_kimodo(
    prompt:           str,
    constraints_json: Path,
    output_stem:      Path,
    model:            str   = "Kimodo-SMPLX-RP-v1",
    duration_sec:     float = 2.0,
    diffusion_steps:  int   = 100,
    num_samples:      int   = 1,
    seed:             int   = 42,
    gpu:              int   = 0,
) -> Path:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [
        "kimodo_gen", prompt,
        "--model",           model,
        "--duration",        str(duration_sec),
        "--constraints",     str(constraints_json),
        "--output",          str(output_stem),
        "--diffusion_steps", str(diffusion_steps),
        "--num_samples",     str(num_samples),
        "--seed",            str(seed),
    ]
    print(f"\n  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"  kimodo_gen exited with code {result.returncode}")
        sys.exit(result.returncode)
    out = Path(str(output_stem) + ".npz")
    if not out.exists():
        print(f"  output.npz not found: {out}")
        sys.exit(1)
    return out




# ── per-keyframe pipeline ─────────────────────────────────────────────────────

def _process_walk_phase(
    constraints_walk:  list,
    walk_prompt:       str,
    xz_offset:         np.ndarray,
    y_offset:          float,
    root_y_normalised: float,
    out_dir:           Path,
    vis_dir:           Path,
    args,
) -> tuple[Path, float]:
    """
    Run the Phase-1 walk for a single keyframe.

    Returns (walk_npz_world, rot_angle).  walk_npz_world is the de-normalised
    output containing the walk motion in world space.
    """
    print(f"\n  [walk] Normalising walk constraints ...")
    walk_norm, rot_angle = normalise_constraints(constraints_walk, xz_offset, y_offset)
    print(f"  [walk] rot_angle: {math.degrees(rot_angle):.2f}°")
    walk_norm = prepend_frame0(
        walk_norm,
        xz_start=np.zeros(2, dtype=np.float32),
        root_y=root_y_normalised,
    )

    walk_norm_path = out_dir / "constraints_walk_normalised.json"
    with open(walk_norm_path, "w") as f:
        json.dump(walk_norm, f, indent=2)
    print(f"  [walk] ✓ {walk_norm_path.name}")

    vis_dir = vis_dir / "walk"
    visualise_constraints_ply(
        constraints_world=constraints_walk,
        constraints_norm=walk_norm,
        out_dir=vis_dir,
        smpl_model_path=args.smpl_model,
        device=args.device,
    )

    walk_root2d = next(e for e in constraints_walk if e["type"] == "root2d")
    walk_frames = len(walk_root2d["frame_indices"])

    print(f"\n{'─'*60}")
    print(f"  Walk  ({walk_frames} frames)")
    print(f"{'─'*60}")
    walk_npz_norm = run_kimodo(
        prompt=walk_prompt,
        constraints_json=walk_norm_path,
        output_stem=out_dir / "output_walk_norm",
        model=args.kimodo_model,
        duration_sec=walk_frames / args.fps,
        diffusion_steps=args.diffusion_steps,
        num_samples=args.num_samples,
        seed=args.seed,
        gpu=args.gpu,
    )

    print(f"\n  [walk] De-normalising ...")
    denormalise_output(walk_npz_norm, xz_offset, y_offset, rot_angle)
    walk_npz_world = out_dir / "output_walk.npz"
    walk_npz_norm.rename(walk_npz_world)
    print(f"  [walk] ✓ output_walk.npz (world space)")

    return walk_npz_world, rot_angle


def _process_interaction_phase(
    constraints_interaction: list,
    interaction_prompt:      str,
    walk_npz_world:          Path,
    y_offset:                float,
    out_dir:                 Path,
    vis_dir:                 Path,
    args,
) -> tuple[Path, int]:
    """
    Run the Phase-2 interaction starting from the walk-end pose.

    Returns (interact_npz_world, tail_frames).
    """
    interact_fb = next(e for e in constraints_interaction if e["type"] == "fullbody")
    tail_frames = max(interact_fb["frame_indices"]) + 1

    print(f"\n  [interaction] Building constraints from walk-end pose ...")

    # Read final frame of walk
    walk_world_data    = dict(np.load(str(walk_npz_world)))
    last_global_orient = walk_world_data["global_orient"][-1]
    last_body_pose     = walk_world_data["body_pose"][-1]
    last_root_pos      = walk_world_data["trans"][-1]

    last_aa       = np.zeros((22, 3), dtype=np.float32)
    last_aa[0]    = last_global_orient
    last_aa[1:22] = last_body_pose.reshape(21, 3)

    interaction_joints = np.array(interact_fb["local_joints_rot"][-1], dtype=np.float32)
    interaction_root   = np.array(interact_fb["root_positions"][-1],   dtype=np.float32)

    p2_constraints = [{
        "type":             "fullbody",
        "frame_indices":    [0, tail_frames - 1],
        "local_joints_rot": [last_aa.tolist(), interaction_joints.tolist()],
        "root_positions":   [last_root_pos.tolist(), interaction_root.tolist()],
        "smooth_root_2d":   [
            [float(last_root_pos[0]), float(last_root_pos[2])],
            [float(interaction_root[0]), float(interaction_root[2])],
        ],
    }]

    p2_xz_offset = np.array([last_root_pos[0], last_root_pos[2]], dtype=np.float32)

    # rot_angle from walk-end direction
    trans_all = walk_world_data["trans"]
    p2_rot_angle = 0.0
    for i in range(1, min(10, len(trans_all))):
        prev_pos = trans_all[-(i + 1)] if i + 1 <= len(trans_all) else trans_all[0]
        dx = float(trans_all[-1][0] - prev_pos[0])
        dz = float(trans_all[-1][2] - prev_pos[2])
        if math.sqrt(dx*dx + dz*dz) > 1e-6:
            p2_rot_angle = -math.atan2(dx, dz)
            break

    print(f"  [interaction] p2_xz_offset={p2_xz_offset.round(3)}  "
          f"p2_rot_angle={math.degrees(p2_rot_angle):.2f}°")

    p2_norm, _ = normalise_constraints(
        p2_constraints, p2_xz_offset, y_offset, rot_angle=p2_rot_angle,
    )
    interact_norm_path = out_dir / "constraints_interaction_normalised.json"
    with open(interact_norm_path, "w") as f:
        json.dump(p2_norm, f, indent=2)
    print(f"  [interaction] ✓ {interact_norm_path.name}")

    vis_dir = vis_dir / "interaction"
    visualise_constraints_ply(
        constraints_world=p2_constraints,
        constraints_norm=p2_norm,
        out_dir=vis_dir,
        smpl_model_path=args.smpl_model,
        device=args.device,
    )

    print(f"\n{'─'*60}")
    print(f"  Interaction  ({tail_frames} frames)")
    print(f"{'─'*60}")
    interact_npz_norm = run_kimodo(
        prompt=interaction_prompt,
        constraints_json=interact_norm_path,
        output_stem=out_dir / "output_interaction_norm",
        model=args.kimodo_model,
        duration_sec=tail_frames / args.fps,
        diffusion_steps=args.diffusion_steps,
        num_samples=args.num_samples,
        seed=args.seed,
        gpu=args.gpu,
    )

    print(f"\n  [interaction] De-normalising ...")
    denormalise_output(interact_npz_norm, p2_xz_offset, y_offset, p2_rot_angle)
    interact_npz_world = out_dir / "output_interaction.npz"
    interact_npz_norm.rename(interact_npz_world)
    print(f"  [interaction] ✓ output_interaction.npz")

    return interact_npz_world, tail_frames


def _process_transition_phase(
    prev_motion_npz:    Path,    # previous KF's last segment npz (start of transition)
    walk_npz_world:     Path,    # this KF's already-generated walk npz (frame 0 = end of transition)
    transition_prompt:  str,
    transition_frames:  int,
    y_offset:           float,
    out_dir:            Path,
    vis_dir:            Path,
    args,
) -> Path:
    """
    Run a transition Kimodo segment between two keyframes.

    The walk for this keyframe has already been generated. We use:
      - frame 0 of the walk as the END target of the transition
      - last frame of the previous KF's motion as the START

    Both endpoints are now real generated SMPL-X poses, so we constrain BOTH
    fullbody endpoints. Kimodo only fills in the in-between motion.

    Returns transition_npz_world.
    """
    print(f"\n  [transition] Building constraints (prev-end → walk-frame-0) ...")

    # Start pose: last frame of previous keyframe's motion (world space)
    prev_data       = dict(np.load(str(prev_motion_npz)))
    start_orient    = prev_data["global_orient"][-1]
    start_body_pose = prev_data["body_pose"][-1]
    start_root_pos  = prev_data["trans"][-1]

    start_aa       = np.zeros((22, 3), dtype=np.float32)
    start_aa[0]    = start_orient
    start_aa[1:22] = start_body_pose.reshape(21, 3)

    # End pose: frame 0 of the already-generated walk (world space)
    walk_data    = dict(np.load(str(walk_npz_world)))
    end_orient   = walk_data["global_orient"][0]
    end_body     = walk_data["body_pose"][0]
    end_root_pos = walk_data["trans"][0]

    end_aa       = np.zeros((22, 3), dtype=np.float32)
    end_aa[0]    = end_orient
    end_aa[1:22] = end_body.reshape(21, 3)

    print(f"  [transition] start: {start_root_pos.round(3)}  →  "
          f"end: {end_root_pos.round(3)}")

    # Build constraints — fullbody at BOTH endpoints (no T-pose problem now,
    # since both are real generated poses), plus root2d trajectory hint.
    transition_constraints = [
        {
            "type":             "fullbody",
            "frame_indices":    [0, transition_frames - 1],
            "local_joints_rot": [start_aa.tolist(), end_aa.tolist()],
            "root_positions":   [start_root_pos.tolist(), end_root_pos.tolist()],
            "smooth_root_2d":   [
                [float(start_root_pos[0]), float(start_root_pos[2])],
                [float(end_root_pos[0]),   float(end_root_pos[2])],
            ],
        },
        {
            "type":          "root2d",
            "frame_indices": [0, transition_frames - 1],
            "smooth_root_2d": [
                [float(start_root_pos[0]), float(start_root_pos[2])],
                [float(end_root_pos[0]),   float(end_root_pos[2])],
            ],
        },
    ]

    # Normalise around the start pose
    t_xz_offset = np.array([start_root_pos[0], start_root_pos[2]], dtype=np.float32)
    t_rot_angle = float(start_orient[1])  # rough Y-rotation guess

    t_norm, _ = normalise_constraints(
        transition_constraints, t_xz_offset, y_offset, rot_angle=t_rot_angle,
    )

    norm_path = out_dir / "constraints_transition_normalised.json"
    with open(norm_path, "w") as f:
        json.dump(t_norm, f, indent=2)
    print(f"  [transition] ✓ {norm_path.name}")

    vis_dir = vis_dir / "transition"
    visualise_constraints_ply(
        constraints_world=transition_constraints,
        constraints_norm=t_norm,
        out_dir=vis_dir,
        smpl_model_path=args.smpl_model,
        device=args.device,
    )

    print(f"\n{'─'*60}")
    print(f"  Transition  ({transition_frames} frames)")
    print(f"{'─'*60}")
    npz_norm = run_kimodo(
        prompt=transition_prompt,
        constraints_json=norm_path,
        output_stem=out_dir / "output_transition_norm",
        model=args.kimodo_model,
        duration_sec=transition_frames / args.fps,
        diffusion_steps=args.diffusion_steps,
        num_samples=args.num_samples,
        seed=args.seed,
        gpu=args.gpu,
    )

    print(f"\n  [transition] De-normalising ...")
    denormalise_output(npz_norm, t_xz_offset, y_offset, t_rot_angle)
    npz_world = out_dir / "output_transition.npz"
    npz_norm.rename(npz_world)
    print(f"  [transition] ✓ output_transition.npz")
    return npz_world


def _stitch_npzs(npz_paths: list, output_path: Path) -> int:
    """Concatenate a list of .npz motion files frame-wise. Returns total frames."""
    if not npz_paths:
        return 0
    datas = [dict(np.load(str(p))) for p in npz_paths]
    keys  = set(datas[0].keys())
    for d in datas[1:]:
        keys &= set(d.keys())

    stitched = {}
    for k in keys:
        try:
            stitched[k] = np.concatenate([d[k] for d in datas], axis=0)
        except Exception:
            stitched[k] = datas[0][k]   # scalar / non-time data

    np.savez(str(output_path), **stitched)
    return stitched[next(iter(stitched))].shape[0] if stitched else 0


def _split_sentences(text: str) -> list:
    """Split text into sentences on . ! ? — drops empties, strips whitespace."""
    import re
    parts = re.split(r"[.!?]+", text)
    return [p.strip() for p in parts if p.strip()]


def _normalize_prompt(s: str) -> str:
    """Strip, ensure starts with 'A person'. Handles 'Person...' / 'A person...' /
    'a person...' without doubling the prefix."""
    s = s.strip().rstrip(",;")
    if not s:
        return s
    low = s.lower()
    if low.startswith("a person"):
        return s
    if low.startswith("person"):
        # "Person walks ..." → "A person walks ..."
        return "A " + s[0].lower() + s[1:]
    return "A person " + s[0].lower() + s[1:]


def _resolve_keyframe_prompts(
    raw_prompt_text:    str,
    kf_index:           int,    # 1-based — KF1 is the first keyframe
) -> tuple[str, str, str]:
    """
    Derive (transition_prompt, walk_prompt, interaction_prompt) for one keyframe
    by splitting the user's raw text.

    The raw text is split into sentences (one sentence per keyframe). For each
    sentence, splitting on " and " gives the phase chunks:

      First sentence  (KF1):       [walk, interaction]
      Other sentences (KF2..KFN):  [transition, walk, interaction]

    Examples
    --------
      Input: "A person walks forward and grabs the bag.
              Turns around and walk forward and grab the fridge handle."

      KF1 (sentence 1):
        walk        = "A person walks forward"
        interaction = "A person grabs the bag"
        transition  = ""  (unused)

      KF2 (sentence 2):
        transition  = "A person turns around"
        walk        = "A person walk forward"
        interaction = "A person grab the fridge handle"

    If a sentence has fewer than the expected chunks, the missing prompts are
    filled with sensible fallbacks ("A person walks", "A person stands up").
    """
    sentences = _split_sentences(raw_prompt_text)
    is_first  = (kf_index == 1)

    # Pick the sentence for this keyframe (1-based)
    if not sentences:
        return "", "A person walks forward", "A person interacts with the object"
    s = sentences[min(kf_index, len(sentences)) - 1]

    chunks = [c.strip() for c in s.split(" and ") if c.strip()]

    if is_first:
        # Expect [walk, interaction]
        walk_chunk        = chunks[0] if len(chunks) >= 1 else "walks forward"
        interaction_chunk = chunks[1] if len(chunks) >= 2 else walk_chunk
        transition_chunk  = ""   # not used
    else:
        # Expect [transition, walk, interaction]
        if len(chunks) >= 3:
            transition_chunk, walk_chunk, interaction_chunk = chunks[0], chunks[1], chunks[2]
        elif len(chunks) == 2:
            # Ambiguous: assume [transition+walk, interaction]
            transition_chunk = chunks[0]
            walk_chunk       = chunks[0]
            interaction_chunk = chunks[1]
        elif len(chunks) == 1:
            transition_chunk  = "stands up"
            walk_chunk        = "walks forward"
            interaction_chunk = chunks[0]
        else:
            transition_chunk = walk_chunk = interaction_chunk = "moves"

    walk_prompt        = _normalize_prompt(walk_chunk)
    interaction_prompt = _normalize_prompt(interaction_chunk)
    transition_prompt  = _normalize_prompt(transition_chunk) if transition_chunk else ""

    return transition_prompt, walk_prompt, interaction_prompt


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 5: constraints.json → dense motion via Kimodo (multi-keyframe)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root",     required=True)
    parser.add_argument("--image-name",      required=True)
    parser.add_argument("--prompt",          required=True,
                        help="Full action description, one sentence per keyframe. "
                             "Each sentence is split by ' and ' to produce phase prompts: "
                             "first sentence → [walk, interaction]; "
                             "subsequent sentences → [transition, walk, interaction]. "
                             "Example: 'A person walks forward and grabs the bag. "
                             "Turns around and walk forward and grab the fridge handle.'")
    parser.add_argument("--smpl-model",      default="deps/body_models")
    parser.add_argument("--fps",             type=int,   default=30)
    parser.add_argument("--diffusion-steps", type=int,   default=100)
    parser.add_argument("--num-samples",     type=int,   default=1)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--gpu",             type=int,   default=0)
    parser.add_argument("--device",          default="cuda")
    parser.add_argument("--kimodo-model",    default="Kimodo-SMPLX-RP-v1")
    parser.add_argument("--kimodo-ground-y", type=float, default=-0.3,
                        help="Kimodo ground plane Y")
    # parser.add_argument("--transition-frames", type=int, default=30,
    parser.add_argument("--transition-frames", type=int, default=45,
                        help="Frames for each inter-keyframe transition phase. "
                             "Only used when there are 2+ object keyframes.")
    parser.add_argument("--skip-if-exists",  action="store_true")
    args = parser.parse_args()

    stage_dir = Path(args.output_root).resolve() / args.image_name
    traj_dir  = stage_dir / "trajectory"
    floor_dir = stage_dir / "scene" / "floor"
    motion_root = stage_dir / "motion" / "world_space"
    motion_root.mkdir(parents=True, exist_ok=True)

    if args.skip_if_exists and (motion_root / "output.npz").exists():
        print("✓ output.npz exists — skipping.")
        return

    print(f"\n{'#'*60}")
    print(f"# Stage 5: constraints → dense motion (Kimodo)")
    print(f"{'#'*60}")
    print(f"  scene:  {args.image_name}")

    # ── Load keyframes.json (for prompts) ─────────────────────────────────────
    kf_json_path = stage_dir / "vlm_parser" / "keyframes.json"
    if not kf_json_path.exists():
        print(f"❌ keyframes.json not found: {kf_json_path}")
        sys.exit(1)
    with open(kf_json_path) as f:
        all_keyframes = json.load(f)
    object_keyframes = [kf for kf in all_keyframes if kf.get("contact_type") == "object"]
    if not object_keyframes:
        object_keyframes = [all_keyframes[-1]]

    # ── Load trajectory_summary.json (one entry per keyframe trajectory) ──────
    summary_path = traj_dir / "trajectory_summary.json"
    if not summary_path.exists():
        print(f"❌ trajectory_summary.json not found: {summary_path}")
        print(f"   Run run_trajectory_gen.py first.")
        sys.exit(1)
    with open(summary_path) as f:
        traj_summary = json.load(f)
    print(f"  Found {len(traj_summary)} trajectory segment(s).")

    # ── Resolve human_mesh_scale + floor Y in SMPL-X space ────────────────────
    from trajectory_planner import load_scene_constants
    constants = load_scene_constants(stage_dir, args.smpl_model)
    scale     = constants["human_mesh_scale"]
    print(f"  human_mesh_scale: {scale:.4f}")

    floor_plane_path = floor_dir / "floor_plane.json"
    if floor_plane_path.exists():
        with open(floor_plane_path) as f:
            fp = json.load(f)
        floor_normal_scene = np.array(fp["normal"], dtype=np.float32)
        floor_d_scene      = float(fp["d"])

        from world_align import load_T, is_identity, apply_T_plane
        T_s2w = load_T(stage_dir / "scene" / "world_align")
        if is_identity(T_s2w):
            print("  [world-align] no transform found — fitting in scene frame")
        floor_normal_scene, floor_d_scene = apply_T_plane(T_s2w, floor_normal_scene, floor_d_scene)

        n_s     = floor_normal_scene / (np.linalg.norm(floor_normal_scene) + 1e-8)
        p_scene = -floor_d_scene * n_s
        floor_y = float(-p_scene[1] / scale)
        print(f"  floor_y(smplx)={floor_y:.4f}")
    else:
        floor_y = 0.0
        print(f"  ⚠  floor_plane.json not found — using floor_y=0")

    y_offset = args.kimodo_ground_y - floor_y
    print(f"  kimodo_ground={args.kimodo_ground_y:.3f}  y_offset={y_offset:+.4f}")

    # ════════════════════════════════════════════════════════════════════════
    # Loop over keyframes
    # ════════════════════════════════════════════════════════════════════════
    all_npz_segments = []   # in chronological order, will be stitched at the end
    prev_motion_npz  = None # last segment's de-normalised npz (for chaining)

    for i, traj_entry in enumerate(traj_summary, start=1):
        kf_id   = traj_entry["keyframe_id"]
        kf_dict = next((k for k in object_keyframes if k.get("keyframe_id") == kf_id), None)
        if kf_dict is None:
            kf_dict = object_keyframes[i - 1] if i - 1 < len(object_keyframes) else {}

        kf_motion_dir = motion_root / f"keyframe_{kf_id:02d}"
        kf_motion_dir.mkdir(parents=True, exist_ok=True)
        # Per-keyframe vis dir: motion/world_space/vis/keyframe_<id>/{walk,interaction,transition}/
        kf_vis_dir = motion_root / "vis" / f"keyframe_{kf_id:02d}"
        kf_vis_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'═'*60}")
        print(f" KEYFRAME {i}/{len(traj_summary)}  KF{kf_id} "
              f"[{traj_entry.get('verb','')} {traj_entry.get('target_object','')}]")
        print(f" output → {kf_motion_dir}/")
        print(f"{'═'*60}")

        # Load this keyframe's walk + interaction constraints
        with open(traj_entry["walk"]) as f:
            constraints_walk = json.load(f)
        with open(traj_entry["interaction"]) as f:
            constraints_interaction = json.load(f)

        walk_root2d   = next(e for e in constraints_walk        if e["type"] == "root2d")
        interact_fb   = next(e for e in constraints_interaction if e["type"] == "fullbody")

        walk_frames = len(walk_root2d["frame_indices"])
        tail_frames = max(interact_fb["frame_indices"]) + 1
        print(f"  walk frames: {walk_frames}  interaction frames: {tail_frames}")

        # Resolve prompts for this keyframe by splitting --prompt by sentence + " and "
        is_first = (i == 1)
        transition_prompt, walk_prompt, interaction_prompt = _resolve_keyframe_prompts(
            raw_prompt_text=args.prompt,
            kf_index=i,
        )
        print(f"  walk prompt:        {walk_prompt}")
        print(f"  interaction prompt: {interaction_prompt}")
        if not is_first:
            print(f"  transition prompt:  {transition_prompt}")

        # ── Phase 1 — WALK ───────────────────────────────────────────────────
        # Run walk FIRST (even for KF2+) so we know the actual frame-0 pose
        # of the walk. The transition (KF2+) is generated AFTER the walk and
        # uses walk frame 0 as the constrained end pose, then is stitched
        # BEFORE the walk in the final output.
        xz_offset = np.array(walk_root2d["smooth_root_2d"][0], dtype=np.float32)
        rp_interaction    = np.array(interact_fb["root_positions"][1], dtype=np.float32)
        transl_norm       = rp_interaction.copy()
        transl_norm[0]   -= xz_offset[0]
        transl_norm[2]   -= xz_offset[1]
        root_y_normalised = float(transl_norm[1]) + y_offset

        walk_npz_world, _walk_rot = _process_walk_phase(
            constraints_walk=constraints_walk,
            walk_prompt=walk_prompt,
            xz_offset=xz_offset,
            y_offset=y_offset,
            root_y_normalised=root_y_normalised,
            out_dir=kf_motion_dir,
            vis_dir=kf_vis_dir,
            args=args,
        )

        # ── Phase 0 — TRANSITION (only for KF2+, runs AFTER walk) ────────────
        # Now that walk is generated, use its frame 0 as the transition's
        # end-frame fullbody constraint. The transition is inserted into
        # `all_npz_segments` BEFORE the walk so the stitched output preserves
        # the correct temporal order: prev → transition → walk → interaction.
        if not is_first and prev_motion_npz is not None:
            transition_npz = _process_transition_phase(
                prev_motion_npz=prev_motion_npz,
                walk_npz_world=walk_npz_world,
                transition_prompt=transition_prompt,
                transition_frames=args.transition_frames,
                y_offset=y_offset,
                out_dir=kf_motion_dir,
                vis_dir=kf_vis_dir,
                args=args,
            )
            all_npz_segments.append(transition_npz)   # appended BEFORE the walk

        # Walk segment goes after the (optional) transition in temporal order
        all_npz_segments.append(walk_npz_world)
        prev_motion_npz = walk_npz_world

        # ── Phase 2 — INTERACTION ─────────────────────────────────────────────
        interact_npz_world, _ = _process_interaction_phase(
            constraints_interaction=constraints_interaction,
            interaction_prompt=interaction_prompt,
            walk_npz_world=walk_npz_world,
            y_offset=y_offset,
            out_dir=kf_motion_dir,
            vis_dir=kf_vis_dir,
            args=args,
        )
        all_npz_segments.append(interact_npz_world)
        prev_motion_npz = interact_npz_world

    # ════════════════════════════════════════════════════════════════════════
    # STITCH all segments
    # ════════════════════════════════════════════════════════════════════════
    print(f"\n{'#'*60}")
    print(f"  Stitching {len(all_npz_segments)} segment(s) → output.npz")
    print(f"{'#'*60}")
    out_npz = motion_root / "output.npz"
    total_frames = _stitch_npzs(all_npz_segments, out_npz)
    print(f"  ✓ {total_frames} frames → {out_npz}")

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 5 complete  ({len(traj_summary)} keyframe(s), "
          f"{len(all_npz_segments)} segments, {total_frames} frames)")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()