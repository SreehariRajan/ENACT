"""
run_visualize_motion.py  —  Stage 6 visualization
──────────────────────────────────────────────────
Renders two videos:
  render.mp4           motion + keyframes only
  render_scene.mp4     motion + keyframes + 3D scene point cloud

Files expected:
  motion/world_space/output.npz       global_orient, body_pose, trans  [T, ...]
  motion/world_space/keyframes.npz    body_pose, global_orient, transl, frame_indices
  scene/moge/            points.npy [H,W,3]  colors.npy [H,W,3]

Output:
  motion/world_space/render.mp4
  motion/world_space/render_scene.mp4

Usage
  python run_visualize_motion.py \\
      --output-root outputs/demo \\
      --image-name  trial \\
      --smpl-model  deps/body_models \\
      [--fps 30] [--width 1280] [--height 720]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))


# ── SAM3D object replacement helper ──────────────────────────────────────────

def _load_sam3d_object_replacements(
    stage_dir: Path,
    image_name: str,
) -> "tuple[np.ndarray | None, list[np.ndarray]]":
    """
    Returns (exclusion_mask [H*W] bool | None, sam3d_chunks list of (pts [N,3], cols [N,3] float32) tuples).
    Reads keyframes.json to find object keyframes that have sam3d_object_pts.npy,
    then builds the exclusion mask from the existing lift-mask files.
    """
    kf_path = stage_dir / "vlm_parser" / "keyframes.json"
    if not kf_path.exists():
        return None, []
    with open(kf_path) as f:
        keyframes = json.load(f)

    moge_mask_path = stage_dir / "scene" / "moge" / "mask_with_edge.npy"
    exclusion_mask = None
    sam3d_chunks   = []

    for kf in keyframes:
        if kf.get("contact_type", "object") != "object":
            continue
        obj_name  = kf["target_object"]
        part_name = kf.get("target_part") or ""
        key       = f"{obj_name}_{part_name}".strip("_") if part_name else obj_name
        kf_id     = kf["keyframe_id"]
        verb      = kf["verb"]

        pts_file = (stage_dir / "human_fitting"
                    / f"keyframe_{kf_id:02d}_{verb}_{key}"
                    / "contacts" / "sam3d_object_pts.npy")
        if not pts_file.exists():
            continue

        valid_pts_path = stage_dir / "objects" / key / "lifted_3d" / "valid_points.npy"
        if valid_pts_path.exists():
            obj_mask = np.load(str(valid_pts_path)).flatten().astype(bool)
            if moge_mask_path.exists():
                moge_mask = np.load(str(moge_mask_path)).flatten().astype(bool)
                if moge_mask.shape[0] == obj_mask.shape[0]:
                    obj_mask = obj_mask & moge_mask
            exclusion_mask = obj_mask if exclusion_mask is None else (exclusion_mask | obj_mask)
            print(f"  [sam3d] will exclude {int(obj_mask.sum()):,} MoGe pts for '{key}'")
        else:
            print(f"  ⚠  [sam3d] valid_points.npy not found for '{key}' — skipping exclusion")

        chunk = np.load(str(pts_file)).astype(np.float32)
        # Read vertex colors from mesh_scene.obj via open3d — same principle as
        # render_mesh_with_intrinsics() in run_sam3d_align.py. open3d loads the
        # .mtl + texture and bakes them into vertex_colors on the mesh.
        mesh_obj_path = stage_dir / "objects" / key / "sam3d" / "mesh_scene.obj"
        chunk_col = None
        if mesh_obj_path.exists():
            try:
                import open3d as o3d
                o3d_mesh = o3d.io.read_triangle_mesh(str(mesh_obj_path))
                if o3d_mesh.has_vertex_colors():
                    chunk_col = np.asarray(o3d_mesh.vertex_colors, dtype=np.float32)  # [N,3] in [0,1]
            except Exception as e:
                print(f"  ⚠  [sam3d] could not read mesh colors: {e}")
        if chunk_col is None or len(chunk_col) != len(chunk):
            chunk_col = np.tile([1.0, 0.55, 0.1], (len(chunk), 1)).astype(np.float32)  # orange fallback
            print(f"  [sam3d] +{len(chunk):,} SAM3D pts (orange fallback)")
        else:
            # chunk_col = (chunk_col * 255).clip(0, 255).astype(np.uint8)
            print(f"  [sam3d] +{len(chunk):,} SAM3D pts (mesh_scene.obj colors)")
        sam3d_chunks.append((chunk, chunk_col))

    return exclusion_mask, sam3d_chunks

# ── Xvfb ─────────────────────────────────────────────────────────────────────

def ensure_display():
    if os.environ.get("DISPLAY"):
        return None
    if not shutil.which("Xvfb"):
        print("WARNING: Xvfb not found — install with: sudo apt-get install xvfb")
        return None
    display = ":99"
    proc = subprocess.Popen(
        ["Xvfb", display, "-screen", "0", "1280x720x24"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)
    os.environ["DISPLAY"] = display
    print(f"  [xvfb] Started on {display}  (pid={proc.pid})")
    return proc


_xvfb_proc = ensure_display()   # before any GL imports


from aitviewer.configuration import CONFIG as C
from aitviewer.headless import HeadlessRenderer
from aitviewer.models.smpl import SMPLLayer
from aitviewer.renderables.smpl import SMPLSequence
from aitviewer.renderables.point_clouds import PointClouds


# ── colours ───────────────────────────────────────────────────────────────────

MOTION_COLOR   = (0.3, 0.5, 1.0, 1.0)
INTERACT_COLOR = (1.0, 0.85, 0.1, 0.7)   # yellow — interaction keyframe


def kf_color(i, n):
    t = i / max(n - 1, 1)
    return (1.0 - 0.5*t, 0.6 - 0.6*t, 0.6 - 0.6*t, 0.6 + 0.15*t)


# ── loaders ───────────────────────────────────────────────────────────────────

def load_output_npz(path: Path):
    d = np.load(str(path), allow_pickle=True)
    return (
        d["global_orient"].astype(np.float32),
        d["body_pose"].astype(np.float32),
        d["trans"].astype(np.float32),
    )


def load_keyframes_npz(path: Path):
    d             = np.load(str(path), allow_pickle=True)
    global_orient = d["global_orient"].astype(np.float32)
    body_pose     = d["body_pose"].astype(np.float32)
    transl        = d["transl"].astype(np.float32)
    frame_indices = d["frame_indices"].tolist()
    return global_orient, body_pose, transl, frame_indices


def load_constraints(path: Path) -> "dict | None":
    """
    Load interaction pose + trajectory from a single constraints.json.
    Returns dict with global_orient, body_pose, transl, frame_indices,
    waypoints_xz [T,2], root_y float — or None if not found.
    """
    if not path.exists():
        print(f"  ⚠  constraints not found: {path}")
        return None
    with open(path) as f:
        c = json.load(f)
    fb  = next((e for e in c if e["type"] == "fullbody"), None)
    r2d = next((e for e in c if e["type"] == "root2d"),   None)
    if fb is None:
        return None
    jr   = np.array(fb["local_joints_rot"], dtype=np.float32)  # [K,22,3]
    rp   = np.array(fb["root_positions"],   dtype=np.float32)  # [K,3]
    fi   = fb["frame_indices"]
    K    = len(fi)
    go   = jr[:, 0, :]
    bp   = jr[:, 1:22, :].reshape(K, 63)
    root_y = float(rp[:, 1].mean())
    wp_xz  = np.array(r2d["smooth_root_2d"], dtype=np.float32) if r2d else None
    heading_xz  = np.array(r2d["global_root_heading"], dtype=np.float32) if (r2d and "global_root_heading" in r2d) else None
    print(f"  constraints: {K} pose(s) at frames {fi}  root_y={root_y:.3f}")
    if wp_xz is not None:
        print(f"  trajectory:  {len(wp_xz)} waypoints")
    return {"global_orient": go, "body_pose": bp, "transl": rp,
            "frame_indices": fi, "waypoints_xz": wp_xz, "root_y": root_y,
            "heading_xz": heading_xz}


def load_all_constraints(stage_dir: Path) -> list:
    """
    Load constraints from every keyframe trajectory segment.

    Stage 4 multi-keyframe layout:
        trajectory/trajectory_summary.json
        trajectory/keyframe_01/constraints.json
        trajectory/keyframe_02/constraints.json
        ...

    Falls back to the legacy single-file layout if trajectory_summary.json
    is missing.

    Each returned dict additionally has a "frame_offset" — the number of frames
    that came BEFORE this segment in the stitched output.npz, so per-keyframe
    `frame_indices` can be remapped to global stitched-frame indices.
    """
    traj_dir = stage_dir / "trajectory"
    summary  = traj_dir / "trajectory_summary.json"

    out = []
    if summary.exists():
        with open(summary) as f:
            entries = json.load(f)
        print(f"  Found trajectory_summary.json with {len(entries)} segment(s).")

        # The frame offset for each KF in the stitched output.npz depends on
        # the order of segments produced by Stage 5:
        #   KF1: walk + interaction
        #   KF2+: transition + walk + interaction
        # Each per-KF constraints.json reports interaction frame indices that
        # are local to (walk+interaction). We add the cumulative count of
        # frames that came before to convert to stitched-frame indices.
        cum_frames = 0
        for i, e in enumerate(entries):
            con_path = traj_dir / f"keyframe_{e['keyframe_id']:02d}" / "constraints.json"
            if not con_path.exists():
                con_path = Path(e.get("constraints", ""))
            con = load_constraints(con_path)
            if con is None:
                continue
            con["keyframe_id"]  = e["keyframe_id"]
            con["frame_offset"] = cum_frames
            out.append(con)
            # advance cum_frames by walk+interaction; transition prepended for KF2+
            walk_n        = e.get("walk_frames",        0)
            interact_n    = e.get("interaction_frames", 0)
            cum_frames += walk_n + interact_n
            # If next KF has a transition phase, it adds frames BEFORE its walk.
            # Account for transition frames (default 30) so the next KF's
            # frame_offset correctly skips over them.
            # (We don't know the exact transition_frames from summary, so use
            # default of 30. If you used --transition-frames=N, override here.)
            if i + 1 < len(entries):
                cum_frames += 30  # default transition_frames in run_constraints_to_motion.py
        return out

    # Legacy: single constraints.json
    legacy = traj_dir / "constraints.json"
    if legacy.exists():
        print(f"  Using legacy single-keyframe constraints.json")
        con = load_constraints(legacy)
        if con is not None:
            con["keyframe_id"]  = 1
            con["frame_offset"] = 0
            out.append(con)
    return out


def make_trajectory_pointcloud(
    waypoints_xz: np.ndarray,
    root_y: float,
    interaction_frame: int,
    T_total: int,
    heading: np.ndarray = None   # [T, 2]
) -> PointClouds:
    """
    Trajectory path as a static coloured point cloud (SMPL-X XZ + fixed Y).
    Color: green=start, cyan→blue=approach, yellow=interaction.
    """
    T   = min(len(waypoints_xz), interaction_frame + 1)
    xz  = waypoints_xz[:T]
    pts = np.column_stack([
        xz[:, 0],
        np.full(T, root_y, dtype=np.float32),
        xz[:, 1],
    ]).astype(np.float32)   # [T, 3]
    
    heading = None
    arrow_pts = []
    arrow_cols = []

    if heading is not None:
        scale = 0.5
        head_scale = 0.2

        for i in range(0, T, 5):
            x, z = xz[i]
            y = root_y

            dx, dz = heading[i]

            start = np.array([x, y, z])
            end   = np.array([x + dx * scale, y, z + dz * scale])

            # main line (trail)
            for t in np.linspace(0, 1, 5):
                px = x + dx * scale * t
                pz = z + dz * scale * t
                arrow_pts.append([px, y, pz])
                arrow_cols.append([1.0, 0.0, 0.0, 1.0])

            # arrow head (triangle-ish)
            perp = np.array([-dz, dx])  # perpendicular

            left  = end + np.array([perp[0]*head_scale, 0, perp[1]*head_scale])
            right = end - np.array([perp[0]*head_scale, 0, perp[1]*head_scale])

            arrow_pts += [end, left, end, right]
            arrow_cols += [[1,0,0,1]] * 4

    cols = np.zeros((T, 3), dtype=np.float32)
    for i in range(T):
        if i == 0:
            cols[i] = [0.2, 1.0, 0.3]                   # green = start
        elif i == T - 1:
            cols[i] = [1.0, 0.85, 0.1]                  # yellow = interaction
        else:
            t = i / max(T - 2, 1)
            cols[i] = [0.15 + 0.25*t, 0.85 - 0.25*t, 1.0 - 0.15*t]  # cyan→blue

    
    alpha   = np.ones((T, 1), dtype=np.float32)
    rgba    = np.concatenate([cols, alpha], axis=-1)          # [T, 4]
    
    if heading is not None:
        arrow_pts  = np.array(arrow_pts, dtype=np.float32)
        arrow_cols = np.array(arrow_cols, dtype=np.float32)

        pts  = np.concatenate([pts, arrow_pts], axis=0)
        rgba = np.concatenate([rgba, arrow_cols], axis=0)
        
    pts_seq = np.tile(pts[np.newaxis],  (T_total, 1, 1))      # [T_total, T, 3]
    col_seq = np.tile(rgba[np.newaxis], (T_total, 1, 1))      # [T_total, T, 4]
    return PointClouds(points=pts_seq, colors=col_seq,
                       name="Trajectory", point_size=8)
    
    
# def make_trajectory_pointcloud(waypoints_xz: np.ndarray, root_y: float,
#                                 interaction_frame: int, T_total: int) -> PointClouds:
#     """
#     Trajectory path as a static coloured point cloud (SMPL-X XZ + fixed Y).
#     Color: green=start, cyan→blue=approach, yellow=interaction.
#     """
#     T   = min(len(waypoints_xz), interaction_frame + 1)
#     xz  = waypoints_xz[:T]
#     pts = np.column_stack([
#         xz[:, 0],
#         np.full(T, root_y, dtype=np.float32),
#         xz[:, 1],
#     ]).astype(np.float32)   # [T, 3]

#     cols = np.zeros((T, 3), dtype=np.float32)
#     for i in range(T):
#         if i == 0:
#             cols[i] = [0.2, 1.0, 0.3]                   # green = start
#         elif i == T - 1:
#             cols[i] = [1.0, 0.85, 0.1]                  # yellow = interaction
#         else:
#             t = i / max(T - 2, 1)
#             cols[i] = [0.15 + 0.25*t, 0.85 - 0.25*t, 1.0 - 0.15*t]  # cyan→blue

#     alpha   = np.ones((T, 1), dtype=np.float32)
#     rgba    = np.concatenate([cols, alpha], axis=-1)          # [T, 4]
#     pts_seq = np.tile(pts[np.newaxis],  (T_total, 1, 1))      # [T_total, T, 3]
#     col_seq = np.tile(rgba[np.newaxis], (T_total, 1, 1))      # [T_total, T, 4]
#     return PointClouds(points=pts_seq, colors=col_seq,
#                        name="Trajectory", point_size=8)


def make_interaction_seqs(smpl_layer, global_orient, body_pose, transl,
                           frame_indices, T_total):
    """Interaction keyframe static overlay (yellow). Skips prepended frame-0."""
    seqs = []
    for i, fi in enumerate(frame_indices):
        if fi == 0 and len(frame_indices) > 1:
            continue
        seq = SMPLSequence(
            poses_body = np.tile(body_pose[i:i+1],     (T_total, 1)),
            smpl_layer = smpl_layer,
            poses_root = np.tile(global_orient[i:i+1], (T_total, 1)),
            trans      = np.tile(transl[i:i+1],        (T_total, 1)),
            color      = INTERACT_COLOR,
            name       = f"Interaction [frame={fi}]",
            z_up       = False,
        )
        seqs.append(seq)
        print(f"    Interaction  frame={fi}  color=yellow")
    return seqs


def load_scene_pointcloud(stage_dir: Path, image_name: str, max_points: int = 100_000,
                          use_sam3d_object: bool = False):
    """
    Load MoGe scene point cloud from scene/moge/points.npy + colors.npy.
    If any keyframe was fitted with --contact-object-source=sam3d, the MoGe object
    pts are removed and the SAM3D mesh vertices are added instead (orange), so the
    visualisation reflects the actual surface used during contact fitting.
    Subsamples to max_points for rendering performance.
    Returns (points [N,3], colors [N,3]) or None if not found.
    """
    moge_dir = stage_dir / "scene" / "moge"
    pts_path = moge_dir / "points.npy"
    col_path = moge_dir / "colors.npy"

    if not pts_path.exists():
        print(f"  ⚠  scene point cloud not found: {pts_path}")
        return None, None

    pts = np.load(str(pts_path)).reshape(-1, 3).astype(np.float32)  # [H*W, 3]
    col = np.load(str(col_path)).reshape(-1, 3).astype(np.float32)  # [H*W, 3]

    valid = np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 1e-6)

    # Exclude MoGe object pts and add SAM3D verts when --use-sam3d-object.
    # The exclusion mask comes from the existing lift-mask files via the helper.
    exclusion_mask, sam3d_chunks_data = (
        _load_sam3d_object_replacements(stage_dir, image_name)
        if use_sam3d_object else (None, [])
    )
    if exclusion_mask is not None:
        if exclusion_mask.shape[0] == valid.shape[0]:
            valid = valid & ~exclusion_mask
        else:
            print(f"  ⚠  exclusion mask shape mismatch — skipping object exclusion")

    pts, col = pts[valid], col[valid]

    # Normalize colors to [0, 1] if in [0, 255]
    if col.max() > 1.5:
        col = col / 255.0

    # Append SAM3D pts after colour normalisation
    for chunk, chunk_col in sam3d_chunks_data:
        pts = np.concatenate([pts, chunk], axis=0)
        col = np.concatenate([col, chunk_col], axis=0)

    # Subsample if needed
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), max_points, replace=False)
        pts, col = pts[idx], col[idx]

    print(f"  scene point cloud: {len(pts):,} points")
    return pts, col


def to_smplx_coords(pts: np.ndarray, scale: float) -> np.ndarray:
    """
    Convert scene points → SMPL-X/motion space.
    Inverse of contact_fitter._to_scene_coords:
      _to_scene_coords: v = verts * scale; v[:,1] *= -1; v[:,2] *= -1
      inverse:          flip Y, flip Z, divide by scale
    """
    pts = pts.copy()
    pts[:, 1] *= -1
    pts[:, 2] *= -1
    pts /= scale
    return pts



def make_motion_seq(smpl_layer, global_orient, body_pose, trans):
    return SMPLSequence(
        poses_body = body_pose,
        smpl_layer = smpl_layer,
        poses_root = global_orient,
        trans      = trans,
        color      = MOTION_COLOR,
        name       = "Motion",
        z_up       = False,
    )


def make_keyframe_seqs(smpl_layer, global_orient, body_pose, transl,
                       frame_indices, T_total):
    seqs = []
    n    = len(frame_indices)
    for i, fi in enumerate(frame_indices):
        col = kf_color(i, n)
        seq = SMPLSequence(
            poses_body = np.tile(body_pose[i:i+1],     (T_total, 1)),
            smpl_layer = smpl_layer,
            poses_root = np.tile(global_orient[i:i+1], (T_total, 1)),
            trans      = np.tile(transl[i:i+1],        (T_total, 1)),
            color      = col,
            name       = f"Keyframe {i+1} [frame={fi}]",
            z_up       = False,
        )
        seqs.append(seq)
        print(f"    KF {i+1:02d}  frame={fi}  color={tuple(round(c,2) for c in col)}")
    return seqs


def make_scene_pointcloud(pts, cols, T_total):
    """Static scene point cloud tiled to T_total frames."""
    # PointClouds expects [T, N, 3] — tile single frame
    pts_seq = np.tile(pts[np.newaxis], (T_total, 1, 1))   # [T, N, 3]
    # PointClouds expects RGBA [T, N, 4]
    alpha   = np.ones((*cols.shape[:-1], 1), dtype=np.float32)
    rgba    = np.concatenate([cols, alpha], axis=-1)       # [N, 4]
    col_seq = np.tile(rgba[np.newaxis], (T_total, 1, 1))   # [T, N, 4]
    return PointClouds(
        points = pts_seq,
        colors = col_seq,
        name   = "Scene",
        point_size = 2,
    )


# ── render helper ─────────────────────────────────────────────────────────────

def render(renderables, out_path: Path, fps: int, width: int, height: int,
           cam_pos, cam_target, export_dir: Path):
    C.update_conf({"export_dir": str(export_dir)})
    v = HeadlessRenderer(size=(width, height))
    v.playback_fps = fps
    v.scene.camera.position = np.array(cam_pos)
    v.scene.camera.target   = np.array(cam_target)
    v.scene.add(*renderables)
    print(f"  Rendering → {out_path} ...")
    v.save_video(video_dir=str(out_path), output_fps=fps)
    print(f"  Saved: {out_path}")


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output-root", required=True)
    p.add_argument("--image-name",  required=True)
    p.add_argument("--smpl-model",  default="deps/body_models")
    p.add_argument("--fps",         type=int, default=30)
    p.add_argument("--width",       type=int, default=1280)
    p.add_argument("--height",      type=int, default=720)
    p.add_argument("--with-scene",  action="store_true",
                   help="Also render render_scene.mp4 with 3D scene point cloud")
    p.add_argument("--use-sam3d-object", action="store_true",
                   help="Replace MoGe object pts with SAM3D mesh vertices "
                        "(orange) for keyframes fitted with --contact-object-source=sam3d.")
    return p.parse_args()


def main():
    args      = parse_args()
    stage_dir = Path(args.output_root).resolve() / args.image_name
    world_dir = stage_dir / "motion" / "world_space"

    output_npz = world_dir / "output.npz"
    kf_npz     = world_dir / "keyframes.npz"

    if not output_npz.exists():
        print(f"  not found: {output_npz}"); sys.exit(1)

    # SMPL-X layer
    model_path = Path(args.smpl_model)
    model_dir  = str(model_path.parent) if model_path.suffix == ".pkl" else str(model_path)
    C.update_conf({"smplx_models": model_dir, "export_dir": str(world_dir)})
    smpl_layer = SMPLLayer(model_type="smplx", gender="neutral")

    # Load motion
    go_mot, bp_mot, tr_mot = load_output_npz(output_npz)
    T = go_mot.shape[0]

    # Load keyframes (legacy) if available
    go_kf, bp_kf, tr_kf, fi = None, None, None, []
    if kf_npz.exists():
        go_kf, bp_kf, tr_kf, fi = load_keyframes_npz(kf_npz)
        print(f"  motion: {T} frames   keyframes: {len(fi)} at {fi}")
    else:
        print(f"  motion: {T} frames   (no keyframes.npz)")

    # Load constraints from every keyframe trajectory segment.
    # Stage 4 writes one constraints.json per keyframe (under
    # trajectory/keyframe_<id>/), and trajectory_summary.json lists them all.
    # Stage 5 stitches Kimodo outputs into one output.npz; the interaction-pose
    # frame indices in each per-KF constraints.json are LOCAL to that segment,
    # so we shift them by the cumulative frame offset of preceding segments.
    all_constraints = load_all_constraints(stage_dir)

    # Build extra renderables — one set of overlays per keyframe segment.
    extra = []
    for con_data in all_constraints:
        # Shift this segment's frame indices to global stitched-frame indices
        offset           = int(con_data.get("frame_offset", 0))
        local_fi         = con_data["frame_indices"]
        # The interaction pose lives at the end of (walk + interaction) within
        # this segment. Stage 5 stitches walk before interaction, so the local
        # frame idx remains the offset into walk+interaction.
        global_fi        = [offset + int(f) for f in local_fi]

        # Interaction keyframe overlay
        extra += make_interaction_seqs(
            smpl_layer,
            con_data["global_orient"], con_data["body_pose"], con_data["transl"],
            global_fi, T,
        )

        # Trajectory path — XZ from constraints, Y from root_positions
        if con_data["waypoints_xz"] is not None:
            interact_fi = next(
                (f for f in global_fi if f != offset),
                global_fi[-1],
            )
            extra.append(make_trajectory_pointcloud(
                con_data["waypoints_xz"],
                con_data["root_y"],
                interact_fi, T,
                heading=con_data.get("heading_xz", None),
            ))

    # Camera
    cam_pos    = [0.0, 2.5, 5.0]
    cam_target = [0.0, 0.8, 0.0]
    
    from world_align import load_T, is_identity, apply_T_points, apply_T_plane
    T_s2w = load_T(stage_dir / "scene" / "world_align")
    if is_identity(T_s2w):
        print("  [world-align] no transform found — fitting in scene frame")

    if args.with_scene:
        # ── Video: motion + interaction + trajectory + scene point cloud ───────
        pts, cols = load_scene_pointcloud(stage_dir, args.image_name,
                                          use_sam3d_object=args.use_sam3d_object)
        pts   = apply_T_points(T_s2w, pts)
        
        if pts is not None:
            from trajectory_planner import load_scene_constants
            constants = load_scene_constants(stage_dir, model_dir)
            scale     = constants["human_mesh_scale"]
            print(f"  human_mesh_scale: {scale:.4f}")

            pts_smplx    = to_smplx_coords(pts, scale)
            scene_center = pts_smplx.mean(axis=0)
            cam_pos_scene    = (scene_center + np.array([0.0, 1.0, 2.0])).tolist()
            cam_target_scene = scene_center.tolist()

            kf_seqs = make_keyframe_seqs(smpl_layer, go_kf, bp_kf, tr_kf, fi, T)                       if go_kf is not None else []

            render([make_scene_pointcloud(pts_smplx, cols, T),
                    make_motion_seq(smpl_layer, go_mot, bp_mot, tr_mot),
                    *kf_seqs, *extra],
                   world_dir / "render_scene.mp4",
                   args.fps, args.width, args.height,
                   cam_pos, cam_target, world_dir)
        else:
            print("  ⚠  Scene point cloud not found — skipping render_scene.mp4")
    else:
        # ── Video: motion + interaction + trajectory ───────────────────────────
        kf_seqs = make_keyframe_seqs(smpl_layer, go_kf, bp_kf, tr_kf, fi, T)                   if go_kf is not None else []
        render([make_motion_seq(smpl_layer, go_mot, bp_mot, tr_mot),
                *kf_seqs, *extra],
               world_dir / "render.mp4",
               args.fps, args.width, args.height, cam_pos, cam_target, world_dir)


if __name__ == "__main__":
    try:
        main()
    finally:
        if _xvfb_proc is not None:
            _xvfb_proc.terminate()
            print("  [xvfb] terminated")