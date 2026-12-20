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
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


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

MOTION_COLOR = (0.3, 0.5, 1.0, 1.0)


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


def load_scene_pointcloud(stage_dir: Path, image_name: str, max_points: int = 100_000):
    """
    Load MoGe scene point cloud from scene/moge/points.npy + colors.npy.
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

    # Remove invalid points (zeros or NaN)
    valid = np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 1e-6)
    pts, col = pts[valid], col[valid]

    # Subsample if needed
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), max_points, replace=False)
        pts, col = pts[idx], col[idx]

    # Normalize colors to [0, 1] if in [0, 255]
    if col.max() > 1.5:
        col = col / 255.0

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
    return p.parse_args()


def main():
    args      = parse_args()
    stage_dir = Path(args.output_root).resolve() / args.image_name
    world_dir = stage_dir / "motion" / "world_space"

    output_npz = world_dir / "output.npz"
    kf_npz     = world_dir / "keyframes.npz"

    for p in (output_npz, kf_npz):
        if not p.exists():
            print(f"  not found: {p}"); sys.exit(1)

    # SMPL-X layer
    model_path = Path(args.smpl_model)
    model_dir  = str(model_path.parent) if model_path.suffix == ".pkl" else str(model_path)
    C.update_conf({"smplx_models": model_dir, "export_dir": str(world_dir)})
    smpl_layer = SMPLLayer(model_type="smplx", gender="neutral")

    # Load motion + keyframes
    go_mot, bp_mot, tr_mot   = load_output_npz(output_npz)
    go_kf, bp_kf, tr_kf, fi = load_keyframes_npz(kf_npz)
    T = go_mot.shape[0]
    print(f"  motion: {T} frames   keyframes: {len(fi)} at {fi}")

    # Camera
    cam_pos    = [0.0, 2.5, 5.0]
    cam_target = [0.0, 0.8, 0.0]


    if args.with_scene:
        # ── Video: motion + keyframes + scene point cloud (optional) ──────────────
        pts, cols = load_scene_pointcloud(stage_dir, args.image_name)
        if pts is not None:
            # Compute human_mesh_scale: 1.70 / SMPL-X T-pose height
            import torch, smplx as _smplx
            _m = _smplx.create(model_dir, model_type="smplx", gender="neutral",
                               num_betas=10, batch_size=1, use_pca=False)
            with torch.no_grad():
                _v = _m(betas=torch.zeros(1,10), global_orient=torch.zeros(1,3),
                        body_pose=torch.zeros(1,63), transl=torch.zeros(1,3)).vertices[0]
            _h    = float(_v[:,1].max() - _v[:,1].min())
            scale = float(1.70 / _h)
            print(f"  human_mesh_scale: {scale:.4f}")

            pts_smplx    = to_smplx_coords(pts, scale)
            scene_center = pts_smplx.mean(axis=0)
            cam_pos_scene    = (scene_center + np.array([0.0, 1.0, 2.0])).tolist()
            cam_target_scene = scene_center.tolist()

            render([make_scene_pointcloud(pts_smplx, cols, T),
                    make_motion_seq(smpl_layer, go_mot, bp_mot, tr_mot),
                    *make_keyframe_seqs(smpl_layer, go_kf, bp_kf, tr_kf, fi, T)],
                   world_dir / "render_scene.mp4",
                   args.fps, args.width, args.height,
                   cam_pos, cam_target, world_dir)
        else:
            print("  ⚠  Scene point cloud not found — skipping render_scene.mp4")
    else:
        # ── Video: motion + keyframes ───────────────────────────────────────────
        render([make_motion_seq(smpl_layer, go_mot, bp_mot, tr_mot),
        *make_keyframe_seqs(smpl_layer, go_kf, bp_kf, tr_kf, fi, T)],
        world_dir / "render.mp4",
        args.fps, args.width, args.height, cam_pos, cam_target, world_dir)


if __name__ == "__main__":
    try:
        main()
    finally:
        if _xvfb_proc is not None:
            _xvfb_proc.terminate()
            print("  [xvfb] terminated")