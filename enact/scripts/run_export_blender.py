#!/usr/bin/env python3
"""
Export ENACT visualization data for Blender rendering.
=============================================================
Exports scene, motion sequence, keyframe poses, trajectory, and affordance
maps as standard mesh/point-cloud files that Blender can import.

Output layout
-------------
  <export_dir>/
    scene.ply                    — scene point cloud (coloured)
    motion/
      frame_0000.obj             — SMPL-X mesh per frame
      frame_0001.obj
      ...
    keyframes/
      kf_01.obj                  — interaction pose mesh (one per keyframe)
      kf_02.obj
      ...
    trajectory/
      trajectory_kf01.ply        — trajectory point cloud per keyframe
      ...
    affordance/
      affordance_kf01.ply        — affordance heatmap per keyframe
      ...
    metadata.json                — frame count, FPS, scale, keyframe info

Blender workflow
----------------
  1. File → Import → PLY for scene, trajectory, affordance
  2. File → Import → OBJ for keyframes (static poses)
  3. For motion animation, use the included Blender Python script
     (import_motion.py) which loads all frame OBJs as a shape-key animation
     or mesh sequence.

Usage
-----
    python run_export_blender.py \\
        --output-root outputs/demo \\
        --image-name  trial \\
        --smpl-model  deps/body_models \\
        --export-dir  outputs/demo/trial/blender_export

    # Export every Nth frame only (faster, less disk)
    python run_export_blender.py ... --frame-step 3

    # Skip scene/affordance to save time
    python run_export_blender.py ... --no-scene --no-affordance
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

# Reuse helpers from the interactive visualizer
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))
sys.path.insert(0, str(project_root / "enact" / "scripts"))

from run_visualize_interactive import (
    get_smplx_verts_faces,
    get_human_mesh_scale,
    to_smplx_coords,
    load_constraints,
    load_affordance_maps,
    load_scene,
    load_motion,
)


def export_mesh_obj(verts: np.ndarray, faces: np.ndarray, path: Path,
                    vertex_colors: np.ndarray = None):
    """Save a triangle mesh as OBJ (or PLY if colors needed)."""
    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
    if vertex_colors is not None:
        mesh.visual.vertex_colors = vertex_colors
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(path))


def export_pointcloud_ply(pts: np.ndarray, colors: np.ndarray, path: Path,
                          point_size: float = 0.01):
    """Save coloured point cloud as PLY."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if colors.dtype == np.float32 or colors.dtype == np.float64:
        colors = (colors * 255).clip(0, 255).astype(np.uint8)
    if colors.shape[1] == 3:
        colors = np.column_stack([colors, np.full(len(colors), 255, dtype=np.uint8)])
    pc = trimesh.PointCloud(vertices=pts, colors=colors)
    pc.export(str(path))


def main():
    parser = argparse.ArgumentParser(
        description="Export ENACT data for Blender rendering",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root",   required=True)
    parser.add_argument("--image-name",    required=True)
    parser.add_argument("--smpl-model",    default="deps/body_models")
    parser.add_argument("--export-dir",    default=None,
                        help="Output directory. Default: <stage_dir>/blender_export")
    parser.add_argument("--device",        default="cuda")
    parser.add_argument("--fps",           type=int, default=30)
    parser.add_argument("--frame-step",    type=int, default=1,
                        help="Export every Nth frame (1=all, 3=every 3rd)")
    parser.add_argument("--max-scene-pts", type=int, default=500000)
    parser.add_argument("--phase",         default="all",
                        choices=["all", "walk", "interaction", "transition"])
    parser.add_argument("--keyframe",      type=int, default=None)
    parser.add_argument("--no-scene",      action="store_true", help="Skip scene export")
    parser.add_argument("--no-affordance", action="store_true", help="Skip affordance export")
    parser.add_argument("--no-motion",     action="store_true", help="Skip per-frame motion export")
    parser.add_argument("--use-sam3d-object", action="store_true")
    parser.add_argument("--show-affordance",  action="store_true")

    args = parser.parse_args()

    stage_dir = Path(args.output_root).resolve() / args.image_name
    world_dir = stage_dir / "motion" / "world_space"
    export_dir = Path(args.export_dir) if args.export_dir else stage_dir / "blender_export"
    export_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"# Blender Export")
    print(f"{'#'*60}")
    print(f"  Scene:      {args.image_name}")
    print(f"  Export to:  {export_dir}")
    print(f"{'#'*60}\n")

    # ── Load scale ────────────────────────────────────────────────────────────
    scale = get_human_mesh_scale(args.smpl_model, stage_dir=stage_dir,
                                 device=args.device)
    print(f"  human_mesh_scale: {scale:.4f}")

    # ── Load motion ───────────────────────────────────────────────────────────
    if not (world_dir / "output.npz").exists():
        print(f"❌ output.npz not found at {world_dir}")
        sys.exit(1)

    go, bp, tr = load_motion(world_dir, args.phase, keyframe_id=args.keyframe)
    T = len(go)
    print(f"  Motion: {T} frames (phase={args.phase})")

    # ── Export motion as SMPL-X NPZ (for Blender SMPL-X addon) ────────────
    # The SMPL-X Blender addon directly loads NPZ with:
    #   global_orient [T, 3], body_pose [T, 63], transl [T, 3], betas [T, 10]
    if not args.no_motion:
        motion_dir = export_dir / "motion"
        motion_dir.mkdir(parents=True, exist_ok=True)

        if args.frame_step > 1:
            idx = list(range(0, T, args.frame_step))
            go_out, bp_out, tr_out = go[idx], bp[idx], tr[idx]
            print(f"\n  Exporting motion: {len(idx)} frames (step={args.frame_step}) ...")
        else:
            go_out, bp_out, tr_out = go, bp, tr
            print(f"\n  Exporting motion: {T} frames ...")

        T_out = len(go_out)
        motion_npz = motion_dir / "motion.npz"
        pose165 = np.zeros((bp_out.shape[0], 165))
        pose165[:, :3] = go_out
        pose165[:, 3:66] = bp_out[:, :63]
        print("trout:",tr_out.shape)
        np.savez(
            str(motion_npz),
            poses     = pose165,                                    # [T, 63]
            trans       = tr_out,                                    # [T, 3]
            betas         = np.zeros(300),   # [T, 10]
            model='smplx2020',
            gender='neutral',
            mocap_frame_rate = args.fps / args.frame_step,
        )
        print(f"  ✓ Motion NPZ → {motion_npz}  ({T_out} frames)")

    # ── Export keyframe poses as individual single-frame NPZ ──────────────
    con_data_list = load_constraints(stage_dir)
    KF_COLORS = [
        [255, 217, 25],    # KF1: yellow
        [255, 100, 50],    # KF2: orange-red
        [50,  220, 100],   # KF3: green
        [180, 80,  255],   # KF4: purple
        [50,  200, 255],   # KF5: cyan
        [255, 80,  180],   # KF6: pink
    ]
    if con_data_list:
        kf_dir = export_dir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n  Exporting {len(con_data_list)} keyframe pose(s) as NPZ ...")
        for ci, con_data in enumerate(con_data_list, 1):
            kf_id = con_data.get("keyframe_id", ci)
            kf_color = KF_COLORS[(ci - 1) % len(KF_COLORS)]
            for i, fi in enumerate(con_data["frame_indices"]):
                if fi == 0 and len(con_data["frame_indices"]) > 1:
                    continue
                kf_npz = kf_dir / f"kf_{kf_id:02d}.npz"
                np.savez(
                    str(kf_npz),
                    global_orient = con_data["global_orient"][i:i+1],   # [1, 3]
                    body_pose     = con_data["body_pose"][i:i+1],       # [1, 63]
                    transl        = con_data["transl"][i:i+1],          # [1, 3]
                    betas         = np.zeros((1, 10), dtype=np.float32),
                    gender        = "neutral",
                )
                print(f"    KF{kf_id}: {kf_npz.name}  color={kf_color}")
        print(f"  ✓ Keyframe NPZs → {kf_dir}/")

    # ── Export trajectory ─────────────────────────────────────────────────────
    traj_dir_out = export_dir / "trajectory"
    traj_dir_out.mkdir(parents=True, exist_ok=True)
    for ci, con_data in enumerate(con_data_list, 1):
        if con_data.get("waypoints_xz") is None:
            continue
        kf_id = con_data.get("keyframe_id", ci)
        wp = con_data["waypoints_xz"]
        T_w = len(wp)
        # Use walk Y from output_walk.npz if available
        walk_npz_path = world_dir / f"keyframe_{kf_id:02d}" / "output_walk.npz"
        if walk_npz_path.exists():
            traj_y = float(np.load(str(walk_npz_path))["trans"][0, 1])
        else:
            traj_y = con_data["root_y"]
        traj_pts = np.column_stack([
            wp[:, 0],
            np.full(T_w, traj_y, dtype=np.float32),
            wp[:, 1],
        ])
        traj_cols = np.zeros((T_w, 3), dtype=np.uint8)
        for i in range(T_w):
            t = i / max(T_w - 1, 1)
            traj_cols[i] = [int((0.15 + 0.25*t)*255),
                            int((0.85 - 0.25*t)*255),
                            int((1.0 - 0.15*t)*255)]
        traj_cols[0] = [50, 255, 80]
        traj_cols[-1] = [255, 217, 25]
        export_pointcloud_ply(
            traj_pts, traj_cols,
            traj_dir_out / f"trajectory_kf{kf_id:02d}.ply",
        )
    print(f"  ✓ Trajectories → {traj_dir_out}/")

    # ── Export scene ──────────────────────────────────────────────────────────
    if not args.no_scene:
        scene_pts, scene_cols = load_scene(
            stage_dir, args.image_name, scale, args.max_scene_pts,
            use_sam3d_object=args.use_sam3d_object,
        )
        if scene_pts is not None:
            cols_uint8 = (scene_cols * 255).clip(0, 255).astype(np.uint8)
            export_pointcloud_ply(
                scene_pts, cols_uint8,
                export_dir / "scene.ply",
            )
            print(f"  ✓ Scene → {export_dir / 'scene.ply'}  ({len(scene_pts):,} pts)")
        else:
            print(f"  ⚠  No scene points found")

    # ── Export affordance maps ────────────────────────────────────────────────
    if not args.no_affordance and args.show_affordance:
        afford_maps = load_affordance_maps(stage_dir, scale)
        if afford_maps:
            afford_dir = export_dir / "affordance"
            afford_dir.mkdir(parents=True, exist_ok=True)
            for am in afford_maps:
                export_pointcloud_ply(
                    am["pts"], am["cols"],
                    afford_dir / f"affordance_kf{am['keyframe_id']:02d}.ply",
                )
            print(f"  ✓ Affordance → {afford_dir}/  ({len(afford_maps)} maps)")

    # ── Export metadata ───────────────────────────────────────────────────────
    metadata = {
        "image_name":       args.image_name,
        "n_frames":         T,
        "frame_step":       args.frame_step,
        "exported_frames":  list(range(0, T, args.frame_step)),
        "fps":              args.fps,
        "phase":            args.phase,
        "human_mesh_scale": scale,
        # "n_verts":          int(all_verts.shape[1]),
        # "n_faces":          int(faces.shape[0]),
        "keyframes": [
            {
                "keyframe_id":   con.get("keyframe_id", i+1),
                "frame_indices": con["frame_indices"],
                "color":         KF_COLORS[i % len(KF_COLORS)][:3],
            }
            for i, con in enumerate(con_data_list)
        ],
    }
    meta_path = export_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Metadata → {meta_path}")

    # ── Generate Blender import helper script ─────────────────────────────────
    blender_script = export_dir / "import_motion.py"
    blender_script.write_text(f'''#!/usr/bin/env python3
"""
Blender Python script to import ENACT motion + scene.

Usage (inside Blender):
  1. Open Blender
  2. Window → Toggle System Console (to see progress)
  3. Scripting tab → Open → select this file
  4. Click "Run Script"

Or from command line:
  blender --python {blender_script.name}
"""
import bpy
import os
import json
from pathlib import Path

EXPORT_DIR = Path(r"{export_dir.resolve()}")
FPS = {args.fps}
FRAME_STEP = {args.frame_step}

# Load metadata
with open(EXPORT_DIR / "metadata.json") as f:
    meta = json.load(f)

# Set scene FPS
bpy.context.scene.render.fps = FPS

# ── Import scene point cloud ──────────────────────────────────────────────
scene_ply = EXPORT_DIR / "scene.ply"
if scene_ply.exists():
    bpy.ops.wm.ply_import(filepath=str(scene_ply))
    obj = bpy.context.active_object
    if obj:
        obj.name = "Scene"
    print(f"Imported scene: {{scene_ply}}")

# ── Import trajectory ────────────────────────────────────────────────────
traj_dir = EXPORT_DIR / "trajectory"
if traj_dir.exists():
    for ply_path in sorted(traj_dir.glob("*.ply")):
        bpy.ops.wm.ply_import(filepath=str(ply_path))
        obj = bpy.context.active_object
        if obj:
            obj.name = ply_path.stem
        print(f"Imported trajectory: {{ply_path.name}}")

# ── Import motion NPZ via SMPL-X Blender addon ───────────────────────────
# Requires the SMPL-X Blender addon:
#   https://smpl-x.is.tue.mpg.de/
#
# The motion.npz contains:
#   global_orient [T, 3], body_pose [T, 63], transl [T, 3], betas [T, 10]
#
# In the SMPL-X addon panel:
#   1. Set model folder to your SMPL-X models directory
#   2. Load motion.npz — it creates an animated SMPL-X armature
#   3. Press Space to play
motion_npz = EXPORT_DIR / "motion" / "motion.npz"
print(f"\\nMotion NPZ: {{motion_npz}}")
print(f"  → Load this in the SMPL-X Blender addon panel")

# ── Import keyframe poses via SMPL-X addon ────────────────────────────────
# Each kf_XX.npz is a single-frame SMPL-X pose.
# Load them as separate SMPL-X bodies in the addon panel.
kf_dir = EXPORT_DIR / "keyframes"
if kf_dir.exists():
    kf_files = sorted(kf_dir.glob("*.npz"))
    for kf_npz in kf_files:
        print(f"  Keyframe NPZ: {{kf_npz.name}}")
    print(f"  → Load each in the SMPL-X addon as separate bodies")

# Set timeline range
n_frames = len(meta.get("exported_frames", []))
bpy.context.scene.frame_start = 0
bpy.context.scene.frame_end = max(n_frames - 1, 1)

print("\\n✓ ENACT import complete!")
print(f"  Frames: 0–{{n_frames - 1}}")
print(f"  FPS: {{FPS}}")
print(f"\\n  Workflow:")
print(f"  1. Import scene.ply and trajectory PLYs (auto-imported above)")
print(f"  2. Open SMPL-X addon panel → Load motion/motion.npz")
print(f"  3. For keyframes: Load each keyframes/kf_XX.npz as separate body")
print(f"  4. Set materials, lighting, camera")
print(f"  5. Render → Animation")
''')
    print(f"  ✓ Blender script → {blender_script}")

    print(f"\n{'#'*60}")
    print(f"# ✓ Blender export complete")
    print(f"{'#'*60}")
    print(f"  Export dir: {export_dir}")
    print(f"  Motion:     motion/motion.npz ({len(range(0, T, args.frame_step))} frames)")
    print(f"  Keyframes:  {len(con_data_list)} single-frame NPZs")
    print(f"\n  To render in Blender:")
    print(f"    1. Open Blender")
    print(f"    2. Scripting tab → Open → {blender_script}")
    print(f"    3. Run Script (imports scene + trajectory)")
    print(f"    4. SMPL-X addon → Load motion/motion.npz")
    print(f"    5. SMPL-X addon → Load keyframes/kf_XX.npz (one per keyframe)")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()