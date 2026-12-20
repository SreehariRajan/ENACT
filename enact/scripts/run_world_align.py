#!/usr/bin/env python3
"""
STAGE 2.8 — Scene→World Alignment
===================================
Computes a single rigid transform T that brings the MoGe scene into Kimodo's
world frame:

    floor plane  →  y = 0
    up direction →  +Y
    walkable centroid → (0, 0, 0)  (optional, for easier debugging)
    camera forward    → +Z         (optional, for canonical yaw)

Runs ONCE per scene, after Stage 2.7 (floor) and before Stage 3 (contact fit).
All downstream stages load  scene/world_align/T_scene_to_world.npy  and apply
it to their inputs / outputs so that everything reaching Kimodo is already in
XZ-plane floor, +Y-up world coordinates.

Reads from
----------
  <stage_dir>/scene/floor/floor_plane.json         (Stage 2.7)
  <stage_dir>/scene/floor/walkable_floor.npy       (Stage 2.7)
  <stage_dir>/scene/moge/points.npy   (Stage 2, optional — for PLY)
  <stage_dir>/scene/moge/colors.npy   (Stage 2, optional)

Writes to
---------
  <stage_dir>/scene/world_align/
      T_scene_to_world.npy            4x4 float64 — load this everywhere
      T_scene_to_world.json           same + T_inv + diagnostics
      walkable_floor_world.npy        Mx3 walkable points in world frame
      walkable_floor_world.ply        coloured PLY for MeshLab inspection
      scene_world.ply                 full scene in world frame (optional)

Usage
-----
    # Default: gravity + center XZ + yaw = camera forward
    python run_world_align.py \\
        --output-root outputs/demo \\
        --image-name  trial

    # Keep scene at original XZ (no centering)
    python run_world_align.py ... --no-center-xz

    # Skip yaw alignment (keep scene yaw relative to floor)
    python run_world_align.py ... --no-align-yaw

    # Use walkable principal axis for yaw (instead of camera forward)
    python run_world_align.py ... --yaw-axis walkable_principal

    # Force recompute if cached
    python run_world_align.py ... --force-recompute

Next step
---------
    run_contact_fit.py, run_trajectory_gen.py will auto-load T from
    <stage_dir>/scene/world_align/ and operate in world frame.
"""

import argparse
import json
import sys
from pathlib import Path
import time
import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

from world_align import (
    compute_scene_to_world_transform,
    apply_T_points,
    save_T,
    load_T,
    is_identity,
    WorldAlignConfig,
)


WORLD_ALIGN_SUBDIR = "scene/world_align"
FLOOR_SUBDIR       = "scene/floor"


def _save_ply(path: Path, pts: np.ndarray, colors: np.ndarray = None):
    """Minimal PLY writer (ASCII) — no trimesh dependency for the runner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pts)
    if colors is None:
        colors = np.full((n, 3), 200, dtype=np.uint8)
    else:
        colors = np.asarray(colors).astype(np.uint8)
        if colors.ndim == 2 and colors.shape[1] == 3 and colors.dtype != np.uint8:
            colors = np.clip(colors, 0, 255).astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(pts, colors):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                    f"{int(c[0])} {int(c[1])} {int(c[2])}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2.8 — Scene→World alignment for Kimodo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--image-name",  required=True)

    parser.add_argument("--no-center-xz", action="store_true",default=True,
                        help="Do NOT translate walkable centroid to origin.")
    parser.add_argument("--no-align-yaw", action="store_true",
                        help="Do NOT rotate around +Y to canonical yaw.")
    parser.add_argument("--yaw-axis",
                        choices=["camera_forward", "walkable_principal"],
                        default="camera_forward",
                        help="Which axis defines the world +Z direction.")
    parser.add_argument("--force-recompute", action="store_true",
                        help="Overwrite cached T_scene_to_world.npy.")
    parser.add_argument("--save-scene-ply", action="store_true",
                        help="Save full scene point cloud in world frame.")
    parser.add_argument("--scene-ply-max-pts", type=int, default=500_000,
                        help="Max points in scene_world.ply (subsample if more).")
    args = parser.parse_args()

    stage_dir = Path(args.output_root).resolve() / args.image_name
    floor_dir = stage_dir / FLOOR_SUBDIR
    out_dir   = stage_dir / WORLD_ALIGN_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"# STAGE 2.8: Scene→World Alignment")
    print(f"{'#'*60}")
    print(f"  scene:    {args.image_name}")
    print(f"  save_dir: {out_dir}")
    print(f"{'#'*60}\n")

    # ── Cache check ───────────────────────────────────────────────────────────
    cached = out_dir / "T_scene_to_world.npy"
    if cached.exists() and not args.force_recompute:
        T = load_T(out_dir)
        if not is_identity(T):
            print(f"  ✓ Using cached transform: {cached}")
            print(f"    (use --force-recompute to redo)\n")
            # Still print the JSON diagnostics so the user sees what they have
            json_path = out_dir / "T_scene_to_world.json"
            if json_path.exists():
                with open(json_path) as f:
                    info = json.load(f)
                _print_diagnostics(info)
            return

    # ── Check prerequisites ───────────────────────────────────────────────────
    floor_plane_json = floor_dir / "floor_plane.json"
    walkable_npy     = floor_dir / "walkable_floor.npy"

    for p, label in [
        (floor_plane_json, "floor_plane.json (Stage 2.7)"),
        (walkable_npy,     "walkable_floor.npy (Stage 2.7)"),
    ]:
        if not p.exists():
            print(f"❌ Missing: {p}  ({label})")
            print("   Run run_build_floor.py first.")
            sys.exit(1)

    # ── Load floor plane + walkable ───────────────────────────────────────────
    with open(floor_plane_json) as f:
        floor = json.load(f)

    # floor_plane.json format used by build_floor_and_walkable():
    #   {"normal": [nx,ny,nz], "d": float, ...}
    # Accept a few aliases defensively.
    floor_normal = np.array(
        floor.get("normal") or floor.get("floor_normal"),
        dtype=np.float64,
    )
    floor_d = float(
        floor.get("d") if "d" in floor else floor.get("floor_d")
    )

    # Floor normal from RANSAC may point either direction — make sure it points "up"
    # in the scene.  MoGe convention (after run_lift_mask's [1,-1,-1] flip) has
    # the scene camera at origin looking along -Z with +Y pointing up in the
    # world.  So the floor normal should have positive Y component.
    if floor_normal[1] < 0:
        print(f"  [flip] floor normal had ny<0, flipping: "
              f"{floor_normal.round(3)} → {(-floor_normal).round(3)}")
        floor_normal = -floor_normal
        floor_d      = -floor_d

    walkable_pts = np.load(walkable_npy).astype(np.float64)

    print(f"  Floor normal (scene): {floor_normal.round(4)}")
    print(f"  Floor d      (scene): {floor_d:.4f}")
    print(f"  Walkable pts:         {len(walkable_pts):,}")

    # Compute tilt for reporting
    tilt = float(np.degrees(np.arccos(np.clip(floor_normal[1], -1, 1))))
    print(f"  Floor tilt from +Y:   {tilt:.2f}°")

    # ── Build config + transform ──────────────────────────────────────────────
    config = WorldAlignConfig(
        center_xz = not args.no_center_xz,
        align_yaw = not args.no_align_yaw,
        yaw_axis  = args.yaw_axis,
    )

    # Camera forward in MoGe scene frame after the [1, -1, -1] flip in
    # run_lift_mask.py is +Z (scene looks "into" the scene along +Z).
    camera_forward_scene = np.array([0.0, 0.0, 1.0])

    _t0 = time.perf_counter()
    T, info = compute_scene_to_world_transform(
        floor_normal=floor_normal,
        floor_d=floor_d,
        walkable_pts=walkable_pts,
        camera_forward_scene=camera_forward_scene,
        config=config,
    )
    run_seconds = time.perf_counter() - _t0
    print(f"  [timing] Scene→World align (run only): {run_seconds:.2f}s")
    with open(out_dir / "timing_run.json", "w") as f:
        json.dump({"stage": "2.8", "name": "Scene→World alignment",
                   "run_seconds": round(run_seconds, 2)}, f, indent=2)

    # ── Persist ───────────────────────────────────────────────────────────────
    save_T(T, info, out_dir)

    walkable_world = apply_T_points(T, walkable_pts)
    np.save(str(out_dir / "walkable_floor_world.npy"),
            walkable_world.astype(np.float32))

    # Coloured PLY: height above floor → blue-to-red gradient
    y = walkable_world[:, 1]
    # All ≈ 0, so the colour is mostly informational.  Use a light green.
    colors = np.full((len(walkable_world), 3), [120, 200, 120], dtype=np.uint8)
    _save_ply(out_dir / "walkable_floor_world.ply",
              walkable_world.astype(np.float32), colors)

    # Optional: full scene point cloud in world frame
    if args.save_scene_ply:
        scene_moge_dir = stage_dir / "scene" / "moge"
        pts_path  = scene_moge_dir / "points.npy"
        cols_path = scene_moge_dir / "colors.npy"
        if pts_path.exists() and cols_path.exists():
            pts = np.load(pts_path)
            if pts.ndim == 3:
                pts = pts.reshape(-1, 3)
            cols = np.load(cols_path)
            if cols.ndim == 3:
                cols = cols.reshape(-1, 3)

            # Drop invalid depth
            valid = np.isfinite(pts).all(axis=-1) & (np.abs(pts).sum(-1) > 1e-6)
            pts = pts[valid]
            cols = cols[valid]

            # run_lift_mask applies [1,-1,-1] before saving its PLYs — but
            # points.npy is in raw MoGe frame.  Match what floor_planner
            # uses as its frame for consistency.
            # NOTE: if your floor_planner uses a different sign convention,
            # adjust here.
            pts = pts * np.array([1, -1, -1], dtype=np.float64)

            # Subsample for file size
            if len(pts) > args.scene_ply_max_pts:
                rng = np.random.default_rng(0)
                idx = rng.choice(len(pts), args.scene_ply_max_pts, replace=False)
                pts  = pts[idx]
                cols = cols[idx]

            pts_world = apply_T_points(T, pts)
            _save_ply(out_dir / "scene_world.ply",
                      pts_world.astype(np.float32), cols)
            print(f"  ✓ scene_world.ply  ({len(pts_world):,} points)")
        else:
            print(f"  ⚠ Scene points/colors not found — skipping scene_world.ply")

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 2.8 complete")
    print(f"{'#'*60}")
    _print_diagnostics(info)
    print(f"\n  Saved to: {out_dir}/")
    print(f"    T_scene_to_world.npy    ← load with world_align.load_T()")
    print(f"    T_scene_to_world.json   ← inspect / debug")
    print(f"    walkable_floor_world.npy")
    print(f"    walkable_floor_world.ply")
    if args.save_scene_ply:
        print(f"    scene_world.ply")
    print(f"{'#'*60}\n")


def _print_diagnostics(info: dict):
    print(f"\n  Floor normal (scene): {np.array(info['floor_normal_scene']).round(4)}")
    print(f"  Floor normal (world): {np.array(info['floor_normal_world']).round(6)}  "
          f"(target: [0, 1, 0])")
    print(f"  Angle to world +Y:    {info['normal_angle_to_up_deg']:.4e}°  "
          f"(target: 0)")
    print(f"  Floor y residual:     {info['floor_y_residual_m']:.4e} m  "
          f"(target: 0)")
    if info.get("walkable_bounds_world"):
        b = info["walkable_bounds_world"]
        print(f"  Walkable bounds (world):")
        print(f"    x: [{b['x'][0]:+.3f}, {b['x'][1]:+.3f}]")
        print(f"    y: [{b['y'][0]:+.2e}, {b['y'][1]:+.2e}]  (should bracket 0)")
        print(f"    z: [{b['z'][0]:+.3f}, {b['z'][1]:+.3f}]")
    cfg = info.get("config", {})
    print(f"  Config: center_xz={cfg.get('center_xz')}, "
          f"align_yaw={cfg.get('align_yaw')}, "
          f"yaw_axis={cfg.get('yaw_axis')!r}")


if __name__ == "__main__":
    main()
