#!/usr/bin/env python3
"""
STAGE 2.7 — Floor Plane + Walkable Region
==========================================
Fits the floor plane and computes the walkable region from the MoGe scene
point cloud and GSAM floor mask.  Runs once per scene after Stage 2 (3D
extraction) and before Stage 3c (contact fitting) so both stages share the
same cached floor data.

Saves to
--------
  <stage_dir>/scene/floor/
      floor_plane.json        ← RANSAC plane normal + d (reusable)
      floor_plane.ply         ← visual quad mesh
      walkable_floor.npy      ← [M, 3] walkable points in scene space
      walkable_floor.ply      ← coloured point cloud for inspection

Consumed by
-----------
  Stage 3c  run_contact_fit.py   → foot grounding loss (feet_on_ground=True)
  Stage 4   run_trajectory_gen.py → A* path planning

Usage
-----
    python run_build_floor.py \\
        --output-root outputs/scenes \\
        --image-name  trial \\
        --smplx-model-path deps/body_models
"""

import argparse
import sys
from pathlib import Path
import time
import json
import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

from floor_planner import build_floor_and_walkable

# Shared save directory used by all downstream stages
FLOOR_SAVE_SUBDIR = "scene/floor"


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2.7 — Floor plane + walkable region",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root",       required=True)
    parser.add_argument("--image-name",        required=True)
    parser.add_argument("--smplx-model-path",  default="./deps/body_models",
                        help="SMPL-X model path (used to load metres_per_moge_unit "
                             "from constants.json)")
    parser.add_argument("--walkable-radius",   type=float, default=0.20,
                        help="XZ obstacle neighbourhood radius (m)")
    parser.add_argument("--walkable-clearance", type=float, default=0.60,
                        help="Min headroom above floor to be walkable (m)")
    parser.add_argument("--max-obstacle-depth", type=float, default=None,
                        help="Max depth (m) before treating as ceiling. "
                             "Default: auto from scene.")
    parser.add_argument("--force-recompute",   action="store_true",
                        help="Recompute even if cached floor_plane.json exists")
    parser.add_argument("--no-snap-start",     action="store_true",
                        help="Extend walkable region from camera origin (for "
                             "trajectory planning without start snapping)")
    args = parser.parse_args()

    stage_dir = Path(args.output_root).resolve() / args.image_name
    save_dir  = stage_dir / FLOOR_SAVE_SUBDIR
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"# STAGE 2.7: Floor Plane + Walkable Region")
    print(f"{'#'*60}")
    print(f"  scene:    {args.image_name}")
    print(f"  save_dir: {save_dir}")
    print(f"{'#'*60}\n")

    # ── Check prerequisites ───────────────────────────────────────────────────
    scene_moge_dir = stage_dir / "scene" / "moge"
    floor_gsam_mask = (
        stage_dir / "objects" / "floor" / "gsam"
        / "target_object_mask.png"
    )

    for p, label in [
        (scene_moge_dir / "points.npy", "MoGe points.npy (Stage 2)"),
        (floor_gsam_mask, "floor GSAM mask (Stage 2)"),
    ]:
        if not p.exists():
            print(f"❌ Missing: {p}  ({label})")
            print("   Run run_full_pipeline.py (Stage 2) first.")
            sys.exit(1)

    # ── Load metres_per_moge_unit from constants.json ─────────────────────────
    from trajectory_planner import load_scene_constants
    constants            = load_scene_constants(stage_dir, args.smplx_model_path)
    metres_per_moge_unit = constants.get("metres_per_moge_unit", 1.0)
    print(f"  metres_per_moge_unit: {metres_per_moge_unit:.4f}")

    # ── Build floor plane + walkable region ───────────────────────────────────
    _t0 = time.perf_counter()
    floor_normal, floor_d, walkable_pts = build_floor_and_walkable(
        scene_moge_dir=scene_moge_dir,
        floor_gsam_mask=floor_gsam_mask,
        save_dir=save_dir,
        radius=args.walkable_radius,
        clearance=args.walkable_clearance,
        max_obstacle_depth=args.max_obstacle_depth,
        force_recompute=args.force_recompute,
        metres_per_moge_unit=metres_per_moge_unit,
        include_camera_origin=args.no_snap_start,
    )
    run_seconds = time.perf_counter() - _t0
    print(f"  [timing] Floor + walkable (run only): {run_seconds:.2f}s")
    
    with open(save_dir / "timing_run.json", "w") as f:
        json.dump({"stage": "2.7", "name": "Floor Plane + Walkable Region",
                   "run_seconds": round(run_seconds, 2)}, f, indent=2)

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 2.7 complete")
    print(f"{'#'*60}")
    print(f"  floor normal:  {floor_normal.round(3)}")
    print(f"  floor d:       {floor_d:.4f}")
    print(f"  walkable pts:  {len(walkable_pts):,}")
    print(f"  saved to:      {save_dir}/")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
