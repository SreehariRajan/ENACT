#!/usr/bin/env python3
"""
STAGE 4 — Trajectory Generation
=================================
Generates a Kimodo-compatible constraints.json for each scene by:
  1. Reading the contact-fitted interaction pose  (optimized_human_pose.npz)
  2. Loading the walkable floor map              (walkable_floor.npy)
  3. Planning a smooth 2D floor-plane trajectory from an auto-derived start
     position to the interaction goal
  4. Writing  trajectory/constraints.json  in the Kimodo format

Reads from
----------
  <stage_dir>/human_fitting/keyframe_<N>_<verb>_<key>/
      optimized_human_pose.npz          ← contact fitter output (Stage 3c)

  <stage_dir>/objects/floor/lifted_3d/
      scene/walkable_floor.npy          ← written by contact_fitter (Stage 3c)

  <stage_dir>/vlm_parser/keyframes.json ← orientation_angle (Stage 1)

Writes to
---------
  <stage_dir>/trajectory/
      constraints.json                  ← Kimodo input
      trajectory.ply                    ← trajectory-only PLY
      trajectory_in_scene.ply           ← merged scene + trajectory (MeshLab)

Usage
-----
    # All keyframes (takes the last object-contact keyframe as the interaction)
    python run_trajectory_gen.py \\
        --output-root outputs/demo \\
        --image-name  scene

    # Tune timing
    python run_trajectory_gen.py \\
        --output-root outputs/demo --image-name scene \\
        --fps 30 --approach-speed 1.2 --tail-frames 30

    # Save a PLY for visual inspection
    python run_trajectory_gen.py \\
        --output-root outputs/demo --image-name scene \\
        --save-ply

Previous step
-------------
    python run_contact_fit.py  --output-root ... --image-name ...

Next step
---------
    Kimodo motion generation using the produced constraints.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

from trajectory_planner import TrajectoryPlanner, TrajectoryConfig
from floor_planner import build_floor_and_walkable


# ── helpers ───────────────────────────────────────────────────────────────────

def dir_name(obj: str, part: str) -> str:
    return f"{obj}_{part}".strip("_") if part else obj


def find_object_keyframes(keyframes: list) -> list:
    """
    Return all object-contact keyframes in chronological order.
    Each becomes one trajectory segment chained from the previous segment's end.
    """
    object_kfs = [kf for kf in keyframes if kf.get("contact_type") == "object"]
    if not object_kfs:
        print("⚠  No object-contact keyframe found — using last keyframe.")
        return [keyframes[-1]]
    return object_kfs


def find_pose_npz(stage_dir: Path, kf: dict) -> Path:
    """
    Locate optimized_human_pose.npz for the given keyframe.
    Matches the naming convention used by run_contact_fit.py.
    """
    obj_name  = kf["target_object"]
    key       = dir_name(obj_name, None)
    kf_id     = kf["keyframe_id"]
    verb      = kf["verb"]

    folder = (stage_dir / "human_fitting"
              / f"keyframe_{kf_id:02d}_{verb}_{key}")
    return folder / "optimized_human_pose.npz"


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 4 — Trajectory Generation (Kimodo constraints.json)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Scene selection
    parser.add_argument("--output-root", required=True,
                        help="Root output directory (same as all other stages)")
    parser.add_argument("--image-name",  required=True,
                        help="Image stem folder key, e.g. 'scene'")

    # Timing
    parser.add_argument("--fps",            type=int,   default=30,
                        help="Frames per second for trajectory")
    parser.add_argument("--approach-speed", type=float, default=0.5,
                        help="Walking speed in m/s")
    parser.add_argument("--spline-tension", type=float, default=0.5,
                        help="Catmull-Rom spline tension (0=linear, 1=tight)")
    parser.add_argument("--astar-cell-size", type=float, default=0.10,
                        help="A* grid cell size in metres (smaller=more precise, slower)")

    # Optional overrides
    parser.add_argument("--pose-npz",      default=None,
                        help="Override path to optimized_human_pose.npz")
    parser.add_argument("--smplx-model-path", default="./deps/body_models",
                        help="SMPL-X model path for computing human_mesh_scale")
    parser.add_argument("--orientation-angle", type=float, default=None,
                        help="Override orientation angle (degrees). "
                             "Default: read from keyframes.json")

    # Floor planner options
    parser.add_argument("--walkable-radius",    type=float, default=0.20,
                        help="XZ radius (m) for obstacle neighbourhood check")
    parser.add_argument("--walkable-clearance", type=float, default=0.60,
                        help="Min headroom (m) above floor to be walkable (person height)")
    parser.add_argument("--max-obstacle-depth", type=float, default=None,
                        help="Max depth (m) before treating as ceiling. "
                             "Default: auto-estimated from scene.")
    parser.add_argument("--force-recompute", action="store_true", default=True,
                        help="Recompute floor plane + walkable even if cached")

    # Output
    parser.add_argument("--save-ply", action="store_true",
                        help="Save trajectory.ply for visual inspection")
    parser.add_argument("--tail-frames", type=int, default=0,
                        help="Frames reserved for interaction phase (phase 2 Kimodo). "
                             "These frames are cut from the end of the walk trajectory.")
    parser.add_argument("--interaction-frames", type=int, default=50,
                        help="Frames for interaction phase (phase 2 Kimodo). ")
    parser.add_argument("--no-snap-start", action="store_true",
                        help="Do not snap the camera-projected start position to the "
                             "nearest walkable point. Instead use the raw camera-floor "
                             "position as the true start (may be outside the scene's "
                             "walkable region). The path walks in a straight line until "
                             "it enters the walkable region, then A* takes over.")


    args = parser.parse_args()

    stage_dir = Path(args.output_root).resolve() / args.image_name
    out_dir   = stage_dir / "trajectory"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"# STAGE 4: Trajectory Generation")
    print(f"{'#'*60}")
    print(f"  Image name:  {args.image_name}")
    print(f"  Output:      {out_dir}/")
    print(f"{'#'*60}\n")

    # ── Load keyframes.json ───────────────────────────────────────────────────
    kf_path = stage_dir / "vlm_parser" / "keyframes.json"
    if not kf_path.exists():
        print(f"❌ keyframes.json not found: {kf_path}")
        print("   Run run_vlm_parse.py first.")
        sys.exit(1)

    with open(kf_path) as f:
        keyframes = json.load(f)

    object_keyframes = find_object_keyframes(keyframes)
    print(f"  Found {len(object_keyframes)} object-contact keyframe(s):")
    for i, kf in enumerate(object_keyframes, 1):
        print(f"    [{i}/{len(object_keyframes)}]  KF{kf['keyframe_id']}  "
              f"{kf['verb']} {kf['target_object']}  "
              f"orient={kf.get('orientation_angle', 0.0)}°")

    # ── Build floor plane + walkable region (shared across all keyframes) ────
    scene_moge_dir  = stage_dir / "scene" / "moge"
    floor_gsam_mask = (
        stage_dir / "objects" / "floor" / "gsam"
        / "target_object_mask.png"
    )

    if not scene_moge_dir.exists():
        print(f"❌ MoGe scene dir not found: {scene_moge_dir}")
        sys.exit(1)
    if not floor_gsam_mask.exists():
        print(f"❌ Floor GSAM mask not found: {floor_gsam_mask}")
        sys.exit(1)

    # ── Resolve human_mesh_scale + metres_per_moge_unit ─────────────────────
    from trajectory_planner import load_scene_constants
    constants            = load_scene_constants(stage_dir, args.smplx_model_path)
    human_mesh_scale     = constants["human_mesh_scale"]
    metres_per_moge_unit = constants.get("metres_per_moge_unit", 1.0)
    print(f"  human_mesh_scale:     {human_mesh_scale:.4f}")
    print(f"  metres_per_moge_unit: {metres_per_moge_unit:.4f}")

    print(f"\n  Building floor plane + walkable region ...")
    floor_normal, floor_d, walkable_pts = build_floor_and_walkable(
        scene_moge_dir=scene_moge_dir,
        floor_gsam_mask=floor_gsam_mask,
        save_dir=stage_dir / "scene" / "floor",
        radius=args.walkable_radius,
        clearance=args.walkable_clearance,
        max_obstacle_depth=args.max_obstacle_depth,
        force_recompute=False,
        metres_per_moge_unit=metres_per_moge_unit,
        include_camera_origin=args.no_snap_start,
    )
    print(f"  Floor plane:  normal={floor_normal.round(3)}  d={floor_d:.4f}")
    print(f"  Walkable pts: {len(walkable_pts):,}")

    # ── Plan one trajectory per keyframe (chained) ───────────────────────────
    config = TrajectoryConfig(
        fps=args.fps,
        approach_speed=args.approach_speed / metres_per_moge_unit,
        spline_tension=args.spline_tension,
        human_mesh_scale=human_mesh_scale,
        astar_cell_size=args.astar_cell_size / metres_per_moge_unit,
        tail_frames=args.tail_frames,
        snap_start=not args.no_snap_start,
    )
    planner = TrajectoryPlanner(config, stage_dir=stage_dir)

    # Each iteration: KF i's trajectory starts where KF i-1 ended.
    # KF 0 starts from camera origin (start_xz_override=None).
    results = []
    prev_end_xz = None  # XZ position where the previous trajectory ended

    for i, interaction_kf in enumerate(object_keyframes, 1):
        print(f"\n{'-'*60}")
        print(f"  Keyframe {i}/{len(object_keyframes)}: "
              f"KF{interaction_kf['keyframe_id']} "
              f"[{interaction_kf['verb']} {interaction_kf['target_object']}]")
        print(f"{'-'*60}")

        orientation_angle = (
            args.orientation_angle
            if args.orientation_angle is not None
            else float(interaction_kf.get("orientation_angle", 0.0))
        )

        pose_npz_path = (
            Path(args.pose_npz) if (args.pose_npz and i == 1)
            else find_pose_npz(stage_dir, interaction_kf)
        )
        if not pose_npz_path.exists():
            print(f"❌ optimized_human_pose.npz not found: {pose_npz_path}")
            print("   Run run_contact_fit.py first.")
            sys.exit(1)
        print(f"  Pose NPZ: {pose_npz_path}")

        print(f"  Planning trajectory ...")
        result = planner.plan(
            pose_npz_path=pose_npz_path,
            walkable_pts=walkable_pts,
            orientation_angle=orientation_angle,
            floor_normal=floor_normal,
            floor_d=floor_d,
            start_xz_override=prev_end_xz,   # None for first KF, end of previous for rest
        )
        results.append((interaction_kf, result))

        # End of this trajectory becomes start of the next
        prev_end_xz = result.waypoints_2d[-1].copy()
        print(f"  End XZ: {prev_end_xz.round(3)}  → start of next keyframe")


    # ── Visualize + export each keyframe ─────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Exporting {len(results)} trajectory segment(s)")
    print(f"{'='*60}")

    scene_pts_path  = scene_moge_dir / "points.npy"
    scene_cols_path = scene_moge_dir / "colors.npy"
    scene_mask_path = scene_moge_dir / "mask_with_edge.npy"

    summary = []  # for the final summary print

    for i, (interaction_kf, result) in enumerate(results, 1):
        # Per-keyframe output dir: trajectory/keyframe_<id>/
        kf_id   = interaction_kf["keyframe_id"]
        kf_dir  = out_dir / f"keyframe_{kf_id:02d}"
        kf_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n  [{i}/{len(results)}] KF{kf_id} → {kf_dir}/")
        planner.visualize(result)   # ASCII map per segment

        if args.save_ply:
            traj_ply = kf_dir / "trajectory.ply"
            planner.visualize(result, save_path=traj_ply)

            if scene_pts_path.exists() and scene_cols_path.exists():
                scene_ply = kf_dir / "trajectory_in_scene.ply"
                planner.save_scene_with_trajectory(
                    result=result,
                    scene_pts_path=scene_pts_path,
                    scene_cols_path=scene_cols_path,
                    save_path=scene_ply,
                    scene_mask_path=scene_mask_path if scene_mask_path.exists() else None,
                )
            else:
                print(f"     ⚠  Scene point cloud missing — skipping trajectory_in_scene.ply")

        constraints_path = kf_dir / "constraints.json"
        walk_path, interaction_path = planner.export(
            result, constraints_path,
            interaction_frames=args.interaction_frames,
        )
        summary.append({
            "keyframe_id":      kf_id,
            "verb":             interaction_kf["verb"],
            "target_object":    interaction_kf["target_object"],
            "walk":             str(walk_path),
            "interaction":      str(interaction_path),
            "constraints":      str(constraints_path),
            "walk_frames":      result.total_frames,
            "interaction_frames": result.tail_frames,
        })

    # Write combined summary so downstream Kimodo runner can iterate easily
    summary_path = out_dir / "trajectory_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  trajectory_summary.json → {summary_path}")

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 4 complete — {len(results)} trajectory segment(s)")
    print(f"{'#'*60}")
    for s in summary:
        print(f"\n  KF{s['keyframe_id']:02d}  [{s['verb']} {s['target_object']}]")
        print(f"    constraints_walk.json        → {s['walk']}")
        print(f"    constraints_interaction.json → {s['interaction']}")
        print(f"    walk frames: {s['walk_frames']}  "
              f"interaction frames: {s['interaction_frames']}")
    print(f"\n  trajectory_summary.json → {summary_path}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()