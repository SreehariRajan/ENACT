#!/usr/bin/env python3
"""
Lift Mask to 3D: Project 2D segmentation mask into 3D space using depth
Clean implementation inspired by src/lift_mask_to_3d/lift.py
"""

import argparse
from pathlib import Path
import numpy as np
import cv2
import time

def save_ply(save_path, vertices, vertex_colors, vertex_normals=None):
    """Save point cloud as PLY file"""
    import trimesh

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=np.zeros((0, 3), dtype=np.int32),  # No faces, just points
        vertex_colors=(vertex_colors * 255).astype(np.uint8),
        vertex_normals=vertex_normals,
        process=False
    )
    mesh.export(str(save_path))


def main():
    parser = argparse.ArgumentParser(description='Lift 2D mask to 3D using MoGe depth reconstruction')
    parser.add_argument('-m', '--moge-dir', required=True, help='MoGe output directory (contains points.npy, etc.)')
    parser.add_argument('-g', '--gsam-mask', required=True, help='Path to GSAM binary mask PNG')
    parser.add_argument('-o', '--output', required=True, help='Output directory for 3D lifted masks')

    args = parser.parse_args()

    # Setup paths
    moge_dir = Path(args.moge_dir)
    gsam_mask_path = Path(args.gsam_mask)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Lift 2D Mask to 3D")
    print(f"{'='*60}")
    print(f"MoGe directory: {moge_dir}")
    print(f"GSAM mask:      {gsam_mask_path}")
    print(f"Output:         {output_dir}")
    print()

    # Load MoGe outputs
    print("Loading MoGe reconstruction...")
    points = np.load(moge_dir / "points.npy")
    colors = np.load(moge_dir / "colors.npy")
    mask_moge = np.load(moge_dir / "mask_with_edge.npy")
    # mask_moge = cv2.imread(str(moge_dir / "mask.png"), cv2.IMREAD_GRAYSCALE)
    # mask_moge = mask_moge > 0

    normal_path = moge_dir / "normal.npy"
    if normal_path.exists():
        normals = np.load(normal_path)
        print("✓ Loaded normals")
    else:
        normals = None
        print("⚠ No normals found")

    print(f"✓ Points shape: {points.shape}")
    print(f"✓ Colors shape: {colors.shape}")
    print(f"✓ MoGe mask shape: {mask_moge.shape}")

    # Load GSAM mask
    print("\nLoading GSAM mask...")
    mask_gsam = cv2.imread(str(gsam_mask_path), cv2.IMREAD_GRAYSCALE)
    mask_gsam = mask_gsam > 0
    print(f"✓ GSAM mask shape: {mask_gsam.shape}")
    
    _t0 = time.perf_counter()    

    # Reshape if needed (points might be flattened)
    if points.ndim == 2:
        H, W = mask_moge.shape
        points = points.reshape(H, W, 3)
        colors = colors.reshape(H, W, 3)
        if normals is not None:
            normals = normals.reshape(H, W, 3)
        print(f"✓ Reshaped to {H}x{W}")

    # Create validity masks
    print("\nCreating validity masks...")
    valid_moge = mask_moge & np.isfinite(points[..., 2]) & (points[..., 2] > 0)
    valid_object = valid_moge & mask_gsam

    num_valid_moge = valid_moge.sum()
    num_valid_object = valid_object.sum()

    print(f"✓ Valid MoGe points: {num_valid_moge:,}")
    print(f"✓ Valid object points: {num_valid_object:,}")

    if num_valid_object < 10:
        print(f"\n❌ Too few object points ({num_valid_object}). Check that masks align!")
        return

    # Extract full scene points
    points_all = points[valid_moge]
    colors_all = colors[valid_moge].astype(np.float32) / 255.0

    # Create overlay (scene with object in red)
    colors_overlay = colors_all.copy()
    colors_overlay[valid_object[valid_moge]] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    # Extract object-only points
    points_obj = points[valid_object]
    colors_obj = colors[valid_object].astype(np.float32) / 255.0

    # Apply OpenGL coordinate convention (Y-up, Z-backward)
    print("\nApplying coordinate transform (OpenGL convention)...")
    points_all = points_all * np.array([1, -1, -1])
    points_obj = points_obj * np.array([1, -1, -1])

    if normals is not None:
        normals_all = normals[valid_moge] * np.array([1, -1, -1])
        normals_obj = normals[valid_object] * np.array([1, -1, -1])
    else:
        normals_all = None
        normals_obj = None
    
    run_seconds = time.perf_counter() - _t0     # ← RUN ends
    print(f"  [timing] Lift mask (run only): {run_seconds:.2f}s")
    import json
    with open(output_dir / "timing_run.json", "w") as f:
        json.dump({"stage": "lift_mask", "name": "Lift mask to 3D",
                   "run_seconds": round(run_seconds, 2)}, f, indent=2)

    # Save numpy arrays
    print("\nSaving numpy arrays...")
    np.save(output_dir / "masked_points.npy", points_obj)
    np.save(output_dir / "masked_colors.npy", (colors_obj * 255).astype(np.uint8))
    np.save(output_dir / "valid_points.npy", valid_object)
    print(f"✓ Saved masked_points.npy")
    print(f"✓ Saved masked_colors.npy")

    # Save PLY files
    print("\nSaving PLY files...")

    # Object-only PLY
    save_ply(
        save_path=output_dir / "masked_object.ply",
        vertices=points_obj,
        vertex_colors=colors_obj,
        vertex_normals=normals_obj
    )
    print(f"✓ Saved masked_object.ply ({len(points_obj):,} points)")

    # Full scene with overlay PLY
    save_ply(
        save_path=output_dir / "scene_with_overlay.ply",
        vertices=points_all,
        vertex_colors=colors_overlay,
        vertex_normals=normals_all
    )
    print(f"✓ Saved scene_with_overlay.ply ({len(points_all):,} points)")

    print(f"\n{'='*60}")
    print(f"✓ Lift complete! Outputs saved to: {output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
