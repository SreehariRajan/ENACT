#!/usr/bin/env python3
"""
MoGe Wrapper: 3D scene reconstruction from single image
Wraps src/MoGe/ with clean CLI interface
"""

import os
import shutil
import sys
import argparse
from pathlib import Path

# Add MoGe to path
project_root = Path(__file__).parent.parent.parent
moge_path = project_root / "src/MoGe"
sys.path.insert(0, str(moge_path))


def main():
    parser = argparse.ArgumentParser(description='MoGe: Monocular 3D reconstruction')
    parser.add_argument('-i', '--image', required=True, help='Input image path')
    parser.add_argument('-o', '--output', required=True, help='Output directory')
    parser.add_argument('--device', default='cuda', help='Device (cuda, cpu, mps)')
    parser.add_argument('--save-maps', action='store_true', default=True, help='Save depth/normal maps')
    parser.add_argument('--save-glb', action='store_true', default=True, help='Save GLB mesh')
    parser.add_argument('--save-ply', action='store_true', default=True, help='Save PLY point cloud')
    parser.add_argument('--fov-x', type=float, default=None,
                    help='Known horizontal FOV in degrees (from cam.json fov_x_deg). '
                         'If set, MoGe uses it instead of predicting focal length.')

    args = parser.parse_args()

    # Build command for MoGe infer script
    image_path = Path(args.image).resolve()
    output_path = Path(args.output).resolve()

    print(f"\n{'='*60}")
    print(f"MoGe: 3D Scene Reconstruction")
    print(f"{'='*60}")
    print(f"Image:  {image_path}")
    print(f"Output: {output_path}")
    print()

    # Build MoGe command
    moge_script = moge_path / "moge/scripts/infer.py"
    cmd_parts = [
        sys.executable,
        str(moge_script),
        "-i", str(image_path),
        "-o", str(output_path),
        "--device", args.device
    ]

    if args.save_maps:
        cmd_parts.append("--maps")
    if args.save_glb:
        cmd_parts.append("--glb")
    if args.save_ply:
        cmd_parts.append("--ply")
    if args.fov_x is not None:
        cmd_parts += ["--fov_x", str(args.fov_x)]
        print(f"Using known horizontal FOV: {args.fov_x} degrees")
    
    

    # Run MoGe
    import subprocess
    print("Running MoGe reconstruction...")
    print(f"Command: {' '.join(cmd_parts)}\n")

    result = subprocess.run(cmd_parts, cwd=str(moge_path))

    if result.returncode == 0:
        # MoGe's infer.py writes into <output>/<image_stem>/ — flatten that away
        # so callers get the files directly in <output>/.
        nested = output_path / image_path.stem
        if nested.is_dir():
            for f in nested.iterdir():
                target = output_path / f.name
                if target.exists():
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                shutil.move(str(f), str(target))
            nested.rmdir()
        moge_output = output_path

        print(f"\n{'='*60}")
        print(f"✓ MoGe reconstruction complete!")
        print(f"Output directory: {moge_output}")
        print(f"\nGenerated files:")
        print(f"  - points.npy      (3D point cloud)")
        print(f"  - colors.npy      (RGB colors)")
        print(f"  - normal.npy      (surface normals)")
        print(f"  - mask.png        (validity mask)")
        if args.save_ply:
            print(f"  - *.ply           (3D visualization)")
        if args.save_glb:
            print(f"  - *.glb           (3D mesh)")
        print(f"{'='*60}\n")
    else:
        print(f"\n❌ MoGe failed with return code {result.returncode}")
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()
