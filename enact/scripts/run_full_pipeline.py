#!/usr/bin/env python3
"""
STAGE 2 — 3D Object Extraction  (per object)
==============================================
Runs Grounded-SAM → MoGe → Lift Mask for every object-part listed in
objects.json (written by Stage 1).  Each object gets its own sub-folder.

Reads from
----------
  <output_root>/<image_name>/vlm_parser/objects.json   — written by run_vlm_parse.py

Output folder structure
-----------------------
  <output_root>/<image_name>/
    scene/
      moge/
        points.npy  colors.npy  normal.npy  mask_with_edge.npy
    objects/<object_key>/
      gsam/
        target_object_mask.png
        boxes_xyxy.npy
        annotated_boxes.png
      lifted_3d/
        masked_object.ply
        scene_with_overlay.ply
        valid_points.npy
        masked_points.npy

Usage
-----
    # After run_vlm_parse.py
    python run_full_pipeline.py \\
        --output-root outputs/demo \\
        --image-name  scene \\
        --image       path/to/scene.jpg

    # Skip specific steps if already done
    python run_full_pipeline.py \\
        --output-root outputs/demo --image-name scene \\
        --image scene.jpg --skip-gsam --skip-moge

    # Process only one specific object (override objects.json)
    python run_full_pipeline.py \\
        --output-root outputs/demo --image-name scene \\
        --image scene.jpg --object-key chair_seat --object-prompt "chair seat"

Previous step
-------------
    python run_vlm_parse.py  (produces vlm_parser/objects.json)

Next step
---------
    python run_flux_edit.py  --output-root outputs/demo --image-name scene
"""

import argparse
import subprocess
import sys
import json
from pathlib import Path


def run_cmd(description: str, cmd: list):
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(str(c) for c in cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n❌ {description} failed!")
        sys.exit(result.returncode)


def dir_name(obj: str, part: str) -> str:
    return f"{obj}_{part}".strip("_") if part else obj


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2 — 3D Object Extraction (Grounded-SAM + MoGe + Lift Mask)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Folder selection — the two keys that locate everything
    parser.add_argument("--output-root", required=True,
                        help="Root output directory (same as used in run_vlm_parse.py)")
    parser.add_argument("--image-name",  required=True,
                        help="Image stem (folder name), e.g. 'scene' for scene.jpg")

    # Original image (needed by Grounded-SAM and MoGe)
    parser.add_argument("--image", required=True,
                        help="Path to the original scene image")

    # Object override (skip objects.json, process just one)
    parser.add_argument("--object-key",    default=None,
                        help="Process only this object key, e.g. 'chair_seat'")
    parser.add_argument("--object-prompt", default=None,
                        help="Text prompt for --object-key, e.g. 'chair seat'")

    # Model paths
    parser.add_argument("--sam-checkpoint",   default="deps/sam_vit_h_4b8939.pth")
    parser.add_argument("--bert-path",        default="deps/bert-base-uncased")
    parser.add_argument("--gdino-checkpoint",
                        default="deps/GroundingDINO/groundingdino_swinb_cogcoor.pth")
    parser.add_argument("--device", default="cuda")

    # Skip flags
    parser.add_argument("--skip-gsam", action="store_true",
                        help="Skip Grounded-SAM (reuse existing mask)")
    parser.add_argument("--skip-moge", action="store_true",
                        help="Skip MoGe (reuse existing scene/moge/ reconstruction)")
    
    parser.add_argument('--fov-x', type=float, default=None,
                    help='Known horizontal FOV in degrees (from cam.json fov_x_deg). '
                         'If set, MoGe uses it instead of predicting focal length.')

    args = parser.parse_args()

    scripts_dir  = Path(__file__).parent
    output_root  = Path(args.output_root).resolve()
    image_name   = args.image_name
    image_path   = Path(args.image).resolve()
    stage_dir    = output_root / image_name   # e.g. outputs/demo/scene/

    print(f"\n{'#'*60}")
    print(f"# STAGE 2: 3D Object Extraction")
    print(f"{'#'*60}")
    print(f"Image name:  {image_name}")
    print(f"Image:       {image_path}")
    print(f"Stage dir:   {stage_dir}")
    print(f"{'#'*60}\n")

    # ── Resolve objects to process ────────────────────────────────────────────
    if args.object_key:
        if not args.object_prompt:
            parser.error("--object-prompt is required when --object-key is given")
        objects = [{"object": args.object_key, "part": "",
                    "prompt": args.object_prompt,
                    "_key":   args.object_key}]
    else:
        objects_json = stage_dir / "vlm_parser" / "objects.json"
        if not objects_json.exists():
            print(f"❌ objects.json not found at {objects_json}")
            print("   Run run_vlm_parse.py first, or use --object-key + --object-prompt")
            sys.exit(1)
        with open(objects_json) as f:
            raw = json.load(f)
        objects = []
        for o in raw:
            key = dir_name(o["object"], None)
            # key = dir_name(o["object"], o.get("part", ""))
            objects.append({**o, "_key": key})

    print(f"Objects to process ({len(objects)}):")
    for o in objects:
        print(f"  [{o['_key']}]  prompt: '{o['prompt']}'")

    # ── Step 1: MoGe — run ONCE for the whole scene ──────────────────────────
    # MoGe reconstructs the full scene; running it once is sufficient for all
    # objects.  Output goes to <stage_dir>/scene/moge/
    scene_moge_dir = stage_dir / "scene" / "moge"

    if not args.skip_moge:
        cmd_moge = [
            sys.executable, scripts_dir / "run_moge.py",
            "-i", image_path, "-o", scene_moge_dir,
            "--device", args.device,
            "--save-maps", "--save-glb", "--save-ply",
        ]
        if args.fov_x is not None:
            cmd_moge += ["--fov-x", str(args.fov_x)]

        run_cmd("MoGe: whole-scene reconstruction (once)", cmd_moge)

        # run_cmd("MoGe: whole-scene reconstruction (once)", [
        #     sys.executable, scripts_dir / "run_moge.py",
        #     "-i", image_path, "-o", scene_moge_dir,
        #     "--device", args.device,
        #     "--save-maps", "--save-glb", "--save-ply",
        # ])
    else:
        print(f"⏭  MoGe skipped  (reusing {scene_moge_dir})")

    if not scene_moge_dir.exists():
        print(f"❌ MoGe output dir not found: {scene_moge_dir}")
        print("   Remove --skip-moge or check run_moge.py output.")
        sys.exit(1)

    # ── Per-object pipeline ───────────────────────────────────────────────────
    for obj in objects:
        key     = obj["_key"]
        prompt  = obj["prompt"]
        obj_dir = stage_dir / "objects" / key

        gsam_out = obj_dir / "gsam"
        lift_out = obj_dir / "lifted_3d"

        print(f"\n{'─'*60}")
        print(f"  Object: [{key}]  →  '{prompt}'")
        print(f"{'─'*60}")

        # Step 2 — Grounded-SAM
        if not args.skip_gsam:
            run_cmd(f"Grounded-SAM: {key}", [
                sys.executable, scripts_dir / "run_grounded_sam.py",
                "-i", image_path, "-t", prompt, "-o", gsam_out,
                "--sam-checkpoint",   args.sam_checkpoint,
                "--bert-path",        args.bert_path,
                "--gdino-checkpoint", args.gdino_checkpoint,
                "--device",           args.device,
            ])
        else:
            print(f"  ⏭  Grounded-SAM skipped")

        # Step 3 — Lift Mask  (uses shared MoGe output from scene/moge/)
        gsam_mask = gsam_out / "target_object_mask.png"

        if not gsam_mask.exists():
            print(f"  ❌ GSAM mask not found: {gsam_mask} — skipping lift")
            continue

        run_cmd(f"Lift Mask: {key}", [
            sys.executable, scripts_dir / "run_lift_mask.py",
            "-m", scene_moge_dir,      # shared scene reconstruction
            "-g", gsam_mask,
            "-o", lift_out,
        ])

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 2 complete")
    print(f"{'#'*60}")
    print(f"\nOutputs under:  {stage_dir}/")
    print(f"  scene/moge/   → points.npy, normal.npy, colors.npy  (shared)")
    print(f"  objects/<key>/gsam/      → target_object_mask.png, boxes_xyxy.npy")
    print(f"  objects/<key>/lifted_3d/ → valid_points.npy, masked_object.ply")
    # print(f"\nNext:  python run_flux_edit.py "
    #       f"--output-root {args.output_root} --image-name {image_name}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()