#!/usr/bin/env python3
"""
STAGE 3b — ViTPose Keypoint Detection + DPoserX Pose Fit
==========================================================
Reads the Flux-generated image (from Stage 3a), runs ViTPose whole-body
keypoint detection, then fits SMPL-X with DPoser-X to produce an initial
body pose  [1, 63] axis-angle  for the contact optimiser.

Reads from
----------
  <output_root>/<image_name>/human_fitting/keyframe_<N>_<verb>_<key>/
    flux_kontext/flux_generated.jpg     (from Stage 3a)

Output (same action folder)
----------------------------
  vitpose/
    vitpose_keypoints.json    — whole-body 2D keypoints (133 joints)
    vitpose_overlay.jpg       — visualisation
  dposerx_fit/
    *.npz                     — SMPL-X fit result
  body_pose_init.npy          — [1, 63] axis-angle, used by Stage 3c

Usage
-----
    # All actions
    python run_vitpose_dposer.py \\
        --output-root outputs/demo \\
        --image-name  scene

    # Single action by index (0-based)
    python run_vitpose_dposer.py \\
        --output-root outputs/demo --image-name scene \\
        --action-index 0

    # Point to an arbitrary flux_generated.jpg (no keyframes.json needed)
    python run_vitpose_dposer.py \\
        --output-root outputs/demo --image-name scene \\
        --action-dir outputs/demo/scene/human_fitting/keyframe_01_sit_chair_seat

Previous step
-------------
    python run_flux_edit.py  --output-root ... --image-name ...

Next step
---------
    python run_contact_fit.py  --output-root ... --image-name ...
"""
import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

from flux_pose_initializer import ViTPoseDetector, HAS_MMPOSE
from dposer_x import DPoserX


# ── helpers ──────────────────────────────────────────────────────────────────

def dir_name(obj: str, part: str) -> str:
    return f"{obj}_{part}".strip("_") if part else obj


def run_vitpose_dposer(
    action_dir: Path,
    dposer_x: DPoserX,
    vitpose: ViTPoseDetector,
    smplx_model_path: str,
):
    """
    Run ViTPose + DPoserX for one action directory.
    Reads  flux_kontext/flux_generated.jpg
    Writes vitpose/  dposerx_fit/  body_pose_init.npy
    """
    gen_image = action_dir / "flux_kontext" / "flux_generated.jpg"
    if not gen_image.exists():
        print(f"  ❌ flux_generated.jpg not found: {gen_image}")
        print(f"     Run run_flux_edit.py first.")
        return None

    import cv2
    gen_bgr = cv2.imread(str(gen_image))
    if gen_bgr is None:
        print(f"  ❌ Cannot read: {gen_image}")
        return None

    # ── ViTPose ──────────────────────────────────────────────────────────────
    print(f"  [ViTPose] Running on: {gen_image.name}")
    vitpose_dir = action_dir / "vitpose"
    kpt_json = vitpose.detect(gen_bgr, str(vitpose_dir))

    if kpt_json is None:
        print("  [ViTPose] No person detected — A-pose.")
        body_pose = torch.zeros(1, 63)
    else:
        print(f"  [ViTPose] Keypoints → {kpt_json}")

        # ── DPoserX fit ──────────────────────────────────────────────────────
        print(f"  [DPoserX] Fitting SMPL-X ...")
        dposer_out = action_dir / "dposerx_fit"
        try:
            body_pose = dposer_x.fit(
                image_path=str(gen_image),
                kpt_json=kpt_json,
                output_dir=str(dposer_out),
            )
        except Exception as e:
            print(f"  [DPoserX] Fit failed: {e}  — A-pose.")
            body_pose = torch.zeros(1, 63)

    # ── Save ─────────────────────────────────────────────────────────────────
    pose_path = action_dir / "body_pose_init.npy"
    np.save(str(pose_path), body_pose.detach().cpu().numpy())
    print(f"  ✓ body_pose_init.npy  (norm={body_pose.norm():.4f})")
    return body_pose


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 3b — ViTPose + DPoserX pose initialisation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Folder selection
    parser.add_argument("--output-root", default=None,
                        help="Root output dir (used with --image-name)")
    parser.add_argument("--image-name",  default=None,
                        help="Image stem folder key, e.g. 'scene'")

    # Alternative: point directly to one action dir
    parser.add_argument("--action-dir", default=None,
                        help="Explicit keyframe directory (skips keyframes.json lookup)")

    # Action filter (only with --output-root + --image-name)
    parser.add_argument("--action-index", type=int, default=None,
                        help="Process only this action (0-based)")

    # Model paths
    parser.add_argument("--dposer-root",      default="src/DPoser-X")
    parser.add_argument("--smplx-model-path", default="./deps/body_models")
    parser.add_argument("--device",           default="cuda")

    # ViTPose checkpoint overrides
    parser.add_argument("--det-config",  default=None,
                        help="RTMDet config path (default: deps/rtmdet_*.py)")
    parser.add_argument("--det-ckpt",    default=None)
    parser.add_argument("--pose-config", default=None,
                        help="ViTPose config path (default: deps/rtmpose-l_*.py)")
    parser.add_argument("--pose-ckpt",   default=None)

    args = parser.parse_args()

    # Validate args
    if args.action_dir is None and (args.output_root is None or args.image_name is None):
        parser.error("Provide either --action-dir  OR  --output-root + --image-name")

    # ── Load shared models ────────────────────────────────────────────────────
    if not HAS_MMPOSE:
        print("❌ mmpose/mmdet not installed. Run:\n"
              "   pip install mmpose mmdet")
        sys.exit(1)

    print(f"\n{'#'*60}")
    print(f"# STAGE 3b: ViTPose + DPoserX Pose Init")
    print(f"{'#'*60}\n")

    print("Loading ViTPose ...")
    vit_kwargs = {}
    if args.det_config:  vit_kwargs["det_config"]  = args.det_config
    if args.det_ckpt:    vit_kwargs["det_ckpt"]    = args.det_ckpt
    if args.pose_config: vit_kwargs["pose_config"] = args.pose_config
    if args.pose_ckpt:   vit_kwargs["pose_ckpt"]   = args.pose_ckpt
    vitpose = ViTPoseDetector(device=args.device, **vit_kwargs)

    print("Loading DPoserX ...")
    
    smplx_model_path = os.path.abspath(args.smplx_model_path)
    dposer_x = DPoserX(
        root=args.dposer_root,
        smplx_model_path=smplx_model_path,
        device=args.device,
        load_prior=False,           # prior loaded later during optimisation
    )

    # ── Resolve action dirs ───────────────────────────────────────────────────
    if args.action_dir:
        action_dirs = [Path(args.action_dir).resolve()]
    else:
        stage_dir    = Path(args.output_root).resolve() / args.image_name
        actions_json = stage_dir / "vlm_parser" / "keyframes.json"

        if not actions_json.exists():
            print(f"❌ keyframes.json not found: {actions_json}")
            sys.exit(1)
        with open(actions_json) as f:
            all_actions = json.load(f)

        hf_dir = stage_dir / "human_fitting"
        action_dirs = []
        for idx, action_d in enumerate(all_actions):
            obj_name  = action_d["target_object"]
            part_name = action_d.get("target_part", "") or ""
            # if obj_name.lower() in {"floor", "ground", "air"}:
            #     continue
            if args.action_index is not None and idx != args.action_index:
                continue
            key = dir_name(obj_name, None)
            # key = dir_name(obj_name, part_name)
            d   = hf_dir / f"keyframe_{idx+1:02d}_{action_d['verb']}_{key}"
            action_dirs.append(d)

    print(f"Action dirs to process: {len(action_dirs)}")

    # ── Process ───────────────────────────────────────────────────────────────
    for action_dir in action_dirs:
        print(f"\n{'─'*60}")
        print(f"  Dir: {action_dir.name}")
        print(f"{'─'*60}")
        run_vitpose_dposer(action_dir, dposer_x, vitpose, args.smplx_model_path)

    try:
        vitpose.release_gpu()
    except Exception:
        pass

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 3b complete")
    print(f"{'#'*60}")
    # if args.output_root and args.image_name:
    #     print(f"\nNext:  python run_contact_fit.py "
    #           f"--output-root {args.output_root} --image-name {args.image_name}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()