#!/usr/bin/env python3
"""
STAGE 3b — GVHMR Human Mesh Recovery
======================================
Reads the Flux-generated image (from Stage 3a), creates a short static video
from it, runs GVHMR to recover world-grounded SMPL-X parameters, and saves
the body pose as initialisation for the contact optimiser.

GVHMR (World-Grounded Human Motion Recovery via Gravity-View Coordinates,
SIGGRAPH Asia 2024) produces world-grounded SMPL-X with global translation
and orientation, significantly better than ViTPose+DPoserX for pose recovery.

Since GVHMR expects a video, we create a 1-second static video by repeating
the Flux image 30 times at 30fps. The -s flag tells GVHMR the camera is
static.  All frames produce the same pose — we take frame 0.

Reads from
----------
  <output_root>/<image_name>/human_fitting/keyframe_<N>_<verb>_<key>/
    flux_kontext/flux_generated.jpg     (from Stage 3a)

Output (same action folder)
----------------------------
  gvhmr/
    temp_video.mp4            — repeated-frame video (input to GVHMR)
    gvhmr_output/             — GVHMR raw output
  body_pose_init.npy          — [1, 63] axis-angle, used by Stage 3c

Usage
-----
    python run_gvhmr.py \\
        --output-root outputs/demo --image-name scene

    python run_gvhmr.py \\
        --output-root outputs/demo --image-name scene --action-index 0

    python run_gvhmr.py \\
        --action-dir outputs/demo/scene/human_fitting/keyframe_01_grab_cup
"""
import os
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))


def dir_name(obj: str, part: str) -> str:
    return f"{obj}_{part}".strip("_") if part else obj


def _create_static_video(image_path: Path, output_path: Path,
                         n_frames: int = 30, fps: int = 30):
    """Create a 1-second video by repeating a single image N times."""
    import cv2
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = img.shape[:2]
    h, w = h - h % 2, w - w % 2
    img = img[:h, :w]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    for _ in range(n_frames):
        writer.write(img)
    writer.release()
    print(f"  [GVHMR] Static video: {output_path.name}  "
          f"({n_frames}f, {fps}fps, {w}x{h})")


def run_gvhmr(action_dir: Path, gvhmr_root: str, device: str = "cuda"):
    """
    Run GVHMR for one action directory.
    Reads  flux_kontext/flux_generated.jpg
    Writes gvhmr/  body_pose_init.npy
    """
    gen_image = action_dir / "flux_kontext" / "flux_generated.jpg"
    if not gen_image.exists():
        print(f"  ❌ flux_generated.jpg not found: {gen_image}")
        return None

    gvhmr_dir = action_dir / "gvhmr"
    gvhmr_dir.mkdir(parents=True, exist_ok=True)
    video_path = gvhmr_dir / "temp_video.mp4"
    _create_static_video(gen_image, video_path)

    output_dir = gvhmr_dir / "gvhmr_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    gvhmr_script = "tools/demo/demo.py"
    # if not gvhmr_script.exists():
    #     print(f"  ❌ GVHMR demo.py not found: {gvhmr_script}")
    #     return _fallback_apose(action_dir)

    cmd = [
        sys.executable, str(gvhmr_script),
        f"--video={video_path}",
        "-s",
        f"--output_root={output_dir}",
    ]
    print(f"  [GVHMR] $ {' '.join(str(c) for c in cmd)}")

    result = subprocess.run(cmd, cwd=str(Path(gvhmr_root).resolve()))
    if result.returncode != 0:
        print(f"  ❌ GVHMR failed (code {result.returncode}) — A-pose fallback.")
        return _fallback_apose(action_dir)

    # ── Extract body_pose from GVHMR output ───────────────────────────────
    body_pose = None
    
    pt_path = output_dir / "temp_video" / "hmr4d_results.pt"
    try:
        data = torch.load(pt_path)
        print(f"  [GVHMR] Loaded {pt_path.name} with keys: {list(data.keys())}")
        data = data["smpl_params_global"]
        if "body_pose" in data:
            bp = data["body_pose"]
            if bp.ndim == 2:
                bp = bp[0:1]
            elif bp.ndim == 1:
                bp = bp[None]
            body_pose = torch.tensor(bp, dtype=torch.float32)
            print(f"  [GVHMR] body_pose from {pt_path.name}  "
                    f"shape={bp.shape}  norm={np.linalg.norm(bp):.4f}")
            if "global_orient" in data:
                go = data["global_orient"]
                if go.ndim == 2:
                    go = go[0:1]
                np.save(str(action_dir / "global_orient_init.npy"), go)
                print(f"  [GVHMR] + global_orient_init.npy")
    except Exception as e:
        print(f"  [GVHMR] skip {pt_path.name}: {e}")

    if body_pose is None:
        print(f"  ⚠  No body_pose in GVHMR output — A-pose.")
        body_pose = torch.zeros(1, 63)

    pose_path = action_dir / "body_pose_init.npy"
    np.save(str(pose_path), body_pose.detach().cpu().numpy())
    print(f"  ✓ body_pose_init.npy  (norm={body_pose.norm():.4f})")
    return body_pose


def _fallback_apose(action_dir: Path):
    bp = torch.zeros(1, 63)
    np.save(str(action_dir / "body_pose_init.npy"), bp.numpy())
    print(f"  ✓ body_pose_init.npy  (A-pose fallback)")
    return bp


def main():
    parser = argparse.ArgumentParser(
        description="Stage 3b — GVHMR pose initialisation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--image-name",  default=None)
    parser.add_argument("--action-dir",  default=None,
                        help="Explicit keyframe dir (skips keyframes.json)")
    parser.add_argument("--action-index", type=int, default=None)
    parser.add_argument("--gvhmr-root",       default="src/GVHMR",
                        help="Path to GVHMR repo root")
    parser.add_argument("--smplx-model-path", default="./deps/body_models")
    parser.add_argument("--device",           default="cuda")

    args = parser.parse_args()

    if args.action_dir is None and (args.output_root is None or args.image_name is None):
        parser.error("Provide either --action-dir  OR  --output-root + --image-name")

    print(f"\n{'#'*60}")
    print(f"# STAGE 3b: GVHMR Pose Init")
    print(f"{'#'*60}\n")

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
            if args.action_index is not None and idx != args.action_index:
                continue
            key = dir_name(action_d["target_object"], None)
            d = hf_dir / f"keyframe_{idx+1:02d}_{action_d['verb']}_{key}"
            action_dirs.append(d)

    print(f"Action dirs: {len(action_dirs)}")

    for action_dir in action_dirs:
        print(f"\n{'─'*60}")
        print(f"  Dir: {action_dir.name}")
        print(f"{'─'*60}")
        run_gvhmr(action_dir, args.gvhmr_root, args.device)

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 3b complete")
    print(f"{'#'*60}")
    # if args.output_root and args.image_name:
    #     print(f"\nNext:  python run_contact_fit.py "
    #           f"--output-root {args.output_root} --image-name {args.image_name}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()