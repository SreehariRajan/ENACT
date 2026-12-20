#!/usr/bin/env python3
"""
STAGE 2.1 — Metric Scale from MoGe-2
======================================
Runs MoGe-2 on the scene image to obtain a metric-scale point map, then
computes `metres_per_moge_unit` by comparing MoGe-2's metric depths with
MoGe v1's affine-invariant depths (already saved by Stage 2).

This replaces the fragile "assume 2.5m room height" heuristic in
set_scene_scale() with a data-driven metric scale.

Reads from
----------
  <stage_dir>/scene/moge/points.npy   ← MoGe v1 (Stage 2)
  <stage_dir>/scene/moge/mask_with_edge.npy

Writes to
---------
  <stage_dir>/scene/moge2/points.npy  ← MoGe-2 metric points
  <stage_dir>/constants.json                        ← metres_per_moge_unit
                                                      + human_mesh_scale

Usage
-----
    python run_moge2_scale.py \\
        --output-root outputs/demo \\
        --image-name  trial \\
        --smplx-model-path deps/body_models

    # Custom MoGe-2 model
    python run_moge2_scale.py \\
        --output-root outputs/demo \\
        --image-name  trial \\
        --moge2-model Ruicheng/moge-2-vitl-normal

Previous step
-------------
    Stage 2 (MoGe v1 scene extraction)

Next step
---------
    Stage 2.7 (run_build_floor.py) or Stage 3c (run_contact_fit.py)
    Both read metres_per_moge_unit from constants.json.
"""

import argparse
import json
import sys
from pathlib import Path
import time
import numpy as np
import torch

def run_moge2_inference(image_path: str, model_name: str, device: str = "cuda") -> dict:
    """
    Run MoGe-2 on a single image.

    Returns dict with:
        points  : [H, W, 3]  metric-scale point map (OpenCV coords: x-right, y-down, z-forward)
        depth   : [H, W]     metric depth
        mask    : [H, W]     validity mask
    """
    import cv2
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(model_name).to(device)
    model.eval()

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    input_tensor = torch.tensor(
        img_rgb / 255.0, dtype=torch.float32, device=device
    ).permute(2, 0, 1)  # [3, H, W]

    with torch.no_grad():
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        _t0 = time.perf_counter()
        output = model.infer(input_tensor)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        run_seconds = time.perf_counter() - _t0
    print(f"  [timing] MoGe-2 infer (run only): {run_seconds:.2f}s")

    return {
        "points": output["points"].cpu().numpy(),
        "depth":  output["depth"].cpu().numpy(),
        "mask":   output["mask"].cpu().numpy(),
        "run_seconds": run_seconds,          # ← add this
    }


def compute_scale_from_moge2(
    pts_v1:  np.ndarray,   # [N, 3]  MoGe v1 points (affine-invariant, arbitrary units)
    pts_v2:  np.ndarray,   # [N, 3]  MoGe-2 points (metric metres)
    mask:    np.ndarray,   # [N]     valid points mask
) -> float:
    """
    Compute metres_per_moge_unit by comparing MoGe v1 vs MoGe v2 depths.

    Both point clouds have the same pixel layout (point i in v1 ↔ point i in v2).
    MoGe v2 is in metres, MoGe v1 is in arbitrary units.  The scale factor is
    the robust median ratio of their depths (Z values, which are both positive
    and correspond to the same physical distance).

    Returns metres_per_moge_unit : float
    """
    valid = mask & np.isfinite(pts_v1).all(axis=1) & np.isfinite(pts_v2).all(axis=1)

    z_v1 = pts_v1[valid, 2]   # MoGe v1 depth (arbitrary units)
    z_v2 = pts_v2[valid, 2]   # MoGe v2 depth (metric metres)

    # Filter out near-zero depths to avoid division instability
    depth_ok = (np.abs(z_v1) > 1e-4) & (np.abs(z_v2) > 1e-4)
    z_v1 = z_v1[depth_ok]
    z_v2 = z_v2[depth_ok]

    if len(z_v1) < 100:
        print(f"  ⚠  Too few valid depth pairs ({len(z_v1)}) — falling back to 1.0")
        return 1.0

    # Robust scale: median ratio
    ratios = z_v2 / z_v1
    metres_per_moge_unit = float(np.median(ratios))

    # Also compute via least-squares as a sanity check
    # scale_ls = (z_v1 @ z_v2) / (z_v1 @ z_v1)  — minimises ||z_v2 - s*z_v1||^2
    scale_ls = float(np.dot(z_v1, z_v2) / np.dot(z_v1, z_v1))

    print(f"  [scale] median ratio:      {metres_per_moge_unit:.6f}")
    print(f"  [scale] least-squares:     {scale_ls:.6f}")
    print(f"  [scale] valid depth pairs: {len(z_v1):,}")
    print(f"  [scale] ratio std:         {float(np.std(ratios)):.6f}")

    return metres_per_moge_unit


def compute_human_mesh_scale(
    metres_per_moge_unit: float,
    smplx_model_path:     str,
    device:               str = "cpu",
) -> float:
    """
    Derive human_mesh_scale from metres_per_moge_unit.

    human_mesh_scale converts SMPL-X native coordinates → MoGe scene units:
        scene_verts = smplx_verts * human_mesh_scale

    A 1.70m person in SMPL-X native has height = smplx_raw_height.
    In MoGe units the same 1.70m person should have height = 1.70 / metres_per_moge_unit.
    So: human_mesh_scale = (1.70 / metres_per_moge_unit) / smplx_raw_height
    """
    try:
        # Suppress chumpy warnings
        import warnings
        warnings.filterwarnings("ignore")
        import smplx as _smplx

        _path = Path(smplx_model_path)
        _mdir = str(_path.parent) if _path.suffix == ".pkl" else str(_path)
        model = _smplx.create(
            _mdir, model_type="smplx", gender="neutral",
            num_betas=10, batch_size=1, use_pca=False,
        ).to(device)

        with torch.no_grad():
            out = model(
                betas=torch.zeros(1, 10, device=device),
                global_orient=torch.zeros(1, 3, device=device),
                body_pose=torch.zeros(1, 63, device=device),
                transl=torch.zeros(1, 3, device=device),
            )
            v = out.vertices[0]
            smplx_raw_height = float((v[:, 1].max() - v[:, 1].min()).item())

        human_height_moge = 1.70 / metres_per_moge_unit
        human_mesh_scale  = human_height_moge / smplx_raw_height

        print(f"  [scale] smplx_raw_height:  {smplx_raw_height:.4f}")
        print(f"  [scale] human_height_moge: {human_height_moge:.4f}")
        print(f"  [scale] human_mesh_scale:  {human_mesh_scale:.4f}")

        return human_mesh_scale

    except Exception as e:
        print(f"  ⚠  Could not compute human_mesh_scale: {e}")
        return 1.0


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2.1 — Metric scale from MoGe-2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root",      required=True)
    parser.add_argument("--image-name",       required=True)
    parser.add_argument("--smplx-model-path", default="./deps/body_models")
    parser.add_argument("--moge2-model",      default="Ruicheng/moge-2-vitl-normal",
                        help="HuggingFace model name or local path for MoGe-2")
    parser.add_argument("--device",           default="cuda")
    parser.add_argument("--force-recompute",  action="store_true",
                        help="Re-run MoGe-2 even if points.npy already exists")
    args = parser.parse_args()

    stage_dir = Path(args.output_root).resolve() / args.image_name
    moge1_dir = stage_dir / "scene" / "moge"
    moge2_dir = stage_dir / "scene" / "moge2"
    moge2_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"# STAGE 2.1: Metric Scale from MoGe-2")
    print(f"{'#'*60}")
    print(f"  scene:      {args.image_name}")
    print(f"  moge1 dir:  {moge1_dir}")
    print(f"  moge2 dir:  {moge2_dir}")
    print(f"{'#'*60}\n")

    # ── Check prerequisites ───────────────────────────────────────────────────
    v1_pts_path = moge1_dir / "points.npy"
    if not v1_pts_path.exists():
        print(f"❌ MoGe v1 points not found: {v1_pts_path}")
        print("   Run Stage 2 (MoGe v1) first.")
        sys.exit(1)

    # Find the input image
    image_path = None
    for ext in [".jpg", ".jpeg", ".png"]:
        p = stage_dir / f"{args.image_name}{ext}"
        if p.exists():
            image_path = str(p)
            break
    if image_path is None:
        # Check parent dirs
        for ext in [".jpg", ".jpeg", ".png"]:
            p = Path(args.output_root).resolve() / f"{args.image_name}{ext}"
            if p.exists():
                image_path = str(p)
                break
    if image_path is None:
        print(f"❌ Input image not found for: {args.image_name}")
        sys.exit(1)
    print(f"  Input image: {image_path}")

    # ── Run MoGe-2 ────────────────────────────────────────────────────────────
    v2_pts_path = moge2_dir / "points.npy"
    run_seconds = None                        # ← default: cache hit = no run
    if v2_pts_path.exists() and not args.force_recompute:
        print(f"  MoGe-2 points already exist — loading from cache.")
        pts_v2_hw = np.load(str(v2_pts_path))
    else:
        print(f"  Running MoGe-2 inference ...")
        result = run_moge2_inference(image_path, args.moge2_model, args.device)
        pts_v2_hw   = result["points"]
        run_seconds = result["run_seconds"]   # ← capture
        np.save(str(v2_pts_path), pts_v2_hw.astype(np.float32))
        print(f"  ✓ Saved MoGe-2 points → {v2_pts_path}")
        print(f"    shape: {pts_v2_hw.shape}  "
              f"depth range: [{pts_v2_hw[:,:,2].min():.3f}, {pts_v2_hw[:,:,2].max():.3f}] m")
    
    with open(moge2_dir / "timing_run.json", "w") as f:
        json.dump({"stage": "2.1", "name": "Metric Scale (MoGe-2)",
                   "run_seconds": round(run_seconds, 2) if run_seconds is not None else None},
                  f, indent=2)

    # ── Load MoGe v1 points ───────────────────────────────────────────────────
    pts_v1_hw = np.load(str(v1_pts_path))   # [H, W, 3] or [H*W, 3]
    print(f"  MoGe v1 points shape: {pts_v1_hw.shape}")
    print(f"  MoGe v2 points shape: {pts_v2_hw.shape}")

    # Flatten to [N, 3]
    pts_v1 = pts_v1_hw.reshape(-1, 3).astype(np.float32)
    pts_v2 = pts_v2_hw.reshape(-1, 3).astype(np.float32)

    # Ensure same number of points (both from the same image, same resolution)
    if len(pts_v1) != len(pts_v2):
        print(f"  ⚠  Point count mismatch: v1={len(pts_v1):,} vs v2={len(pts_v2):,}")
        print(f"     Images may have different resolutions. Using min overlap.")
        n = min(len(pts_v1), len(pts_v2))
        pts_v1 = pts_v1[:n]
        pts_v2 = pts_v2[:n]

    # Validity mask — use MoGe v1's mask_with_edge if available
    mask = np.isfinite(pts_v1).all(axis=1) & np.isfinite(pts_v2).all(axis=1)
    mask_path = moge1_dir / "mask_with_edge.npy"
    if mask_path.exists():
        moge_mask = np.load(str(mask_path)).flatten().astype(bool)
        if len(moge_mask) == len(mask):
            mask = mask & moge_mask
            print(f"  Applied mask_with_edge.npy ({int(mask.sum()):,} valid pts)")
    print(f"  Valid points for scale: {int(mask.sum()):,} / {len(mask):,}")

    # ── Compute scale ─────────────────────────────────────────────────────────
    print(f"\n  Computing metres_per_moge_unit ...")
    metres_per_moge_unit = compute_scale_from_moge2(pts_v1, pts_v2, mask)

    # ── Compute human_mesh_scale ──────────────────────────────────────────────
    print(f"\n  Computing human_mesh_scale ...")
    human_mesh_scale = compute_human_mesh_scale(
        metres_per_moge_unit, args.smplx_model_path, args.device,
    )

    # ── Save to constants.json ────────────────────────────────────────────────
    constants_path = stage_dir / "constants.json"
    constants = {}
    if constants_path.exists():
        with open(constants_path) as f:
            constants = json.load(f)
    constants["metres_per_moge_unit"] = round(metres_per_moge_unit, 6)
    constants["human_mesh_scale"]     = round(human_mesh_scale, 6)
    constants["scale_source"]         = "moge2"
    with open(constants_path, "w") as f:
        json.dump(constants, f, indent=2)

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 2.1 complete")
    print(f"{'#'*60}")
    print(f"  metres_per_moge_unit: {metres_per_moge_unit:.6f}")
    print(f"  human_mesh_scale:     {human_mesh_scale:.6f}")
    print(f"  scale_source:         moge2")
    print(f"  saved to:             {constants_path}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
