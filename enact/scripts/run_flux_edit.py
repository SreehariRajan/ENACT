#!/usr/bin/env python3
"""
STAGE 3a — Flux.1-Kontext Image Editing  (per keyframe)
=========================================================
Crops the scene image around the target object bounding box and edits it
with Flux.1-Kontext using the VLM-written flux_prompt from keyframes.json.

The prompt was written by the VLM in Stage 1 and is specifically designed to:
  - Add a realistic full-body person in the described pose
  - NOT remove, alter, or replace anything else in the scene

Falls back to the generic build_flux_prompt() only if the keyframe has an
empty flux_prompt or --no-vlm-prompt is passed.

Reads from
----------
  <stage_dir>/vlm_parser/keyframes.json                  (Stage 1)
  <stage_dir>/objects/<key>/gsam/boxes_xyxy.npy  (Stage 2)

Writes to
---------
  <stage_dir>/human_fitting/keyframe_<N>_<verb>_<key>/
    flux_kontext/
      flux_crop_input.jpg   expanded crop sent to Flux
      flux_generated.jpg    Flux-edited result  ← Stage 3b input
      flux_prompt.txt       exact prompt used (for traceability)

Usage
-----
    # All 3 keyframes (floor → full image, object → bbox crop)
    python run_flux_edit.py \\
        --output-root outputs/demo \\
        --image-name  scene \\
        --image       path/to/scene.jpg

    # Single keyframe by 0-based index
    python run_flux_edit.py ... --keyframe-index 2

    # Skip Flux (save raw crop only)
    python run_flux_edit.py ... --no-flux

    # Ignore VLM prompt, use generic fallback
    python run_flux_edit.py ... --no-vlm-prompt

Previous step
-------------
    python run_full_pipeline.py  --output-root ... --image-name ...

Next step
---------
    python run_vitpose_dposer.py --output-root ... --image-name ...
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple
import time

import cv2
import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

from flux_pose_initializer import (
    FluxKontextPoseInitializer,
    build_flux_prompt,
    expand_bbox,
    HAS_FLUX,
)
from dposer_x import DPoserX


# ── helpers ───────────────────────────────────────────────────────────────────

def dir_name(obj: str, part: str) -> str:
    return f"{obj}_{part}".strip("_") if part else obj


def load_bbox(
    output_root: Path, image_name: str, key: str
) -> Optional[Tuple[int, int, int, int]]:
    npy = (output_root / image_name / "objects" / key
           / "gsam" / "boxes_xyxy.npy")
    if npy.exists():
        boxes = np.load(str(npy))
        return tuple(int(v) for v in boxes[0])
    return None


def load_keyframes(stage_dir: Path) -> list:
    """Load keyframes.json. Raises if missing."""
    kf_path = stage_dir / "vlm_parser" / "keyframes.json"
    if not kf_path.exists():
        raise FileNotFoundError(
            f"keyframes.json not found: {kf_path}\n"
            "Run run_vlm_parse.py first.")
    with open(kf_path) as f:
        return json.load(f)


def get_flux_prompt(kf: dict, use_vlm_prompt: bool) -> Tuple[str, str]:
    """
    Return (prompt, source_label).
    Prefers VLM-written prompt from keyframes.json; falls back to generic.
    """
    vlm = (kf.get("flux_prompt") or "").strip()
    if use_vlm_prompt and vlm:
        return vlm, "VLM (keyframes.json)"
    generic = build_flux_prompt(
        action_verb=kf["verb"],
        body_part=kf["body_part"],
        target_object=kf["target_object"],
    )
    return generic, "generic fallback"


def run_flux_for_keyframe(
    kf: dict,
    scene_image_path: str,
    bbox_xyxy: Optional[Tuple[int, int, int, int]],  # None → full image
    output_dir: Path,
    flux_model: str,
    flux_guidance_scale: float,
    flux_steps: int,
    device: str,
    use_flux: bool,
    use_vlm_prompt: bool,
    dposer_root: str,
    smplx_model_path: str,
    flux_seed: int
):
    output_dir.mkdir(parents=True, exist_ok=True)
    flux_dir = output_dir / "flux_kontext"
    flux_dir.mkdir(parents=True, exist_ok=True)

    # ── Crop or full image ────────────────────────────────────────────────────
    img = cv2.imread(str(scene_image_path))
    if img is None:
        print(f"  ❌ Cannot read image: {scene_image_path}")
        return
    H, W = img.shape[:2]

    if bbox_xyxy is not None:
        # Object keyframe: crop around the bounding box
        x1, y1, x2, y2 = expand_bbox(bbox_xyxy, (W, H),
                                      expand_w=0.40, keep_full_height=True)
        crop = img.copy()
        # crop = img[y1:y2, x1:x2].copy()
        print(f"  [crop]  Using full image")
        # print(f"  [crop]  bbox ({x1},{y1})→({x2},{y2})  from {W}×{H}")
    else:
        # Floor keyframe: use the full scene image
        crop = img.copy()
        print(f"  [crop]  full image  {W}×{H}")

    cv2.imwrite(str(flux_dir / "flux_crop_input.jpg"), crop)

    # ── Resolve prompt ────────────────────────────────────────────────────────
    prompt, source = get_flux_prompt(kf, use_vlm_prompt)
    print(f"  [prompt source]  {source}")
    print(f"  [prompt]  {prompt}")
    (flux_dir / "flux_prompt.txt").write_text(prompt)

    # ── Flux edit ─────────────────────────────────────────────────────────────
    gen_path = flux_dir / "flux_generated.jpg"
    run_seconds = None   
    if use_flux and HAS_FLUX:
        dposer_x = DPoserX(
            root=dposer_root,
            smplx_model_path=smplx_model_path,
            device=device,
            load_prior=False,
        )
        initializer = FluxKontextPoseInitializer(
            dposer_x=dposer_x,
            device=device,
            use_flux=True,
            skip_flux=False,
            flux_model_id=flux_model,
            flux_guidance_scale=flux_guidance_scale,
            flux_steps=flux_steps,
            save_intermediates=True,
        )
        try:
            import torch
            _cuda = isinstance(device, str) and device.startswith("cuda")
            if _cuda: torch.cuda.synchronize()
            _t0 = time.perf_counter()
            gen_bgr = initializer._run_flux(crop, prompt,seed=flux_seed)
            if _cuda: torch.cuda.synchronize()
            run_seconds = time.perf_counter() - _t0
            print(f"  [timing] Flux run only (KF): {run_seconds:.2f}s")
            initializer.release_flux()
        except Exception as e:
            print(f"  [Flux] failed: {e}  — saving raw crop.")
            gen_bgr = crop
    else:
        print("  [Flux] disabled — saving raw crop.")
        gen_bgr = crop

    cv2.imwrite(str(gen_path), gen_bgr)
    print(f"  ✓ {gen_path}")
    return run_seconds


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 3a — Flux image editing per keyframe",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--image-name",  required=True)
    parser.add_argument("--image",       required=True,
                        help="Path to original scene image")

    parser.add_argument("--keyframe-index", type=int, default=None,
                        help="Process only this keyframe (0-based). Default: all.")
    parser.add_argument("--bbox", nargs=4, type=int,
                        metavar=("X1", "Y1", "X2", "Y2"),
                        help="Override bbox (only with --keyframe-index)")

    parser.add_argument("--flux-model",
                        default="black-forest-labs/FLUX.1-Kontext-dev")
    parser.add_argument("--flux-guidance-scale", type=float, default=2.5)
    parser.add_argument("--flux-steps",          type=int,   default=28)
    parser.add_argument("--dposer-root",          default="src/DPoser-X")
    parser.add_argument("--smplx-model-path",     default="./deps/body_models")
    parser.add_argument("--device",               default="cuda")

    parser.add_argument("--no-flux",       action="store_true",
                        help="Save raw crop instead of running Flux")
    parser.add_argument("--no-vlm-prompt", action="store_true",
                        help="Ignore VLM prompt from keyframes.json; "
                             "use generic build_flux_prompt() instead")
    parser.add_argument("--flux-seed", type=int, default=None,
                    help="Fixed Flux.1-Kontext seed for reproducible generation.")

    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    image_name  = args.image_name
    stage_dir   = output_root / image_name

    # Load
    try:
        raw_keyframes = load_keyframes(stage_dir)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)

    # Filter by index if requested
    if args.keyframe_index is not None:
        if args.keyframe_index >= len(raw_keyframes):
            print(f"❌ --keyframe-index {args.keyframe_index} out of range "
                  f"(0–{len(raw_keyframes)-1})")
            sys.exit(1)
        selected = [(args.keyframe_index, raw_keyframes[args.keyframe_index])]
    else:
        selected = list(enumerate(raw_keyframes))

    # All keyframes are processed:
    #   contact_type="object" → bbox crop around the target object
    #   contact_type="floor"  → full scene image (no specific object to crop)

    print(f"\n{'#'*60}")
    print(f"# STAGE 3a: Flux Image Editing")
    print(f"{'#'*60}")
    print(f"  image name:  {image_name}")
    print(f"  keyframes:   {len(selected)} (floor→full image, object→bbox crop)")
    print(f"  Flux:        {'disabled' if args.no_flux else 'enabled'}")
    print(f"  prompt src:  {'generic fallback' if args.no_vlm_prompt else 'VLM (keyframes.json)'}")
    print(f"{'#'*60}\n")

    total_run = 0.0
    n_runs = 0
    for _, kf in selected:
        obj_name     = kf["target_object"]
        part_name    = kf.get("target_part") or ""
        key          = dir_name(obj_name, None)
        # key          = dir_name(obj_name, part_name)
        kf_id        = kf["keyframe_id"]
        verb         = kf["verb"]
        contact_type = kf.get("contact_type", "floor")

        # Resolve bbox:
        #   object keyframes → crop around the target object bbox
        #   floor keyframes  → None (full scene image used)
        if contact_type == "object":
            if args.bbox and args.keyframe_index is not None:
                bbox = tuple(args.bbox)
            else:
                bbox = load_bbox(output_root, image_name, key)
                if bbox is None:
                    print(f"  ⚠  KF{kf_id:02d} [{key}]: bbox not found, "
                          f"falling back to full image.")
        else:
            bbox = None  # floor keyframe → full image
            print(f"  Skipping flux edit for KF{kf_id:02d} [{contact_type}] since, trajectory module will handle trajectory.")
            continue

        out_dir = (stage_dir / "human_fitting"
                   / f"keyframe_{kf_id:02d}_{verb}_{key}")

        print(f"\n  KF{kf_id:02d} [{contact_type:>6}]  "
              f"{verb} ({kf['body_part']} → {obj_name})")
        print(f"  {kf.get('description', '')}")
        print(f"  crop: {'bbox ' + str(bbox) if bbox else 'full image'}")
        print(f"  output → {out_dir.name}")

        rs = run_flux_for_keyframe(
            kf=kf,
            scene_image_path=args.image,
            bbox_xyxy=bbox,
            output_dir=out_dir,
            flux_model=args.flux_model,
            flux_guidance_scale=args.flux_guidance_scale,
            flux_steps=args.flux_steps,
            device=args.device,
            use_flux=not args.no_flux,
            use_vlm_prompt=not args.no_vlm_prompt,
            dposer_root=args.dposer_root,
            smplx_model_path=args.smplx_model_path,
            flux_seed=args.flux_seed
        )
        if rs is not None:
            total_run += rs
            n_runs += 1
    
    with open(stage_dir / "flux_timing_run.json", "w") as f:
        json.dump({"stage": "3a", "name": "Flux Image Editing",
                   "run_seconds": round(total_run, 2), "n_keyframes": n_runs},
                  f, indent=2)

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 3a complete")
    print(f"{'#'*60}")
    print(f"\nOutputs: {stage_dir}/human_fitting/keyframe_*/flux_kontext/")
    # print(f"\nNext:  python run_vitpose_dposer.py "
    #       f"--output-root {args.output_root} --image-name {image_name}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()