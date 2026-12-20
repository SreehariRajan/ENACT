#!/usr/bin/env python3
"""
STAGE 1 — VLM Keyframe Parsing
================================
Single VLM call: scene image + high-level text → structured keyframe plan.

Outputs
-------
  <output_root>/<image_name>/vlm_parser/
    keyframes.json    ordered keyframe list with Flux prompts baked in
    objects.json      deduplicated object-parts  (for Grounded-SAM)

keyframes.json schema (per entry)
----------------------------------
  keyframe_id:       int       1-based index
  description:       str       human-readable pose description
  contact_type:      str       "floor" (approach) | "object" (interaction)
  verb:              str       walk / step / sit / lean / grab / …
  body_part:         str       feet / L_Leg / R_Leg / gluteus / back / R_Hand / …
  target_object:     str       floor | chair | cup | …
  target_part:       str       seat | backrest | handle | ""
  orientation_angle: float     human yaw relative to camera, 0–360°
  flux_prompt:       str       Flux.1-Kontext edit prompt for this keyframe

Usage
-----
    python run_vlm_parse.py \\
        -i scene.jpg \\
        -t "walk to the chair and sit down" \\
        -o outputs/demo

    # Generate more keyframes for complex descriptions
    python run_vlm_parse.py ... --n-keyframes 5

    # Use Anthropic instead of local VLM
    python run_vlm_parse.py ... --vlm-provider anthropic

Next step
---------
    python run_full_pipeline.py  --output-root outputs/demo --image-name <stem>
"""

import argparse
import json
import sys
from pathlib import Path
import time

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

from vlm_action_parser import VLMActionParser, Keyframe


# ── helpers ───────────────────────────────────────────────────────────────────

def extract_unique_objects(keyframes: list) -> list:
    """
    Build the deduplicated object-part list that Grounded-SAM needs.
    Only "object" keyframes contribute real objects; floor keyframes are skipped
    here (floor is always appended separately as a penetration constraint).
    """
    seen: dict = {}
    for kf in keyframes:
        if kf.contact_type != "object":
            continue
        obj  = kf.target_object
        part = kf.target_part or ""
        if obj.lower() in {"floor", "ground", "air"}:
            continue
        key = (obj, part)
        if key not in seen:
            seen[key] = {
                "object": obj,
                "part":   part,
                "prompt": f"{obj}".strip() if part else obj,
                # "prompt": f"{obj} {part}".strip() if part else obj,
            }
    # Always include the floor — used as ground-plane penetration constraint
    seen[("floor", "")] = {"object": "floor", "part": "", "prompt": "floor"}
    return list(seen.values())


def print_keyframe_table(keyframes: list):
    """Print a compact ASCII table of all keyframes."""
    w = 42
    print(f"\n  {'ID':>3}  {'TYPE':>6}  {'VERB':>8}  {'BODY PART':>9}  "
          f"{'TARGET':>18}  DESCRIPTION")
    print(f"  {'─'*3}  {'─'*6}  {'─'*8}  {'─'*9}  {'─'*18}  {'─'*w}")
    for kf in keyframes:
        tp  = f".{kf.target_part}" if kf.target_part else ""
        tgt = (kf.target_object + tp)[:18]
        desc = kf.description[:w]
        print(f"  {kf.keyframe_id:>3}  {kf.contact_type:>6}  {kf.verb:>8}  "
              f"{kf.body_part:>9}  {tgt:>18}  {desc}")
    n_floor  = sum(1 for kf in keyframes if kf.contact_type == "floor")
    n_object = sum(1 for kf in keyframes if kf.contact_type == "object")
    print(f"\n  Approach keyframes (floor):      {n_floor}")
    print(f"  Interaction keyframes (object):  {n_object}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 1 — VLM Keyframe Parsing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--image",       required=True,
                        help="Scene image path (e.g. scene.jpg)")
    parser.add_argument("-t", "--text",        required=True,
                        help='High-level description, e.g. "walk to the chair and sit"')
    parser.add_argument("-o", "--output-root", required=True,
                        help="Root output dir. Files → <output_root>/<image_name>/vlm_parser/")
    parser.add_argument("--vlm-provider", choices=["local", "anthropic", "openai"],
                        default="local")
    parser.add_argument("--vlm-model",  default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--device",     default="cuda")

    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    image_name = image_path.stem
    output_dir = Path(args.output_root) / image_name / "vlm_parser"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'#'*60}")
    print(f"# STAGE 1: VLM Keyframe Parsing")
    print(f"{'#'*60}")
    print(f"  Image:       {image_path}")
    print(f"  Text:        {args.text}")
    print(f"  Provider:    {args.vlm_provider} / {args.vlm_model}")
    print(f"  Output dir:  {output_dir}  (vlm_parser/)")
    print(f"{'#'*60}\n")

    vlm = VLMActionParser(
        provider=args.vlm_provider,
        model=args.vlm_model,
        device=args.device,
    )

    _t0 = time.perf_counter()
    keyframes = vlm.parse_keyframes(
        text=args.text,
        image_path=str(image_path),
    )
    run_seconds = time.perf_counter() - _t0
    print(f"  [timing] VLM parse (run only): {run_seconds:.2f}s")
    with open(output_dir / "timing_run.json", "w") as f:
        json.dump({"stage": "1", "name": "VLM Action Parsing",
                   "run_seconds": round(run_seconds, 2)}, f, indent=2)

    vlm.release_gpu()

    print_keyframe_table(keyframes)

    # ── Derive unique objects for Grounded-SAM ────────────────────────────────
    unique_objects = extract_unique_objects(keyframes)
    print(f"\n  Unique object-parts for Grounded-SAM ({len(unique_objects)}):")
    for o in unique_objects:
        print(f"    [{o['prompt']}]")

    # ── Save outputs ──────────────────────────────────────────────────────────
    kf_path  = output_dir / "keyframes.json"
    obj_path = output_dir / "objects.json"

    with open(kf_path, "w") as f:
        json.dump([kf.to_dict() for kf in keyframes], f, indent=2)

    with open(obj_path, "w") as f:
        json.dump(unique_objects, f, indent=2)

    print(f"\n  ✓ {kf_path}")
    print(f"  ✓ {obj_path}")

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 1 complete")
    print(f"{'#'*60}")
    # print(f"\nNext:  python run_full_pipeline.py "
    #       f"--output-root {args.output_root} --image-name {image_name}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()