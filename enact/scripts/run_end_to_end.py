#!/usr/bin/env python3
"""
End-to-End ENACT Pipeline
================================
Orchestrates all stages by calling the standalone scripts.
Use  --image-name  (the image file stem) to select / resume a specific scene.

Pipeline stages
---------------
  0    Resize Input Image  (matches Flux internal resizing logic)
  1    VLM Parsing         run_vlm_parse.py
  2    3D Extraction       run_full_pipeline.py      (per object)
  2.5  SAM3D Align         run_sam3d_align.py        (per unique object)
  3a   Flux Edit           run_flux_edit.py          (per action)
  3b.5 InteractVLM         run_interactvlm.py        (per object keyframe)
  3b   ViTPose + DPoserX   run_vitpose_dposer.py     (per action)
  3c   Contact Fit         run_contact_fit.py        (per action)
  4   Trajectory Gen     run_trajectory_gen.py          (floor plane + A* + constraints.json)
  5   Motion Infill      run_constraints_to_motion.py   (normalise → Kimodo → denormalise)
  6   Visualization       run_visualize_motion.py

Output folder structure
-----------------------
  <output_root>/
    <image_name>/
      image_name -> ewsized input image for Flux (matches FluxKontextPipeline internal resizing logic)
      vlm_parser/
        keyframes.json
        objects.json
      objects/
        <object_key>/
          gsam/  moge/  lifted_3d/
      human_fitting/
        keyframe_01_<verb>_<key>/
          flux_kontext/  vitpose/  dposerx_fit/  contacts/
          body_pose_init.npy
          optimized_human_pose.ply
          optimized_human_pose.npz
      trajectory/
        constraints.json
        floor_plane.json
        walkable_floor.npy
        trajectory_in_scene.ply
      motion/
        world_space/
          constraints_normalised.json
          output.npz
          render.mp4

Usage
-----
    python run_end_to_end.py \\
        -i scene.jpg \\
        -t "walk to the chair, sit down, grab the cup" \\
        -o outputs/demo \\
        --device cuda

    # Resume from stage 3a (skip VLM + 3D extraction)
    python run_end_to_end.py \\
        -i scene.jpg -t "..." -o outputs/demo \\
        --skip-vlm --skip-3d

    # Skip Flux generation (reuse existing flux_generated.jpg)
    python run_end_to_end.py ... --skip-flux

    # Disable Flux entirely
    python run_end_to_end.py ... --no-flux

Skip flags
----------
    --skip-vlm          Stage 1    (reuse vlm_parser/keyframes.json + objects.json)
    --skip-3d           Stage 2    (reuse gsam / moge / lifted_3d)
    --skip-sam3d        Stage 2.5  (reuse sam3d/mesh_origin.obj)
    --skip-flux         Stage 3a   (reuse flux_generated.jpg)
    --skip-interactvlm  Stage 3b.5 (reuse interactvlm/ contact outputs)
    --skip-vitpose      Stage 3b   (reuse body_pose_init.npy)
    --skip-contact      Stage 3c   (reuse optimized_human_pose.npz)
    --skip-trajectory   Stage 4    (reuse trajectory/constraints.json)
    --skip-motion       Stage 5    (reuse output.npz)
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import atexit
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import json
import time


# ── helpers ───────────────────────────────────────────────────────────────────

def flux_compatible_size(W: int, H: int, max_area: int = 1024 * 1024) -> tuple:
    """
    Compute the exact (new_w, new_h) that FluxKontextPipeline would internally
    snap to — so our pre-resize matches Flux's output dimensions exactly and the
    "Generation height and width have been adjusted" warning never fires.

    Flux's formula (from diffusers pipeline_flux_kontext.py):
      1. Preserve aspect ratio
      2. Scale so W * H ≈ max_area  (default 1024²)
      3. Snap both dims to nearest multiple of 16
    """
    import math
    aspect = W / H
    new_h  = math.sqrt(max_area / aspect)
    new_w  = aspect * new_h
    new_w  = max(16, round(new_w / 16) * 16)
    new_h  = max(16, round(new_h / 16) * 16)
    return int(new_w), int(new_h)

def resize_for_flux(image_path: Path, output_dir: Path, max_area: int = 1024 * 1024) -> Path:
    """
    Resize the input image to the exact dimensions FluxKontextPipeline would
    internally compute — so every downstream stage (GSAM, MoGe, Flux) works in
    one consistent coordinate space and Flux never re-adjusts the dimensions.

    Formula: preserve aspect ratio, scale to max_area total pixels, snap to
    multiples of 16  (matches diffusers FluxKontextPipeline internal logic).

    Saves as <output_dir>/input_resized.jpg and writes image_info.json.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    H, W    = img.shape[:2]
    new_w, new_h = flux_compatible_size(W, H, max_area)
    out_path = output_dir / f"{image_path.stem}.jpg"

    if (new_w, new_h) == (W, H):
        import shutil
        shutil.copy2(str(image_path), str(out_path))
        print(f"  [resize]  {W}×{H} already Flux-compatible — copied")
    else:
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(out_path), resized)
        print(f"  [resize]  {W}×{H} ({W*H/1e6:.2f}MP)  →  "
              f"{new_w}×{new_h} ({new_w*new_h/1e6:.2f}MP)  "
              f"[multiples of 16, matches Flux internal dims]")

    json.dump(
        {"original": str(image_path), "resized": str(out_path), "image_name": out_path.parent.name},
        open(output_dir / "image_info.json", "w"),
        indent=2,
    )

    return out_path

# Held for the lifetime of the process: if this is garbage-collected its stdin
# pipe closes, tee exits, and every later write to fd 1/2 hits a dead pipe.
_TEE_PROC = None


def start_tee(log_path: Path):
    """Mirror everything on stdout/stderr into log_path.

    Redirects at the file-descriptor level so output from the stage
    subprocesses lands in the log as well, while still showing live
    in the terminal.
    """
    global _TEE_PROC

    log_path.parent.mkdir(parents=True, exist_ok=True)

    tee = shutil.which("tee")
    if tee is None:
        print("  [log] 'tee' not found — no log file written")
        return None

    with open(log_path, "a") as f:
        f.write(f"\n{'='*60}\n# run started {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                f"# {' '.join(sys.argv)}\n{'='*60}\n")

    sys.stdout.flush()
    sys.stderr.flush()

    saved_stdout = os.dup(1)
    _TEE_PROC = subprocess.Popen(
        [tee, "-a", str(log_path)],
        stdin=subprocess.PIPE,
        stdout=saved_stdout,
        stderr=subprocess.DEVNULL,
    )
    os.close(saved_stdout)

    os.dup2(_TEE_PROC.stdin.fileno(), 1)
    os.dup2(_TEE_PROC.stdin.fileno(), 2)

    # fd 1 is a pipe now, so Python would block-buffer our own prints and they
    # would land out of order relative to the stage subprocesses.
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    atexit.register(_stop_tee)

    print(f"  [log] terminal output -> {log_path}")
    return _TEE_PROC


def _stop_tee():
    """Flush our output and let tee drain before the process goes away."""
    if _TEE_PROC is None:
        return
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        _TEE_PROC.stdin.close()
        _TEE_PROC.wait(timeout=10)
    except Exception:
        pass


def run_cmd(description: str, cmd: list):
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(str(c) for c in cmd)}\n")
    
    start = time.perf_counter()
    result = subprocess.run(cmd)
    elapsed = time.perf_counter() - start
    
    if result.returncode != 0:
        print(f"\n❌  {description} failed!")
        sys.exit(result.returncode)
        
    return elapsed

def main():
    parser = argparse.ArgumentParser(
        description="ENACT end-to-end pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Core I/O
    parser.add_argument("-i", "--image",       required=True,
                        help="Input scene image path")
    parser.add_argument("-t", "--text",        required=True,
                        help='Action description, e.g. "sit on the chair"')
    parser.add_argument("-o", "--output-root", required=True,
                        help="Root output directory")
    parser.add_argument('--fov-x', type=float, default=None,
                    help='Known horizontal FOV in degrees (from cam.json fov_x_deg). '
                         'If set, MoGe uses it instead of predicting focal length.')

    # Model paths
    parser.add_argument("--sam-checkpoint",   default="deps/sam_vit_h_4b8939.pth")
    parser.add_argument("--bert-path",        default="deps/bert-base-uncased")
    parser.add_argument("--gdino-checkpoint",
                        default="deps/GroundingDINO/groundingdino_swinb_cogcoor.pth")
    parser.add_argument("--smplx-model-path", default="./deps/body_models")
    parser.add_argument("--dposer-root",      default="src/DPoser-X")
    parser.add_argument("--flux-model",
                        default="black-forest-labs/FLUX.1-Kontext-dev")
    parser.add_argument("--flux-guidance-scale", type=float, default=2.5)
    parser.add_argument("--flux-steps",          type=int,   default=28)
    parser.add_argument("--device",              default="cuda")

    # VLM
    parser.add_argument("--vlm-provider",
                        choices=["local","anthropic","openai"], default="local")
    parser.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    
    #Image resize
    parser.add_argument("--max-area", type=int, default=1024*1024,
                        help="Max pixel area for input image resize (default 1024²). "
                             "Matches FluxKontextPipeline internal formula exactly.")

    # Trajectory generation (Stage 4)
    parser.add_argument("--astar-cell-size",    type=float, default=0.05,
                        help="A* grid resolution in metres")
    parser.add_argument("--walkable-clearance", type=float, default=0.6,
                        help="Min headroom above floor (m) — person height")
    # parser.add_argument("--walkable-radius",    type=float, default=0.5,
    parser.add_argument("--walkable-radius",    type=float, default=0.4,
                        help="XZ obstacle buffer radius (m)")
    parser.add_argument("--approach-speed",     type=float, default=0.5,
                        help="Walking speed in m/s for frame count")
    parser.add_argument("--tail-frames",        type=int,   default=0,
                        help="Frames reserved for interaction phase 2 (sit/grab transition)")
    parser.add_argument("--interaction-frames", type=int, default=60,
                        help="Frames for interaction phase (phase 2 Kimodo). ")
    # parser.add_argument("--interaction-frames", type=int, default=30,
    #                     help="Frames for interaction phase (phase 2 Kimodo). ")
    parser.add_argument("--no-snap-start",      action="store_true",
                        help="Use raw camera-floor position as trajectory start instead "
                             "of snapping to nearest walkable point.")

    # Skip flags
    parser.add_argument("--skip-vlm",     action="store_true",
                        help="Skip stage 1 (reuse existing actions/objects.json)")
    parser.add_argument("--skip-3d",      action="store_true",
                        help="Skip stage 2 (reuse 3D data)")
    parser.add_argument("--skip-get-scene-scale", action="store_true",
                        help="Skip Scene scale estimation from MoGE2")
    parser.add_argument("--skip-floor",   action="store_true",
                        help="Skip stage 2.7 (reuse scene/floor/walkable_floor.npy)")
    parser.add_argument("--skip-align-world",   action="store_true",
                        help="Skip stage 2.8 (reuse scene/world_align")
    parser.add_argument("--skip-flux",    action="store_true",
                        help="Skip Flux generation (reuse flux_generated.jpg)")
    # parser.add_argument("--skip-vitpose", action="store_true",
    #                     help="Skip stage 3b (reuse body_pose_init.npy)")
    parser.add_argument("--skip-gvhmr", action="store_true",
                        help="Skip stage 3b (reuse body_pose_init.npy)")
    parser.add_argument("--skip-sam3d",        action="store_true",
                        help="Skip stage 2.5 (reuse sam3d/mesh_origin.obj)")
    parser.add_argument("--sam3d-root",        default="src/sam-3d-objects",
                        help="Path to SAM3D repo root")
    parser.add_argument("--skip-interactvlm", action="store_true",
                        help="Skip stage 3b.5 (reuse interactvlm/ contact outputs)")
    parser.add_argument("--interactvlm-root", default="src/InteractVLM",
                        help="Path to InteractVLM repo root")
    parser.add_argument("--skip-contact", action="store_true",
                        help="Skip stage 3c (reuse contacts / human_fitting)")

    parser.add_argument("--no-flux",      action="store_true",
                        help="Disable Flux entirely (use raw crop)")
    parser.add_argument("--no-dposer",    action="store_true",
                        help="Disable DPoserX prior in stage 3c")
    
    
    
    parser.add_argument(
        "--contact-object-source",
        dest="contact_object_source",
        choices=["moge_snap", "sam3d"],
        default="moge_snap",
        help=(
            "moge_snap (default): oafford scores NN-transferred onto MoGe object "
            "point cloud — MoGe pts used as contact/penetration target. "
            "sam3d: SAM3D mesh vertices replace MoGe pts entirely; oafford scores "
            "used directly, normals from mesh faces."
        ),
    )
    parser.add_argument("--use-static-human-contacts", action="store_true",
                        help="Use static human contacts (based on VLM) instead of InteractVLM per-vertex contact scores.")
    parser.add_argument("--use-sam3d-object", action="store_true",
                   help="Replace MoGe object pts with SAM3D mesh vertices while visualizing"
                        "(orange) for keyframes fitted with --contact-object-source=sam3d.")

    # Stage 5: Motion infill (Kimodo)
    parser.add_argument("--fps",              type=int,   default=30)
    parser.add_argument("--diffusion-steps",  type=int,   default=100)
    parser.add_argument("--num-samples",      type=int,   default=1)
    parser.add_argument("--seed",             type=int,   default=42)
    parser.add_argument("--gpu",              type=int,   default=0)
    parser.add_argument("--skip-trajectory",  action="store_true",
                        help="Skip stage 4 (reuse trajectory/constraints_walk.json + constraints_interaction.json)")
    parser.add_argument("--skip-motion",      action="store_true",
                        help="Skip stage 5 (reuse output.npz)")

    # Stage 6: Visualization
    parser.add_argument("--skip-viz",         action="store_true",
                        help="Skip stage 6 visualization")
    
    parser.add_argument("--log-file", default=None,
                        help="Where to tee all terminal output "
                             "(default: <output_root>/<image_name>/run_log.txt). "
                             "Use --no-log to disable.")
    parser.add_argument("--no-log", action="store_true",
                        help="Do not write a terminal log file")

    args = parser.parse_args()

    image_path   = Path(args.image).resolve()
    image_name   = image_path.stem              # ← the single folder key
    output_root  = Path(args.output_root).resolve()
    scripts_dir  = Path(__file__).parent
    stage_dir    = output_root / image_name

    stage_dir.mkdir(parents=True, exist_ok=True)

    log_path = None
    if not args.no_log:
        log_path = Path(args.log_file) if args.log_file else stage_dir / "run_log.txt"
        start_tee(log_path)

    print(f"\n{'#'*60}")
    print(f"# ENACT — End-to-End Pipeline")
    print(f"{'#'*60}")
    print(f"Image:      {image_path}")
    print(f"Image name: {image_name}  (folder key)")
    print(f"Text:       {args.text}")
    print(f"Output:     {output_root}")
    print(f"{'#'*60}\n")
    
    print("Preparing input image...")
    resized_image = resize_for_flux(image_path, stage_dir, max_area=args.max_area)
    print(f"  ✓ Using: {resized_image}\n")

    S = scripts_dir  # shorthand
    
    
    timing_stats = []

    # ── Stage 1: VLM Parsing ─────────────────────────────────────────────────
    if args.skip_vlm:
        print("⏭  Stage 1: skipped")
        for f in ["vlm_parser/keyframes.json", "vlm_parser/objects.json"]:
            if not (stage_dir / f).exists():
                print(f"❌ {f} not found in {stage_dir} — remove --skip-vlm")
                sys.exit(1)
    else:
        elapsed = run_cmd("STAGE 1/5: VLM Action Parsing", [
            sys.executable, S / "run_vlm_parse.py",
            "-i", resized_image,
            "-t", args.text,
            "-o", output_root,
            "--vlm-provider", args.vlm_provider,
            "--vlm-model",    args.vlm_model,
            "--device",       args.device,
        ])
        timing_stats.append({
            "stage": "1",
            "name": "VLM Action Parsing",
            "seconds": elapsed
        })

    # ── Stage 2: 3D Extraction ───────────────────────────────────────────────
    if args.skip_3d:
        print("⏭  Stage 2: skipped")
    else:
        
        cmd_fullpipeline = [
            sys.executable, S / "run_full_pipeline.py",
            "--output-root", output_root,
            "--image-name",  image_name,
            "--image",       resized_image,
            "--sam-checkpoint",   args.sam_checkpoint,
            "--bert-path",        args.bert_path,
            "--gdino-checkpoint", args.gdino_checkpoint,
            "--device",           args.device,
        ]

        if args.fov_x is not None:
            cmd_fullpipeline += ["--fov-x", str(args.fov_x)]
        else:
            print(f"  [info]  cam.json not found or fov_x_deg not set")

        elapsed = run_cmd("STAGE 2/5: 3D Object Extraction", cmd_fullpipeline)

        # elapsed = run_cmd("STAGE 2/5: 3D Object Extraction", [
        #     sys.executable, S / "run_full_pipeline.py",
        #     "--output-root", output_root,
        #     "--image-name",  image_name,
        #     "--image",       resized_image,
        #     "--sam-checkpoint",   args.sam_checkpoint,
        #     "--bert-path",        args.bert_path,
        #     "--gdino-checkpoint", args.gdino_checkpoint,
        #     "--device",           args.device,
        # ])
        timing_stats.append({
            "stage": "2",
            "name": "3D Object Extraction",
            "seconds": elapsed
        })

    # ── Stage 2.5: SAM3D Align — reconstruct + align object mesh ────────────
    # Requires: GSAM mask (Stage 2) + MoGe points/intrinsics (Stage 2)
    # Writes:   objects/<key>/sam3d/mesh_origin.obj   ← needed by InteractVLM
    #                                mesh_scene.obj
    #                                mesh_scene_centroid.npy
    # Only runs for object keyframes (floor has no mesh to reconstruct).
    if args.skip_sam3d:
        print("⏭  Stage 2.5: skipped (reusing sam3d/mesh_origin.obj)")
    else:
        import json as _json
        kf_path = stage_dir / "vlm_parser" / "keyframes.json"
        if not kf_path.exists():
            print(f"❌ keyframes.json not found — cannot run SAM3D align")
            sys.exit(1)
        with open(kf_path) as _f:
            _keyframes_s3d = _json.load(_f)

        def _dir_name(obj, part):
            return f"{obj}_{part}".strip("_") if part else obj

        _seen_keys_s3d = set()

        total_elapsed = 0
        for _kf in _keyframes_s3d:
            if _kf.get("contact_type", "object") != "object":
                continue
            _obj_key = _dir_name(_kf["target_object"], None)
            # _obj_key = _dir_name(_kf["target_object"], _kf.get("target_part") or "")
            if _obj_key in _seen_keys_s3d:
                continue   # each object only needs one mesh reconstruction
            _seen_keys_s3d.add(_obj_key)
            
            
            
            elapsed = run_cmd(f"STAGE 2.5: SAM3D Align [{_obj_key}]", [
                "conda", "run", "-n", "sam3d-objects", "--live-stream",
                "python", S / "run_sam3d_align.py",
                "--output-root", output_root,
                "--image-name",  image_name,
                "--object-key",  _obj_key,
                "--sam3d-root",  args.sam3d_root,
                "--device",      args.device,
            ])
            total_elapsed += elapsed
        timing_stats.append({
            "stage": "2.5",
            "name": "SAM3D Align",
            "seconds": total_elapsed
        })

    if args.skip_get_scene_scale:
        print("⏭  Stage 2.6: skipped (reusing scale from constants.json)")
    else:
        # Stage 2.1: Metric scale from MoGe-2
        moge2_cmd = [
            sys.executable, S / "run_moge2_scale.py",
            "--output-root",      output_root,
            "--image-name",       image_name,
            "--smplx-model-path", args.smplx_model_path,
            "--device",           args.device,
        ]
        elapsed = run_cmd("STAGE 2.1: Metric Scale (MoGe-2)", moge2_cmd)
        timing_stats.append({
            "stage": "2.1",
            "name": "Metric Scale (MoGe-2)",
            "seconds": elapsed
        })

    # ── Stage 2.7: Floor Plane + Walkable Region ────────────────────────────
    # Requires: MoGe points (Stage 2) + floor GSAM mask (Stage 2)
    # Writes:   scene/floor/floor_plane.json  walkable_floor.npy
    # Shared by Stage 3c (foot grounding) and Stage 4 (A* path planning).
    if args.skip_floor:
        print("⏭  Stage 2.7: skipped (reusing scene/floor/walkable_floor.npy)")
    else:
        cmd_walk = [
            sys.executable, S / "run_build_floor.py",
            "--output-root",        output_root,
            "--image-name",         image_name,
            "--smplx-model-path",   args.smplx_model_path,
            "--walkable-radius",    str(args.walkable_radius),
            "--walkable-clearance", str(args.walkable_clearance),
        ]
        if args.no_snap_start:
            cmd_walk.append("--no-snap-start")
        elapsed = run_cmd("STAGE 2.7: Floor Plane + Walkable Region",cmd_walk)
        timing_stats.append({
            "stage": "2.7",
            "name": "Floor Plane + Walkable Region",
            "seconds": elapsed
        })

    if args.skip_align_world:
        print("⏭  Stage 2.7: skipped (reusing scene/world_align")
    else:
        elapsed = run_cmd("Scene→World alignment (Kimodo frame)", [
            sys.executable, scripts_dir / "run_world_align.py",
            "--output-root", args.output_root,
            "--image-name",  image_name,
        ])
        timing_stats.append({
            "stage": "2.8",
            "name": "Scene→World alignment (Kimodo frame)",
            "seconds": elapsed
        })

        
    # ── Stage 3a: Flux Edit ──────────────────────────────────────────────────
    if args.skip_flux:
        print("⏭  Stage 3a: skipped (reusing flux_generated.jpg)")
    elif args.no_flux:
        print("⏭  Stage 3a: skipped (--no-flux set, raw crop will be used in 3b)")
    else:
        flux_edit_cmd = [
            sys.executable, S / "run_flux_edit.py",
            "--output-root",         output_root,
            "--image-name",          image_name,
            "--image",               resized_image,
            "--flux-model",          args.flux_model,
            "--flux-guidance-scale", str(args.flux_guidance_scale),
            "--flux-steps",          str(args.flux_steps),
            "--dposer-root",         args.dposer_root,
            "--smplx-model-path",    args.smplx_model_path,
            "--device",              args.device,
        ]
        elapsed = run_cmd("STAGE 3a/5: Flux Image Editing", flux_edit_cmd)
        timing_stats.append({
            "stage": "3a/5",
            "name": "Flux Image Editing",
            "seconds": elapsed
        })

    # ── Stage 3b.5: InteractVLM — human contact + object affordance ─────────
    # Requires: flux_generated.jpg (Stage 3a) + sam3d/mesh_origin.obj (Stage 2)
    # Writes:   keyframe_*/interactvlm/contact_pts_scene.npy
    #                                  human_contact_smplx.npy
    # Only runs for object keyframes (floor keyframes have no mesh to query).
    if args.skip_interactvlm:
        print("⏭  Stage 3b.5: skipped (reusing interactvlm/ outputs)")
    else:
        import json as _json
        kf_path = stage_dir / "vlm_parser" / "keyframes.json"
        if not kf_path.exists():
            print(f"❌ keyframes.json not found — cannot run InteractVLM")
            sys.exit(1)
        with open(kf_path) as _f:
            _keyframes = _json.load(_f)

        def _dir_name(obj, part):
            return f"{obj}_{part}".strip("_") if part else obj

        total_elapsed = 0
        for _idx, _kf in enumerate(_keyframes):
            if _kf.get("contact_type", "object") != "object":
                continue
            _obj_key = _dir_name(_kf["target_object"], None)
            # _obj_key = _dir_name(_kf["target_object"], _kf.get("target_part") or "")
            _kf_idx  = _kf["keyframe_id"]   # 1-based, matches keyframe_<N>_ dir prefix
            _verb    = _kf["verb"]
            elapsed = run_cmd(f"STAGE 3b.5: InteractVLM — KF{_kf_idx:02d} {_verb} [{_obj_key}]", [
                "conda", "run", "-n", "interactvlm", "--live-stream",
                "python", S / "run_interactvlm.py",
                "--output-root",      output_root,
                "--image-name",       image_name,
                "--object-key",       _obj_key,
                "--keyframe-idx",     str(_kf_idx),
                "--verb",             _verb,
                "--interactvlm-root", args.interactvlm_root,
                "--skip-hcontact"
            ])
            total_elapsed += elapsed
            # run_cmd(f"STAGE 3b.5: InteractVLM — KF{_kf_idx:02d} {_verb} [{_obj_key}]", [
            #     sys.executable, S / "run_interactvlm.py",
            #     "--output-root",      output_root,
            #     "--image-name",       image_name,
            #     "--object-key",       _obj_key,
            #     "--keyframe-idx",     str(_kf_idx),
            #     "--verb",             _verb,
            #     "--interactvlm-root", args.interactvlm_root,
            # ])
        timing_stats.append({
            "stage": "3b.5",
            "name": "InteractVLM",
            "seconds": total_elapsed
        })

    # ── Stage 3b: ViTPose + DPoserX ──────────────────────────────────────────
    if args.skip_gvhmr:
        print("⏭  Stage 3b: skipped (reusing body_pose_init.npy)")
    else:
        gvhmr_cmd = [
            sys.executable, S / "run_gvhmr.py",
            "--output-root",      output_root,
            "--image-name",       image_name,
        ]
        elapsed = run_cmd("STAGE 3b/5: GVHMR Pose Init", gvhmr_cmd)
        timing_stats.append({
            "stage": "3b",
            "name": "GVHMR Pose Init",
            "seconds": elapsed
        })

    # if args.skip_vitpose:
    #     print("⏭  Stage 3b: skipped (reusing body_pose_init.npy)")
    # else:
    #     vitpose_cmd = [
    #         sys.executable, S / "run_vitpose_dposer.py",
    #         "--output-root",      output_root,
    #         "--image-name",       image_name,
    #         "--dposer-root",      args.dposer_root,
    #         "--smplx-model-path", args.smplx_model_path,
    #         "--device",           args.device,
    #     ]
    #     if args.no_flux:
    #         # No flux_generated.jpg — run_vitpose_dposer will use the raw crop
    #         vitpose_cmd.append("--no-flux")
    #     run_cmd("STAGE 3b/5: ViTPose + DPoserX Pose Init", vitpose_cmd)

    # ── Stage 3c: Contact Fit ─────────────────────────────────────────────────
    if args.skip_contact:
        print("⏭  Stage 3c: skipped")
    else:
        # use_flux_initializer=True  → load body_pose_init.npy from stage 3b
        # use_flux_initializer=False → A-pose (when stage 3b was skipped or
        #                              Flux was fully disabled)
        use_flux_init = not args.no_flux

        contact_cmd = [
            sys.executable, S / "run_contact_fit.py",
            "--output-root",      output_root,
            "--image-name",       image_name,
            "--smplx-model-path", args.smplx_model_path,
            "--device",           args.device,
            "--contact-object-source", args.contact_object_source,
        ]
        if not use_flux_init:
            contact_cmd.append("--no-flux-init")
        if args.no_dposer:
            contact_cmd.append("--no-dposer")
        if args.use_static_human_contacts:
            contact_cmd.append("--use-static-human-contacts")
            
        elapsed = run_cmd("STAGE 3c/5: Contact Fitting + Pose Optimisation", contact_cmd)
        timing_stats.append({
            "stage": "3c",
            "name": "Contact Fitting + Pose Optimisation",
            "seconds": elapsed
        })

    # ── Stage 4: Trajectory Generation ──────────────────────────────────────
    if args.skip_trajectory:
        print("⏭  Stage 4: skipped (reusing trajectory/constraints_walk.json + constraints_interaction.json)")

    else:
        cmd4 = [
            sys.executable, S / "run_trajectory_gen.py",
            "--output-root",        output_root,
            "--image-name",         image_name,
            "--smplx-model-path",   args.smplx_model_path,
            "--astar-cell-size",    str(args.astar_cell_size),
            "--walkable-clearance", str(args.walkable_clearance),
            "--walkable-radius",    str(args.walkable_radius),
            "--approach-speed",     str(args.approach_speed),
            "--tail-frames",        str(args.tail_frames),
            "--interaction-frames",        str(args.interaction_frames),
            "--fps",                str(args.fps),
            "--save-ply",
        ]
        if args.no_snap_start:
            cmd4.append("--no-snap-start")
        elapsed = run_cmd("STAGE 4/5: Trajectory Generation", cmd4)
        timing_stats.append({
            "stage": "4",
            "name": "Trajectory Generation",
            "seconds": elapsed
        })

    # ── Stage 5: Motion Infill ────────────────────────────────────────────────
    if args.skip_motion:
        print("⏭  Stage 5: skipped (reusing output.npz)")
    else:
        elapsed = run_cmd("STAGE 5/5: Trajectory Constraints → Dense Motion (Kimodo)", [
            sys.executable, S / "run_constraints_to_motion.py",
            "--output-root",     output_root,
            "--image-name",      image_name,
            "--prompt",          args.text,
            "--smpl-model",      args.smplx_model_path,
            "--fps",             str(args.fps),
            "--diffusion-steps", str(args.diffusion_steps),
            "--num-samples",     str(args.num_samples),
            "--seed",            str(args.seed),
            "--gpu",             str(args.gpu),
            "--device",          args.device,
        ])
        timing_stats.append({
            "stage": "5",
            "name": "Trajectory Constraints → Dense Motion (Kimodo)",
            "seconds": elapsed
        })

    # ── Stage 6: Visualization ────────────────────────────────────────────────
    if args.skip_viz:
        print("⏭  Stage 6: skipped")
    else:
        _viz_cmd = [
            sys.executable, S / "run_visualize_motion.py",
            "--output-root", output_root,
            "--image-name",  image_name,
            "--smpl-model",  args.smplx_model_path,
            "--fps",         str(args.fps),
        ]
        if args.use_sam3d_object:
            _viz_cmd.extend(["--use-sam3d-object"])
            
        run_cmd("STAGE 6/6: Render Motion Video (motion only)", _viz_cmd)
        run_cmd("STAGE 6/6: Render Motion Video (with scene)", _viz_cmd + ["--with-scene"])
 
    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'#'*60}")
    print(f"# ✓ PIPELINE COMPLETE")    
    print(f"{'#'*60}")
    print(f"\nAll outputs under:  {stage_dir}/")
    print(f"  vlm_parser/          keyframes.json  objects.json")
    print(f"  objects/<key>/       gsam/  moge/  lifted_3d/")
    print(f"  human_fitting/       per-action: optimized_human_pose.npz/.ply")
    print(f"  trajectory/          constraints_walk.json  constraints_interaction.json  walkable_floor.npy")
    print(f"  motion/world_space/  output_walk.npz  output_interaction.npz  output.npz  render.mp4")
    print(f"{'#'*60}\n")

    total_time = 0
    for stat in timing_stats:
        print(f"  Stage {stat['stage']}: {stat['name']} took {stat['seconds']:.2f} seconds")
        total_time += stat['seconds']
        
    print(f"Total time: {total_time:.2f} seconds")  
    # save time stats
    with open(stage_dir / "timing_stats.json", "w") as f:
        json.dump(timing_stats, f)

if __name__ == "__main__":
    main()