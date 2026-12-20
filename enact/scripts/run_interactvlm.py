"""
run_interactvlm.py  —  Run InteractVLM for 3D human contact + 3D object affordance
====================================================================================
Runs both predictions using the flux-generated interaction keyframe image.

Input folder structure required by InteractVLM (folder mode):
  <input_dir>/<sample_name>/<sample_name>.jpg   ← flux image
  <input_dir>/<sample_name>/object_mesh.obj     ← mesh_origin.obj (for oafford)

Output from InteractVLM:
  <sample_folder>/contact_output/{fname}_hcontact_vertices.npz  → pred_contact_3d_smplx
  <sample_folder>/contact_output/{fname}_oafford_vertices.npz   → pred_contact_3d

Outputs saved to:
  human_fitting/keyframe_<N>_<verb>_<key>/interactvlm/
    hcontact_vertices.npz       raw hcontact output
    oafford_vertices.npz        raw oafford output
    contact_pts_scene.npy       object contact points in MoGe scene space
    human_contact_smplx.npy     SMPL-X vertex contact scores

Usage
-----
    python run_interactvlm.py \
        --output-root      outputs/demo \
        --image-name       trial \
        --object-key       "teal armchair_seat" \
        --keyframe-idx     0 \
        --interactvlm-root src/InteractVLM
"""

import argparse
import subprocess
import shutil
import sys
import numpy as np
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-root",      required=True)
    p.add_argument("--image-name",       required=True)
    p.add_argument("--object-key",       required=True)
    p.add_argument("--keyframe-idx",     type=int, default=1,
                   help="Keyframe index (1-based) for the interaction keyframe e.g. 3 for keyframe_03")
    p.add_argument("--verb",             default="",
                   help="Verb from keyframe e.g. 'sit' — used to find flux image path")
    p.add_argument("--interactvlm-root", default="src/InteractVLM")
    p.add_argument("--precision",        default="bf16",
                   choices=["fp32", "bf16", "fp16"])
    p.add_argument("--skip-hcontact",    action="store_true")
    p.add_argument("--skip-oafford",     action="store_true")
    return p.parse_args()


def find_flux_image(stage_dir, keyframe_idx, verb, obj_key):
    """Find the flux-generated image for the interaction keyframe."""
    # Debug: show available keyframe dirs
    kf_dirs = list((stage_dir / "human_fitting").glob(f"keyframe_{keyframe_idx:02d}_*")) \
              if (stage_dir / "human_fitting").exists() else []
    if kf_dirs:
        print(f"  Keyframe dirs found: {[d.name for d in kf_dirs]}")

    for pattern in [
        f"human_fitting/keyframe_{keyframe_idx:02d}_{verb}_*/flux_kontext/flux_generated.jpg",
        f"human_fitting/keyframe_{keyframe_idx:02d}_*/flux_kontext/flux_generated.jpg",
        f"human_fitting/keyframe_{keyframe_idx:02d}_*/flux_kontext/*.jpg",
    ]:
        matches = list(stage_dir.glob(pattern))
        if matches:
            return matches[0]

    # Fallback: original scene image
    for ext in [".jpg", ".png", ".jpeg"]:
        p = stage_dir / f"{stage_dir.name}{ext}"
        if p.exists():
            print(f"  ⚠ No flux image found — using original scene image: {p.name}")
            return p
    return None


def prepare_sample_folder(sample_dir, flux_image, mesh_origin_path=None):
    """
    Prepare InteractVLM input folder for one sample.
    Structure: <sample_dir>/<sample_name>.jpg  (+ object_mesh.obj for oafford)
    """
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_name = sample_dir.name

    # Image must be named {sample_name}.jpg
    dst_img = sample_dir / f"{sample_name}.jpg"
    if flux_image.suffix.lower() in [".jpg", ".jpeg"]:
        shutil.copy2(str(flux_image), str(dst_img))
    else:
        # Convert to jpg
        from PIL import Image as PILImage
        PILImage.open(str(flux_image)).convert("RGB").save(str(dst_img), "JPEG")
    print(f"  Copied image → {dst_img}")

    # Object mesh for oafford — must be named object_mesh.obj
    if mesh_origin_path is not None:
        dst_mesh = sample_dir / "object_mesh.obj"
        shutil.copy2(str(mesh_origin_path), str(dst_mesh))
        print(f"  Copied mesh  → {dst_mesh}")


def run_interactvlm(interactvlm_root, contact_type, input_dir, model_path, precision):
    """Run InteractVLM run_demo.py directly."""
    ivlm_root = Path(interactvlm_root).resolve()
    run_demo  = ivlm_root / "run_demo.py"
    if not run_demo.exists():
        raise FileNotFoundError(f"run_demo.py not found: {run_demo}")

    cmd = [
        sys.executable, str(run_demo),
        f"--version={model_path}",
        f"--img_folder={input_dir}",
        f"--contact_type={contact_type}",
        "--input_mode=folder",
        "--load_in_4bit",
        # precision is forced to fp16 internally when load_in_4bit is set
    ]
    print(f"\n  $ {' '.join(cmd)}")
    # Run from InteractVLM root so relative paths inside run_demo.py resolve correctly
    result = subprocess.run(cmd, cwd=str(ivlm_root))
    return result.returncode == 0


def collect_outputs(sample_dir, contact_type, out_dir, mesh_origin_path, centroid_path):
    """
    Collect InteractVLM output from sample_dir/contact_output/ and save to out_dir.
    Also maps object contacts back to scene space.
    """
    contact_output = sample_dir
    if not contact_output.exists():
        print(f"  ⚠ contact_output not found: {contact_output}")
        return

    npz_files = list(contact_output.glob(f"*_{contact_type}_vertices.npz"))
    if not npz_files:
        npz_files = list(contact_output.glob("*.npz"))
    if not npz_files:
        print(f"  ⚠ No .npz output found in {contact_output}")
        return

    npz_path = npz_files[0]
    data = np.load(str(npz_path), allow_pickle=True)
    print(f"  Output: {npz_path.name}  keys={list(data.keys())}")

    if contact_type == "hcontact":
        key = "pred_contact_3d_smplx" if "pred_contact_3d_smplx" in data else list(data.keys())[0]
        scores = data[key].flatten()                  # [10475]
        np.save(str(out_dir / "human_contact_smplx.npy"), scores)
        shutil.copy2(str(npz_path), str(out_dir / "hcontact_vertices.npz"))
        print(f"  ✓ human_contact_smplx.npy  shape={scores.shape}")

    elif contact_type in ["oafford", "ocontact"]:
        key = "pred_contact_3d" if "pred_contact_3d" in data else list(data.keys())[0]
        scores = np.array(data[key]).flatten()        # [N_verts] — squeeze any leading dims
        shutil.copy2(str(npz_path), str(out_dir / "oafford_vertices.npz"))
        np.save(str(out_dir / "oafford_scores.npy"), scores)
        print(f"  ✓ oafford_scores.npy  shape={scores.shape}")

        # Map contact vertices to scene space
        import trimesh
        mesh = trimesh.load(str(mesh_origin_path), force="mesh")
        verts = np.array(mesh.vertices, dtype=np.float32)
        verts[:, 1] *= -1                                  # undo Y flip from mesh_origin creation
        centroid = np.load(str(centroid_path)) if centroid_path.exists() else np.zeros(3)
        verts_scene = verts + centroid

        if len(scores) == len(verts_scene):
            threshold = 0.5
            contact_mask      = scores > threshold
            contact_pts_scene = verts_scene[contact_mask]

            np.save(str(out_dir / "contact_pts_scene.npy"),   contact_pts_scene)
            np.save(str(out_dir / "contact_vertex_mask.npy"), contact_mask)
            print(f"  ✓ contact_pts_scene.npy  ({len(contact_pts_scene)} pts, threshold={threshold})")
            print(f"    centroid restored: {centroid.round(4)}")
        else:
            print(f"  ⚠ Score length {len(scores)} != mesh verts {len(verts_scene)} — skipping scene mapping")


def main():
    args      = parse_args()
    stage_dir = Path(args.output_root).resolve() / args.image_name
    obj_dir   = stage_dir / "objects" / args.object_key
    sam3d_dir = obj_dir / "sam3d"

    ivlm_root    = Path(args.interactvlm_root).resolve()
    models_dir   = ivlm_root / "trained_models"

    print(f"\n{'#'*60}")
    print(f"# InteractVLM: 3D Human Contact + Object Affordance")
    print(f"{'#'*60}")
    print(f"  scene:      {args.image_name}")
    print(f"  object key: {args.object_key}")

    # ── Find flux image ───────────────────────────────────────────────────────
    flux_image = find_flux_image(stage_dir, args.keyframe_idx,
                                 args.verb, args.object_key)
    if flux_image is None:
        print("  ❌ No flux image found")
        sys.exit(1)
    print(f"  flux image: {flux_image}")

    # ── Check mesh_origin.obj ─────────────────────────────────────────────────
    mesh_origin_path = sam3d_dir / "mesh_origin.obj"
    centroid_path    = sam3d_dir / "mesh_scene_centroid.npy"
    if not mesh_origin_path.exists():
        print(f"  ❌ mesh_origin.obj not found — run run_sam3d_align.py first")
        sys.exit(1)

    # ── Output goes to keyframe interactvlm dir ───────────────────────────────
    # Construct the keyframe dir name directly from args — this is the same
    # naming convention used by run_flux_edit.py and run_vitpose_dposer.py.
    # We create it here if it doesn't exist yet (InteractVLM runs before
    # Stage 3b which would otherwise be the first to create it).
    kf_dir_name = f"keyframe_{args.keyframe_idx:02d}_{args.verb}_{args.object_key}"
    kf_out_dir  = stage_dir / "human_fitting" / kf_dir_name / "interactvlm"
    kf_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output dir: {kf_out_dir}")

    # ── 3D Human Contact ──────────────────────────────────────────────────────
    if not args.skip_hcontact:
        print(f"\n  [1/2] 3D Human Contact ...")
        sample_name   = f"{args.image_name}__hcontact"
        hcontact_dir  = kf_out_dir / "hcontact_input"
        sample_dir    = hcontact_dir / sample_name
        prepare_sample_folder(sample_dir, flux_image)

        model_path = str(models_dir / "interactvlm-3d-hcontact-damon")
        run_interactvlm(ivlm_root, "hcontact", str(hcontact_dir),
                        model_path, args.precision)
        collect_outputs(sample_dir, "hcontact", kf_out_dir,
                        mesh_origin_path, centroid_path)

    # ── 3D Object Affordance (same image as hcontact) ─────────────────────────
    if not args.skip_oafford:
        print(f"\n  [2/2] 3D Object Affordance ...")
        sample_name  = f"{args.image_name}__oafford"
        oafford_dir  = kf_out_dir / "oafford_input"
        sample_dir   = oafford_dir / sample_name
        prepare_sample_folder(sample_dir, flux_image, mesh_origin_path)

        model_path = str(models_dir / "interactvlm-3d-oafford-lemon-piad")
        run_interactvlm(ivlm_root, "oafford", str(oafford_dir),
                        model_path, args.precision)
        collect_outputs(sample_dir, "oafford", kf_out_dir,
                        mesh_origin_path, centroid_path)

    print(f"\n{'#'*60}")
    print(f"# ✓ InteractVLM complete → {kf_out_dir}/")
    print(f"{'#'*60}")
    print(f"  human_contact_smplx.npy   SMPL-X vertex contact scores")
    print(f"  hcontact_vertices.npz     raw hcontact output")
    print(f"  oafford_scores.npy        per-vertex affordance scores")
    print(f"  oafford_vertices.npz      raw oafford output")
    print(f"  contact_pts_scene.npy     object contacts in scene space ← for contact fitting")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()