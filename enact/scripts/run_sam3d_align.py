"""
run_sam3d_align.py  —  SAM3D object reconstruction aligned to ENACT scene
================================================================================
Uses MoGe outputs already computed by Stage 2 (intrinsics.json, points.npy).
Saves two meshes:
  mesh.obj         — SAM3D Z-up space (for correct overlay rendering)
  mesh_scene.obj   — MoGe raw scene space (for contact estimation)

Alignment to scene uses the official SAM3D mesh_alignment.py approach:
  scale by visible height, translate by visible center.

Usage
-----
    python run_sam3d_align.py \
        --output-root outputs/demo \
        --image-name  trial \
        --object-key  "teal armchair_seat" \
        --seed        42
"""

import argparse
import copy
import json
import sys
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image

sys.path.append("src/sam-3d-objects/notebook")
from inference import Inference, load_image
from pytorch3d.transforms import quaternion_to_matrix, Transform3d
import open3d as o3d

R_yup_to_zup = torch.tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.float32)
R_flip_z     = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=torch.float32)
R_pytorch3d_to_zup = torch.tensor(
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.float32
)


# ── SAM3D pose transform ──────────────────────────────────────────────────────

def transform_mesh_vertices(vertices, rotation, translation, scale):
    if isinstance(vertices, np.ndarray):
        vertices = torch.tensor(vertices, dtype=torch.float32)
    vertices = vertices.unsqueeze(0)
    vertices = vertices @ R_flip_z.to(vertices.device)
    vertices = vertices @ R_yup_to_zup.to(vertices.device)
    R_mat = quaternion_to_matrix(rotation.to(vertices.device))
    tfm = (
        Transform3d(dtype=vertices.dtype, device=vertices.device)
        .scale(scale)
        .rotate(R_mat)
        .translate(translation[0], translation[1], translation[2])
    )
    vertices_world = tfm.transform_points(vertices)
    vertices_world = vertices_world @ R_pytorch3d_to_zup.to(vertices_world.device)
    return vertices_world[0]


# ── Scene alignment (from mesh_alignment.py) ─────────────────────────────────

def align_mesh_to_scene(verts_zup, faces, moge_points, mask, focal_length, device="cuda"):
    """
    Align SAM3D Z-up mesh to MoGe raw scene space.
    Uses rasterization to find visible front-surface vertices (like official code).
    """
    from pytorch3d.structures import Meshes
    from pytorch3d.renderer import (PerspectiveCameras, RasterizationSettings,
                                     MeshRasterizer, TexturesVertex)
    import cv2

    H, W = mask.shape

    if isinstance(verts_zup, torch.Tensor):
        verts_np = verts_zup.cpu().numpy()
    else:
        verts_np = np.asarray(verts_zup, dtype=np.float32)

    # SAM3D Z-up → MoGe raw (for final output)
    # X=right, Y(fwd)→Z(fwd), Z(up)→-Y(down)
    verts_moge = np.stack([
         verts_np[:, 0],
        -verts_np[:, 2],
         verts_np[:, 1],
    ], axis=1).astype(np.float32)

    # SAM3D Z-up → PyTorch3D (for rasterization)
    # PyTorch3D: X=left, Y=up, Z=forward(into screen)
    # SAM3D Z-up: X=right, Y=forward, Z=up
    # p3d_x=-x, p3d_y=z, p3d_z=y
    verts_p3d = torch.tensor(np.stack([
        -verts_np[:, 0],  # flip X: right→left
         verts_np[:, 2],  # Z(up)→Y(up)
         verts_np[:, 1],  # Y(fwd)→Z(fwd)
    ], axis=1), dtype=torch.float32, device=device)

    faces_t = torch.tensor(np.array(faces), dtype=torch.long, device=device)
    mask_t  = torch.from_numpy(mask.astype(np.float32)).to(device)

    textures = TexturesVertex(verts_features=torch.ones_like(verts_p3d)[None])
    mesh_p3d = Meshes(verts=[verts_p3d], faces=[faces_t], textures=textures)

    camera = PerspectiveCameras(
        focal_length=((focal_length, focal_length),),
        principal_point=((W / 2.0, H / 2.0),),
        image_size=((H, W),),
        in_ndc=False, device=device
    )
    fragments = MeshRasterizer(
        cameras=camera,
        raster_settings=RasterizationSettings(
            image_size=(H, W), blur_radius=0.0,
            faces_per_pixel=1, cull_backfaces=False, bin_size=0,
        )
    )(mesh_p3d)

    face_indices     = fragments.pix_to_face[0, ..., 0]
    visible_mask     = (mask_t > 0) & (face_indices >= 0)
    visible_face_ids = face_indices[visible_mask]
    n_visible        = len(visible_face_ids)
    print(f"  rasterized visible faces: {n_visible}")

    if n_visible > 0:
        visible_vert_ids = torch.unique(faces_t[visible_face_ids])
        verts_moge_t     = torch.tensor(verts_moge, device=device)
        verts_cropped    = verts_moge_t[visible_vert_ids].cpu().numpy()
        # target: MoGe points at the exact visible pixels (mask ∩ rasterized)
        visible_mask_np  = visible_mask.cpu().numpy()
        H_pts, W_pts     = moge_points.shape[:2]
        import cv2
        vis_resized      = cv2.resize(visible_mask_np.astype(np.uint8), (W_pts, H_pts),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
        target_pts_vis   = moge_points[vis_resized].astype(np.float32)
        use_visible_target = len(target_pts_vis) > 100
    else:
        print("  ⚠ Rasterization found no visible faces — using front 50% of vertices")
        z_median      = np.median(verts_moge[:, 2])
        verts_cropped = verts_moge[verts_moge[:, 2] <= z_median]
        use_visible_target = False
        target_pts_vis     = None

    # MoGe target points under mask
    H_pts, W_pts = moge_points.shape[:2]
    mask_r  = cv2.resize(mask.astype(np.uint8), (W_pts, H_pts),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    target_pts = moge_points[mask_r].astype(np.float32)
    valid      = np.isfinite(target_pts).all(axis=1) & (np.abs(target_pts).sum(axis=1) > 1e-6)
    target_pts = target_pts[valid]

    if len(target_pts) > 0:
        z_range   = target_pts[:, 2].max() - target_pts[:, 2].min()
        thresh    = 0.90 if z_range > 6.0 else (0.93 if z_range > 2.0 else 0.95)
        target_pts = target_pts[target_pts[:, 2] <= np.quantile(target_pts[:, 2], thresh)]

    print(f"  visible verts: {len(verts_cropped)}  target pts: {len(target_pts)}")

    if len(target_pts) == 0:
        print("  ⚠ No target points — returning without alignment")
        return verts_moge

    # Scale by height (Y = vertical in MoGe raw)
    h_src = verts_cropped[:, 1].max() - verts_cropped[:, 1].min()
    h_tgt = target_pts[:, 1].max()    - target_pts[:, 1].min()
    scale = float(h_tgt / h_src) if h_src > 1e-6 else 1.0

    verts_moge_scaled    = verts_moge    * scale
    verts_cropped_scaled = verts_cropped * scale

    # Official approach: simple center-to-center translation
    # verts_cropped = visible front surface vertices (from rasterization)
    # t_target_use  = MoGe points at same visible pixels → same region
    # Their centers should match exactly
    t_target_use = (target_pts_vis if (n_visible > 0 and use_visible_target and target_pts_vis is not None)
                    else target_pts)
    valid_t      = np.isfinite(t_target_use).all(axis=1)
    t_target_use = t_target_use[valid_t]

    t = t_target_use.mean(axis=0) - verts_cropped_scaled.mean(axis=0)
    verts_aligned = verts_moge_scaled + t

    verts_aligned = verts_moge_scaled + t

    print(f"  scale={scale:.4f}  t={t.round(4)}")
    return verts_aligned.astype(np.float32)


# ── Intrinsics / rendering ────────────────────────────────────────────────────

def load_intrinsics_from_pipeline(moge_dir, height, width):
    with open(Path(moge_dir) / "intrinsics.json") as f:
        data = json.load(f)
    norm_K = np.array(data["intrinsics"])
    fx = norm_K[0, 0] * width
    fy = norm_K[1, 1] * height
    cx = norm_K[0, 2] * width
    cy = norm_K[1, 2] * height
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def render_mesh_with_intrinsics(obj_path, K, width, height):
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([0, 0, 0, 1])
    renderer.scene.set_lighting(
        renderer.scene.LightingProfile.NO_SHADOWS, (0.577, -0.577, -0.577)
    )
    mesh = o3d.io.read_triangle_mesh(obj_path)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    renderer.scene.add_geometry("mesh", mesh, mat)
    renderer.scene.camera.set_projection(np.array(K, dtype=np.float64), 0.01, 100.0, width, height)
    renderer.scene.camera.look_at([0, 1, 0], [0, 0, 0], [0, 0, 1])
    return np.asarray(renderer.render_to_image())


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", required=True)
    p.add_argument("--image-name",  required=True)
    p.add_argument("--object-key",  required=True)
    p.add_argument("--sam3d-root",  default="src/sam-3d-objects")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--no-render",   action="store_true")
    p.add_argument("--device",      default="cuda")
    return p.parse_args()


def main():
    args      = parse_args()
    stage_dir = Path(args.output_root).resolve() / args.image_name
    moge_dir  = stage_dir / "scene" / "moge"
    obj_dir   = stage_dir / "objects" / args.object_key
    out_dir   = obj_dir / "sam3d"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load image
    img_path = next(
        (stage_dir / f"{args.image_name}{ext}"
         for ext in [".jpg", ".png", ".jpeg"]
         if (stage_dir / f"{args.image_name}{ext}").exists()), None
    )
    if img_path is None:
        raise FileNotFoundError(f"Image not found in {stage_dir}")
    image = load_image(str(img_path))
    H, W  = image.shape[0], image.shape[1]
    print(f"  Image: {img_path}  ({H}x{W})")

    # Load mask
    mask_path = obj_dir / "gsam" / "target_object_mask.png"
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask not found: {mask_path}")
    mask = np.array(Image.open(mask_path).convert("L")) > 0
    print(f"  Mask coverage: {mask.sum()/mask.size:.4f}")

    # Load intrinsics and MoGe points from pipeline
    K_matrix    = load_intrinsics_from_pipeline(moge_dir, H, W)
    moge_points = np.load(str(moge_dir / "points.npy"))   # [H, W, 3] MoGe raw
    focal_length = float(K_matrix[1, 1])                  # fy in pixels

    # SAM3D inference
    config_path = Path(args.sam3d_root) / "checkpoints/hf/pipeline.yaml"
    inference   = Inference(str(config_path), compile=False)
    print(f"\n  Running SAM3D ...")
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    _t0 = time.perf_counter()
    output = inference(image, mask, seed=args.seed)

    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    run_seconds = time.perf_counter() - _t0
    print(f"  [timing] SAM3D infer (run only): {run_seconds:.2f}s")
    
    mesh = output["glb"]
    S    = output["scale"][0].cpu().float()
    T    = output["translation"][0].cpu().float()
    R    = output["rotation"].squeeze().cpu().float()
    del output
    torch.cuda.empty_cache()
    print("  SAM3D done")

    with open(out_dir / "timing_run.json", "w") as f:
        json.dump({"stage": "2.5", "name": "SAM3D Align",
                   "run_seconds": round(run_seconds, 2)}, f, indent=2)
        
    # ── Mesh 1: SAM3D Z-up space (for overlay rendering) ─────────────────────
    verts_zup = transform_mesh_vertices(mesh.vertices, R, T, S)
    mesh_zup  = copy.deepcopy(mesh)
    mesh_zup.vertices = verts_zup.cpu().numpy().astype(np.float32)
    mesh_path = out_dir / "mesh.obj"
    mesh_zup.export(str(mesh_path))
    print(f"  ✓ mesh (SAM3D Z-up):  {mesh_path}")
    print(f"    center: {mesh_zup.vertices.mean(axis=0).round(4)}")

    # ── Mesh 2: MoGe scene space (for contact estimation) ────────────────────
    print(f"\n  Aligning to scene ...")
    faces = np.array(mesh.faces)
    verts_scene = align_mesh_to_scene(
        verts_zup, faces, moge_points, mask, focal_length, device=args.device
    )
    mesh_scene = copy.deepcopy(mesh)
    mesh_scene.vertices = verts_scene
    mesh_scene_path = out_dir / "mesh_scene.obj"
    mesh_scene.export(str(mesh_scene_path))
    
    # # Save vertex colors aligned to verts_scene so downstream scripts can use
    # # the SAM3D texture instead of a flat fallback color.
    # # trimesh stores vertex colors as RGBA uint8 [N, 4] in mesh.visual.vertex_colors
    # # when the GLB has per-vertex color data.
    # try:
    #     vc = np.array(mesh_scene.visual.vertex_colors, dtype=np.uint8)  # [N, 4] RGBA
    #     if vc.shape == (len(verts_scene), 4):
    #         np.save(str(out_dir / "mesh_scene_vertex_colors.npy"), vc)
    #         print(f"  ✓ mesh_scene_vertex_colors.npy  ({len(vc)} verts, RGBA uint8)")
    #     else:
    #         print(f"  ⚠  unexpected vertex_colors shape {vc.shape} — skipping color save")
    # except Exception as e:
    #     print(f"  ⚠  could not extract vertex colors: {e}")

    # Save origin-centered mesh for InteractVLM
    centroid = verts_scene.mean(axis=0)
    verts_origin = verts_scene - centroid
    verts_origin[:, 1] *= -1  # flip Y so height is in +Y direction
    mesh_origin = copy.deepcopy(mesh)
    mesh_origin.vertices = verts_origin
    mesh_origin_path = out_dir / "mesh_origin.obj"
    mesh_origin.export(str(mesh_origin_path))
    np.save(str(out_dir / "mesh_scene_centroid.npy"), centroid)
    print(f"  ✓ mesh (origin):      {mesh_origin_path}")
    print(f"    centroid saved to mesh_scene_centroid.npy  (add back after InteractVLM)")

    # Save in OpenGL space (same as pointcloud.ply) for visualization
    # SAM3D Z-up: X=right, Y=forward, Z=up
    # OpenGL:     X=right, Y=up,      Z=backward
    # Conversion: opengl_x=x, opengl_y=z, opengl_z=-y
    verts_opengl = verts_scene.copy()
    # verts_scene is MoGe raw: X=right, Y=down, Z=forward
    # MoGe raw → OpenGL: * [1,-1,-1]
    verts_opengl[:, 1] *= -1
    verts_opengl[:, 2] *= -1
    mesh_vis = copy.deepcopy(mesh)
    mesh_vis.vertices = verts_opengl
    mesh_vis.export(str(out_dir / "mesh_scene_vis.ply"))

    print(f"  ✓ mesh (scene space): {mesh_scene_path}")
    print(f"    center: {verts_scene.mean(axis=0).round(4)}")
    print(f"  ✓ mesh_scene_vis.ply  (OpenGL space, matches pointcloud.ply)")

    np.save(str(out_dir / "intrinsics.npy"), K_matrix)

    # ── Render overlay ────────────────────────────────────────────────────────
    if not args.no_render:
        img_arr = render_mesh_with_intrinsics(str(mesh_path), K_matrix, W, H)
        Image.fromarray(img_arr).save(str(out_dir / "render.png"))
        orig = Image.fromarray(image[..., :3] if image.shape[2] == 4 else image)
        Image.blend(orig.convert("RGBA"), Image.fromarray(img_arr).convert("RGBA"), 0.5).save(
            str(out_dir / "overlay.png")
        )
        print(f"  ✓ render + overlay saved")

    print(f"\n  ✓ Done → {out_dir}/")
    print(f"    mesh.obj        SAM3D Z-up space (rendering)")
    print(f"    mesh_scene.obj  MoGe raw scene space (contact estimation)")


if __name__ == "__main__":
    main()