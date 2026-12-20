import os
from pathlib import Path
import numpy as np
import cv2
from typing import Optional, Union

# ==========================
# CONFIG
# ==========================
image_name = "132915685142382920_frame_02301"  # your image stem
save_folder_root = Path("outputs/step_1")
moge_folder = save_folder_root / "moge" / image_name
gsam_mask_path = save_folder_root / "gsam" / image_name / "target_object_mask.png"
output_dir = save_folder_root / "lifted_3d_mask" / image_name
output_dir.mkdir(parents=True, exist_ok=True)

# ==========================
# LOAD DATA
# ==========================
points = np.load(moge_folder / "points.npy")      # shape (H, W, 3) or (H*W,3)
colors = np.load(moge_folder / "colors.npy")      # shape (H, W, 3), uint8
mask_moge = np.load(moge_folder / "mask_with_edge.npy")      # shape (H, W, 3), uint8
# mask_moge = cv2.imread(str(moge_folder / "mask.png"), cv2.IMREAD_GRAYSCALE)
# mask_moge = mask_moge > 0

normal_path = moge_folder / "normal.npy"
normal = np.load(normal_path) if normal_path.exists() else None

# Load GSAM mask
mask_gsam = cv2.imread(str(gsam_mask_path), cv2.IMREAD_GRAYSCALE)
mask_gsam = mask_gsam > 0

# ==========================
# RESHAPE if needed
# ==========================
if points.ndim == 2:   # flattened H*W
    H, W = mask_moge.shape
    points = points.reshape(H, W, 3)
    colors = colors.reshape(H, W, 3)
    if normal is not None:
        normal = normal.reshape(H, W, 3)

# ==========================
# VALIDITY MASKS
# ==========================
valid_moge = mask_moge & np.isfinite(points[..., 2]) & (points[..., 2] > 0)
valid_object = valid_moge & mask_gsam

# ==========================
# FULL SCENE POINTS
# ==========================
points_all = points[valid_moge]
colors_all = colors[valid_moge].astype(np.float32) / 255.0

# RED overlay for object
colors_all_overlay = colors_all.copy()
colors_all_overlay[valid_object[valid_moge]] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

# ==========================
# OBJECT-ONLY POINTS
# ==========================
points_obj = points[valid_object]
colors_obj = colors[valid_object].astype(np.float32) / 255.0

# ==========================
# APPLY OPENGL COORDINATE CONVENTION
# - x right, y up, z backward
# ==========================
points_all = points_all * np.array([1, -1, -1])
points_obj = points_obj * np.array([1, -1, -1])
if normal is not None:
    normal_all = normal[valid_moge] * np.array([1, -1, -1])
    normal_obj = normal[valid_object] * np.array([1, -1, -1])
else:
    normal_all = normal_obj = None

# ==========================
# SAVE NUMPY
# ==========================
np.save(output_dir / "masked_points.npy", points_obj)
np.save(output_dir / "masked_colors.npy", (colors_obj * 255).astype(np.uint8))

# ==========================
# TRIMESH PLY SAVE FUNCTION
# ==========================
def save_ply(
    save_path: Union[str, Path],
    vertices: np.ndarray,
    faces: Optional[np.ndarray],
    vertex_colors: np.ndarray,
    vertex_normals: Optional[np.ndarray] = None
):
    import trimesh
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces if faces is not None else np.zeros((0,3), dtype=np.int32),
        vertex_colors=(vertex_colors * 255).astype(np.uint8),
        vertex_normals=vertex_normals,
        process=False
    )
    mesh.export(str(save_path))

# ==========================
# SAVE OBJECT-ONLY PLY
# ==========================
save_ply(
    save_path=output_dir / "masked_object_from_moge.ply",
    vertices=points_obj,
    faces=None,
    vertex_colors=colors_obj,
    vertex_normals=normal_obj
)

# ==========================
# SAVE FULL SCENE + OBJECT OVERLAY
# ==========================
save_ply(
    save_path=output_dir / "scene_overlay_from_moge.ply",
    vertices=points_all,
    faces=None,
    vertex_colors=colors_all_overlay,
    vertex_normals=normal_all
)

print(f"[DONE] Saved object-only + full scene overlay PLYs in {output_dir}")
