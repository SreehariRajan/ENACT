import torch
import smplx
import trimesh
import numpy as np
from pathlib import Path

moge_dir = Path("outputs/part_aware_demo/objects/chair_backrest/moge/132915685125056707_frame_02249")
points_file = moge_dir / "points.npy"
normals_file = moge_dir / "normal.npy"
colors_file = moge_dir / "colors.npy"
target_object_points_path = Path("outputs/part_aware_demo/contacts/action_02_sit_chair_seat/target_object_points.npy")

points = np.load(points_file)
normals = np.load(normals_file)
colors = np.load(colors_file) if colors_file.exists() else None
target_points = np.load(target_object_points_path)

# Reshape from (H, W, 3) to (N, 3) if needed
if points.ndim == 3:
    H, W = points.shape[:2]
    points = points.reshape(-1, 3)
    if colors is not None:
        colors = colors.reshape(-1, 3)
    normals = normals.reshape(-1, 3)

# SMPL-X setup with proper human scale
model = smplx.create("deps/body_models", model_type='smplx')
output = model(betas=torch.zeros(1,10))
smplx_verts = output.vertices[0].detach().cpu().numpy()  # (V,3)

# Fix inversion (flip Y-axis)
smplx_verts_corrected = smplx_verts.copy()
smplx_verts_corrected[:, 1] = -smplx_verts_corrected[:, 1]

# FIXED HUMAN SCALE (1.75m)
HUMAN_HEIGHT_METERS = 1.75
smplx_h = smplx_verts_corrected[:,1].max() - smplx_verts_corrected[:,1].min()
scale = HUMAN_HEIGHT_METERS / smplx_h

# **STEP 1: FIRST move pelvis to target object center (X,Z position)**
target_center_xz = np.mean(target_points, axis=0)  # Chair seat center
smplx_center = smplx_verts_corrected.mean(axis=0)
temp_positioned = (smplx_verts_corrected - smplx_center) * scale
temp_positioned += np.array([target_center_xz[0], 0, target_center_xz[2]])  # X,Z only

# **STEP 2: Align foot height with scene floor (min Y of scene)**
scene_floor_y = points[:,1].max()  # Scene floor level
print("Scene floor Y:", scene_floor_y)
foot_y_current = temp_positioned[:,1].max()  # Current foot height
print("Current foot Y:", foot_y_current)
floor_offset_y = scene_floor_y - foot_y_current  # Shift so feet match scene floor
scaled_smplx = temp_positioned + np.array([0, floor_offset_y, 0])
print("Applied floor offset Y:", floor_offset_y)

# Create scene point cloud with original colors
if colors is None:
    scene_colors = np.ones((len(points), 3)) * 0.7
else:
    scene_colors = colors.astype(np.float32) / 255.0 if colors.max() > 1.0 else colors

pcd_scene = trimesh.points.PointCloud(vertices=points, colors=scene_colors)

# Create target object point cloud (green)
target_colors = np.ones((len(target_points), 3)) * [0.0, 1.0, 0.0]
pcd_target = trimesh.points.PointCloud(vertices=target_points, colors=target_colors)

# Create SMPL-X point cloud with red color (at target X,Z + scene floor Y)
smplx_colors = np.ones((len(scaled_smplx), 3)) * [1.0, 0.3, 0.3]
pcd_smplx = trimesh.points.PointCloud(vertices=scaled_smplx, colors=smplx_colors)

# SAVE ONLY - No visualization
print("Saving scene-floor aligned PLY files...")

# Save individual files
pcd_scene.export("./outputs/scene_with_colors.ply")
pcd_target.export("./outputs/target_chair_seat_green.ply")
pcd_smplx.export("./outputs/smplx_red_scene_floor.ply")

# Save combined colored point cloud
combined_vertices = np.vstack([points, target_points, scaled_smplx])
combined_colors = np.vstack([scene_colors, target_colors, smplx_colors])
pcd_combined = trimesh.points.PointCloud(vertices=combined_vertices, colors=combined_colors)
pcd_combined.export("./outputs/merged_scene_floor.ply")

print(f"✅ Saved 4 PLY files (human height: 1.75m)")
print(f"- Scene floor: y={scene_floor_y:.3f}")
print(f"- Foot offset applied: {floor_offset_y:.3f}")
print("- scene_with_colors.ply")
print("- target_chair_seat_green.ply") 
print("- smplx_red_scene_floor.ply (human at chair X,Z + scene floor)")
print("- merged_scene_floor.ply")
