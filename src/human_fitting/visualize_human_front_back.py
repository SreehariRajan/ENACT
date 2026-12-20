import numpy as np
import trimesh
import matplotlib.pyplot as plt
import torch
import smplx

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load SMPL-X neutral template (10475 verts)
model = smplx.create("deps/body_models", model_type='smplx',
        gender="neutral", ext='npz', num_pca_comps=10,
        create_global_orient=True, create_transl=True, create_body_pose=True,
        create_betas=True, create_left_hand_pose=True, create_right_hand_pose=True,
        create_expression=True, create_jaw_pose=True, create_leye_pose=True,
        create_reye_pose=True).to(device)

output = model()
vertices = output.vertices.detach().cpu().numpy().squeeze()  # (10475, 3)
faces = model.faces.astype(np.int32)
num_verts = vertices.shape[0]

print(f"Loaded SMPL-X mesh: {num_verts} vertices, {faces.shape[0]} faces")

# === CREATE MESH & COMPUTE NORMALS ===
mesh_template = trimesh.Trimesh(vertices=vertices, faces=faces)
vertex_normals = mesh_template.vertex_normals  # (10475, 3)

print("🔄 Computed vertex normals")

# === FRONT/BACK SEGMENTATION ===
z_normal = vertex_normals[:, 2]  # Z-component (view direction)
front_threshold = 0.1

front_mask = z_normal > front_threshold
back_mask = z_normal < -front_threshold

print(f"🎯 Front: {np.sum(front_mask)} verts ({100*np.sum(front_mask)/num_verts:.1f}%)")
print(f"🎯 Back:  {np.sum(back_mask)} verts ({100*np.sum(back_mask)/num_verts:.1f}%)")

# === 2-COLOR MESH (FRONT=BLUE, BACK=RED) ===
front_color = [0.1, 0.6, 1.0, 1.0]  # Bright blue
back_color = [1.0, 0.2, 0.2, 1.0]    # Bright red

vcolors = np.zeros((num_verts, 4))
vcolors[front_mask] = front_color
vcolors[back_mask] = back_color
vcolors[~front_mask & ~back_mask] = [0.7, 0.7, 0.7, 1.0]  # Gray sides

# === SAVE COLORED MESH ===
mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vcolors)
mesh.export('./outputs/smplx_front_back.obj')
mesh.export('./outputs/smplx_front_back.ply')
print("✅ Saved: smplx_front_back.obj and .ply")

# === QUICK PREVIEW ===
fig = plt.figure(figsize=(10, 4))

# Front/Back distribution
plt.subplot(131)
plt.scatter(vertices[front_mask, 0], vertices[front_mask, 1], c='blue', s=0.5, alpha=0.6)
plt.scatter(vertices[back_mask, 0], vertices[back_mask, 1], c='red', s=0.5, alpha=0.6)
plt.title('Front/Back View (XY)')
plt.axis('equal')
plt.grid(alpha=0.3)

# Normal Z histogram
plt.subplot(132)
plt.hist(z_normal[front_mask], bins=30, alpha=0.7, color='blue', label='Front')
plt.hist(z_normal[back_mask], bins=30, alpha=0.7, color='red', label='Back')
plt.axvline(front_threshold, color='blue', ls='--')
plt.axvline(-front_threshold, color='red', ls='--')
plt.xlabel('Normal Z')
plt.title('Normal Distribution')
plt.legend()

plt.tight_layout()
plt.savefig('./outputs/front_back_preview.png', dpi=200, bbox_inches='tight')
plt.show()

print("🎨 FRONT=BLUE, BACK=RED mesh ready!")
print("📁 Files: smplx_front_back.obj/.ply")
print("🖼️ Preview: front_back_preview.png")
