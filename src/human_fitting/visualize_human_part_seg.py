import json
import numpy as np
import trimesh
import matplotlib.pyplot as plt
import torch
import smplx
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Parts you support
contact_parts = ["L_Leg", "R_Leg", "L_Hand", "R_Hand", "gluteus", "back", "thighs"]

# Load SMPL-X neutral template (10475 verts)
model = smplx.create(
    "deps/body_models",
    model_type='smplx',
    gender="neutral",
    ext='npz',
    num_pca_comps=10,
    create_global_orient=True,
    create_transl=True,
    create_body_pose=True,
    create_betas=True,
    create_left_hand_pose=True,
    create_right_hand_pose=True,
    create_expression=True,
    create_jaw_pose=True,
    create_leye_pose=True,
    create_reye_pose=True
).to(device)

output = model()
vertices = output.vertices.detach().cpu().numpy().squeeze()  # (10475, 3)
faces = model.faces.astype(np.int32)

num_verts = vertices.shape[0]

# Initialize all vertices as -1 (unassigned)
vertex_labels = np.full(num_verts, -1, dtype=int)

# Generate distinct colors
n_parts = len(contact_parts)
colors_rgb = plt.cm.tab10(np.linspace(0, 1, n_parts))[:, :3]

# Load each contact part JSON
for part_id, part_name in enumerate(contact_parts):

    file_path = f"enact/data/body_segments/{part_name}.json"

    if not os.path.exists(file_path):
        print(f"⚠ Missing file for {part_name}")
        continue

    with open(file_path, "r") as f:
        data = json.load(f)

    vert_ids = list(set(data["verts_ind"]))

    # Safety check
    vert_ids = [vid for vid in vert_ids if vid < num_verts]

    vertex_labels[vert_ids] = part_id

print("Loaded contact parts:", contact_parts)

# Count unassigned vertices
unassigned_mask = (vertex_labels == -1)
n_unassigned = np.sum(unassigned_mask)
print(f"Unassigned vertices: {n_unassigned}/{num_verts}")

# Assign colors
vcolors = np.tile([0.7, 0.7, 0.7, 1.0], (num_verts, 1))  # default gray

for part_id in range(n_parts):
    mask = (vertex_labels == part_id)
    if np.any(mask):
        color_rgba = np.append(colors_rgb[part_id], 1.0)
        vcolors[mask] = color_rgba

# Create mesh
mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    vertex_colors=vcolors
)

# Save mesh
mesh.export("smplx_contact_parts.obj")
mesh.export("smplx_contact_parts.ply")
print("✅ Saved: smplx_contact_parts.obj and .ply")

# ---------------------------
# Simple Legend Plot
# ---------------------------
plt.figure(figsize=(6, 6))

for i, part_name in enumerate(contact_parts):
    plt.barh(i, 1, color=colors_rgb[i], edgecolor='black')
    
plt.yticks(range(len(contact_parts)), contact_parts)
plt.xticks([])
plt.title("SMPL-X Contact Parts")
plt.tight_layout()
plt.savefig("smplx_contact_parts_legend.png", dpi=300)
plt.show()

print("✅ Saved: smplx_contact_parts_legend.png")
