import cv2
import torch
# from moge.model.v1 import MoGeModel
from moge.model.v2 import MoGeModel # Let's try MoGe-2
import os
import numpy as np

output_dir = "./output"
image_path = "example_images/01_HouseIndoor.jpg"


os.makedirs(output_dir, exist_ok=True)
device = torch.device("cuda")

# Load the model from huggingface hub (or load from local).
model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(device)                             

# Read the input image and convert to tensor (3, H, W) with RGB values normalized to [0, 1]
input_image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)                       
input_image = torch.tensor(input_image / 255, dtype=torch.float32, device=device).permute(2, 0, 1)    

# Infer 
with torch.no_grad():
    output = model.infer(input_image)
"""
`output` has keys "points", "depth", "mask", "normal" (optional) and "intrinsics",
The maps are in the same size as the input image. 
{
    "points": (H, W, 3),    # point map in OpenCV camera coordinate system (x right, y down, z forward). For MoGe-2, the point map is in metric scale.
    "depth": (H, W),        # depth map
    "normal": (H, W, 3)     # normal map in OpenCV camera coordinate system. (available for MoGe-2-normal)
    "mask": (H, W),         # a binary mask for valid pixels. 
    "intrinsics": (3, 3),   # normalized camera intrinsics
}
"""


# -----------------------
# Convert outputs to numpy
# -----------------------
points = output["points"].detach().cpu().numpy()        # (H, W, 3)
depth = output["depth"].detach().cpu().numpy()          # (H, W)
mask = output["mask"].detach().cpu().numpy().astype(np.uint8)  # (H, W)
intrinsics = output["intrinsics"].detach().cpu().numpy()       # (3, 3)
normal = output.get("normal", None)
if normal is not None:
    normal = normal.detach().cpu().numpy()              # (H, W, 3)

# -----------------------
# Save raw outputs as .npy
# -----------------------
np.save(os.path.join(output_dir, "points.npy"), points)
np.save(os.path.join(output_dir, "depth.npy"), depth)
np.save(os.path.join(output_dir, "mask.npy"), mask)
np.save(os.path.join(output_dir, "intrinsics.npy"), intrinsics)
if normal is not None:
    np.save(os.path.join(output_dir, "normal.npy"), normal)

# -----------------------
# Save depth, mask, normal for visualization
# -----------------------
# Depth map (normalized to 0-255)
depth_vis = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
cv2.imwrite(os.path.join(output_dir, "depth.png"), depth_vis)

# Mask
cv2.imwrite(os.path.join(output_dir, "mask.png"), mask * 255)

# Normal map ([-1,1] -> [0,255])
if normal is not None:
    normal_vis = ((normal + 1) / 2 * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "normal.png"), cv2.cvtColor(normal_vis, cv2.COLOR_RGB2BGR))

# -----------------------
# Save point cloud as OBJ
# -----------------------
H, W, _ = points.shape
points_flat = points.reshape(-1, 3)
mask_flat = mask.reshape(-1)
valid_points = points_flat[mask_flat > 0]

obj_path = os.path.join(output_dir, "points.obj")
with open(obj_path, "w") as f:
    for p in valid_points:
        f.write(f"v {p[0]} {p[1]} {p[2]}\n")

print(f"Saved {valid_points.shape[0]} points to {obj_path}")
print(f"All outputs saved successfully in {output_dir}/")