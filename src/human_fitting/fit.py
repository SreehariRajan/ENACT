import torch
import smplx
import trimesh
import numpy as np
from pathlib import Path
import torch.optim as optim
import json

# Constants
human_height_m = 1.75  # meters

def load_smplx_part_vertices(part_json_path: Path) -> dict:
    """Load SMPL-X part vertex indices from JSON file."""
    with open(part_json_path, 'r') as f:
        part_verts = json.load(f)
    print(f"Loaded SMPL-X parts: {list(part_verts.keys())}")
    return part_verts

def load_point_clouds(moge_dir: Path, target_points_path: Path):
    """Load scene and target object point clouds with consistent reshaping."""
    points = np.load(moge_dir / "points.npy")
    normals = np.load(moge_dir / "normal.npy")
    colors = np.load(moge_dir / "colors.npy") if (moge_dir / "colors.npy").exists() else None
    target_points = np.load(target_points_path)
    
    # Reshape from (H, W, 3) to (N, 3)
    if points.ndim == 3:
        points = points.reshape(-1, 3)
        if colors is not None:
            colors = colors.reshape(-1, 3)
        normals = normals.reshape(-1, 3)
    
    # Fix colors boolean evaluation
    scene_colors = colors if colors is not None else np.ones((len(points), 3)) * 0.7
    
    return points, scene_colors, target_points

def load_contact_data(target_points_path: Path, contact_prob_path: Path):
    """Load target points and their contact probabilities."""
    target_points = np.load(target_points_path)
    contact_probs = np.load(contact_prob_path)
    return target_points.astype(np.float32), contact_probs.astype(np.float32)

def compute_contact_loss_cuda(smplx_verts: torch.Tensor, part_vert_indices: torch.Tensor,
                             target_points: torch.Tensor, contact_probs: torch.Tensor, 
                             scene_floor_y: float) -> torch.Tensor:
    """100% CUDA contact loss - ONLY using specified SMPL-X part vertices."""
    device = smplx_verts.device
    
    # Select ONLY part vertices (e.g., buttocks, thighs for sitting)
    part_verts = smplx_verts[part_vert_indices]  # [N_part, 3]
    
    # Pairwise L2 distances: part_verts vs target_points
    part_expanded = part_verts.unsqueeze(0)      # [1, N_part, 3]
    target_expanded = target_points.unsqueeze(1) # [N_target, 1, 3]
    
    # Squared distances
    dists_sq = torch.sum((target_expanded - part_expanded) ** 2, dim=2)  # [N_target, N_part]
    min_dists_sq, _ = torch.min(dists_sq, dim=1)  # [N_target]
    
    # Weighted by contact probability
    weighted_loss = torch.sqrt(min_dists_sq) * contact_probs
    
    # Floor penalty
    floor_penalty = torch.clamp(scene_floor_y - target_points[:, 1], min=0.0)
    
    total_loss = torch.mean(weighted_loss + floor_penalty * 0.1)
    return total_loss

def optimize_pose_params(model_path: str, target_points: np.ndarray, 
                        contact_probs: np.ndarray, scene_points: np.ndarray,
                        part_verts_dict: dict, target_part_name: str,
                        num_iters: int = 300, lr: float = 0.02) -> dict:
    """FULLY CUDA gradient-based SMPL-X pose optimization using SPECIFIC part vertices."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Optimizing for part: '{target_part_name}' ({len(part_verts_dict[target_part_name])} verts)")
    
    model = smplx.create(model_path, model_type='smplx').to(device)
    model.eval()
    
    # Pre-compute scene constants
    target_center_xz = np.mean(target_points, axis=0)[[0, 2]]
    scene_floor_y = scene_points[:, 1].max()
    
    # Load data to GPU
    target_points_t = torch.from_numpy(target_points).float().to(device)
    contact_probs_t = torch.from_numpy(contact_probs).float().to(device)
    contact_probs_t = contact_probs_t / (contact_probs_t.max() + 1e-8)
    
    # Convert part indices to CUDA tensor (fixed indices)
    part_vert_indices = torch.tensor(part_verts_dict[target_part_name], 
                                   device=device, dtype=torch.long)
    
    # Reference foot offset
    ref_model = smplx.create(model_path, model_type='smplx')
    ref_params = {'betas': torch.zeros(1, 10), 'global_orient': torch.zeros(1, 3),
                  'body_pose': torch.zeros(1, 63), 'transl': torch.zeros(1, 3)}
    ref_output = ref_model(**ref_params)
    ref_verts = ref_output.vertices[0].detach().cpu().numpy()
    ref_verts[:, 1] = -ref_verts[:, 1]
    foot_to_pelvis_offset = ref_verts.mean(axis=0)[1] - ref_verts[:, 1].min()
    
    print(f"Foot-to-pelvis offset: {foot_to_pelvis_offset:.3f}m")
    
    # Initialize parameters (ALL ON GPU)
    pose_params = {
        'betas': torch.zeros(1, 10, device=device, requires_grad=False),
        'global_orient': torch.zeros(1, 3, device=device, requires_grad=True),
        'body_pose': torch.zeros(1, 63, device=device, requires_grad=True),
        'transl': torch.tensor([[target_center_xz[0], foot_to_pelvis_offset, target_center_xz[1]]], 
                              device=device, dtype=torch.float32, requires_grad=True),
    }
    
    # Sitting initialization
    # with torch.no_grad():
    #     pose_params['body_pose'][:, 12:15] = torch.tensor([0.0, 0.0, -1.4], device=device)  # R hip
    #     pose_params['body_pose'][:, 18:21] = torch.tensor([0.0, 0.0, -1.4], device=device)  # L hip
    #     pose_params['body_pose'][:, 30:33] = torch.tensor([1.9, 0.0, 0.0], device=device)   # R knee
    #     pose_params['body_pose'][:, 36:39] = torch.tensor([1.9, 0.0, 0.0], device=device)   # L knee
    
    optimizer = optim.Adam([pose_params['global_orient'], pose_params['body_pose'], pose_params['transl']], lr=lr)
    
    best_loss = float('inf')
    best_params = None
    
    print("🔄 Starting part-specific CUDA optimization...")
    for i in range(num_iters):
        optimizer.zero_grad()
        
        # Forward pass
        output = model(**pose_params)
        smplx_verts = output.vertices[0]  # Full [10475, 3]
        
        # Y-inversion
        smplx_verts_aligned = smplx_verts.clone()
        smplx_verts_aligned[:, 1] = -smplx_verts_aligned[:, 1]
        
        # ✅ ONLY use target part vertices for loss!
        loss = compute_contact_loss_cuda(smplx_verts_aligned, part_vert_indices,
                                       target_points_t, contact_probs_t, scene_floor_y)
        
        loss.backward()
        optimizer.step()
        
        # Clipping
        with torch.no_grad():
            pose_params['body_pose'].clamp_(-2.5, 2.5)
            pose_params['transl'][:, 1].clamp_(0.0, 2.0)
            pose_params['global_orient'].clamp_(-0.8, 0.8)
        
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_params = {k: v.detach().clone() for k, v in pose_params.items()}
        
        if i % 50 == 0 or i == num_iters-1:
            transl = pose_params['transl'][0].detach().cpu().numpy()
            print(f"Iter {i:3d}: Loss={loss.item():.6f}, Transl=({transl[0]:.3f}, {transl[1]:.3f}, {transl[2]:.3f})")
    
    print(f"✅ Part '{target_part_name}' optimization complete! Best loss: {best_loss:.6f}")
    return best_params

def generate_positioned_smplx(model_path: str, pose_params: dict) -> tuple:
    """Generate final positioned + scaled SMPL-X mesh."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = smplx.create(model_path, model_type='smplx').to(device)
    
    output = model(**pose_params)
    smplx_verts = output.vertices[0].detach().cpu().numpy()
    smplx_verts[:, 1] = -smplx_verts[:, 1]
    
    smplx_height = smplx_verts[:, 1].max() - smplx_verts[:, 1].min()
    scale = human_height_m / smplx_height
    scaled_smplx = smplx_verts * scale
    
    print(f"Applied scale: {scale:.3f}x (height: {smplx_height*scale:.2f}m)")
    return scaled_smplx, scale

def create_output_pointclouds(scene_points: np.ndarray, scene_colors: np.ndarray,
                             target_points: np.ndarray, smplx_verts_scaled: np.ndarray,
                             output_dir: Path):
    """Create and save point clouds."""
    output_dir.mkdir(exist_ok=True)
    
    target_colors = np.ones((len(target_points), 3)) * [0.0, 1.0, 0.0]  # Green
    smplx_colors = np.ones((len(smplx_verts_scaled), 3)) * [1.0, 0.3, 0.3]  # Red
    
    scene_colors_norm = scene_colors.astype(np.float32) / 255.0 if scene_colors.max() > 1.0 else scene_colors
    
    # Individual
    trimesh.points.PointCloud(scene_points, scene_colors_norm).export(output_dir / "scene_with_colors.ply")
    trimesh.points.PointCloud(target_points, target_colors).export(output_dir / "target_chair_seat_green.ply")
    trimesh.points.PointCloud(smplx_verts_scaled, smplx_colors).export(output_dir / "smplx_red_OPTIMIZED.ply")
    
    # Combined
    combined_verts = np.vstack([ target_points, smplx_verts_scaled])
    combined_colors = np.vstack([ target_colors, smplx_colors])
    trimesh.points.PointCloud(combined_verts, combined_colors).export(output_dir / "merged_final_OPTIMIZED.ply")
    # combined_verts = np.vstack([scene_points, target_points, smplx_verts_scaled])
    # combined_colors = np.vstack([scene_colors_norm, target_colors, smplx_colors])
    # trimesh.points.PointCloud(combined_verts, combined_colors).export(output_dir / "merged_final_OPTIMIZED.ply")
    
    print("💾 Saved 4 PLY files!")

def main():
    # Paths
    moge_dir = Path("outputs/part_aware_demo/objects/chair_backrest/moge/132915685125056707_frame_02249")
    target_points_path = Path("outputs/part_aware_demo/contacts/action_02_sit_chair_seat/target_object_points.npy")
    contact_probs_path = Path("outputs/part_aware_demo/contacts/action_02_sit_chair_seat/target_object_contact_probs.npy")
    part_json_path = Path("enact/data/smplx_vert_segmentation.json")  # ← ADD YOUR JSON PATH
    model_path = "deps/body_models"
    output_dir = Path("./outputs/fit_human_part_optimized")
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # ⚙️ CONFIGURE TARGET PART HERE
    target_part_name = "hips"  # or "rightHand", "pelvis", etc.
    
    print("🚀 SMPL-X Part-Specific Contact Optimization")
    print("=" * 60)
    
    # Load data
    print("🔄 Loading data...")
    scene_points, scene_colors, _ = load_point_clouds(moge_dir, target_points_path)
    target_points, contact_probs = load_contact_data(target_points_path, contact_probs_path)
    part_verts_dict = load_smplx_part_vertices(part_json_path)
    
    print(f"Scene: {len(scene_points):,} pts, Target: {len(target_points):,} pts")
    print(f"Contact probs: mean={contact_probs.mean():.3f}")
    
    # Optimize
    print(f"\n🔄 Optimizing '{target_part_name}' contact...")
    best_pose_params = optimize_pose_params(model_path, target_points, contact_probs, 
                                          scene_points, part_verts_dict, target_part_name,
                                          num_iters=300, lr=1e-2)
    
    # Generate & save
    print("\n🔄 Generating final mesh...")
    smplx_verts_scaled, scale_factor = generate_positioned_smplx(model_path, best_pose_params)
    
    print("\n💾 Saving...")
    create_output_pointclouds(scene_points, scene_colors, target_points, 
                            smplx_verts_scaled, output_dir)
    
    print(f"\n✅ '{target_part_name}' optimized pose saved!")
    print("Files:")
    print("  • smplx_red_OPTIMIZED.ply ← Optimized part contact!")
    print("  • merged_final_OPTIMIZED.ply")

if __name__ == "__main__":
    main()
