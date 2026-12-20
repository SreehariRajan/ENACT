# python 3.9
# pip install numpy==1.23.5 pandas viser trimesh smplx chumpy open3d torch torchvision mesh-to-sdf scipy

from ast import arg
import argparse, sys, time, threading, pickle
import numpy as np
import pandas as pd
import trimesh, viser
from pathlib import Path
import os
import torch
import json
import smplx
import re
try:
    from tqdm import tqdm
except Exception:
    def tqdm(x, **k): return x

# Headless OpenGL for mesh_to_sdf
os.environ['PYOPENGL_PLATFORM'] = 'egl'


from mesh_to_sdf import mesh_to_sdf, sample_sdf_near_surface
from scipy.spatial import cKDTree


def get_action_caption(frame_idx, action_df, body_idx):
    if action_df is None or len(action_df) == 0:
        return ""
    row = action_df[
        (action_df["frame_interval_start"] <= frame_idx) &
        (action_df["frame_interval_end"] > frame_idx) &
        (action_df["body_idx_0"] == body_idx)
    ]
    if len(row) == 0:
        return ""
    return row.iloc[0]["body_0_des"]


# FIXED mesh_to_sdf contact extraction
def extract_contacts_sdf(body_verts, scene_mesh, threshold=0.015, n_sdf_samples=20000):
    body_verts_np = body_verts.detach().cpu().numpy()
    
    # Safe mesh_to_sdf parameters
    sdf_at_body = mesh_to_sdf(
        scene_mesh,
        body_verts_np,
        surface_point_method='scan', sign_method='normal', bounding_radius=None, scan_count=100, scan_resolution=400, sample_point_count=10000000, normal_sample_count=11)


    print(sdf_at_body.min(), sdf_at_body.max())
    body_contact = torch.tensor(
        sdf_at_body < threshold,
        # np.abs(sdf_at_body) < threshold,
        device=body_verts.device,
        dtype=torch.bool
    )
    
    return body_contact, torch.tensor(sdf_at_body, device=body_verts.device)


def apply_transform_torch(verts, transform):
    ones = torch.ones_like(verts)[..., :1]
    homo_verts = torch.cat([verts, ones], dim=-1)
    transformed = torch.einsum('bnj,bj->bni', homo_verts, transform)
    return transformed[..., :3]


def load_camera_transform(args, seq_name, view='master'):
    calib_trans_dir = Path(args.data_root) / 'calibrations' / seq_name / 'cal_trans'
    if view == 'master':
        return None
    
    view_to_file = {
        'sub_1': 'kinect_11to12_color.json',
        'sub_2': 'kinect_13to12_color.json', 
        'sub_3': 'kinect_14to12_color.json',
        'sub_4': 'kinect_15to12_color.json'
    }
    
    trans_file = calib_trans_dir / view_to_file.get(view, '')
    if not trans_file.exists():
        print(f"[WARN] Camera transform not found: {trans_file}")
        return None
    
    with open(trans_file, 'r') as f:
        trans_subtomain = np.asarray(json.load(f)['trans'])
        trans_maintosub = np.linalg.inv(trans_subtomain)
    
    return torch.tensor(trans_maintosub, dtype=torch.float32, device=device)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_smplx_params(fitting_root, body_idx, frame_id, model_type='smplx'):
    import os.path as osp
    pkl_path = osp.join(fitting_root, f'body_idx_{body_idx}', 'results', frame_id, '000.pkl')
    if not osp.exists(pkl_path):
        return None
    
    with open(pkl_path, 'rb') as f:
        param = pickle.load(f)
    
    torch_param = {}
    if model_type == 'smpl':
        for key in ['transl', 'global_orient', 'betas', 'body_pose']:
            if key in param:
                torch_param[key] = torch.tensor(param[key]).to(device)
    else:
        for key in param.keys():
            if key in ['pose_embedding', 'camera_rotation', 'camera_translation', 'gender']:
                continue
            torch_param[key] = torch.tensor(param[key]).to(device)
    return torch_param


def create_smplx_model(model_folder, model_type='smplx', num_pca_comps=12, gender="neutral"):
    try:
        if model_type == 'smplx':
            model = smplx.create(os.path.join(model_folder), model_type='smplx',
                               gender=gender, ext='npz', num_pca_comps=num_pca_comps,
                               create_global_orient=True, create_transl=True, create_body_pose=True,
                               create_betas=True, create_left_hand_pose=True, create_right_hand_pose=True,
                               create_expression=True, create_jaw_pose=True, create_leye_pose=True,
                               create_reye_pose=True).to(device)
        else:
            model = smplx.create(model_folder, model_type='smpl', gender=gender).to(device)
        return model
    except Exception as e:
        print(f"[ERROR] Failed to create SMPL-X model: {e}")
        return None


def load_rgb_image(img_path):
    if not img_path.exists():
        return None
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def main():
    parser = argparse.ArgumentParser(description="SMPL-X viewer - FIXED mesh_to_sdf")
    parser.add_argument("--seq_name", type=str, default="recording_20210921_S05_S12_02")
    parser.add_argument("--view", type=str, default="master", choices=['master', 'sub_1', 'sub_2', 'sub_3', 'sub_4'])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--contact_thresh", type=float, default=0.015)
    parser.add_argument("--sdf_samples", type=int, default=20000)
    parser.add_argument("--data_root", type=str, default="data/EgoBody")
    parser.add_argument("--model_folder", default='deps/body_models', type=str)
    parser.add_argument("--model_type", type=str, default='smplx', choices=['smplx', 'smpl'])
    parser.add_argument("--num_pca_comps", type=int, default=12)
    args = parser.parse_args()

    print(f"Viser: http://127.0.0.1:{args.port}")
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction('+z')

    seq_name = args.seq_name
    df = pd.read_csv(Path(args.data_root) / "data_info_release.csv")
    row = df[df["recording_name"] == seq_name].iloc[0]
    scene_name = row["scene_name"]
    
    desc_csv_path = Path("data/MotionX/egobody_description_all.csv")
    action_df = pd.read_csv(desc_csv_path)[lambda x: x["recording_name"] == seq_name] if desc_csv_path.exists() else None

    camera_transform = load_camera_transform(args, seq_name, args.view)
    
    try:
        data_split_info = pd.read_csv(Path(args.data_root) / 'data_splits.csv')
        split = 'train' if seq_name in list(data_split_info['train']) else 'val' if seq_name in list(data_split_info['val']) else 'test'
    except:
        split = 'train'

    body_idx_fpv = row['body_idx_fpv']
    interactee_idx = int(body_idx_fpv.split(' ')[0])
    interactee_gender = body_idx_fpv.split(' ')[1]
    
    fitting_root = Path(args.data_root) / f'{args.model_type}_interactee_{split}' / seq_name

    smpl_handle_box = {"handle_gt": None, "scene_mesh": None, "model_interactee": None, "camera_transform": camera_transform}
    current_idx = {"idx": 0}
    total_frames = {"n": 0}
    STOP = threading.Event()

    # GUI
    server.gui.add_markdown(f"**Sequence:** {seq_name}")
    frame_number = server.gui.add_markdown("Frame (0 / 0)")
    play_fwd = server.gui.add_checkbox("▶ Play", initial_value=False)
    play_bwd = server.gui.add_checkbox("◀ Play", initial_value=False)
    fps_slider = server.gui.add_slider("FPS", min=1.0, max=60.0, step=1.0, initial_value=12.0)
    loop_checkbox = server.gui.add_checkbox("Loop", initial_value=True)
    show_contact_checkbox = server.gui.add_checkbox("🟢 SDF Contacts", initial_value=True)
    show_gt_checkbox = server.gui.add_checkbox("👤 Show Body", initial_value=True)

    DUMMY_IMG = np.zeros((10, 10, 3), dtype=np.uint8)
    frame_image = server.gui.add_image(label="RGB Frame", image=DUMMY_IMG)
    frame_idx_displayer = server.gui.add_markdown("Frame id:")
    action_text = server.gui.add_markdown("**Action:** ")
    sdf_stats = server.gui.add_markdown("mesh_to_sdf: Ready")

    gt_mesh_paths = []
    ready_event = threading.Event()

    def set_frame_header(cur):
        frame_number.content = f"Frame ({cur} / {max(0, total_frames['n'] - 1)})"

    def background_init():
        nonlocal gt_mesh_paths
        scene_path = Path(args.data_root) / "scene_mesh" / scene_name / f"{scene_name}.obj"
        
        if scene_path.exists():
            scene_mesh = trimesh.load(scene_path)
            cam2world_dir = Path(args.data_root) / 'calibrations' / seq_name / 'cal_trans/kinect12_to_world'
            cam2world_file = cam2world_dir / f'{scene_name}.json'
            
            if cam2world_file.exists():
                with open(cam2world_file, 'r') as f:
                    trans = np.linalg.inv(np.array(json.load(f)['trans']))
                scene_mesh.apply_transform(trans)
                if camera_transform is not None:
                    scene_mesh.apply_transform(camera_transform.cpu().numpy())
            
            server.scene.add_mesh_trimesh("scene", scene_mesh)
            smpl_handle_box["scene_mesh"] = scene_mesh
            print(f"[INFO] Scene: {len(scene_mesh.vertices):,} verts")

        smpl_handle_box["model_interactee"] = create_smplx_model(args.model_folder, args.model_type, args.num_pca_comps, interactee_gender)

        frame_dir = fitting_root / f'body_idx_{interactee_idx}' / 'results'
        if frame_dir.exists():
            gt_mesh_paths = sorted([p for p in frame_dir.glob('frame_*') if p.is_dir()])
            total_frames["n"] = len(gt_mesh_paths)
            set_frame_header(0)
            print(f"[INFO] Loaded {total_frames['n']} frames")

        ready_event.set()

    threading.Thread(target=background_init, daemon=True).start()

    def update_frame(idx):
        if not ready_event.is_set() or total_frames["n"] == 0: 
            return
        
        idx = max(0, min(idx, total_frames["n"] - 1))
        current_idx["idx"] = idx
        set_frame_header(idx)

        frame_path = gt_mesh_paths[idx]
        frame_id = frame_path.name
        torch_param = load_smplx_params(fitting_root, interactee_idx, frame_id, args.model_type)
        if torch_param is None: 
            return

        model = smpl_handle_box["model_interactee"]
        scene_mesh = smpl_handle_box["scene_mesh"]
        camera_transform = smpl_handle_box["camera_transform"]
        
        if model is None or scene_mesh is None:
            return
            
        frame_idx_displayer.content = f"Frame id: {frame_id[7:]}"
        
        # Image
        try:
            img_path = Path(args.data_root) / "kinect_color" / seq_name / "master" / f"{frame_id}.jpg"
            img = load_rgb_image(img_path)
            if img is not None:
                frame_image.image = img
        except: pass

        # Action
        try:
            caption = get_action_caption(int(frame_id[7:]), action_df,body_idx_fpv)
            caption = re.sub(r'_clip\d+', '', caption).replace('_', ' ').strip()
            action_text.content = f"**Action:** {caption}"
        except: pass

        # Mesh
        with torch.no_grad():
            output = model(return_verts=True, **torch_param)
            body_verts = output.vertices.squeeze(0)
            if camera_transform is not None:
                body_verts = apply_transform_torch(body_verts[None, ...], camera_transform).squeeze(0)
            vertices = body_verts.detach().cpu().numpy()

        body = trimesh.Trimesh(vertices=vertices, faces=model.faces, process=False)

        # 🔥 ALWAYS mesh_to_sdf
        if show_contact_checkbox.value:
            try:
                body_contact, sdf_values = extract_contacts_sdf(
                    body_verts, scene_mesh, args.contact_thresh, args.sdf_samples
                )
                
                n_contacts = body_contact.sum().item()
                sdf_stats.content = f"🟢 SDF Contacts: {n_contacts} | SDF: {sdf_values.min():+.3f}"
                
                # ✅ FIXED: Proper numpy array coloring
                body_colors = np.full((vertices.shape[0], 4), [180, 180, 180, 255], dtype=np.uint8)
                
                contact_idx = body_contact.cpu().numpy()
                body_colors[contact_idx] = [0, 255, 0, 255]  # Green contacts
                
                sdf_np = sdf_values.cpu().numpy()
                near_surface = np.abs(sdf_np) < args.contact_thresh * 2
                near_mask = near_surface & ~contact_idx
                
                # ✅ FIXED: Create RGB values directly as numpy array
                if near_mask.any():
                    r = (255 * np.abs(sdf_np[near_mask]) / (args.contact_thresh * 2)).astype(np.uint8)
                    g = np.zeros_like(r)
                    b = (255 * (1 - np.abs(sdf_np[near_mask]) / (args.contact_thresh * 2))).astype(np.uint8)
                    a = np.full_like(r, 255, dtype=np.uint8)
                    
                    near_colors = np.stack([r, g, b, a], axis=1)
                    body_colors[near_mask] = near_colors
                
                body.visual.vertex_colors = body_colors
                print(f"[{frame_id[7:]}] SDF Contacts: {n_contacts}")
                
            except Exception as e:
                print(f"[SDF ERROR] {e}")
                body.visual.vertex_colors = [180, 180, 180, 255]
                sdf_stats.content = f"SDF Error"
        else:
            body.visual.vertex_colors = [180, 180, 180, 255]
            sdf_stats.content = "SDF: OFF"

        # Update viewer
        if show_gt_checkbox.value:
            try:
                if smpl_handle_box["handle_gt"] is not None:
                    server.scene.remove_node("smpl_body_gt")
            except: pass
            smpl_handle_box["handle_gt"] = server.scene.add_mesh_trimesh("smpl_body_gt", body)
        else:
            try:
                server.scene.remove_node("smpl_body_gt")
            except: pass

    def autoplay_loop():
        while not STOP.is_set():
            if not ready_event.is_set() or total_frames["n"] == 0:
                time.sleep(0.1)
                continue
            fwd, bwd = play_fwd.value, play_bwd.value
            if not (fwd or bwd):
                time.sleep(0.1)
                continue
            fps = max(1, int(round(fps_slider.value)))
            step = 1 if fwd else -1
            nxt = current_idx["idx"] + step
            if loop_checkbox.value:
                nxt = nxt % total_frames["n"]
            else:
                nxt = max(0, min(nxt, total_frames["n"] - 1))
                if nxt < 0 or nxt >= total_frames["n"]:
                    (play_fwd if step == 1 else play_bwd).value = False
                    time.sleep(0.1)
                    continue
            update_frame(nxt)
            time.sleep(1.0 / fps)

    threading.Thread(target=autoplay_loop, daemon=True).start()

    try:
        while True: 
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        STOP.set()
        try:
            server.stop()
        except: pass


if __name__ == "__main__":
    main()
