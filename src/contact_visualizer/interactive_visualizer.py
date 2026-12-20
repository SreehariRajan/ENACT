# python 3.9
# pip install numpy==1.23.5 pandas viser trimesh smplx chumpy open3d torch torchvision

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


def get_action_caption(frame_idx, action_df,body_idx):
    if action_df is None or len(action_df) == 0:
        return ""

    row = action_df[
        (action_df["frame_interval_start"] <= frame_idx) &
        (frame_idx < action_df["frame_interval_end"]) &
        (action_df["body_idx_0"] == body_idx)
    ]

    if len(row) == 0:
        return ""

    return row.iloc[0]["body_0_des"]



# ---------------------- FIXED contact extraction ----------------------
def extract_contacts(body_verts, scene_points, threshold=0.02):
    """Extract contacts between body vertices and scene points - GPU-ONLY"""
    body_verts_np = body_verts.squeeze()  # torch tensor (N_body, 3)ba
    dists = torch.norm(body_verts_np[:, None, :] - scene_points[None, :, :], dim=-1)
    body_contact = torch.any(dists <= threshold, dim=1)
    scene_contact = torch.any(dists <= threshold, dim=0)
    return body_contact, scene_contact

# ---------------------- TRANSFORM FUNCTIONS ----------------------
def apply_transform_torch(verts, transform):
    """Apply 4x4 transform to torch vertices (B, N, 3) -> (B, N, 3)"""
    ones = torch.ones_like(verts)[..., :1]
    homo_verts = torch.cat([verts, ones], dim=-1)  # (B, N, 4)
    transformed = torch.einsum('bnj,bj->bni', homo_verts, transform)  # (B, N, 4)
    return transformed[..., :3]  # (B, N, 3)

def load_camera_transform(args, seq_name, view='master'):
    """Load EgoBody camera calibration transforms"""
    calib_trans_dir = Path(args.data_root) / 'calibrations' / seq_name / 'cal_trans'
    
    if view == 'master':
        return None
    
    # Map view to calibration file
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

# ---------------------- helpers ----------------------
def try_stop_server(server):
    for method_name in ("stop", "close", "shutdown"):
        meth = getattr(server, method_name, None)
        if callable(meth):
            try:
                meth(); return
            except Exception:
                continue
    print("[warn] Could not cleanly stop server; exiting anyway.", file=sys.stderr)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_smplx_params(fitting_root, body_idx, frame_id, model_type='smplx'):
    """Load SMPL-X parameters from EgoBody fitting pkl files"""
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
    else:  # smplx
        for key in param.keys():
            if key in ['pose_embedding', 'camera_rotation', 'camera_translation', 'gender']:
                continue
            torch_param[key] = torch.tensor(param[key]).to(device)
    return torch_param

def create_smplx_model(model_folder, model_type='smplx', num_pca_comps=12,gender="neutral"):
    """Create SMPL-X model"""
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
    # print(f"[info] Loading RGB image: {img_path}")
    if not img_path.exists():
        return None
    # viser expects uint8 HxWx3
    img = trimesh.util.attach_to_log()
    import cv2
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img



# ---------------------- main ----------------------
def main():
    parser = argparse.ArgumentParser(description="SMPL-X viewer with camera transforms")
    parser.add_argument("--seq_name", type=str, default="recording_20210921_S05_S12_02")
    parser.add_argument("--view", type=str, default="master", choices=['master', 'sub_1', 'sub_2', 'sub_3', 'sub_4'])
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--contact_thresh", type=float, default=0.05)
    parser.add_argument("--data_root", type=str, default="data/EgoBody")
    parser.add_argument("--model_folder", default='deps/body_models', type=str)
    parser.add_argument("--model_type", type=str, default='smplx', choices=['smplx', 'smpl'])
    parser.add_argument("--num_pca_comps", type=int, default=12)
    args = parser.parse_args()

    # ---------------- interactive viewer ----------------
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction('+z')
    
    print(f"Viser running at http://127.0.0.1:{args.port}")

    seq_name = args.seq_name
    df = pd.read_csv(Path(args.data_root) / "data_info_release.csv")
    row = df[df["recording_name"] == seq_name].iloc[0]
    scene_name = row["scene_name"]
    
    # ---------------- action captions ----------------
    desc_csv_path = Path("data/MotionX/egobody_description_all.csv")
    # desc_csv_path = Path(args.data_root) / "egobody_description_all.csv"
    action_df = None

    if desc_csv_path.exists():
        action_df = pd.read_csv(desc_csv_path)
        action_df = action_df[action_df["recording_name"] == seq_name]
        print(f"[info] Loaded {len(action_df)} action segments")
    else:
        print(f"[WARN] egobody_description_all.csv not found at {desc_csv_path}")


    # Load camera transform
    camera_transform = load_camera_transform(args, seq_name, args.view)
    print(f"[INFO] Using view: {args.view}, transform: {'Yes' if camera_transform is not None else 'No'}")

    # Determine split and body indices
    try:
        data_split_info = pd.read_csv(Path(args.data_root) / 'data_splits.csv')
        train_split_list = list(data_split_info['train'])
        if seq_name in train_split_list:
            split = 'train'
        elif seq_name in list(data_split_info['val']):
            split = 'val'
        else:
            split = 'test'
    except:
        split = 'train'

    body_idx_fpv = row['body_idx_fpv']
    interactee_idx = int(body_idx_fpv.split(' ')[0])
    interactee_gender = body_idx_fpv.split(' ')[1]
    print(f"[info] Interactee body idx: {interactee_idx}, gender: {interactee_gender}")
    
    fitting_root_interactee = Path(args.data_root) / f'{args.model_type}_interactee_{split}' / seq_name

    smpl_handle_box = {
        "handle_gt": None,
        "scene_mesh": None,
        "scene_mesh_handle": None,        
        "model_interactee": None,
        "scene_points": None,
        "camera_transform": camera_transform,
        "scene_affordance_handle": None
    }

    current_idx = {"idx": 0}
    total_frames = {"n": 0}
    STOP = threading.Event()

    # ---------------- GUI ----------------
    seq_name_dispalyer = server.gui.add_markdown("Sequence: " + seq_name)
    frame_number = server.gui.add_markdown("Frame (0 / 0)")
    # frame_number = server.gui.add_number("Frame (0 / 0)", initial_value=0.0, min=0.0, step=1.0)
    play_fwd = server.gui.add_checkbox("▶ Play", initial_value=False)
    play_bwd = server.gui.add_checkbox("◀ Play", initial_value=False)
    fps_slider = server.gui.add_slider("FPS", min=1.0, max=60.0, step=1.0, initial_value=12.0)
    loop_checkbox = server.gui.add_checkbox("Loop", initial_value=True)
    show_contact_checkbox = server.gui.add_checkbox("Show Contacts", initial_value=True)
    show_scene_affordance_checkbox = server.gui.add_checkbox("Show Scene Affordance", initial_value=False)
    show_gt_checkbox = server.gui.add_checkbox("Show Body", initial_value=True)
    # action_text = server.gui.add_text(
    # "Action",
    #     initial_value="",
    #     disabled=True
    # )

    DUMMY_IMG = np.zeros((10, 10, 3), dtype=np.uint8)

    frame_image = server.gui.add_image(
        label="Frame Image (Kinect Master)",
        image=DUMMY_IMG
    )
    frame_idx_displayer = server.gui.add_markdown("Frame id:")
    action_text = server.gui.add_markdown("**Action:** ")


    gt_mesh_paths = []
    ready_event = threading.Event()

    def frame_title(cur, total_n): 
        return f"Frame ({cur} / {max(0, total_n - 1)})"

    def set_frame_header(cur):
        try:
            frame_number.content = frame_title(cur, total_frames["n"])
            # frame_number.label = frame_title(cur, total_frames["n"])
        except: pass

    # ---------------- background init ----------------
    def background_init():
        nonlocal gt_mesh_paths

        # Load scene mesh + camera-to-world transform
        scene_path = Path(args.data_root) / "scene_mesh" / scene_name / f"{scene_name}.obj"
        if scene_path.exists():
            scene_mesh = trimesh.load(scene_path)
            # scene_mesh = trimesh.load(scene_path, process=False)
            
            # Apply camera-to-world transform (kinect12_to_world)
            cam2world_dir = Path(args.data_root) / 'calibrations' / seq_name / 'cal_trans/kinect12_to_world'
            cam2world_file = cam2world_dir / f'{scene_name}.json'
            if cam2world_file.exists():
                print(f"[info] Applying camera-to-world transform from {cam2world_file}")
                with open(cam2world_file, 'r') as f:
                    trans = np.array(json.load(f)['trans'])
                    trans = np.linalg.inv(trans)  # world-to-camera
                scene_mesh.apply_transform(trans)
                if args.view != 'master' and smpl_handle_box["camera_transform"] is not None:
                    scene_mesh.apply_transform(smpl_handle_box["camera_transform"].cpu().numpy())
            
            # server.scene.add_mesh_trimesh("scene", scene_mesh)
            smpl_handle_box["scene_mesh_handle"] = server.scene.add_mesh_trimesh(
                "scene", scene_mesh
            )
            smpl_handle_box["scene_mesh"] = scene_mesh
            
            # Sample scene points
            scene_points_np, _ = trimesh.sample.sample_surface(scene_mesh, 10000)
            # scene_points_np, _ = trimesh.sample.sample_surface(scene_mesh, 100000)
            smpl_handle_box["scene_points"] = torch.tensor(scene_points_np, dtype=torch.float32, device=device)

        # Create SMPL-X model
        smpl_handle_box["model_interactee"] = create_smplx_model(args.model_folder, args.model_type, args.num_pca_comps,gender=interactee_gender)

        # Get frame list
        frame_dir = fitting_root_interactee / f'body_idx_{interactee_idx}' / 'results'
        if frame_dir.exists():
            gt_mesh_paths = sorted([p for p in frame_dir.glob('frame_*') if p.is_dir()])
            total_frames["n"] = len(gt_mesh_paths)
            set_frame_header(0)
            print(f"[info] Found {total_frames['n']} frames in {frame_dir}")
        else:
            print(f"[ERROR] Fitting directory not found: {frame_dir}")

        ready_event.set()

    threading.Thread(target=background_init, daemon=True).start()

    # ---------------- frame update ----------------
    def update_frame(idx):
        if not ready_event.is_set() or total_frames["n"] == 0:
            return
        idx = max(0, min(idx, total_frames["n"] - 1))
        current_idx["idx"] = idx
        set_frame_header(idx)

        frame_path = gt_mesh_paths[idx]
        frame_id = frame_path.name

        torch_param = load_smplx_params(fitting_root_interactee, interactee_idx, frame_id, args.model_type)
        
        print(torch_param.keys(),"Beta params:",torch_param["betas"].unique())
        if torch_param is None:
            return

        model = smpl_handle_box["model_interactee"]
        scene_points = smpl_handle_box["scene_points"]
        camera_transform = smpl_handle_box["camera_transform"]
        frame_idx_displayer.content = f"Frame id: {frame_id[7:]}"
        
        # -------- update RGB image --------
        try:
            img_path = (
                Path(args.data_root)
                / "kinect_color"
                / seq_name
                / "master"
                / f"{frame_id}.jpg"
            )

            img = load_rgb_image(img_path)
            if img is not None:
                frame_image.image = img
        except Exception as e:
            print("[WARN] RGB image load failed:", e)


        if model is None:
            return
        
        # -------- update action caption --------
        try:
            print("frame idx:", idx, frame_id)
            
            def process_caption(text):
                result = re.sub(r'_clip\d+', '', text)
                result = result.replace('_', ' ')
                result = re.sub(r'\s+', ' ', result)
                return result
            caption = process_caption(get_action_caption(int(frame_id[7:]), action_df,body_idx_fpv))
            

            print("action caption:", caption)
            action_text.content = f"**Action:** {caption}"
            # action_text.set_markdown(f"**Action:** {caption}")

        except Exception as e:
            print(e)
            pass

        
        
        
        # -------- scene visualization mode switch --------
        if show_scene_affordance_checkbox.value:
            # Remove scene mesh
            try:
                if smpl_handle_box["scene_mesh_handle"] is not None:
                    server.scene.remove_by_name("scene")
                    smpl_handle_box["scene_mesh_handle"] = None
            except Exception as e:
                print("[warn] Failed to remove scene mesh:", e)
                pass
        else:
            # Restore scene mesh
            if smpl_handle_box["scene_mesh_handle"] is None and smpl_handle_box["scene_mesh"] is not None:
                smpl_handle_box["scene_mesh_handle"] = server.scene.add_mesh_trimesh(
                    "scene",
                    smpl_handle_box["scene_mesh"]
                )



        # Generate mesh
        with torch.no_grad():
            output = model(return_verts=True, **torch_param)
            body_verts = output.vertices.squeeze(0)  # (N, 3)
            
            # ✅ APPLY CAMERA TRANSFORM
            if camera_transform is not None:
                print("[info] Applying camera transform to body vertices")
                body_verts = apply_transform_torch(body_verts[None, ...], camera_transform).squeeze(0)
            
            vertices = body_verts.detach().cpu().numpy()

        # Create trimesh
        body = trimesh.Trimesh(vertices=vertices, faces=model.faces, process=False)

        # Contact detection + coloring
        if show_contact_checkbox.value and scene_points is not None:
            body_contact, scene_contacts = extract_contacts(body_verts[None, ...], scene_points, threshold=args.contact_thresh)
            print("body contact verts:", body_contact.shape)
            body_colors = np.zeros((vertices.shape[0], 4), dtype=np.uint8)
            body_colors[:, :] = [180, 180, 180, 255]
            contact_idx = body_contact.cpu().numpy()
            # contact_idx = body_contact[0].cpu().numpy()
            body_colors[contact_idx] = [255, 0, 0, 255]
            body.visual.vertex_colors = body_colors
        else:
            body.visual.vertex_colors = [180, 180, 180, 255]
        
        
        # -------- scene affordance visualization (REPLACES scene mesh) --------
        if show_scene_affordance_checkbox.value and scene_contacts is not None:
            try:
                if smpl_handle_box["scene_affordance_handle"] is not None:
                    server.scene.remove_by_name("scene_affordance_points")
            except:
                pass

            scene_pts = smpl_handle_box["scene_points"].detach().cpu().numpy()

            scene_colors = np.zeros((scene_pts.shape[0], 3), dtype=np.uint8)
            scene_colors[:, :] = [120, 120, 120]          # background
            scene_colors[scene_contacts.cpu().numpy()] = [0, 255, 0]  # contact


            smpl_handle_box["scene_affordance_handle"] = server.scene.add_point_cloud(
                "scene_affordance_points",
                points=scene_pts,
                colors=scene_colors,
                point_size=0.01
            )
        else:
            try:
                server.scene.remove_by_name("scene_affordance_points")
                smpl_handle_box["scene_affordance_handle"] = None
            except:
                pass


        # Update visualization
        if bool(show_gt_checkbox.value):
            try:
                if smpl_handle_box["handle_gt"] is not None:
                    server.scene.remove_by_name("smpl_body_gt")
            except:
                pass
            smpl_handle_box["handle_gt"] = server.scene.add_mesh_trimesh("smpl_body_gt", body)
        else:
            try:
                server.scene.remove_by_name("smpl_body_gt")
            except:
                pass

    # ---------------- autoplay + UI ----------------
    def autoplay_loop():
        while not STOP.is_set():
            if not ready_event.is_set() or total_frames["n"] == 0:
                time.sleep(0.1); continue
            fwd, bwd = bool(play_fwd.value), bool(play_bwd.value)
            if not (fwd or bwd):
                time.sleep(0.1); continue
            fps = max(1, int(round(fps_slider.value)))
            step = 1 if fwd else -1
            nxt = current_idx["idx"] + step
            if nxt < 0 or nxt >= total_frames["n"]:
                if loop_checkbox.value:
                    nxt = (nxt + total_frames["n"]) % total_frames["n"]
                else:
                    (play_fwd if step == 1 else play_bwd).value = False
                    time.sleep(0.1); continue
            update_frame(nxt)
            time.sleep(1.0 / float(fps))

    threading.Thread(target=autoplay_loop, daemon=True).start()

    try:
        while True: time.sleep(1)
    except KeyboardInterrupt: 
        pass
    finally:
        STOP.set()
        try_stop_server(server)

if __name__ == "__main__":
    main()
