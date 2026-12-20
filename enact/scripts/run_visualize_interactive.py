"""
run_visualize_viser.py  —  Interactive web viewer via viser
────────────────────────────────────────────────────────────
Serves a 3D interactive viewer at http://localhost:<port>.
VS Code forwards the port automatically — open in browser.

Features
--------
  - SMPL-X motion playback (play/pause/scrub)
  - Scene point cloud overlay
  - Trajectory path
  - Interaction keyframe pose overlay
  - Phase selection (all / walk / interaction)

Usage
-----
    python run_visualize_viser.py \\
        --output-root outputs/demo \\
        --image-name  trial \\
        --smpl-model  deps/body_models

    # Skip scene
    python run_visualize_viser.py ... --no-scene

    # Specific phase
    python run_visualize_viser.py ... --phase walk

    # Custom port
    python run_visualize_viser.py ... --port 8080
"""

import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np
import torch
import viser
import viser.transforms as tf

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))


# ── SAM3D object replacement helper ──────────────────────────────────────────

def _load_sam3d_object_replacements(
    stage_dir: Path,
    image_name: str,
) -> "tuple[np.ndarray | None, list[np.ndarray]]":
    """
    Returns (exclusion_mask [H*W] bool | None, sam3d_chunks list of (pts [N,3], cols [N,3] float32) tuples).
    Reads keyframes.json to find object keyframes that have sam3d_object_pts.npy,
    then builds the exclusion mask from the existing lift-mask files.
    """
    kf_path = stage_dir / "vlm_parser" / "keyframes.json"
    if not kf_path.exists():
        return None, []
    with open(kf_path) as f:
        keyframes = json.load(f)

    moge_mask_path = stage_dir / "scene" / "moge" / "mask_with_edge.npy"
    exclusion_mask = None
    sam3d_chunks   = []

    for kf in keyframes:
        if kf.get("contact_type", "object") != "object":
            continue
        obj_name  = kf["target_object"]
        part_name = kf.get("target_part") or ""
        key       = f"{obj_name}_{part_name}".strip("_") if part_name else obj_name
        kf_id     = kf["keyframe_id"]
        verb      = kf["verb"]

        pts_file = (stage_dir / "human_fitting"
                    / f"keyframe_{kf_id:02d}_{verb}_{key}"
                    / "contacts" / "sam3d_object_pts.npy")
        if not pts_file.exists():
            continue

        valid_pts_path = stage_dir / "objects" / key / "lifted_3d" / "valid_points.npy"
        if valid_pts_path.exists():
            obj_mask = np.load(str(valid_pts_path)).flatten().astype(bool)
            if moge_mask_path.exists():
                moge_mask = np.load(str(moge_mask_path)).flatten().astype(bool)
                if moge_mask.shape[0] == obj_mask.shape[0]:
                    obj_mask = obj_mask & moge_mask
            exclusion_mask = obj_mask if exclusion_mask is None else (exclusion_mask | obj_mask)
            print(f"  [sam3d] will exclude {int(obj_mask.sum()):,} MoGe pts for '{key}'")
        else:
            print(f"  ⚠  [sam3d] valid_points.npy not found for '{key}' — skipping exclusion")

        chunk = np.load(str(pts_file)).astype(np.float32)
        # Read vertex colors from mesh_scene.obj via open3d — same principle as
        # render_mesh_with_intrinsics() in run_sam3d_align.py. open3d loads the
        # .mtl + texture and bakes them into vertex_colors on the mesh.
        mesh_obj_path = stage_dir / "objects" / key / "sam3d" / "mesh_scene.obj"
        chunk_col = None
        if mesh_obj_path.exists():
            try:
                import open3d as o3d
                o3d_mesh = o3d.io.read_triangle_mesh(str(mesh_obj_path))
                if o3d_mesh.has_vertex_colors():
                    print("min/max vertex colors:", np.asarray(o3d_mesh.vertex_colors).min(axis=0), np.asarray(o3d_mesh.vertex_colors).max(axis=0))
                    chunk_col = np.asarray(o3d_mesh.vertex_colors, dtype=np.float32)  # [N,3] in [0,1]
            except Exception as e:
                print(f"  ⚠  [sam3d] could not read mesh colors: {e}")
        if chunk_col is None or len(chunk_col) != len(chunk):
            chunk_col = np.tile([1.0, 0.55, 0.1], (len(chunk), 1)).astype(np.float32)  # orange fallback
            print(f"  [sam3d] +{len(chunk):,} SAM3D pts (orange fallback)")
        else:
            chunk_col = (chunk_col * 255).clip(0, 255).astype(np.uint8)
            print(f"  [sam3d] +{len(chunk):,} SAM3D pts (mesh_scene.obj colors)")
        sam3d_chunks.append((chunk, chunk_col))

    return exclusion_mask, sam3d_chunks

# ── SMPL-X helpers ────────────────────────────────────────────────────────────

def _patch_chumpy():
    import importlib.util
    spec = importlib.util.find_spec("chumpy")
    if not spec:
        return
    init = Path(spec.origin)
    src  = init.read_text()
    bad  = "from numpy import bool, int, float, complex, object, unicode, str, nan, inf"
    if bad not in src:
        return
    good = (
        "from numpy import nan, inf\n"
        "import builtins as _builtins\n"
        "bool=_builtins.bool; int=_builtins.int; float=_builtins.float\n"
        "complex=_builtins.complex; object=_builtins.object; str=_builtins.str\n"
        "unicode=_builtins.str"
    )
    init.write_text(src.replace(bad, good))


def get_smplx_verts_faces(
    smplx_model_path: str,
    global_orient:    np.ndarray,   # [T, 3]
    body_pose:        np.ndarray,   # [T, 63]
    trans:            np.ndarray,   # [T, 3]
    device:           str = "cuda",
    batch_size:       int = 32,
) -> "tuple[np.ndarray, np.ndarray]":
    """Returns verts [T, V, 3] and faces [F, 3] in SMPL-X space."""
    _patch_chumpy()
    import smplx as _smplx
    _path = Path(smplx_model_path)
    _mdir = str(_path.parent) if _path.suffix == ".pkl" else str(_path)

    T = len(global_orient)
    all_verts = []

    with torch.no_grad():
        for start in range(0, T, batch_size):
            end = min(start + batch_size, T)
            bs  = end - start
            model = _smplx.create(
                _mdir, model_type="smplx", gender="neutral",
                num_betas=10, batch_size=bs, use_pca=False,
            ).to(device)
            model.eval()
            out = model(
                global_orient = torch.tensor(global_orient[start:end], dtype=torch.float32, device=device),
                body_pose     = torch.tensor(body_pose[start:end],     dtype=torch.float32, device=device),
                transl        = torch.tensor(trans[start:end],         dtype=torch.float32, device=device),
                betas         = torch.zeros(bs, 10, device=device),
            )
            all_verts.append(out.vertices.cpu().numpy())
            faces = model.faces.astype(np.int32)

    return np.concatenate(all_verts, axis=0).astype(np.float32), faces


def get_human_mesh_scale(smplx_model_path: str, stage_dir: "Path | None" = None,
                         device: str = "cpu") -> float:
    if stage_dir is not None:
        from trajectory_planner import load_scene_constants
        return load_scene_constants(stage_dir, smplx_model_path, device)["human_mesh_scale"]
    # Fallback
    _patch_chumpy()
    import smplx as _smplx
    _path = Path(smplx_model_path)
    _mdir = str(_path.parent) if _path.suffix == ".pkl" else str(_path)
    model = _smplx.create(_mdir, model_type="smplx", gender="neutral",
                          num_betas=10, batch_size=1, use_pca=False).to(device)
    with torch.no_grad():
        v = model(betas=torch.zeros(1,10), global_orient=torch.zeros(1,3),
                  body_pose=torch.zeros(1,63), transl=torch.zeros(1,3)).vertices[0]
    return float(1.70 / (v[:,1].max() - v[:,1].min()).item())


def to_smplx_coords(pts: np.ndarray, scale: float) -> np.ndarray:
    """MoGe raw → SMPL-X space: flip Y, flip Z, divide by scale."""
    pts = pts.copy()
    pts[:, 1] *= -1
    pts[:, 2] *= -1
    return pts / scale


# ── loaders ───────────────────────────────────────────────────────────────────

def load_motion(world_dir: Path, phase: str, keyframe_id: int = None):
    """
    Load motion from output.npz with optional phase / keyframe filtering.

    Multi-keyframe layout:
        world_dir/output.npz                  ← stitched, all KFs
        world_dir/keyframe_01/output_walk.npz
        world_dir/keyframe_01/output_interaction.npz
        world_dir/keyframe_02/output_transition.npz
        world_dir/keyframe_02/output_walk.npz
        world_dir/keyframe_02/output_interaction.npz

    phase = "all"          → full stitched motion
    phase = "walk"         → walk segments only (concatenated across KFs)
    phase = "interaction"  → interaction segments only (concatenated across KFs)
    phase = "transition"   → transition segments only (KF2+ only)

    keyframe_id : limit to a specific KF (e.g. 1 = KF1 only). None = all.
    """
    npz = np.load(str(world_dir / "output.npz"))
    full_go = npz["global_orient"].astype(np.float32)
    full_bp = npz["body_pose"].astype(np.float32)
    full_tr = npz["trans"].astype(np.float32)

    if phase == "all" and keyframe_id is None:
        print(f"  [phase] all: {len(full_go)} frames")
        return full_go, full_bp, full_tr

    # Discover per-KF directories
    kf_dirs = sorted([d for d in world_dir.glob("keyframe_*") if d.is_dir()],
                     key=lambda p: int(p.name.split("_")[-1]))
    if not kf_dirs:
        # Legacy layout: world_dir/output_walk.npz only
        walk_npz = world_dir / "output_walk.npz"
        if walk_npz.exists() and phase in ("walk", "interaction"):
            T_walk = len(np.load(str(walk_npz))["trans"])
            if phase == "walk":
                print(f"  [phase] walk (legacy): {T_walk} frames")
                return full_go[:T_walk], full_bp[:T_walk], full_tr[:T_walk]
            else:
                print(f"  [phase] interaction (legacy): {len(full_go) - T_walk} frames")
                return full_go[T_walk:], full_bp[T_walk:], full_tr[T_walk:]
        print(f"  [phase] all (legacy): {len(full_go)} frames")
        return full_go, full_bp, full_tr

    # Multi-keyframe: walk through each KF dir, accumulate frame ranges
    pos = 0
    selected_ranges = []  # list of (start, end) into the stitched arrays
    phase_files = {
        "transition":  "output_transition.npz",
        "walk":        "output_walk.npz",
        "interaction": "output_interaction.npz",
    }
    # Stage 5 stitch order per keyframe: transition (KF2+), walk, interaction
    phase_order = ["transition", "walk", "interaction"]

    for kf_dir in kf_dirs:
        kf_id = int(kf_dir.name.split("_")[-1])
        for ph in phase_order:
            fp = kf_dir / phase_files[ph]
            if not fp.exists():
                continue
            n = len(np.load(str(fp))["trans"])
            keep = (phase in ("all", ph)) and (keyframe_id is None or kf_id == keyframe_id)
            if keep:
                selected_ranges.append((pos, pos + n))
            pos += n

    if not selected_ranges:
        print(f"  ⚠  phase={phase!r} keyframe_id={keyframe_id} matched no segments — returning all")
        return full_go, full_bp, full_tr

    # Concatenate selected ranges in order
    parts_go, parts_bp, parts_tr = [], [], []
    total = 0
    for s, e in selected_ranges:
        parts_go.append(full_go[s:e]);  parts_bp.append(full_bp[s:e]);  parts_tr.append(full_tr[s:e])
        total += e - s
    out_go = np.concatenate(parts_go, axis=0)
    out_bp = np.concatenate(parts_bp, axis=0)
    out_tr = np.concatenate(parts_tr, axis=0)
    print(f"  [phase] {phase}"
          f"{f' KF{keyframe_id}' if keyframe_id is not None else ''}: "
          f"{total} frames from {len(selected_ranges)} segment(s)")
    return out_go, out_bp, out_tr


def load_constraints(stage_dir: Path) -> list:
    """
    Load constraints from every keyframe trajectory segment.
    Returns a list of dicts (one per keyframe). Empty list if nothing found.

    Multi-keyframe layout:
        trajectory/trajectory_summary.json
        trajectory/keyframe_01/constraints.json
        trajectory/keyframe_02/constraints.json
        ...

    Falls back to legacy trajectory/constraints.json if summary is absent.
    """
    import json

    def _parse(path: Path) -> "dict | None":
        if not path.exists():
            return None
        with open(path) as f:
            c = json.load(f)
        fb  = next((e for e in c if e["type"] == "fullbody"), None)
        r2d = next((e for e in c if e["type"] == "root2d"),   None)
        if fb is None:
            return None
        jr = np.array(fb["local_joints_rot"], dtype=np.float32)
        rp = np.array(fb["root_positions"],   dtype=np.float32)
        fi = fb["frame_indices"]
        K  = len(fi)
        return {
            "global_orient": jr[:, 0, :],
            "body_pose":     jr[:, 1:22, :].reshape(K, 63),
            "transl":        rp,
            "frame_indices": fi,
            "root_y":        float(rp[:, 1].mean()),
            "waypoints_xz":  np.array(r2d["smooth_root_2d"], dtype=np.float32) if r2d else None,
        }

    traj_dir = stage_dir / "trajectory"
    summary  = traj_dir / "trajectory_summary.json"
    out = []

    if summary.exists():
        with open(summary) as f:
            entries = json.load(f)
        cum_frames = 0
        for i, e in enumerate(entries):
            con_path = traj_dir / f"keyframe_{e['keyframe_id']:02d}" / "constraints.json"
            d = _parse(con_path)
            if d is None:
                continue
            d["keyframe_id"]  = e["keyframe_id"]
            d["frame_offset"] = cum_frames
            out.append(d)
            walk_n     = e.get("walk_frames",        0)
            interact_n = e.get("interaction_frames", 0)
            cum_frames += walk_n + interact_n
            if i + 1 < len(entries):
                cum_frames += 30  # default --transition-frames
        return out

    # Legacy single-file layout
    legacy = traj_dir / "constraints.json"
    d = _parse(legacy)
    if d is not None:
        d["keyframe_id"]  = 1
        d["frame_offset"] = 0
        out.append(d)
    return out

def load_affordance_maps(
    stage_dir: Path,
    scale:     float,
) -> list:
    """
    Load per-keyframe object affordance maps for display.

    Each object keyframe has:
        human_fitting/keyframe_<id>_<verb>_<key>/
            contacts/obj_points.npy        [N, 3]  MoGe scene-space object pts
            contacts/obj_contact_probs.npy [N]     affordance scores 0..1

    Points are converted to SMPL-X world space (flip Y, flip Z, divide by scale)
    and coloured blue→green→red by score.

    Returns list of dicts per keyframe with affordance data:
        { "keyframe_id", "pts" [N,3] float32, "cols" [N,3] uint8, "label" str }
    """
    import json as _json

    kf_json = stage_dir / "vlm_parser" / "keyframes.json"
    if not kf_json.exists():
        return []
    with open(kf_json) as f:
        keyframes = _json.load(f)

    result = []
    hf_dir = stage_dir / "human_fitting"
    for kf in keyframes:
        if kf.get("contact_type") != "object":
            continue
        kf_id = kf["keyframe_id"]
        verb  = kf["verb"]
        key   = kf["target_object"]

        folder   = hf_dir / f"keyframe_{kf_id:02d}_{verb}_{key}"
        pts_path = folder / "contacts" / "obj_points.npy"
        prb_path = folder / "contacts" / "obj_contact_probs.npy"

        if not pts_path.exists() or not prb_path.exists():
            print(f"  [affordance] KF{kf_id}: contacts/ not found at {folder.name}")
            continue

        pts   = np.load(str(pts_path)).astype(np.float32)   # [N, 3] scene space
        probs = np.load(str(prb_path)).astype(np.float32)   # [N]

        from world_align import load_T, is_identity, apply_T_points, apply_T_plane
        T_s2w = load_T(stage_dir / "scene" / "world_align")
        if is_identity(T_s2w):
            print("  [world-align] no transform found — fitting in scene frame")
        pts   = apply_T_points(T_s2w, pts)
        
        pts_smplx = to_smplx_coords(pts, scale)

        # Colour by affordance score: blue (low) → green (mid) → red (high)
        p = np.clip(probs, 0.0, 1.0)
        # keep = p >= 0.5   # skip blue points
        keep = p >= 0.0 
        pts_smplx = pts_smplx[keep]
        p = p[keep]
        
        cols = np.zeros((len(p), 3), dtype=np.uint8)
        cols[:, 0] = (np.clip(p * 2 - 1, 0, 1) * 255).astype(np.uint8)
        cols[:, 1] = (np.clip(1 - np.abs(p * 2 - 1), 0, 1) * 200).astype(np.uint8)
        cols[:, 2] = (np.clip(1 - p * 2, 0, 1) * 255).astype(np.uint8)

        result.append({
            "keyframe_id": kf_id,
            "pts":         pts_smplx,
            "cols":        cols,
            "label":       f"KF{kf_id} {verb} {key}",
        })
        print(f"  [affordance] KF{kf_id}: {len(pts):,} pts  "
              f"active(>0.5)={int((p > 0.5).sum())}")
    return result


def load_scene(stage_dir: Path, image_name: str, scale: float, max_pts: int,
               use_sam3d_object: bool = False):
    moge_dir  = stage_dir / "scene" / "moge"
    pts_path  = moge_dir / "points.npy"
    col_path  = moge_dir / "colors.npy"
    mask_path = moge_dir / "mask_with_edge.npy"
    if not pts_path.exists():
        return None, None

    pts  = np.load(str(pts_path)).reshape(-1, 3).astype(np.float32)
    cols = np.load(str(col_path)).reshape(-1, 3).astype(np.float32)
    valid = np.isfinite(pts).all(axis=1) & (np.abs(pts).sum(axis=1) > 1e-6)

    if mask_path.exists():
        mask = np.load(str(mask_path)).flatten().astype(bool)
        if mask.shape[0] == valid.shape[0]:
            valid = valid & mask

    # Exclude MoGe object pts and add SAM3D verts when use_sam3d_object=True.
    # The exclusion mask comes from the existing lift-mask files via the helper.
    exclusion_mask, sam3d_chunks_data = (
        _load_sam3d_object_replacements(stage_dir, image_name)
        if use_sam3d_object else (None, [])
    )
    if exclusion_mask is not None:
        if exclusion_mask.shape[0] == valid.shape[0]:
            valid = valid & ~exclusion_mask
        else:
            print(f"  ⚠  exclusion mask shape mismatch — skipping object exclusion")

    pts, cols = pts[valid], cols[valid]

    # Append SAM3D pts (still in scene space, converted to SMPL-X below)
    for chunk, chunk_col in sam3d_chunks_data:
        pts  = np.concatenate([pts,  chunk],     axis=0)
        cols = np.concatenate([cols, chunk_col], axis=0)

    if len(pts) > max_pts:
        idx = np.random.choice(len(pts), max_pts, replace=False)
        pts, cols = pts[idx], cols[idx]

    if cols.max() > 1.5:
        cols = cols / 255.0

    from world_align import load_T, is_identity, apply_T_points, apply_T_plane
    T_s2w = load_T(stage_dir / "scene" / "world_align")
    if is_identity(T_s2w):
        print("  [world-align] no transform found — fitting in scene frame")
    pts   = apply_T_points(T_s2w, pts)
    
    pts_smplx = to_smplx_coords(pts, scale)
    print(f"  scene: {len(pts_smplx):,} pts")
    return pts_smplx, cols


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--output-root", required=True)
    p.add_argument("--image-name",  required=True)
    p.add_argument("--smpl-model",  default="deps/body_models")
    p.add_argument("--device",      default="cuda")
    p.add_argument("--fps",         type=int,   default=30)
    p.add_argument("--port",        type=int,   default=8080)
    p.add_argument("--no-scene",    action="store_true")
    p.add_argument("--max-scene-pts", type=int, default=200_000)
    p.add_argument("--phase",       default="all",
                   choices=["all", "walk", "interaction", "transition"],
                   help="Filter to a specific phase across all keyframes. "
                        "'transition' only exists for KF2+.")
    p.add_argument("--keyframe",    type=int, default=None,
                   help="Filter to a specific keyframe ID (1-based). "
                        "Default: all keyframes.")
    p.add_argument("--use-sam3d-object", action="store_true",
                   help="Replace MoGe object pts with SAM3D mesh vertices "
                        "(orange) for keyframes fitted with --contact-object-source=sam3d.")
    return p.parse_args()


def main():
    args      = parse_args()
    stage_dir = Path(args.output_root).resolve() / args.image_name
    world_dir = stage_dir / "motion" / "world_space"

    if not (world_dir / "output.npz").exists():
        print(f"❌ output.npz not found"); raise SystemExit(1)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n  Loading motion ...")
    go, bp, tr = load_motion(world_dir, args.phase, keyframe_id=args.keyframe)
    T = len(go)

    print("  Running SMPL-X forward pass ...")
    all_verts, faces = get_smplx_verts_faces(
        args.smpl_model, go, bp, tr, device=args.device
    )
    print(f"  verts: {all_verts.shape}  faces: {faces.shape}")

    scale = get_human_mesh_scale(args.smpl_model, stage_dir=stage_dir,
                                  device=args.device)
    print(f"  scale: {scale:.4f}")

    con_data_list = load_constraints(stage_dir)
    print(f"  loaded {len(con_data_list)} constraint segment(s)")
    
    afford_maps = []
    afford_maps = load_affordance_maps(stage_dir, scale)
    print(f"  loaded {len(afford_maps)} affordance map(s)")

    
    scene_pts, scene_cols = None, None
    if not args.no_scene:
        scene_pts, scene_cols = load_scene(
            stage_dir, args.image_name, scale, args.max_scene_pts,
            use_sam3d_object=args.use_sam3d_object
        )

    # ── Viser server ──────────────────────────────────────────────────────────
    server = viser.ViserServer(port=args.port)
    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")
    print(f"\n  Viser running at http://localhost:{args.port}")
    print(f"  (VS Code will forward the port automatically)\n")

    # ── Scene point cloud (static) ────────────────────────────────────────────
    scene_handle = None
    if scene_pts is not None:
        colors_uint8 = (scene_cols * 255).clip(0, 255).astype(np.uint8)
        scene_handle = server.scene.add_point_cloud(
            name       = "/scene",
            points     = scene_pts,
            colors     = colors_uint8,
            point_size = 0.01,
        )
    
    # ── Affordance maps (static) — one coloured point cloud per keyframe ─────
    afford_handles = []
    for am in afford_maps:
        h = server.scene.add_point_cloud(
            name       = f"/affordance_kf{am['keyframe_id']:02d}",
            points     = am["pts"],
            colors     = am["cols"],
            point_size = 0.007,
        )
        afford_handles.append(h)
        print(f"  [affordance] added /affordance_kf{am['keyframe_id']:02d}  "
              f"({am['label']})")

    # ── Trajectory (static) — one trajectory per keyframe ────────────────────
    # Place the trajectory on the scene floor plane, converted to SMPL-X space
    # (the same space the motion trans and scene pts are displayed in).
    # Loads scene/floor/floor_plane.json, transforms it through T_s2w + scale,
    # then projects each waypoint XZ onto the floor plane to get its Y.
    # Falls back to frame-0 root Y of output_walk.npz, then to root_y mean.

    # Pre-load the floor plane in SMPL-X space (shared across all keyframes)
    floor_normal_smplx = None
    floor_d_smplx      = None
    floor_plane_path   = stage_dir / "scene" / "floor" / "floor_plane.json"
    if floor_plane_path.exists():
        import json as _json
        with open(floor_plane_path) as f:
            fp = _json.load(f)
        fn_scene = np.array(fp["normal"], dtype=np.float32)
        fd_scene = float(fp["d"])
        try:
            from world_align import load_T, is_identity, apply_T_plane
            T_s2w = load_T(stage_dir / "scene" / "world_align")
            fn_scene, fd_scene = apply_T_plane(T_s2w, fn_scene, fd_scene)
        except Exception:
            pass  # no world-align — use raw scene coords
        # Convert plane from scene space (Y-down, Z-fwd) to SMPL-X space
        # (flip Y, flip Z, divide by scale).
        # Scene point on plane: p_scene = -fd_scene * fn_scene
        # SMPL-X point: p_smplx = [p[0], -p[1], -p[2]] / scale
        # Transformed normal: n_smplx = [fn[0], -fn[1], -fn[2]] (direction flip, not scale)
        # New d: -(n_smplx · p_smplx) = -(fn[0]*p[0]/s - fn[1]*(-p[1])/s - fn[2]*(-p[2])/s)
        # Simplified: just flip n[1] and n[2], adjust d by scale.
        n = fn_scene.copy()
        n[1] *= -1
        n[2] *= -1
        # A point on the scene plane is -fd_scene * fn_scene; convert it to SMPL-X
        p_scene = -fd_scene * fn_scene
        p_smplx = np.array([p_scene[0], -p_scene[1], -p_scene[2]], dtype=np.float32) / scale
        d_smplx = -float(n @ p_smplx)
        # Normalise
        norm_len = float(np.linalg.norm(n))
        if norm_len > 1e-6:
            floor_normal_smplx = n / norm_len
            floor_d_smplx      = d_smplx / norm_len
            print(f"  [traj] floor plane (SMPL-X): normal={floor_normal_smplx.round(3)}  "
                  f"d={floor_d_smplx:.4f}")

    def _floor_y(x: float, z: float) -> float:
        """Y on the floor plane in SMPL-X space at (x, z)."""
        if floor_normal_smplx is not None and abs(floor_normal_smplx[1]) > 1e-6:
            return float((-floor_d_smplx - floor_normal_smplx[0]*x
                          - floor_normal_smplx[2]*z) / floor_normal_smplx[1])
        return 0.0

    traj_handles = []
    for ci, con_data in enumerate(con_data_list, 1):
        if con_data["waypoints_xz"] is None:
            continue
        wp    = con_data["waypoints_xz"]
        T_w   = len(wp)
        kf_id = con_data.get("keyframe_id", ci)

        # Compute floor Y for each waypoint via the floor plane
        if floor_normal_smplx is not None:
            wp_y = np.array([_floor_y(float(wp[i, 0]), float(wp[i, 1]))
                             for i in range(T_w)], dtype=np.float32)
        else:
            # Fallback: frame-0 Y of walk output, then mean root_y
            walk_npz_path = world_dir / f"keyframe_{kf_id:02d}" / "output_walk.npz"
            if walk_npz_path.exists():
                wp_y = np.full(T_w, float(np.load(str(walk_npz_path))["trans"][0, 1]),
                               dtype=np.float32)
            else:
                wp_y = np.full(T_w, con_data["root_y"], dtype=np.float32)

        traj_pts = np.column_stack([wp[:, 0], wp_y, wp[:, 1]])
        traj_cols = np.zeros((T_w, 3), dtype=np.uint8)
        for i in range(T_w):
            t = i / max(T_w - 1, 1)
            traj_cols[i] = [
                int((0.15 + 0.25*t) * 255),
                int((0.85 - 0.25*t) * 255),
                int((1.0  - 0.15*t) * 255),
            ]
        traj_cols[0]  = [50,  255, 80]
        traj_cols[-1] = [255, 217, 25]
        h = server.scene.add_point_cloud(
            name       = f"/trajectory_kf{kf_id:02d}",
            points     = traj_pts,
            colors     = traj_cols,
            point_size = 0.03,
        )
        traj_handles.append(h)

    # ── Interaction keyframe pose (static, yellow) — one per keyframe ────────
    kf_handles = []
    kf_verts_list = []   # store keyframe vertices for frame-matching in playback
    
    # Distinct colours for each keyframe — visually distinguishable
    KF_COLORS = [
        (255, 217, 25),    # KF1: yellow
        (255, 100, 50),    # KF2: orange-red
        (50,  220, 100),   # KF3: green
        (180, 80,  255),   # KF4: purple
        (50,  200, 255),   # KF5: cyan
        (255, 80,  180),   # KF6: pink
        (255, 180, 50),    # KF7: amber
        (100, 255, 200),   # KF8: mint
    ]
    
    
    for ci, con_data in enumerate(con_data_list, 1):
        kf_id = con_data.get("keyframe_id", ci)
        kf_color = KF_COLORS[(ci - 1) % len(KF_COLORS)]
        
        kf_verts, _ = get_smplx_verts_faces(
            args.smpl_model,
            con_data["global_orient"],
            con_data["body_pose"],
            con_data["transl"],
            device = args.device,
        )
        for i, fi in enumerate(con_data["frame_indices"]):
            if fi == 0 and len(con_data["frame_indices"]) > 1:
                continue
            kf_verts_list.append(kf_verts[i])   # [V, 3]
            h = server.scene.add_mesh_simple(
                name         = f"/keyframe_{kf_id:02d}_pose_{i}",
                vertices     = kf_verts[i],
                faces        = faces,
                # color        = kf_color,
                color        = (255, 217, 25),
                opacity      = 1,
                flat_shading = False,
            )
            kf_handles.append(h)

    # Pre-compute which motion frames match a keyframe pose (by vertex distance).
    # This is more reliable than frame-index arithmetic — it checks the actual
    # geometry. A frame "matches" if the mean vertex distance to any keyframe
    # is below a tight threshold.
    KF_MATCH_THRESH = 1e-3   # metres — effectively identical
    kf_frame_set = set()
    if kf_verts_list:
        print(f"  Matching motion frames to {len(kf_verts_list)} keyframe pose(s) ...")
        for t in range(T):
            for kv in kf_verts_list:
                mean_dist = float(np.abs(all_verts[t] - kv).mean())
                if mean_dist < KF_MATCH_THRESH:
                    kf_frame_set.add(t)
                    break
        print(f"  Keyframe frames (skipped in motion/trail): {sorted(kf_frame_set)}")

    # ── GUI controls ──────────────────────────────────────────────────────────
    with server.gui.add_folder("Playback"):
        gui_frame   = server.gui.add_slider("Frame", min=0, max=T-1, step=1, initial_value=0)
        gui_playing = server.gui.add_checkbox("Playing", initial_value=False)
        gui_fps     = server.gui.add_slider("FPS", min=1, max=60, step=1,
                                            initial_value=args.fps)
    with server.gui.add_folder("Visibility"):
        gui_show_kf = server.gui.add_checkbox("Keyframe", initial_value=True)
        gui_show_tr = server.gui.add_checkbox("Trajectory", initial_value=True)
        gui_show_sc = server.gui.add_checkbox("Scene", initial_value=True)
        gui_show_af = server.gui.add_checkbox("Affordance", initial_value=True) if afford_handles else None
    with server.gui.add_folder("Trail"):
        gui_show_trail  = server.gui.add_checkbox("Show Trail", initial_value=False)
        gui_trail_every = server.gui.add_slider("Trail Every N Frames", min=5, max=60,
                                                step=5, initial_value=30)

    # ── Motion mesh handle ────────────────────────────────────────────────────
    motion_handle = server.scene.add_mesh_simple(
        name         = "/motion",
        vertices     = all_verts[0],
        faces        = faces,
        color        = (80, 130, 255),
        flat_shading = False,
    )

    # ── Trail ghost meshes ────────────────────────────────────────────────────
    # Pre-create a pool of trail mesh handles. As the frame advances, ghost
    # meshes appear at every Nth past frame — all stay visible simultaneously.
    # Colour: lightest blue at frame 0 → darkest blue at the most recent ghost.
    # The pool size = T / min_step + 1 (worst case at step=5).
    MAX_TRAIL_GHOSTS = (T // 5) + 2
    trail_handles = []
    for i in range(MAX_TRAIL_GHOSTS):
        h = server.scene.add_mesh_simple(
            name         = f"/trail_{i:03d}",
            vertices     = all_verts[0],
            faces        = faces,
            color        = (180, 210, 240),
            opacity      = 1,
            flat_shading = False,
        )
        h.visible = False
        trail_handles.append(h)

    # ── Visibility toggles via handle.visible ─────────────────────────────────
    @gui_show_kf.on_update
    def _toggle_kf(_):
        for h in kf_handles:
            h.visible = gui_show_kf.value

    @gui_show_tr.on_update
    def _toggle_tr(_):
        # traj_handles is a list (one per keyframe) — toggle all of them
        for h in traj_handles:
            h.visible = gui_show_tr.value

    @gui_show_sc.on_update
    def _toggle_sc(_):
        if scene_handle is not None:
            scene_handle.visible = gui_show_sc.value
    
    if gui_show_af is not None:
        @gui_show_af.on_update
        def _toggle_af(_):
            for h in afford_handles:
                h.visible = gui_show_af.value

    @gui_show_trail.on_update
    def _toggle_trail(_):
        if not gui_show_trail.value:
            for h in trail_handles:
                h.visible = False

    # ── Playback loop ─────────────────────────────────────────────────────────
    print(f"  Serving — open browser at http://localhost:{args.port}")
    print(f"  Ctrl+C to stop\n")

    frame = 0
    prev_trail_count = 0   # track how many ghosts were visible last tick
    while True:
        if gui_playing.value:
            frame = (frame + 1) % T
            gui_frame.value = frame
        else:
            frame = gui_frame.value

        motion_handle.vertices = all_verts[frame]
        # Hide the blue motion mesh at keyframe frames — the yellow keyframe
        # pose is already showing there, no need to double-render.
        motion_handle.visible = (frame not in kf_frame_set)

        # ── Update trail ──────────────────────────────────────────────────
        # Show a ghost mesh at every Nth past frame from 0 up to (but not
        # including) the current frame. All ghosts stay visible simultaneously.
        # Colour gradient: lightest (oldest / frame 0) → darkest (most recent).
        # Skip ghost frames that land on a keyframe index.
        if gui_show_trail.value:
            step = max(1, int(gui_trail_every.value))
            # Collect past frame indices, excluding keyframe frames
            trail_frames = [f for f in range(0, frame, step) if f not in kf_frame_set]
            n_ghosts = len(trail_frames)

            for i in range(len(trail_handles)):
                if i < n_ghosts:
                    tf = trail_frames[i]
                    trail_handles[i].vertices = all_verts[tf]
                    # t = 0.0 (oldest / frame 0) → 1.0 (most recent ghost)
                    t = i / max(n_ghosts - 1, 1)
                    # Light blue → dark blue
                    r = int(180 - 120 * t)      # 180 → 60
                    g = int(210 - 130 * t)      # 210 → 80
                    b = int(240 - 10 * t)       # 240 → 230
                    trail_handles[i].color   = (r, g, b)
                    trail_handles[i].opacity = 1   # 0.60 → 0.90
                    # trail_handles[i].opacity = 0.60 + 0.30 * t   # 0.60 → 0.90
                    trail_handles[i].visible = True
                else:
                    if trail_handles[i].visible:
                        trail_handles[i].visible = False

            prev_trail_count = n_ghosts
        else:
            # Trail off — hide any visible ghosts
            if prev_trail_count > 0:
                for h in trail_handles:
                    if h.visible:
                        h.visible = False
                prev_trail_count = 0

        time.sleep(1.0 / max(gui_fps.value, 1))


if __name__ == "__main__":
    main()