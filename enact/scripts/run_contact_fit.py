#!/usr/bin/env python3
"""
STAGE 3c — Contact Fitting + Human Pose Optimisation  (per action)
====================================================================
Branches on keyframe contact_type from keyframes.json:

  contact_type = "object"  (e.g. sit on sofa)
  ─────────────────────────────────────────────
  Uses object point cloud + geometric contact probabilities.
  Reads MoGe from scene/moge/ (shared, written once by Stage 2).

  contact_type = "floor"   (e.g. walk, step — approach keyframes)
  ──────────────────────────────────────────────────────────────────
  ViTPose runs on flux_generated.jpg and gives 2D foot pixel positions.
  Those pixels are looked up directly in the original scene MoGe point map
  [H, W, 3] — valid because Flux preserves scene layout and floor pixels
  stay at the same (u,v) in both images.  The 3D foot points are then
  projected onto the fitted floor plane to correct any small depth offset.
  No extra MoGe run is needed.

Pose initialisation (both paths):
  use_flux_initializer=True   → load body_pose_init.npy from stage 3b output
  use_flux_initializer=False  → A-pose (zeros)

Actual on-disk layout
---------------------
  <stage_dir>/scene/moge/
                             points.npy  [H, W, 3]   ← shared scene MoGe (Stage 2)
  <stage_dir>/objects/<key>/lifted_3d/valid_points.npy
  <stage_dir>/human_fitting/keyframe_<N>_<verb>_<key>/
    body_pose_init.npy                 ← Stage 3b
    vitpose/vitpose_keypoints.json     ← Stage 3b

Usage
-----
    python run_contact_fit.py \\
        --output-root outputs/demo \\
        --image-name  132915685125056707_frame_02249

    python run_contact_fit.py ... --action-index 0   # single action (0-based)
    python run_contact_fit.py ... --no-flux-init      # A-pose fallback

Previous step:  python run_vitpose_dposer.py  --output-root ... --image-name ...
Next step:      python run_temporal_ordering.py  --output-root ... --image-name ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "enact" / "modules"))

from contact_fitter import GeometricContactFitter


# ── helpers ──────────────────────────────────────────────────────────────────

def dir_name(obj: str, part: str) -> str:
    return f"{obj}_{part}".strip("_") if part else obj


def load_vitpose_keypoints(action_dir: Path) -> "np.ndarray | None":
    """
    Load ViTPose keypoints from vitpose/vitpose_keypoints.json.
    Returns np.ndarray [133, 3] (x, y, score) or None.
    """
    kpt_path = action_dir / "vitpose" / "vitpose_keypoints.json"
    if not kpt_path.exists():
        print(f"  ⚠  vitpose_keypoints.json not found: {kpt_path}")
        return None
    with open(kpt_path) as f:
        data = json.load(f)
    
    data = data[0]
    kpts = data if isinstance(data, list) else data.get("keypoints", data)
    arr = np.array(kpts, dtype=np.float32)
    print(f"  [ViTPose] Loaded {len(arr)} keypoints")
    return arr


# ── floor keyframe processing ─────────────────────────────────────────────────

def process_floor_action(idx: int, action_d: dict, stage_dir: Path,
                         image_name: str, args, fitter: GeometricContactFitter):
    """
    Floor-contact keyframe (walk / step).

    Two contact-generation methods, selected by --floor-contact-method:

    vitpose (default)
      Uses ViTPose foot keypoints looked up in the original scene MoGe map.
      Foot pixels are gated by plane-distance, then snapped to nearest walkable.

    moge
      Runs MoGe + GSAM on flux_generated.jpg (the flux-edited image with the
      added person).  Lifts the GSAM human mask into 3D, takes the mean of the
      human point cloud, projects it onto the floor plane → raw contact.
      Snaps to nearest walkable floor point → final contact.
      MoGe output saved in:
        human_fitting/keyframe_<N>_<verb>_floor/moge_flux/
    """
    verb      = action_d["verb"]
    body_part = action_d["body_part"]
    method    = getattr(args, "floor_contact_method", "vitpose")

    action_dir = stage_dir / "human_fitting" / f"keyframe_{idx+1:02d}_{verb}_floor"
    fitter.flux_init_dir = action_dir

    # ── Shared: scene MoGe + floor points ────────────────────────────────────
    scene_moge_dir = stage_dir / "scene" / "moge"
    floor_lift     = stage_dir / "objects" / "floor" / "lifted_3d"

    for p, label in [
        (scene_moge_dir / "points.npy",        "scene MoGe points.npy"),
        (floor_lift      / "valid_points.npy", "floor lifted_3d valid_points.npy"),
    ]:
        if not p.exists():
            print(f"  ❌ Missing: {p}  ({label})")
            print(f"     Run run_full_pipeline.py first.")
            return

    scene_moge_pts = np.load(scene_moge_dir / "points.npy")   # [H, W, 3]
    if scene_moge_pts.ndim == 2:
        colors_tmp     = np.load(scene_moge_dir / "colors.npy")
        H, W           = colors_tmp.shape[:2]
        scene_moge_pts = scene_moge_pts.reshape(H, W, 3)

    mask_scene_moge = np.load(scene_moge_dir / "mask_with_edge.npy").flatten().astype(bool)
    floor_mask_raw = np.load(floor_lift / "valid_points.npy").flatten().astype(bool)
    combined_mask = mask_scene_moge & floor_mask_raw
    
    floor_pts      = scene_moge_pts.reshape(-1, 3)[combined_mask]
    plane_save_dir = stage_dir / "scene"
    print(f"  Floor: {len(floor_pts):,} pts  |  method: {method.upper()}")

    # ── Contact generation ────────────────────────────────────────────────────
    if method == "moge":
        raw_contacts, foot_contacts = _floor_contacts_moge(
            action_dir=action_dir,
            floor_pts=floor_pts,
            scene_moge_pts=scene_moge_pts,
            plane_save_dir=plane_save_dir,
            fitter=fitter,
            args=args,
        )
    else:
        # vitpose (default)
        kpts = load_vitpose_keypoints(action_dir)
        if kpts is None:
            print(f"  ⚠  No ViTPose keypoints — run run_vitpose_dposer.py first.")
            return
        print(f"  Deriving foot contact points (ViTPose) ...")
        raw_contacts, foot_contacts = fitter.get_floor_foot_contacts(
            vitpose_keypoints=kpts,
            scene_moge_points=scene_moge_pts,
            floor_points=floor_pts,
            score_thresh=0.3,
            plane_save_dir=plane_save_dir,
        )

    if raw_contacts is None or foot_contacts is None:
        return   # error already printed inside helper

    # ── Save contact visualisations ───────────────────────────────────────────
    contact_dir = action_dir / "contacts"
    contact_dir.mkdir(parents=True, exist_ok=True)

    # 1. Raw single vertex/vertices — before walkable snap (diagnostic)
    np.save(contact_dir / "foot_contact_points_raw.npy", raw_contacts)
    fitter.visualize_contact(raw_contacts, np.ones(len(raw_contacts)),
                             contact_dir / "floor_foot_contacts_raw.ply")

    # 2. Snapped single vertex/vertices — after walkable snap (used in optimisation)
    np.save(contact_dir / "foot_contact_points.npy", foot_contacts)
    fitter.visualize_contact(foot_contacts, np.ones(len(foot_contacts)),
                             contact_dir / "floor_foot_contacts.ply")

    # 3. Expanded Gaussian heatmap on existing walkable vertices.
    #    Also used as the contact target for optimisation (replaces the single vertex).
    heatmap_pts_for_opt   = foot_contacts   # fallback: single snapped vertex
    heatmap_probs_for_opt = np.ones(len(foot_contacts), dtype=np.float32)

    plane = fitter.load_floor_plane(plane_save_dir)
    if plane is not None:
        plane_normal, plane_d = plane

        # Load walkable pts from cache (written by get_floor_foot_contacts / get_floor_contacts_moge)
        walkable_npy = plane_save_dir / "walkable_floor.npy"
        if walkable_npy.exists():
            walkable_pts_for_heatmap = np.load(walkable_npy)
        else:
            walkable_pts_for_heatmap = floor_pts   # fallback

        # Flat scene point cloud for combined PLY
        scene_pts_flat = scene_moge_pts.reshape(-1, 3)
        valid_scene    = (np.all(np.isfinite(scene_pts_flat), axis=1)
                          & (scene_pts_flat[:, 2] != 0))
        scene_pts_flat = scene_pts_flat[valid_scene]

        heatmap_pts_for_opt, heatmap_probs_for_opt = fitter.expand_floor_contact_heatmap(
            contact_pts     = foot_contacts,
            walkable_pts    = walkable_pts_for_heatmap,
            scene_pts       = scene_pts_flat,
            save_path       = contact_dir / "contact_heatmap_object.ply",
            scene_save_path = contact_dir / "contact_heatmap.ply",
        )
    else:
        print("  ⚠  floor_plane.json not found — skipping heatmap expansion.")

    np.save(contact_dir / "floor_points.npy", floor_pts)
    print(f"  ✓ Floor contacts → {contact_dir}")
    print(f"    raw:              floor_foot_contacts_raw.ply  ({len(raw_contacts)} pts)")
    print(f"    snapped:          floor_foot_contacts.ply      ({len(foot_contacts)} pts)")
    print(f"    heatmap (obj):    contact_heatmap_object.ply   ({len(heatmap_pts_for_opt)} pts)")
    print(f"    heatmap (scene):  contact_heatmap.ply")

    # ── Pose optimisation ─────────────────────────────────────────────────────
    print(f"  Optimising human pose (floor contact) ...")
    fitter.optimize_human_pose_floor(
        foot_contact_points      = foot_contacts,          # single snapped pt — translation init only
        heatmap_pts              = heatmap_pts_for_opt,    # full walkable heatmap → contact loss
        heatmap_probs            = heatmap_probs_for_opt,  # Gaussian weights → cont_obj_bool
        action_verb              = verb,
        action_orientation_angle = action_d.get("orientation_angle", 0.0),
        body_part                = body_part,
        human_fitting_output_dir = action_dir,
        floor_points             = floor_pts,
    )
    print(f"  ✓ Human fitting → {action_dir}")


def _floor_contacts_moge(
    action_dir:       Path,
    floor_pts:        np.ndarray,
    scene_moge_pts:   np.ndarray,   # [H, W, 3] original scene MoGe — for walkable region
    plane_save_dir:   Path,
    fitter:           "GeometricContactFitter",
    args,
) -> "tuple[np.ndarray | None, np.ndarray | None]":
    """
    MoGe-based floor contact helper called from process_floor_action.

    Runs MoGe + GSAM on flux_generated.jpg, lifts the human mask to 3D,
    projects the human point-cloud mean onto the floor plane, then snaps
    to the nearest walkable point.

    MoGe output is cached in:
      <action_dir>/moge_flux/points.npy  etc.
    GSAM human mask cached in:
      <action_dir>/moge_flux/gsam_human/target_object_mask.png

    Returns (raw_contacts [1,3], snapped_contacts [1,3]) or (None, None).
    """
    flux_img = action_dir / "flux_kontext" / "flux_generated.jpg"
    if not flux_img.exists():
        print(f"  ❌ flux_generated.jpg not found: {flux_img}")
        print(f"     Run run_flux_edit.py first.")
        return None, None

    # Directory layout (per keyframe):
    #   human_fitting/keyframe_<N>_<verb>_floor/
    #     moge_flux/    ← MoGe point maps
    #     gsam_human/               ← GSAM human mask  (sibling, not nested)
    moge_parent  = action_dir / "moge_flux"
    moge_out_dir = moge_parent   # run_moge.py writes into parent/<stem>/
    gsam_out_dir = action_dir / "gsam_human"     # sibling of moge_flux/

    scripts_dir = Path(__file__).parent
    gsam_args = {
        "scripts_dir":      str(scripts_dir),
        "device":           args.device,
        "sam_checkpoint":   args.sam_checkpoint,
        "bert_path":        args.bert_path,
        "gdino_checkpoint": args.gdino_checkpoint,
    }

    try:
        raw_contacts, foot_contacts = fitter.get_floor_contacts_moge(
            flux_image_path   = flux_img,
            floor_points      = floor_pts,
            scene_moge_points = scene_moge_pts,
            moge_save_dir     = moge_out_dir,
            gsam_save_dir     = gsam_out_dir,
            plane_save_dir    = plane_save_dir,
            gsam_args         = gsam_args,
        )
    except RuntimeError as e:
        print(f"  ❌ MoGe-based contact generation failed: {e}")
        return None, None

    return raw_contacts, foot_contacts


# ── object keyframe processing ────────────────────────────────────────────────

def _sample_verts_score_weighted_fps(
    pts: np.ndarray,
    scores: np.ndarray,
    nrm: np.ndarray,
    max_verts: int,
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """
    Downsample a vertex set to at most max_verts using score-weighted farthest
    point sampling (FPS).

    Standard FPS maximises spatial coverage but ignores affordance scores —
    it can under-sample the contact region if the object is large.  Here we
    bias the selection by initialising FPS from the highest-score vertex so
    the contact region is always seeded first, then continuing with standard
    greedy FPS for the remaining slots.

    Args
        pts    [N, 3]  vertex positions
        scores [N]     affordance scores in [0, 1]
        nrm    [N, 3]  vertex normals
        max_verts      target count (no-op if N <= max_verts)

    Returns downsampled (pts, scores, nrm), all [max_verts, 3 / 1 / 3].
    """
    N = len(pts)
    if max_verts <= 0 or N <= max_verts:
        return pts, scores, nrm

    selected = np.zeros(max_verts, dtype=np.int64)

    # Seed from the vertex with the highest affordance score so the contact
    # region is guaranteed to be included in the first sample.
    selected[0] = int(np.argmax(scores))

    # Greedy FPS: keep a running min-distance array to the selected set.
    dists = np.full(N, np.inf, dtype=np.float32)
    for i in range(1, max_verts):
        last = pts[selected[i - 1]]
        d = np.sum((pts - last) ** 2, axis=1)
        np.minimum(dists, d, out=dists)
        selected[i] = int(np.argmax(dists))

    print(f"  [sam3d sample] {N:,} → {max_verts:,} verts via score-seeded FPS  "
          f"(seed idx={selected[0]}, score={scores[selected[0]]:.3f})")
    return pts[selected], scores[selected], nrm[selected]


def process_object_action(idx: int, action_d: dict, stage_dir: Path,
                          image_name: str, args, fitter: GeometricContactFitter):
    """
    Object-contact keyframe (sit, grab, lean, ...):
      Geometric contact probabilities on object point cloud → optimize_human_pose()
    """
    obj_name  = action_d["target_object"]
    part_name = action_d.get("target_part", "") or ""

    if obj_name.lower() in {"floor", "ground", "air"}:
        print(f"  ⏭  Skipping non-physical target '{obj_name}'")
        return

    key  = dir_name(obj_name, None)
    # key  = dir_name(obj_name, part_name)
    verb = action_d["verb"]

    # ── 3D data paths ─────────────────────────────────────────────────────────
    obj_dir    = stage_dir / "objects" / key
    moge_dir   = stage_dir / "scene" / "moge"   # shared scene MoGe
    lift_dir   = obj_dir / "lifted_3d"
    floor_lift = stage_dir / "objects" / "floor" / "lifted_3d"

    for p, label in [
        (moge_dir  / "points.npy",        "points.npy (scene MoGe)"),
        (lift_dir  / "valid_points.npy",  "valid_points.npy (object lifted_3d)"),
        (floor_lift / "valid_points.npy", "valid_points.npy (floor lifted_3d)"),
    ]:
        if not p.exists():
            print(f"  ❌ Missing: {p}  ({label})")
            print(f"     Run run_full_pipeline.py first.")
            return

    action_dir = stage_dir / "human_fitting" / f"keyframe_{idx+1:02d}_{verb}_{key}"
    fitter.flux_init_dir = action_dir

    if args.use_flux_init and not (action_dir / "body_pose_init.npy").exists():
        print(f"  ⚠  body_pose_init.npy not found — falling back to A-pose.")

    # ── Load 3D data ──────────────────────────────────────────────────────────
    points   = np.load(moge_dir / "points.npy")
    colors_p = moge_dir / "colors.npy"
    colors   = np.load(colors_p) if colors_p.exists() else None

    normal_path = moge_dir / "normal.npy"
    if normal_path.exists():
        normals = np.load(normal_path)
        print(f"  [normals] Loaded from normal.npy")
    else:
        # MoGe v1 does not output normals — estimate from point cloud via Open3D.
        print(f"  [normals] normal.npy not found — estimating from point cloud ...")
        import open3d as o3d
        pts_flat = points.reshape(-1, 3) if points.ndim == 3 else points
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_flat.astype(np.float64))
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
        )
        pcd.orient_normals_towards_camera_location(camera_location=np.array([0., 0., 0.]))
        normals = np.asarray(pcd.normals).astype(np.float32)
        if points.ndim == 3:
            normals = normals.reshape(points.shape)
        print(f"  [normals] Estimated {len(normals.reshape(-1,3)):,} normals")

    floor_mask = np.load(floor_lift / "valid_points.npy").flatten().astype(bool)
    obj_mask   = np.load(lift_dir   / "valid_points.npy").flatten().astype(bool)
    mask_scene_moge = np.load(moge_dir / "mask_with_edge.npy").flatten().astype(bool)

    floor_mask = floor_mask & mask_scene_moge
    obj_mask   = obj_mask   & mask_scene_moge

    if points.ndim == 3:
        points  = points.reshape(-1, 3)
        normals = normals.reshape(-1, 3)
        if colors is not None:
            colors = colors.reshape(-1, 3)

    obj_pts   = points[obj_mask]
    obj_nrm   = normals[obj_mask]
    floor_pts = points[floor_mask]

    print(f"  Scene: {len(points):,} pts  "
          f"|  Object: {len(obj_pts):,} pts  "
          f"|  Floor: {len(floor_pts):,} pts")

    # ── Contact probabilities (InteractVLM) ──────────────────────────────────
    #
    # oafford_scores.npy  — per-vertex affordance scores on the SAM3D mesh [N_verts]
    # contact_pts_scene.npy — SAM3D mesh vertices in scene space (scores > 0.5 only)
    # human_contact_smplx.npy — per-vertex SMPL-X contact scores [10475]
    #
    # We transfer the oafford scores onto the MoGe obj_pts via nearest-neighbour
    # lookup: each MoGe point gets the score of its closest SAM3D mesh vertex.
    # This preserves the actual InteractVLM signal without any smoothing.
    # MoGe obj_pts are still used as target_object_points so the penetration
    # loss covers the full object surface.
    interactvlm_dir    = action_dir / "interactvlm"
    oafford_scores_path = interactvlm_dir / "oafford_scores.npy"
    oafford_pts_path    = interactvlm_dir / "contact_pts_scene.npy"  # scene-space SAM3D verts (all)
    

    # We need the full SAM3D mesh in scene space to do the NN transfer —
    # reconstruct it from mesh_origin.obj + centroid (same as collect_outputs).
    sam3d_dir      = stage_dir / "objects" / key / "sam3d"
    mesh_origin_path = sam3d_dir / "mesh_origin.obj"
    centroid_path    = sam3d_dir / "mesh_scene_centroid.npy"

    for p, label in [
        (oafford_scores_path, "oafford_scores.npy (interactvlm)"),
        (mesh_origin_path,    "mesh_origin.obj (sam3d)"),
    ]:
        if not p.exists():
            print(f"  ❌ Missing: {p}  ({label})")
            return

    import trimesh
    from scipy.spatial import cKDTree

    oafford_scores       = np.load(oafford_scores_path).flatten()  # [N_sam3d_verts]
    
    if args.use_static_human_contacts is True:
        print(f"Using static human contacts not from InteractVLM.")
        smplx_contact_scores = None
    else:
        smplx_contact_path  = interactvlm_dir / "human_contact_smplx.npy"
        for p, label in [
            (smplx_contact_path,  "human_contact_smplx.npy (interactvlm)"),
        ]:
            if not p.exists():
                print(f"  ❌ Missing: {p}  ({label})")
                return
        smplx_contact_scores = np.load(smplx_contact_path)             # [10475]

    # Full SAM3D mesh back in scene space.
    # mesh_origin.obj = (verts_scene - centroid) with Y flipped.
    # Invert: flip Y first, then add centroid back.
    sam3d_mesh        = trimesh.load(str(mesh_origin_path), force="mesh")
    sam3d_verts       = np.array(sam3d_mesh.vertices, dtype=np.float32)
    centroid          = np.load(str(centroid_path)) if centroid_path.exists() else np.zeros(3)
    sam3d_verts[:, 1] *= -1
    sam3d_verts_scene = sam3d_verts + centroid       # [N_sam3d_verts, 3]

    print(f"  [InteractVLM] oafford scores:        {oafford_scores.shape}  "
          f"range=[{oafford_scores.min():.3f}, {oafford_scores.max():.3f}]")
    
    if args.use_static_human_contacts is False:
        print(f"  [InteractVLM] SMPL-X contact scores: {smplx_contact_scores.shape}")
    print(f"  [contact source] {args.contact_object_source}")

    if args.contact_object_source == "sam3d":
        # Use SAM3D mesh vertices directly — no MoGe obj_pts, no NN transfer.
        # Normals from mesh faces; oafford scores map 1-to-1 onto vertices.
        obj_pts           = sam3d_verts_scene
        obj_contact_probs = oafford_scores.astype(np.float32)
        _mesh_scene = trimesh.Trimesh(
            vertices=sam3d_verts_scene,
            faces=np.array(sam3d_mesh.faces),
            process=False,
        )
        _nrm = np.array(_mesh_scene.vertex_normals, dtype=np.float32)
        _nrm_len = np.linalg.norm(_nrm, axis=1, keepdims=True)
        obj_nrm = _nrm / np.where(_nrm_len > 1e-8, _nrm_len, 1.0)
        print(f"  [sam3d] {len(obj_pts):,} mesh verts as contact target")

        # Downsample if the mesh is large — keeps cdist tractable every iteration.
        obj_pts, obj_contact_probs, obj_nrm = _sample_verts_score_weighted_fps(
            obj_pts, obj_contact_probs, obj_nrm, args.sam3d_max_verts,
        )
    else:
        # moge_snap (default): NN-transfer oafford scores onto MoGe obj_pts.
        if len(sam3d_verts_scene) > 0 and len(obj_pts) > 0:
            tree = cKDTree(sam3d_verts_scene)
            _, nn_idx = tree.query(obj_pts)
            obj_contact_probs = oafford_scores[nn_idx].astype(np.float32)
        else:
            print(f"  ⚠  No SAM3D vertices — uniform object weights.")
            obj_contact_probs = np.ones(len(obj_pts), dtype=np.float32) / max(len(obj_pts), 1)
        print(f"  [moge_snap] {len(obj_pts):,} MoGe pts  "
              f"min={obj_contact_probs.min():.4f}  max={obj_contact_probs.max():.4f}")

    # ── Save contact visualisations ───────────────────────────────────────────
    contact_dir = action_dir / "contacts"
    contact_dir.mkdir(parents=True, exist_ok=True)

    # contact_heatmap_object.ply always shows the actual target pts with scores
    fitter.visualize_contact(
        obj_pts, obj_contact_probs, contact_dir / "contact_heatmap_object_scene_space.ply")
    # interactvlm_oafford.ply shows raw SAM3D mesh scores (always saved for reference)
    fitter.visualize_contact(
        sam3d_verts_scene, oafford_scores,
        contact_dir / "interactvlm_oafford_scene_space.ply")
    np.save(contact_dir / "obj_contact_probs.npy", obj_contact_probs)
    np.save(contact_dir / "obj_points.npy",        obj_pts)

    # In sam3d mode save the (sampled) mesh vertices used during fitting so
    # downstream scripts (metrics, visualization) can merge the SAM3D object
    # into the scene point cloud instead of relying on the MoGe surface.
    # Also save the flat bool exclusion mask so downstream scripts can remove
    # the MoGe object points before appending the SAM3D pts — avoids a double
    # object surface in metrics/visualization.
    if args.contact_object_source == "sam3d":
        np.save(contact_dir / "sam3d_object_pts.npy", sam3d_verts_scene)
        print(f"  ✓ sam3d_object_pts.npy  ({len(sam3d_verts_scene):,} full mesh pts) ")

    print(f"  ✓ Contacts → {contact_dir}")

    # ── Load walkable pts from Stage 2.7 cache ───────────────────────────────
    floor_dir    = stage_dir / "scene" / "floor"
    walkable_npy = floor_dir / "walkable_floor.npy"
    if walkable_npy.exists():
        walkable_pts = np.load(str(walkable_npy))
        print(f"  Walkable pts: {len(walkable_pts):,}  (loaded from scene/floor/)")
    else:
        walkable_pts = None
        print(f"  ⚠  walkable_floor.npy not found at {walkable_npy}")
        print(f"     Run run_build_floor.py (Stage 2.7) first for foot grounding.")

    # ── Pose optimisation ─────────────────────────────────────────────────────
    constants_path = stage_dir / "constants.json"
    print(f"  Optimising human pose (object contact) ...")
    fitter.optimize_human_pose(
        target_object_contacts=obj_contact_probs,
        target_object_points=obj_pts,
        target_object_normals=obj_nrm,
        action_verb=verb,
        action_orientation_angle=action_d.get("orientation_angle", 0.0),
        body_part=action_d["body_part"],
        human_fitting_output_dir=action_dir,
        floor_points=floor_pts,
        contact_threshold=args.contact_threshold,
        target_object=obj_name,
        object_key=key,
        smplx_contact_scores=smplx_contact_scores,
        scene_points=points,
        scene_normals=normals,
        constants_path=constants_path,
        max_scene_pts_pene_cal=args.max_scene_pts_pene_cal,
        feet_on_ground=action_d.get("feet_on_ground", False),
        walkable_pts=walkable_pts,
        stage_dir=stage_dir,
    )
    print(f"  ✓ Human fitting → {action_dir}")


# ── dispatcher ────────────────────────────────────────────────────────────────

def process_action(idx: int, action_d: dict, stage_dir: Path,
                   image_name: str, args, fitter: GeometricContactFitter):
    contact_type = action_d.get("contact_type", "object")
    if contact_type == "floor":
        print(f"  ⏭  Skipping floor keyframe — handled by trajectory module")
        return
    else:
        process_object_action(idx, action_d, stage_dir, image_name, args, fitter)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 3c — Contact fitting + human pose optimisation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--output-root", required=True)
    parser.add_argument("--image-name",  required=True,
                        help="Image stem folder key, e.g. '132915685125056707_frame_02249'")
    parser.add_argument("--action-index", type=int, default=None,
                        help="Process only this action (0-based). Default: all.")
    parser.add_argument("--no-flux-init", dest="use_flux_init",
                        action="store_false", default=True,
                        help="Use A-pose instead of loading body_pose_init.npy")
    parser.add_argument("--smplx-model-path", default="./deps/body_models")
    parser.add_argument("--device",            default="cuda")
    parser.add_argument("--contact-threshold", type=float, default=0.7)
    parser.add_argument("--no-dposer", action="store_true",
                        help="Disable DPoserX prior during optimisation")
    parser.add_argument("--use-static-human-contacts", action="store_true",
                        help="Use static human contacts (based on VLM) instead of InteractVLM per-vertex contact scores.")
    parser.add_argument("--max-scene-pts-pene-cal", default=8192, type=float,
                        help="Max number of scene points to consider when calculating penetration loss — subsampled randomly each iteration if exceeded. Set to 0 to disable subsampling (use all points).")

    parser.add_argument(
        "--contact-object-source",
        dest="contact_object_source",
        choices=["moge_snap", "sam3d"],
        default="moge_snap",
        help=(
            "moge_snap (default): oafford scores NN-transferred onto MoGe object "
            "point cloud — MoGe pts used as contact/penetration target. "
            "sam3d: SAM3D mesh vertices replace MoGe pts entirely; oafford scores "
            "used directly, normals from mesh faces."
        ),
    )

    parser.add_argument(
        "--sam3d-max-verts",
        type=int,
        default=4096,
        help=(
            "Maximum number of SAM3D mesh vertices to use as the contact target "
            "when --contact-object-source=sam3d. Vertices are sampled using "
            "score-weighted farthest point sampling so the high-affordance contact "
            "region is always well represented. Default: 4096. Set to 0 to disable "
            "sampling and use all vertices."
        ),
    )

    # ── Floor contact method ──────────────────────────────────────────────────
    parser.add_argument(
        "--floor-contact-method",
        dest="floor_contact_method",
        choices=["vitpose", "moge"],
        default="moge",
        help=(
            "vitpose (default): ViTPose foot keypoints via scene MoGe. "
            "moge: run MoGe+GSAM on flux_generated.jpg, "
            "lift human mask to 3D, project mean to floor plane."
        ),
    )
    # GSAM checkpoints — only required when --floor-contact-method=moge
    parser.add_argument("--sam-checkpoint",
                        default="deps/sam_vit_h_4b8939.pth",
                        help="SAM checkpoint (required for moge method)")
    parser.add_argument("--bert-path",
                        default="deps/bert-base-uncased",
                        help="BERT path for GroundingDINO (required for moge method)")
    parser.add_argument("--gdino-checkpoint",
                        default="deps/GroundingDINO/groundingdino_swinb_cogcoor.pth",
                        help="GroundingDINO checkpoint (required for moge method)")

    args = parser.parse_args()

    output_root = Path(args.output_root).resolve()
    image_name  = args.image_name
    stage_dir   = output_root / image_name

    actions_json = stage_dir / "vlm_parser" / "keyframes.json"
    if not actions_json.exists():
        print(f"❌ keyframes.json not found: {actions_json}")
        print("   Run run_vlm_parse.py first.")
        sys.exit(1)

    with open(actions_json) as f:
        all_actions = json.load(f)

    n_floor  = sum(1 for a in all_actions if a.get("contact_type") == "floor")
    n_object = sum(1 for a in all_actions if a.get("contact_type", "object") == "object")

    print(f"\n{'#'*60}")
    print(f"# STAGE 3c: Contact Fitting + Pose Optimisation")
    print(f"{'#'*60}")
    print(f"Image name:  {image_name}")
    print(f"Stage dir:   {stage_dir}")
    print(f"Keyframes:   {len(all_actions)} total  "
          f"({n_floor} floor,  {n_object} object)")
    print(f"Pose init:   {'body_pose_init.npy (stage 3b)' if args.use_flux_init else 'A-pose (zeros)'}")
    print(f"Floor method:{args.floor_contact_method.upper()}")
    print(f"Paths:")
    print(f"  scene MoGe:  scene/moge/  [H,W,3]  (shared, Stage 2)")
    print(f"  lifted_3d:   objects/<key>/lifted_3d/")
    print(f"{'#'*60}\n")

    fitter = GeometricContactFitter(
        smplx_model_path=args.smplx_model_path,
        use_dposer=not args.no_dposer,
        use_flux_initializer=args.use_flux_init,
        flux_init_dir=None,
    )

    for idx, action_d in enumerate(all_actions):
        if args.action_index is not None and idx != args.action_index:
            continue

        contact_type = action_d.get("contact_type", "object")
        obj_name     = action_d["target_object"]
        part_name    = action_d.get("target_part", "") or ""
        display_key  = "floor" if contact_type == "floor" else dir_name(obj_name, None)
        # display_key  = "floor" if contact_type == "floor" else dir_name(obj_name, part_name)

        print(f"\n{'─'*60}")
        print(f"  Action {idx+1}: [{contact_type.upper():>6}]  "
              f"{action_d['verb']} "
              f"({action_d['body_part']} → {obj_name})")
        print(f"{'─'*60}")
        process_action(idx, action_d, stage_dir, image_name, args, fitter)

    print(f"\n{'#'*60}")
    print(f"# ✓ Stage 3c complete")
    print(f"{'#'*60}")
    # print(f"\nNext:  python run_temporal_ordering.py "
    #       f"--output-root {args.output_root} --image-name {image_name}")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()