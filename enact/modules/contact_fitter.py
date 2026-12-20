#!/usr/bin/env python3
"""
contact_fitter.py
=================
Fits a human SMPL-X body to 3D scene contact regions.

Pose initialisation (once per action, before the optimisation loop):
    scene image + GSAM bbox
        → Flux.1-Kontext crop edit
        → ViTPose 133-keypoint detection
        → DPoserX.fit()  (wholebody demo_fit, DPoser-regularised SMPLify)
        → body_pose [1, 63]

Pose regularisation (every optimisation step):
    → DPoserX.prior_loss(body_pose_aa, betas, t)

A single DPoserX instance is created once in __init__ and shared for
both jobs — no duplicate model loading.
"""

import json
import struct
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import smplx
from tqdm import tqdm
import os



# ─── Project imports ──────────────────────────────────────────────────────────
DPOSER_ROOT = Path("./src/DPoser-X")  # <-- CHANGE THIS

# Add DPoser-X and enact to sys.path
sys.path.insert(0, str(DPOSER_ROOT))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "enact"))

from utils.geometry import rotmat_to_rot6d, aa_to_rotmat, rot6d_to_rotmat, rotmat_to_aa
from modules.dposer_x import DPoserX


# ─── GeometricContactFitter ───────────────────────────────────────────────────

class GeometricContactFitter:
    """
    Fits a human SMPL-X body to 3D scene contact regions.

    Object contact targets come from InteractVLM (oafford + hcontact models)
    and are passed in by run_contact_fit.py — no heuristic contact estimation
    is performed inside this class.

    Constructor args
    ----------------
    smplx_model_path      : path to SMPL-X body models
    use_dposer            : enable DPoser prior during optimisation
    use_flux_initializer  : if True, load precomputed body_pose_init.npy from
                            flux_init_dir (written by run_vitpose_dposer.py).
                            if False, start from A-pose (zeros).
    flux_init_dir         : directory that contains body_pose_init.npy.
                            Required when use_flux_initializer=True.
                            Can also be set per-action via self.flux_init_dir.
    """

    def __init__(
        self,
        smplx_model_path: str = "./deps/body_models",
        use_dposer: bool = True,
        use_flux_initializer: bool = True,
        flux_init_dir: Optional[str] = None,
    ):
        self.device              = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pose_rep            = "aa"
        self.use_dposer          = use_dposer
        self.use_flux_initializer = use_flux_initializer
        self.flux_init_dir       = Path(flux_init_dir) if flux_init_dir else None
        smplx_model_path         = os.path.abspath(smplx_model_path)

        # ── SMPL-X model ──────────────────────────────────────────────────
        self.smplx_model = smplx.create(smplx_model_path, model_type="smplx").to(self.device)
        self.smplx_model.eval()

        # ── DPoserX (prior only — no fit called here) ─────────────────────
        self.dposer_x = DPoserX(
            root=DPOSER_ROOT,
            smplx_model_path=smplx_model_path,
            device=str(self.device),
            load_prior=use_dposer,
        )

        if use_flux_initializer:
            print("[GeometricContactFitter] Pose init: load body_pose_init.npy from disk.")
        else:
            print("[GeometricContactFitter] Pose init: A-pose (zeros).")

        # Floor plane tensors — set in optimize_human_pose when floor_normal/floor_d
        # are provided. None = fall back to scalar floor_height (legacy).
        self.floor_normal_t = None
        self.floor_d_t      = None
        # Foot / walkable attributes — set in optimize_human_pose.
        self.foot_vert_mask   = torch.zeros(10475, dtype=torch.bool, device=self.device)
        self.walkable_pts_xz  = None

    # ── Visualization ─────────────────────────────────────────────────────────

    def visualize_contact(self, points, contact_probs, output_path, colors=None):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        N = len(points)
        if colors is None:
            colors = self._heatmap_colors(contact_probs)
        else:
            bright = 0.3 + 0.7 * contact_probs[:, None]
            colors = (colors * bright).clip(0, 255).astype(np.uint8)
        with open(output_path, "wb") as f:
            f.write(b"ply\nformat binary_little_endian 1.0\n")
            f.write(f"element vertex {N}\n".encode())
            for p in ("float x","float y","float z","uchar red","uchar green","uchar blue"):
                f.write(f"property {p}\n".encode())
            f.write(b"end_header\n")
            for i in range(N):
                f.write(struct.pack("fff", *points[i]))
                f.write(struct.pack("BBB", *colors[i]))
        print(f"[visualize_contact] {output_path}")

    def _heatmap_colors(self, v):
        v = v / (v.max() + 1e-8)
        c = np.zeros((len(v), 3), dtype=np.uint8)
        for i, val in enumerate(v):
            if   val < 0.25: t=val/0.25;         c[i]=[0,          int(255*t),    255]
            elif val < 0.50: t=(val-0.25)/0.25;  c[i]=[0,          255,           int(255*(1-t))]
            elif val < 0.75: t=(val-0.50)/0.25;  c[i]=[int(255*t), 255,           0]
            else:            t=(val-0.75)/0.25;  c[i]=[255,        int(255*(1-t)),0]
        return c

    # ── Floor data loading (shared Stage 2.7 cache) ──────────────────────────
    def load_floor_data(
        self,
        stage_dir: "Path | str",
        floor_subdir: str = "scene/floor",
    ) -> "tuple[np.ndarray | None, float | None, np.ndarray | None]":
        """
        Load floor plane (normal, d) and walkable floor points from the shared
        cache written by Stage 2.7 (run_build_floor.py).

        Expected layout
        ---------------
          <stage_dir>/<floor_subdir>/
              floor_plane.json      — {"normal": [nx, ny, nz], "d": float}
              walkable_floor.npy    — [M, 3] walkable floor pts in scene space

        Returns
        -------
          floor_normal : [3] np.ndarray, or None if file missing
          floor_d      : float,          or None if file missing
          walkable_pts : [M, 3] np.ndarray, or None if file missing

        Missing files do not raise — callers get None and fall back to
        legacy behaviour (scalar floor_height).
        """
        import json
        stage_dir = Path(stage_dir)
        floor_dir = stage_dir / floor_subdir

        # ── Floor plane ──────────────────────────────────────────────────────
        plane_json = floor_dir / "floor_plane.json"
        if plane_json.exists():
            with open(plane_json) as f:
                plane = json.load(f)
            floor_normal = np.asarray(plane["normal"], dtype=np.float32)
            floor_d      = float(plane["d"])
            print(f"[load_floor_data] floor plane  normal={floor_normal.round(3)}  "
                  f"d={floor_d:.4f}  ← {plane_json}")
        else:
            floor_normal, floor_d = None, None
            print(f"[load_floor_data] ⚠  {plane_json} not found — "
                  f"losses will fall back to scalar floor_height.")

        # ── Walkable floor points ────────────────────────────────────────────
        walkable_npy = floor_dir / "walkable_floor.npy"
        if walkable_npy.exists():
            walkable_pts = np.load(walkable_npy)
            print(f"[load_floor_data] walkable_pts  {len(walkable_pts):,} pts "
                  f"← {walkable_npy}")
        else:
            walkable_pts = None
            print(f"[load_floor_data] ⚠  {walkable_npy} not found — "
                  f"foot-walkable loss disabled.")

        return floor_normal, floor_d, walkable_pts

    def _save_pose_npz(self, params: "nn.ParameterDict", output_dir: Path):
        """
        Save final optimised SMPL-X parameters as <output_dir>/optimized_human_pose.npz.

        Fields
        ------
        body_pose     [1, 63]  axis-angle (21 joints × 3)
        global_orient [1,  3]  axis-angle
        transl        [1,  3]  metres
        betas         [1, 10]  shape coefficients

        If pose_rep == "rot6d" the stored params are rot6d tensors; this method
        converts them back to axis-angle before saving so downstream code
        (smplx_to_smpl.py, retiming wrapper) always gets plain axis-angle.
        """
        go = params["global_orient"].detach()
        bp = params["body_pose"].detach()

        if self.pose_rep == "rot6d":
            go = rotmat_to_aa(rot6d_to_rotmat(go)).reshape(1, 3)
            bp = rotmat_to_aa(rot6d_to_rotmat(bp)).reshape(1, 63)

        np.savez(
            output_dir / "optimized_human_pose.npz",
            body_pose     = bp.cpu().numpy(),
            global_orient = go.cpu().numpy(),
            transl        = params["transl"].detach().cpu().numpy(),
            betas         = params.get("betas", torch.zeros(1, 10)).detach().cpu().numpy(),
        )
        print(f"[_save_pose_npz] → {output_dir}/optimized_human_pose.npz")
        
    def visualize_human_pose(self, pose_params, contacts, path, threshold=0.5):
        
        """
        Render SMPL-X mesh with contact vertices highlighted.

        Colouring
        ---------
          contacts >= threshold  →  red (true contact verts)
          contacts > 0           →  interpolated grey→red shading by score
          contacts == 0          →  plain grey
          contacts is bool       →  binary red/grey

        The old behaviour coloured every vertex with `contacts > 0` red,
        which turned the whole body red when InteractVLM returns dense
        low-magnitude scores (the common case). Now only vertices above
        `threshold` are fully red; intermediate scores are shaded, and the
        bulk of low-score verts stay grey.
        """
        
        import trimesh
        go = pose_params["global_orient"]
        bp = pose_params["body_pose"]
        
        print("Inside visualize human pose:",pose_params.get("transl", torch.zeros(1,3,device=self.device)))
        if self.pose_rep == "rot6d":
            go = rotmat_to_aa(rot6d_to_rotmat(go)).reshape(1, 3)
            bp = rotmat_to_aa(rot6d_to_rotmat(bp)).reshape(1, 63)
        out   = self.smplx_model(
            betas=pose_params.get("betas", torch.zeros(1,10,device=self.device)),
            global_orient=go, body_pose=bp,
            transl=pose_params.get("transl", torch.zeros(1,3,device=self.device)),
        )
        verts = self._to_scene_coords(out.vertices[0], numpy=True)
        c = contacts.detach().cpu().numpy() if torch.is_tensor(contacts) else np.asarray(contacts)

        # Bool mask OR continuous score — handle both.
        if c.dtype == bool:
            # Binary: red where True, grey elsewhere
            vcol = np.where(c[:, None], [[255, 0, 0]], [[200, 200, 200]]).astype(np.uint8)
            n_red = int(c.sum())
        else:
            # Continuous: grey → red by score, fully red for score >= threshold
            c = c.astype(np.float32)
            vcol = np.full((len(c), 3), 200, dtype=np.float32)  # grey baseline
            # Interpolate 0..threshold as grey→red, threshold..1 stays red
            above = c >= threshold
            t     = np.clip(c / max(threshold, 1e-8), 0.0, 1.0)   # 0..1 ramp
            vcol[:, 0] = 200 + (255 - 200) * t   # R grows 200→255
            vcol[:, 1] = 200 * (1 - t)           # G shrinks 200→0
            vcol[:, 2] = 200 * (1 - t)           # B shrinks 200→0
            vcol[above] = [255, 0, 0]            # hard red for above-threshold
            vcol = vcol.clip(0, 255).astype(np.uint8)
            n_red = int(above.sum())

        trimesh.Trimesh(vertices=verts, faces=self.smplx_model.faces, vertex_colors=vcol).export(path)
        print(f"[visualize_human_pose] {path}  ({n_red} contact verts ≥ {threshold})")

    # ── SMPL-X helpers ────────────────────────────────────────────────────────

    # def _to_scene_coords(self, verts, numpy=False):
    #     v       = verts * self.human_mesh_scale
    #     v       = v.clone()
    #     v[:, 1] = -v[:, 1]
    #     return v.detach().cpu().numpy() if numpy else v
    def _to_scene_coords(self, verts, numpy=False):
        v       = verts * self.human_mesh_scale
        v       = v.clone()
        v[:, 1] = -v[:, 1]   # Y flip  — was already here
        v[:, 2] = -v[:, 2]   # Z flip  — added to match run_lift_mask [1,-1,-1]
        return v.detach().cpu().numpy() if numpy else v

    def generate_template_human_mesh(self):
        p = dict(
            betas=torch.zeros(1,10,device=self.device),
            global_orient=torch.zeros(1,3,device=self.device),
            body_pose=torch.zeros(1,63,device=self.device),
            transl=torch.zeros(1,3,device=self.device),
        )
        self.smplx_template_out = self.smplx_model(**p)
        v = self.smplx_model(**p).vertices[0]
        self._smplx_raw_height = float((v[:,1].max() - v[:,1].min()).detach())
        # Scale is set to 1.0 initially; call set_scene_scale() with MoGe
        # floor/object points before optimisation to match scene units.
        self.human_mesh_scale     = torch.tensor(1.0, device=self.device)
        self.metres_per_moge_unit = 1.0   # updated by set_scene_scale

    def set_scene_scale(self, scene_points: np.ndarray, constants_path: "Path") -> float:
        # """
        # Derive human_mesh_scale from the full MoGe scene point cloud and save
        # to constants.json so all downstream stages use the same value.

        # MoGe v1 outputs normalised depth — not metric metres.  We estimate the
        # scene scale from the full scene point cloud's vertical (Y) span.
        # Y is inverted in MoGe/OpenGL coords so we use percentiles to be robust
        # against outliers.  A typical indoor scene is ~2.5m tall.

        # Saves to: <constants_path>   (JSON, key "metres_per_moge_unit" + "human_mesh_scale")
        # """
        # import json as _json
        # from pathlib import Path as _Path

        # valid = np.isfinite(scene_points).all(axis=1)
        # pts   = scene_points[valid]

        # y_high       = float(np.percentile(pts[:, 1], 95))
        # y_low        = float(np.percentile(pts[:, 1],  5))
        # scene_y_span = abs(y_high - y_low)

        # if scene_y_span < 1e-4:
        #     print(f"[set_scene_scale] ⚠ degenerate scene span — keeping scale=1.0")
        #     metres_per_moge_unit = 1.0
        #     human_mesh_scale_val = 1.0
        # else:
        #     assumed_scene_height_m = 2.5   # typical indoor scene height in metres
        #     metres_per_moge_unit   = assumed_scene_height_m / scene_y_span
        #     human_height_moge      = 1.70 / metres_per_moge_unit
        #     human_mesh_scale_val   = human_height_moge / self._smplx_raw_height
        #     print(f"[set_scene_scale] scene_y_span={scene_y_span:.4f}  "
        #           f"metres_per_unit={metres_per_moge_unit:.4f}  "
        #           f"human_height_moge={human_height_moge:.4f}  "
        #           f"scale={human_mesh_scale_val:.4f}")

        # self.human_mesh_scale = torch.tensor(
        #     human_mesh_scale_val, device=self.device, dtype=torch.float32,
        # )
        # self.metres_per_moge_unit = metres_per_moge_unit

        # # Save to constants.json for downstream stages
        # constants_path = _Path(constants_path)
        # constants_path.parent.mkdir(parents=True, exist_ok=True)
        # constants = {}
        # if constants_path.exists():
        #     with open(constants_path) as f:
        #         constants = _json.load(f)
        # constants["metres_per_moge_unit"] = round(metres_per_moge_unit, 6)
        # constants["human_mesh_scale"]     = round(human_mesh_scale_val, 6)
        # with open(constants_path, "w") as f:
        #     _json.dump(constants, f, indent=2)
        # print(f"[set_scene_scale] ✓ saved → {constants_path}")
        # return human_mesh_scale_val
        
        """
        Load human_mesh_scale and metres_per_moge_unit from constants.json.
 
        Stage 2.1 (run_moge2_scale.py) pre-computes these values using MoGe-2
        metric depth as the scale oracle. If constants.json already has them,
        this method simply loads and applies them — no recomputation needed.
 
        Falls back to the legacy Y-span heuristic ONLY if constants.json is
        missing or doesn't contain the keys (e.g. MoGe-2 was not run).
        """
        import json as _json
        from pathlib import Path as _Path
 
        constants_path = _Path(constants_path)
        constants = {}
        if constants_path.exists():
            with open(constants_path) as f:
                constants = _json.load(f)
 
        # ── Try loading pre-computed scale ────────────────────────────────────
        if "human_mesh_scale" in constants and "metres_per_moge_unit" in constants:
            human_mesh_scale_val = float(constants["human_mesh_scale"])
            metres_per_moge_unit = float(constants["metres_per_moge_unit"])
            source = constants.get("scale_source", "constants.json")
            print(f"[set_scene_scale] Loaded from {constants_path}  "
                  f"(source={source})")
            print(f"  metres_per_moge_unit: {metres_per_moge_unit:.6f}")
            print(f"  human_mesh_scale:     {human_mesh_scale_val:.6f}")
        else:
            print("No scale, run_moge2_scale first. ")
            exit(1)
            
        self.human_mesh_scale = torch.tensor(
            human_mesh_scale_val, device=self.device, dtype=torch.float32,
        )
        self.metres_per_moge_unit = metres_per_moge_unit
        return human_mesh_scale_val

    def get_floor_height(self, floor_points):
        return float(np.percentile(floor_points[:, 1], 95))

    def get_static_human_contacts(self, part):
        valid = {"L_Leg","R_Leg","L_Hand","R_Hand","gluteus","back","thighs"}
        
        # Split multiple parts
        parts = [p.strip() for p in part.split("|")]
        part = parts[0]
        
        if part not in valid:
            print(f"[get_static_human_contacts] Unknown part '{part}' – zero contacts.")
            return torch.zeros(10475, device=self.device)
        with open(f"enact/data/body_segments/{part}.json") as f:
            verts = list(set(json.load(f)["verts_ind"]))
        c = torch.zeros(1, 10475, device=self.device)
        c[:, verts] = 1
        print(f"[get_static_human_contacts] {len(verts)} verts for '{part}'")
        return c[0]

    # ── Pose initialisation ───────────────────────────────────────────────────

    def initialize_human_pose(
        self,
        body_part: str,
        action: str,
        target_object: str,
        target_object_points: Optional[np.ndarray],
        action_orientation_angle,
        floor_points: np.ndarray,
        output_path: str,
        object_key: Optional[str] = None,
        contact_init_point: Optional[np.ndarray] = None,
        floor_normal: Optional[np.ndarray] = None,
        floor_d: Optional[float] = None,
    ) -> dict:
        import math

        try:
            angle_deg = int(action_orientation_angle)
        except Exception as e:
            print(f"Invalid orientation angle: {e}"); sys.exit(1)
        angle_rad = angle_deg * math.pi / 180

        centre = target_object_points.mean(0)
        direction_to_origin = -centre / np.linalg.norm(centre) if np.linalg.norm(centre) > 1e-6 else np.array([0., 0., -1.])



        # # Reuse existing offset logic (object depth + buffer), or simplify
        # if target_object_points is not None:
        #     proj = target_object_points @ (-direction_to_origin)  # Optional: project along new dir
        #     offset = (proj.max() - proj.min()) * 0.5 + 0.3 / self.metres_per_moge_unit
        # else:
        #     offset = 0.5 / self.metres_per_moge_unit
        
        if target_object_points is not None:
            proj = target_object_points @ (-direction_to_origin)
            # Robust near/far edges using percentiles
            near_edge = float(np.percentile(proj, 95))
            centre_proj = float(np.median(proj))
            nearest_surface_dist = near_edge - centre_proj
            buffer_m = 0.0  # 30cm clearance
            # buffer_m = 0.3  # 30cm clearance
            offset = nearest_surface_dist + buffer_m / self.metres_per_moge_unit
 
            # Clamp to a reasonable range: at least 20cm, at most 1.0m
            min_offset = 0.20 / self.metres_per_moge_unit
            max_offset = 1.00 / self.metres_per_moge_unit
            offset = float(np.clip(offset, min_offset, max_offset))
        else:
            offset = 0.5 / self.metres_per_moge_unit
            
            
            
            
            
            
            

        init_pos = centre + direction_to_origin * offset  # Move toward origin by offset

        # ── Scene XZ of the init position (before any Z-flip) ─────────────────
        # The floor plane was fit in scene space. The Z-flip at line below
        # converts scene_Z → SMPL-X_Z for the `transl` parameter, so we must
        # query the floor plane using the ORIGINAL scene Z, not the flipped one.
        scene_x = float(init_pos[0])
        scene_z = float(init_pos[2])

        transl_scene = init_pos.copy()
        transl_scene[2] = -transl_scene[2]  # SMPL-X Z = -scene Z

        # ── Floor Y at init XZ ────────────────────────────────────────────────
        # Use the saved floor plane (normal, d) to compute the exact floor Y
        # at this XZ location. This handles tilted floors correctly, unlike
        # the old scalar floor_height = 95th percentile of floor Y.
        #
        # Plane: normal · p + d = 0  =>  Y = (-d - n[0]*X - n[2]*Z) / n[1]
        # NOTE: use scene_x / scene_z (unflipped), since (normal, d) is in
        # scene space. Using transl_scene[2] here would be wrong because
        # that value has been Z-flipped for SMPL-X compatibility.
        if floor_normal is not None and floor_d is not None and abs(floor_normal[1]) > 1e-6:
            floor_y_at_init = (-floor_d - floor_normal[0] * scene_x
                               - floor_normal[2] * scene_z) / floor_normal[1]
            self.floor_height = float(floor_y_at_init)
            print(f"[initialize_human_pose] floor plane Y at scene_XZ=({scene_x:.3f}, "
                  f"{scene_z:.3f}) = {self.floor_height:.4f}  (from saved plane)")
        else:
            self.floor_height = self.get_floor_height(floor_points)
            print(f"[initialize_human_pose] ⚠  no floor plane — fallback to 95th pct "
                  f"floor_h={self.floor_height:.4f}")

        print(f"[initialize_human_pose] offset={offset:.4f} (scene units)")

        feet_h = float(
            self._to_scene_coords(self.smplx_template_out.vertices[0].clone())[:, 1]
            .max()
            .detach().cpu()
        )

        # Set Y so the feet land on the floor.
        # Derivation:
        #   Scene_Y_feet = feet_h - transl_smplx_y * scale        (from _to_scene_coords)
        #   want:  Scene_Y_feet = floor_height
        #   →   transl_smplx_y = (feet_h - floor_height) / scale
        #   →   transl_scene_y = feet_h - floor_height
        #   (divided by scale later, see transl_np below)
        #
        # The previous code did `transl_scene[1] += -(floor_height - feet_h)`
        # which left init_pos[1] (the object Y) mixed in — the feet landed
        # relative to the object, not to the floor.  Now we set directly.
        transl_scene[1] = feet_h - self.floor_height
        
        # [[-0.8853,  0.5501, -3.6272]
        transl_np = transl_scene / float(self.human_mesh_scale.detach().cpu())
        
        transl = torch.tensor(
            transl_np[None], dtype=torch.float32, device=self.device, requires_grad=True
        )

        # Body pose from precomputed stage 3b output (or A-pose zeros)
        body_pose = self._get_body_pose(
            action=action, body_part=body_part,
            target_object=target_object, object_key=object_key,
            output_path=output_path,
        )
        
        
        
        # # translating y based on init pose instead of template pose.
        # out   = self.smplx_model(
        #     betas=torch.zeros(1,10,device=self.device),
        #     global_orient=torch.zeros(1,3,device=self.device), body_pose=body_pose,
        #     transl=torch.zeros(1,3,device=self.device),
        # )
        # feet_h = float(
        #     self._to_scene_coords(out.vertices[0].clone())[:, 1]
        #     .max()
        #     .detach().cpu()
        # )
        # transl_scene[1] = feet_h - self.floor_height
        # print("Overwriting transl_scene[1] =", transl_scene[1])
        
        
        


        print(f"[initialize_human_pose] init transl = {transl}")
        print("Target object centre=", centre)
        # Global orientation
        #
        # DPoserX fits in camera space: X-right, Y-down, Z-forward.
        # The scene points are in OpenGL space: X-right, Y-up, Z-backward.
        # (run_lift_mask.py applies [1,-1,-1]; _to_scene_coords flips Y only)
        #
        # Going from camera → OpenGL flips both Y and Z, which is equivalent
        # to a 180° rotation around the X-axis:
        #   R_x(π) = [[1,0,0],[0,-1,0],[0,0,-1]]
        # In axis-angle: [π, 0, 0]
        #
        # When body_pose comes from DPoserX (use_flux_initializer=True):
        #   Apply the camera→OpenGL correction [π, 0, 0] plus the scene
        #   orientation angle.  Do NOT add a Y-axis π flip — that would
        #   mirror the pose.
        #
        # When body_pose is A-pose (use_flux_initializer=False):
        #   Use the standard geometry convention: face away from object
        #   (π + angle_rad around Y).
        # Global orientation: face the person away from the object.
        # This is the same regardless of whether body_pose comes from DPoserX
        # or is A-pose — the optimiser adjusts from here.
        
        # Directly swapping axis-angle[1] doesn't work because axis-angle
        # couples all three axes — it's not a clean yaw/pitch/roll decomposition.
        # We convert to rotation matrix → Euler YXZ → swap Y → recompose.
        gvhmr_go_init_file = Path(self.flux_init_dir) / "global_orient_init.npy" if self.flux_init_dir else None
        if gvhmr_go_init_file is not None and gvhmr_go_init_file.exists():
            from scipy.spatial.transform import Rotation as R
 
            go_aa = np.load(str(gvhmr_go_init_file)).flatten()[:3].astype(np.float64)
            rot = R.from_rotvec(go_aa)
 
            # Decompose into intrinsic YXZ Euler angles (yaw, pitch, roll)
            # Convention: Y = yaw (facing), X = pitch (tilt fwd/back), Z = roll (sideways)
            yaw, pitch, roll = rot.as_euler("YXZ", degrees=False)
 
            print(f"[initialize_human_pose] GVHMR orient: "
                  f"yaw={math.degrees(yaw):.1f}°  pitch={math.degrees(pitch):.1f}°  "
                  f"roll={math.degrees(roll):.1f}°")
 
            # Replace yaw with scene angle, keep pitch and roll
            new_rot = R.from_euler("YXZ", [float(angle_rad), pitch, roll])
            new_aa  = new_rot.as_rotvec().astype(np.float32)
 
            global_orient = torch.tensor(
                new_aa[None], device=self.device, requires_grad=True,
            )
            print(f"[initialize_human_pose] global_orient = "
                  f"[{new_aa[0]:.3f}, {new_aa[1]:.3f}, {new_aa[2]:.3f}]  "
                  f"(GVHMR pitch/roll + scene yaw={angle_deg}°)")
        else:
            global_orient = torch.tensor(
                [[0.0, angle_rad, 0.0]],
                device=self.device, requires_grad=True,
            )
            print(f"[initialize_human_pose] global_orient = [0, {angle_deg}°, 0]")
            
            
        # global_orient = torch.tensor(
        #     [[0.0, angle_rad, 0.0]],
        #     device=self.device, requires_grad=True,
        # )
        # print(f"[initialize_human_pose] global_orient = [0, {angle_deg}°, 0]")
        return {
            "betas":         torch.zeros(1, 10, device=self.device, requires_grad=False),
            "global_orient": global_orient,
            "body_pose":     body_pose,
            "transl":        transl,
        }

    def _get_body_pose(
        self,
        action: str,
        body_part: str,
        target_object: str,
        object_key: Optional[str],
        output_path: str,
    ) -> torch.Tensor:
        """
        Return body_pose [1, 63] on self.device with requires_grad=True.

        use_flux_initializer=True  → load body_pose_init.npy from
                                     self.flux_init_dir (set per-action).
        use_flux_initializer=False → A-pose (zeros).

        NOTE: global_orient is always set to [0, π+angle_rad, 0] in
        initialize_human_pose() regardless of whether body_pose is fitted
        or A-pose. The optimiser adjusts from that starting point.
        """
        if not self.use_flux_initializer:
            print("[_get_body_pose] use_flux_initializer=False → A-pose.")
            return torch.zeros(1, 63, device=self.device, requires_grad=True)

        if self.flux_init_dir is None:
            print("[_get_body_pose] flux_init_dir not set → A-pose.")
            return torch.zeros(1, 63, device=self.device, requires_grad=True)

        pose_file = Path(self.flux_init_dir) / "body_pose_init.npy"
        if not pose_file.exists():
            print(f"[_get_body_pose] body_pose_init.npy not found: {pose_file} → A-pose.")
            print("  Run run_vitpose_dposer.py first.")
            return torch.zeros(1, 63, device=self.device, requires_grad=True)

        body_pose = torch.tensor(
            np.load(str(pose_file)), dtype=torch.float32
        ).to(self.device).requires_grad_(True)
        print(f"[_get_body_pose] Loaded body_pose_init.npy  norm={body_pose.norm():.4f}")
        return body_pose

    # ── Optimiser ─────────────────────────────────────────────────────────────

    def initialize_optimizer(self, params: nn.ParameterDict):
        self.optimizer = torch.optim.Adam([
            {"params": [params["transl"]],        "lr": 1e-3},
            {"params": [params["global_orient"]], "lr": 1e-4},
            {"params": [params["body_pose"]],     "lr": 1e-3},
            {"params": [params["betas"]],         "lr": 1e-4},
        ])

    def _offload_to_cpu(self):
        """
        Move SMPL-X and DPoserX models to CPU and empty the CUDA cache so that
        subprocesses (MoGe, GSAM) can use the full GPU VRAM.
        Called before each subprocess block in get_floor_contacts_moge.
        """
        self.smplx_model.cpu()
        if hasattr(self.dposer_x, "model") and self.dposer_x.model is not None:
            self.dposer_x.model.cpu()
        torch.cuda.empty_cache()
        print("  [GPU] models offloaded to CPU — CUDA cache cleared")

    def _restore_to_gpu(self):
        """
        Move SMPL-X and DPoserX models back to self.device after subprocesses finish.
        """
        self.smplx_model.to(self.device)
        if hasattr(self.dposer_x, "model") and self.dposer_x.model is not None:
            self.dposer_x.model.to(self.device)
        print(f"  [GPU] models restored to {self.device}")

    def _compute_smplx_vertex_normals(self, verts: torch.Tensor) -> torch.Tensor:
        """
        Compute per-vertex normals for the current posed SMPL-X mesh.

        Args
        ----
        verts : [V, 3] torch.Tensor
            Vertices in scene/world coordinates.

        Returns
        -------
        v_normals : [V, 3] torch.Tensor
            Unit vertex normals in scene/world coordinates.
        """
        faces = torch.as_tensor(
            self.smplx_model.faces.astype(np.int64),
            device=verts.device,
            dtype=torch.long,
        )  # [F, 3]

        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]

        f_normals = torch.cross(v1 - v0, v2 - v0, dim=1)  # [F, 3]
        f_normals = f_normals / (f_normals.norm(dim=1, keepdim=True) + 1e-8)

        v_normals = torch.zeros_like(verts)  # [V, 3]
        v_normals.index_add_(0, faces[:, 0], f_normals)
        v_normals.index_add_(0, faces[:, 1], f_normals)
        v_normals.index_add_(0, faces[:, 2], f_normals)

        v_normals = v_normals / (v_normals.norm(dim=1, keepdim=True) + 1e-8)
        return v_normals

    def _get_init_human_contact_positions(self) -> torch.Tensor:
        """Get scene-space positions of human contact vertices from the init pose."""
        go = self.params_init["global_orient"]
        bp = self.params_init["body_pose"]
 
        if self.pose_rep == "rot6d":
            go = rotmat_to_aa(rot6d_to_rotmat(go)).reshape(1, 3)
            bp = rotmat_to_aa(rot6d_to_rotmat(bp)).reshape(1, 63)
 
        betas = self.params_init.get("betas", torch.zeros(1, 10, device=self.device))
        transl = self.params_init.get("transl", torch.zeros(1, 3, device=self.device))
 
        verts = self._to_scene_coords(
            self.smplx_model(betas=betas, global_orient=go, body_pose=bp,
                             transl=transl).vertices[0]
        )
        contact_verts = verts[self.cont_human_bool]
        if contact_verts.shape[0] == 0:
            contact_verts = verts  # fallback: all verts
            print("[_get_init_human_contact_positions] cont_human_bool empty — using all verts")
        return contact_verts
    
    def _refine_object_contacts_with_init_normals(
        self,
        cont_obj_bool: torch.Tensor,
        normal_dot_thresh: float = -0.3,
    ) -> torch.Tensor:
        """
        Filter object contact points by normal compatibility with the nearest
        human contact vertex.
 
        Two surfaces in contact should have normals pointing roughly toward
        each other (opposing directions). The dot product of their normals
        should be negative — more negative means more directly facing.
 
        For each candidate object contact point:
          1. Find the nearest human contact vertex (by position)
          2. Compute the dot product of the object normal with that vertex's normal
          3. Keep the point only if dot <= normal_dot_thresh (default -0.3)
 
        This eliminates object points on the wrong side of the object — e.g.
        the back of a chair when the person is sitting on the front.
 
        Falls back to the threshold-only mask if all points are filtered out.
        """
        if cont_obj_bool.sum() == 0:
            return cont_obj_bool
 
        human_contact_normals = self._get_init_human_contact_normals()
        human_contact_positions = self._get_init_human_contact_positions()
        obj_candidate_normals = self.target_obj_nrm[cont_obj_bool]
        obj_candidate_positions = self.target_obj_pts[cont_obj_bool]
        obj_candidate_normals = torch.nn.functional.normalize(obj_candidate_normals, dim=-1, eps=1e-8)
 
        if human_contact_normals.shape[0] == 0 or obj_candidate_normals.shape[0] == 0:
            print("[_refine_object_contacts_with_init_normals] empty normals — skipping normal filter")
            return cont_obj_bool
 
        # For each object candidate, find the nearest human contact vertex
        # dists: [N_obj, N_human] pairwise distances
        dists = torch.cdist(obj_candidate_positions.unsqueeze(0),
                            human_contact_positions.unsqueeze(0)).squeeze(0)  # [N_obj, N_human]
        nearest_human_idx = dists.argmin(dim=1)  # [N_obj]
 
        # Dot product of each object normal with its nearest human normal
        nearest_human_normals = human_contact_normals[nearest_human_idx]  # [N_obj, 3]
        dots = (obj_candidate_normals * nearest_human_normals).sum(dim=1)  # [N_obj]
 
        # Keep points where normals face each other (dot <= threshold, i.e. negative)
        keep_local = (dots <= normal_dot_thresh)
 
        refined = torch.zeros_like(cont_obj_bool, dtype=torch.bool)
        refined_idx = torch.where(cont_obj_bool)[0][keep_local]
        refined[refined_idx] = True
 
        if refined.sum() == 0:
            print(
                f"[_refine_object_contacts_with_init_normals] no object contacts survived "
                f"normal_dot_thresh={normal_dot_thresh:.3f} — fallback to threshold-only mask"
            )
            return cont_obj_bool
 
        print(
            f"[_refine_object_contacts_with_init_normals] kept "
            f"{int(refined.sum())}/{int(cont_obj_bool.sum())} object contact pts "
            f"after init-pose normal filtering (dot <= {normal_dot_thresh:.3f})"
        )
        return refined

    def _get_init_human_contact_normals(self) -> torch.Tensor:
        go = self.params_init["global_orient"]
        bp = self.params_init["body_pose"]

        if self.pose_rep == "rot6d":
            go = rotmat_to_aa(rot6d_to_rotmat(go)).reshape(1, 3)
            bp = rotmat_to_aa(rot6d_to_rotmat(bp)).reshape(1, 63)

        betas = self.params_init.get("betas", torch.zeros(1, 10, device=self.device))
        transl = self.params_init.get("transl", torch.zeros(1, 3, device=self.device))

        verts = self._to_scene_coords(
            self.smplx_model(betas=betas, global_orient=go, body_pose=bp,
                             transl=self.params_init["transl"]).vertices[0]
        )
        normals = self._compute_smplx_vertex_normals(verts)

        human_contact_normals = normals[self.cont_human_bool]
        if human_contact_normals.shape[0] == 0:
            human_contact_normals = normals
            print("[_get_init_human_contact_normals] cont_human_bool empty — using all human normals")
        return human_contact_normals
    # ── Main optimisation loop ────────────────────────────────────────────────

    def optimize_human_pose(
        self,
        target_object_contacts: np.ndarray,
        target_object_points: np.ndarray,
        target_object_normals: np.ndarray,
        action_verb: str,
        action_orientation_angle,
        body_part: str,
        human_fitting_output_dir: Path,
        floor_points: np.ndarray,
        n_iter: int = 300,
        # n_iter: int = 500,
        # n_iter: int = 1000,
        contact_threshold: float = 0.5,
        target_object: str = "",
        object_key: Optional[str] = None,
        smplx_contact_scores: Optional[np.ndarray] = None,
        scene_points: Optional[np.ndarray] = None,
        scene_normals: Optional[np.ndarray] = None,
        constants_path: Optional["Path"] = None,
        contact_init_point: Optional[np.ndarray] = None,
        max_scene_pts_pene_cal: float = 8192,
        feet_on_ground: bool = False,   # pin foot verts to floor height during optimisation
        stage_dir: Optional["Path"] = None,  # <stage_dir> — auto-loads scene/floor/ cache
        walkable_pts: Optional[np.ndarray] = None,  # [M,3]  override auto-loaded walkable
        floor_normal: Optional[np.ndarray] = None,  # [3]    override auto-loaded plane normal
        floor_d: Optional[float] = None,            # float  override auto-loaded plane d
        normal_dot_thresh: float = -0.6,
    ):  
        # ── Auto-load floor data from Stage 2.7 cache if stage_dir given ─────
        # Callers normally pass only stage_dir; the floor plane + walkable
        # points are loaded from <stage_dir>/scene/floor/ automatically.
        # Explicit floor_normal / floor_d / walkable_pts override the loaded
        # values (useful for testing or custom floor overrides).
        
        from world_align import load_T, is_identity, apply_T_points, apply_T_plane, apply_T_normals
        T_s2w = load_T(stage_dir / "scene" / "world_align")
        if is_identity(T_s2w):
            print("  [world-align] no transform found — fitting in scene frame")
        
            
        if stage_dir is not None:
            auto_normal, auto_d, auto_walkable = self.load_floor_data(stage_dir)
            if floor_normal is None:  floor_normal = auto_normal
            if floor_d is None:       floor_d      = auto_d
            if walkable_pts is None:  walkable_pts = auto_walkable
        
        print(f"[optimize_human_pose] Transforming data from scene space to world space using T_s2w:")
        walkable_pts   = apply_T_points(T_s2w, walkable_pts)
        scene_points   = apply_T_points(T_s2w, scene_points)
        floor_points   = apply_T_points(T_s2w, floor_points)
        target_object_points   = apply_T_points(T_s2w, target_object_points)
        
        # normals
        target_object_normals   = apply_T_normals(T_s2w, target_object_normals)
        scene_normals   = apply_T_normals(T_s2w, scene_normals)
        

        # ── Store floor plane as tensors for per-vertex signed-distance loss ─
        # Using the plane equation n·p + d = 0 gives correct penetration depth
        # for tilted floors, unlike a scalar floor_height (which assumes the
        # floor is a horizontal Y-plane).
        if floor_normal is not None and floor_d is not None:
            
            floor_normal, floor_d = apply_T_plane(T_s2w, floor_normal, floor_d)
            
            self.floor_normal_t = torch.tensor(
                np.asarray(floor_normal, dtype=np.float32),
                device=self.device)
            self.floor_d_t = torch.tensor(float(floor_d),
                                           dtype=torch.float32, device=self.device)
            print(f"[optimize_human_pose] floor plane: normal={np.asarray(floor_normal).round(3)}  "
                  f"d={floor_d:.4f}  (used for penetration + grounding losses)")
        else:
            self.floor_normal_t = None
            self.floor_d_t = None

        self.generate_template_human_mesh()
        self.set_scene_scale(
            scene_points if scene_points is not None else floor_points,
            constants_path,
        )
        body_params = self.initialize_human_pose(
            body_part=body_part,
            action=action_verb,
            target_object=target_object,
            target_object_points=target_object_points,
            action_orientation_angle=action_orientation_angle,
            floor_points=floor_points,
            output_path=str(human_fitting_output_dir),
            object_key=object_key,
            contact_init_point=contact_init_point,
            floor_normal=floor_normal,
            floor_d=floor_d,
        )

        # Foot vertex mask — built after initialize_human_pose so self.floor_height is set.
        # When feet_on_ground=True, foot verts are pinned to the floor in compute_losses.
        # When False the mask is empty so foot_grounding_loss is always zero.
        if feet_on_ground:
            self.foot_vert_mask = self._get_both_feet_mask().bool()
            print(f"[optimize_human_pose] feet_on_ground=True  "
                  f"({int(self.foot_vert_mask.sum())} foot verts will be pinned to floor)")
        else:
            self.foot_vert_mask = torch.zeros(10475, dtype=torch.bool, device=self.device)

        # Walkable floor XZ — used for foot placement loss when feet_on_ground=True.
        # Pulls foot verts toward the nearest walkable point in XZ so they land
        # on the actual floor surface rather than floating over furniture.
        
        
        
        if feet_on_ground and walkable_pts is not None and len(walkable_pts) > 0:
            wk_xz = walkable_pts[:, [0, 2]].astype(np.float32)
            self.walkable_pts_xz = torch.tensor(wk_xz, device=self.device)
            print(f"[optimize_human_pose] walkable_pts loaded: "
                  f"{len(walkable_pts):,} pts for foot placement loss")
        else:
            self.walkable_pts_xz = None
        # if feet_on_ground and walkable_pts is not None and len(walkable_pts) > 0:
        #     wk_xz = walkable_pts[:, [0, 2]].astype(np.float32)
        #     MAX_WK = 8192
        #     if len(wk_xz) > MAX_WK:
        #         sel = np.random.default_rng(0).choice(len(wk_xz), MAX_WK, replace=False)
        #         wk_xz = wk_xz[sel]
        #     self.walkable_pts_xz = torch.tensor(wk_xz, device=self.device)
        #     print(f"[optimize_human_pose] walkable_pts loaded: "
        #           f"{len(walkable_pts):,} pts (using {len(wk_xz):,}) for foot placement loss")
        # else:
        #     self.walkable_pts_xz = None
        
        
        
        
        
        

        def to_param(k, v):
            if self.pose_rep == "rot6d" and k not in ("transl", "betas"):
                v = rotmat_to_rot6d(aa_to_rotmat(v.reshape(-1, 3)))
            return nn.Parameter(v)

        params = nn.ParameterDict({k: to_param(k, v) for k, v in body_params.items()})
        params["betas"].requires_grad         = False
        params["global_orient"].requires_grad = True
        params["body_pose"].requires_grad     = True
        params["transl"].requires_grad        = True

        self.params_init = {k: v.detach().clone().cuda() for k, v in params.items()}

        # Human contact mask: use InteractVLM per-vertex SMPL-X scores when
        # available, otherwise fall back to the static body-segment heuristic.
        if smplx_contact_scores is not None:
            scores = torch.tensor(
                smplx_contact_scores.flatten(), dtype=torch.float32, device=self.device
            )
            # Normalise to [0, 1]
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            self.cont_human_conf = scores
            print(f"[optimize_human_pose] Using InteractVLM SMPL-X contact scores  "
                  f"(n_verts={len(scores)}, active>{contact_threshold}: "
                  f"{int((scores >= contact_threshold).sum())})")
        else:
            self.cont_human_conf = self.get_static_human_contacts(body_part)
            print(f"[optimize_human_pose] Using static heuristic contacts for body_part='{body_part}'")
        self.cont_human_bool = (self.cont_human_conf >= contact_threshold).to(self.device)
        if self.cont_human_bool.sum() == 0:
            # No vertices above threshold — use all vertices as fallback
            self.cont_human_bool = torch.ones(self.cont_human_conf.shape[0],
                                              dtype=torch.bool, device=self.device)
            print(f"[optimize_human_pose] cont_human_bool empty at threshold {contact_threshold} "
                  f"— using all human vertices as fallback")

        
        # # ── Cap object cloud size to bound cdist memory in compute_losses ────
        # MAX_OBJ = 16384
        # if len(target_object_points) > MAX_OBJ:
        #     sel = np.random.default_rng(1).choice(len(target_object_points), MAX_OBJ, replace=False)
        #     target_object_points   = target_object_points[sel]
        #     target_object_normals  = target_object_normals[sel]
        #     target_object_contacts = target_object_contacts[sel]
        #     print(f"[optimize_human_pose] Subsampled object cloud → {MAX_OBJ:,} pts")
            
            
            
        # target_object_contacts are oafford scores transferred from the SAM3D
        # mesh onto MoGe obj_pts via nearest-neighbour — already in [0, 1] range.
        toc_raw = torch.tensor(target_object_contacts, device=self.device).float()
        toc = (toc_raw - toc_raw.min()) / (toc_raw.max() - toc_raw.min() + 1e-8)
        self.target_obj_contacts = toc
        self.target_obj_pts      = torch.tensor(target_object_points,  device=self.device).float()
        self.target_obj_nrm      = torch.tensor(target_object_normals, device=self.device).float()

        # Build object contact mask — use threshold first, fall back to top-20%
        cont_obj_bool = (toc >= contact_threshold)
        if cont_obj_bool.sum() == 0:
            k = max(1, int(0.20 * len(toc)))
            topk_idx = toc.topk(k).indices
            cont_obj_bool = torch.zeros_like(toc, dtype=torch.bool)
            cont_obj_bool[topk_idx] = True
            print(f"[optimize_human_pose] cont_obj_bool empty at threshold {contact_threshold} "
                  f"— using top-{k} ({20}%) object points instead")
        
        # cont_obj_bool = self._refine_object_contacts_with_init_normals(
        #     cont_obj_bool,
        #     normal_dot_thresh=normal_dot_thresh,
        # )
        
        self.cont_obj_bool = cont_obj_bool
        


        cont_obj_bool_vis = cont_obj_bool.detach().cpu().numpy()
        self.visualize_contact(
        target_object_points[cont_obj_bool_vis], 
        np.ones(len(target_object_points[cont_obj_bool_vis]), dtype=np.float32),
        human_fitting_output_dir /"contacts" / "filtered_object_afford_points.ply")
        
        
        
        
        # ── Scene points for scene-wide penetration loss ─────────────────
        # Build a bounding box around the target object expanded by human
        # max-stretch radius (~1 m).  Only scene points inside this box are
        # used for penetration — avoids paying cdist on the whole scene and
        # focuses the loss on geometry the body can actually reach.
        if scene_points is not None and scene_normals is not None:
            sp = scene_points.reshape(-1, 3) if scene_points.ndim > 2 else scene_points
            sn = scene_normals.reshape(-1, 3) if scene_normals.ndim > 2 else scene_normals
 
            # Human max stretch radius in scene (MoGe) units.
            # ~1.0 m arm span from body centre → convert via metres_per_moge_unit.
            human_reach_m  = 1.0   # metres
            reach_scene    = human_reach_m / max(self.metres_per_moge_unit, 1e-6)
 
            # Target object bounding box (axis-aligned) expanded by reach
            obj_min = target_object_points.min(axis=0)
            obj_max = target_object_points.max(axis=0)
            bbox_min = obj_min - reach_scene
            bbox_max = obj_max + reach_scene
 
            # Clip scene to the bounding box
            inside = np.all((sp >= bbox_min) & (sp <= bbox_max), axis=1)
            sp_clip = sp[inside]
            sn_clip = sn[inside]
 
            print(f"[optimize_human_pose] Scene BBox: "
                  f"min={bbox_min.round(3)}  max={bbox_max.round(3)}  "
                  f"reach={reach_scene:.4f} scene-units ({human_reach_m}m)")
            print(f"[optimize_human_pose] Clipped scene: "
                  f"{int(inside.sum()):,}/{len(sp):,} pts inside bbox")
 
            # Save clipped scene for debugging
            debug_dir = human_fitting_output_dir / "debug"
            debug_dir.mkdir(parents=True, exist_ok=True)
            if len(sp_clip) > 0:
                self.visualize_contact(
                    sp_clip,
                    np.ones(len(sp_clip), dtype=np.float32),
                    debug_dir / "scene_bbox_clipped.ply",
                )
                # Also save the bbox itself as a JSON for reference
                import json as _json
                bbox_info = {
                    "obj_min": obj_min.tolist(),
                    "obj_max": obj_max.tolist(),
                    "bbox_min": bbox_min.tolist(),
                    "bbox_max": bbox_max.tolist(),
                    "human_reach_m": human_reach_m,
                    "reach_scene_units": round(float(reach_scene), 6),
                    "n_scene_total": len(sp),
                    "n_scene_clipped": len(sp_clip),
                }
                with open(debug_dir / "scene_bbox_info.json", "w") as f:
                    _json.dump(bbox_info, f, indent=2)
                print(f"[optimize_human_pose] Debug saved → {debug_dir}")
 
            # Subsample for tractability if still large
            # max_scene_pts_pene_cal = 8192
            if len(sp_clip) > max_scene_pts_pene_cal:
                idx_sub = np.random.default_rng(42).choice(
                    len(sp_clip), max_scene_pts_pene_cal, replace=False)
                sp_clip = sp_clip[idx_sub]
                sn_clip = sn_clip[idx_sub]
                print(f"[optimize_human_pose] Subsampled clipped scene: "
                      f"{max_scene_pts_pene_cal:,} pts")
                
                self.visualize_contact(
                    sp_clip,
                    np.ones(len(sp_clip), dtype=np.float32),
                    debug_dir / "scene_bbox_clipped_subsampled.ply",
                )
 
            if len(sp_clip) > 0:
                self.scene_pts = torch.tensor(sp_clip, device=self.device).float()
                self.scene_nrm = torch.tensor(sn_clip, device=self.device).float()
                print(f"[optimize_human_pose] Scene penetration: "
                      f"{self.scene_pts.shape[0]:,} pts loaded")
            else:
                self.scene_pts = None
                self.scene_nrm = None
                print(f"[optimize_human_pose] Scene penetration: "
                      f"no scene pts inside bbox — disabled")
        else:
            self.scene_pts = None
            self.scene_nrm = None
            print(f"[optimize_human_pose] Scene penetration: disabled (no scene_normals)")
            
            
            

        self.visualize_human_pose(
            self.params_init, self.cont_human_conf,
            human_fitting_output_dir / "initial_human_pose.ply", threshold=contact_threshold
        )


        self.initialize_optimizer(params)
        
        # def scale_pitch_roll_grad(grad):
        #     grad[:, [0, 2]] *= 0.01  # Reduce X/Z grad by 100x; Y untouched
        #     return grad
        # params['global_orient'].register_hook(scale_pitch_roll_grad)
        

        weights = {
            "contact_loss":           1.0,
            "penetration_loss":       0.8,
            "scene_penetration_loss": 1,
            "floor_penetration_loss": 0.8,
            # "floor_penetration_loss": 1.0,
            "foot_grounding_loss":    5.0 if self.foot_vert_mask.any() else 0.0,
            # "foot_grounding_loss":    1.0 if self.foot_vert_mask.any() else 0.0,
            "foot_walkable_loss":     0.5 if (self.foot_vert_mask.any()
                                              and self.walkable_pts_xz is not None) else 0.0,
            "orient_tilt_reg":        2.0,   # keep pitch/roll near GVHMR init
        }
        if self.use_dposer:
            weights["dposer_loss"] = 0.1
            # weights["dposer_loss"] = 0.01
            weights["shape_loss"]  = 0.001

        prev_loss = 1e10
        pbar      = tqdm(range(n_iter))
        for idx in pbar:
            ld = self.compute_losses(params, idx, n_iter)
            assert set(ld) == set(weights), f"Key mismatch: {set(ld)} vs {set(weights)}"

            loss = sum(ld[k] * weights[k] for k in weights)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            diff = prev_loss - loss.item()
            pbar.set_description(
                f"total={loss.item():.4f} diff={diff*1e4:.2f}e-4 "
                + " ".join(f"{k}={v.item():.4f}" for k, v in ld.items())
            )
            if abs(diff) < 1e-6:
                print(f"\n[optimize_human_pose] Early stop at iter {idx}.")
                break
            prev_loss = loss.item()

        print(f"[optimize_human_pose] Done. Final loss: {loss.item():.6f}")
        self.visualize_human_pose(
            params, self.cont_human_conf,
            human_fitting_output_dir / "optimized_human_pose.ply", threshold=contact_threshold
        )
        self._save_pose_npz(params, human_fitting_output_dir)
    # ── Loss functions ────────────────────────────────────────────────────────

    def compute_losses(self, params: nn.ParameterDict, iteration=0, total_iters=1000) -> dict:
        go = params["global_orient"]
        bp = params["body_pose"]
        if self.pose_rep == "rot6d":
            go = rotmat_to_aa(rot6d_to_rotmat(go)).reshape(1, 3)
            bp = rotmat_to_aa(rot6d_to_rotmat(bp)).reshape(1, 63)

        betas = params.get("betas", torch.zeros(1, 10, device=self.device))
        verts = self._to_scene_coords(
            self.smplx_model(betas=betas, global_orient=go, body_pose=bp,
                             transl=params["transl"]).vertices[0]
        )

        # Bidirectional chamfer contact loss
        hc  = verts[self.cont_human_bool]
        oc  = self.target_obj_pts[self.cont_obj_bool]
        if hc.shape[0] == 0 or oc.shape[0] == 0:
            # Safety fallback: use all human verts / all object pts
            hc = verts if hc.shape[0] == 0 else hc
            oc = self.target_obj_pts if oc.shape[0] == 0 else oc
            print(f"[compute_losses] WARNING: empty contact mask — using all verts as fallback")
        d   = torch.cdist(hc, oc)
        c_loss = d.min(1).values.mean() + d.min(0).values.mean()

        # Object penetration loss (non-contact verts)
        nc       = verts[~self.cont_human_bool]
        d2       = torch.cdist(nc, self.target_obj_pts)
        min_d, idx = d2.min(1)
        sign     = ((nc - self.target_obj_pts[idx]) * self.target_obj_nrm[idx]).sum(-1)
        pen_loss = min_d[sign < 0].mean() if (sign < 0).any() else torch.tensor(0., device=self.device)
        
        # Scene penetration loss — penalise body vertices that penetrate ANY
        # scene geometry (walls, furniture, etc.), not just the target object.
        # self.scene_pts / self.scene_nrm are set in optimize_human_pose /
        # optimize_human_pose_floor; if absent, this term is zero.
        if self.scene_pts is not None and self.scene_nrm is not None and self.scene_pts.shape[0] > 0:
            d_scene       = torch.cdist(nc, self.scene_pts)
            min_ds, idx_s = d_scene.min(1)
            sign_s        = ((nc - self.scene_pts[idx_s]) * self.scene_nrm[idx_s]).sum(-1)
            scene_pen_loss     = min_ds[sign_s < 0].mean() if (sign_s < 0).any() else torch.tensor(0., device=self.device)
        else:
            scene_pen_loss = torch.tensor(0., device=self.device)
        

        # ── Floor penetration + foot grounding via floor plane ───────────────
        # Use signed distance to the fitted floor plane: signed_d = n·p + d
        # In scene space (Y-down), normal[1] > 0, so:
        #   signed_d < 0  : above the floor (upright space)  — OK
        #   signed_d > 0  : below/through the floor          — penetration
        # This is exact for tilted floors, unlike the old (verts.y - floor_h).
        if self.floor_normal_t is not None and self.floor_d_t is not None:
            signed_d = verts @ self.floor_normal_t + self.floor_d_t     # [V]

            # Floor penetration: any vertex with signed_d > 0 has sunk below
            # the plane. Penalty is the mean depth of those penetrating verts.
            below   = signed_d
            fp_loss = below[below > 0].mean() if (below > 0).any() else torch.tensor(0., device=self.device)

            # Foot grounding: pull foot verts onto the plane (signed_d ≈ 0).
            # Uses absolute distance so feet are attracted from both sides.
            if self.foot_vert_mask.any():
                foot_signed_d = signed_d[self.foot_vert_mask]
                fg_loss = foot_signed_d.abs().mean()
            else:
                fg_loss = torch.tensor(0., device=self.device)
        else:
            # Fallback to scalar floor_height (legacy behaviour)
            above   = verts[:, 1] - self.floor_height
            fp_loss = above[above > 0].mean() if (above > 0).any() else torch.tensor(0., device=self.device)
            if self.foot_vert_mask.any():
                foot_y  = verts[self.foot_vert_mask, 1]
                fg_loss = (foot_y - self.floor_height).abs().mean()
            else:
                fg_loss = torch.tensor(0., device=self.device)

        # Foot walkable loss — pulls foot verts toward the nearest walkable point
        # in XZ so they land on the actual floor surface, not over furniture.
        # Only active when feet_on_ground=True and walkable_pts are available.
        if self.foot_vert_mask.any() and self.walkable_pts_xz is not None:
            foot_xz  = verts[self.foot_vert_mask][:, [0, 2]]    # [Nfoot, 2]
            d_wk     = torch.cdist(foot_xz, self.walkable_pts_xz)  # [Nfoot, M]
            fw_loss  = d_wk.min(1).values.mean()
        else:
            fw_loss = torch.tensor(0., device=self.device)

        ld = {
            "contact_loss":           c_loss,
            "penetration_loss":       pen_loss,
            "scene_penetration_loss": scene_pen_loss,
            "floor_penetration_loss": fp_loss,
            "foot_grounding_loss":    fg_loss,
            "foot_walkable_loss":     fw_loss,
            "orient_tilt_reg":        self._orient_tilt_reg(params),
        }

        if self.use_dposer:
            t = self.dposer_x.sample_t(iteration, total_iters)
            ld["dposer_loss"] = self.dposer_x.prior_loss(bp, betas, t)
            ld["shape_loss"]  = torch.sum(betas ** 2)

        return ld
    
    
    def _orient_tilt_reg(self, params: nn.ParameterDict) -> torch.Tensor:
        """
        Regularise global_orient's pitch (X) and roll (Z) toward the initial
        values from GVHMR, while leaving yaw (Y) free.
 
        Converts both current and initial global_orient to rotation matrices,
        extracts the pitch and roll via a YXZ decomposition, and penalises
        the difference. This is exact for any angle range (unlike the
        axis-angle component approximation which breaks for large rotations).
        """
        go_curr = params["global_orient"]           # [1, 3] axis-angle
        go_init = self.params_init["global_orient"]  # [1, 3] axis-angle
 
        if self.pose_rep == "rot6d":
            go_curr_aa = rotmat_to_aa(rot6d_to_rotmat(go_curr)).reshape(3)
            go_init_aa = rotmat_to_aa(rot6d_to_rotmat(go_init)).reshape(3)
        else:
            go_curr_aa = go_curr.reshape(3)
            go_init_aa = go_init.detach().reshape(3)
 
        # Convert axis-angle → rotation matrix (differentiable via PyTorch)
        def aa_to_rotmat(aa):
            """Axis-angle [3] → rotation matrix [3, 3] (Rodrigues)."""
            angle = aa.norm() + 1e-8
            axis  = aa / angle
            K = torch.tensor([[0, -axis[2], axis[1]],
                              [axis[2], 0, -axis[0]],
                              [-axis[1], axis[0], 0]],
                             device=aa.device, dtype=aa.dtype)
            R = (torch.eye(3, device=aa.device)
                 + torch.sin(angle) * K
                 + (1 - torch.cos(angle)) * (K @ K))
            return R
 
        R_curr = aa_to_rotmat(go_curr_aa)
        R_init = aa_to_rotmat(go_init_aa)
 
        # Relative rotation: how much did the orient change?
        R_delta = R_curr @ R_init.T   # [3, 3]
 
        # Extract pitch (X) and roll (Z) from the delta rotation.
        # For a YXZ decomposition of R_delta:
        #   pitch ≈ asin(-R_delta[1, 2])
        #   roll  ≈ atan2(R_delta[0, 2], R_delta[2, 2])
        # We don't need the actual angles — we can penalise the matrix
        # elements that should be zero/one if there's no pitch/roll change.
        #
        # If R_delta = identity (no change), then:
        #   R_delta[1,0] = 0, R_delta[1,2] = 0  (no pitch)
        #   R_delta[0,1] = 0, R_delta[2,1] = 0  (no roll)
        #
        # Penalising these off-diagonal elements constrains pitch and roll
        # while yaw (rotation around Y) only affects R_delta[0,0], [0,2],
        # [2,0], [2,2] — which we don't penalise.
        tilt_loss = (R_delta[1, 0] ** 2 + R_delta[1, 2] ** 2 +
                     R_delta[0, 1] ** 2 + R_delta[2, 1] ** 2)
 
        return tilt_loss

    def _get_both_feet_mask(self) -> torch.Tensor:
        """Return a vertex confidence mask covering both feet (L_Leg + R_Leg)."""
        import json
        mask = torch.zeros(10475, device=self.device)
        for part in ("L_Leg", "R_Leg"):
            try:
                with open(f"enact/data/body_segments/{part}.json") as f:
                    verts = list(set(json.load(f)["verts_ind"]))
                mask[verts] = 1.0
            except FileNotFoundError:
                print(f"[_get_both_feet_mask] {part}.json not found — skipped.")
        print(f"[_get_both_feet_mask] {int(mask.sum())} foot vertices.")
        return mask