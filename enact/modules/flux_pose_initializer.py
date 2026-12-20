#!/usr/bin/env python3
"""
FluxKontextPoseInitializer
==========================
Scene-grounded human pose initialisation for ENACT.

Pipeline
--------
1. Expand the GSAM bounding box (full height, wider width)
2. Crop the scene image around the object
3. Edit the crop with Flux.1-Kontext to synthesise a person interacting
4. Detect 2D whole-body keypoints with ViTPose (MMPose, 133 joints)
5. Fit SMPL-X via DPoserX.fit() → DPoser-X wholebody demo_fit
6. Return body_pose [1, 63] axis-angle, CPU tensor, detached

Dependencies
------------
    pip install diffusers>=0.30 transformers accelerate   # Flux.1-Kontext
    pip install mmpose mmdet                              # ViTPose + RTMDet
    # DPoser-X:
    #   git clone https://github.com/moonbow721/DPoser-X.git  src/DPoser-X
    #   cd src/DPoser-X && python download_models.py body wholebody
"""

from __future__ import annotations

import json
import os
import sys
import unittest.mock
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


sys.path.insert(0, str(Path(__file__).parent.parent.parent / "enact"))

from modules.dposer_x import DPoserX


# ── Compatibility patch: prevent mmpretrain from importing BLIP ───────────────
# mmdet pulls in mmpretrain but we only need its core utils.
sys.modules['mmpretrain.models.multimodal'] = unittest.mock.MagicMock()

# ── Compatibility patch: strip unsupported 'enable_gqa' kwarg from SDPA ──────
_original_sdpa = F.scaled_dot_product_attention

def _patched_sdpa(*args, **kwargs):
    kwargs.pop('enable_gqa', None)
    return _original_sdpa(*args, **kwargs)

F.scaled_dot_product_attention = _patched_sdpa


# ──────────────────────────────────────────────────────────────────────────────
# Optional heavy imports
# ──────────────────────────────────────────────────────────────────────────────

try:
    from diffusers import FluxKontextPipeline, BitsAndBytesConfig as DiffusersBnBConfig
    from transformers import T5EncoderModel, BitsAndBytesConfig as TransformersBnBConfig
    from diffusers.quantizers import PipelineQuantizationConfig
    HAS_FLUX = True
except ImportError:
    HAS_FLUX = False
    print("[FluxKontextPoseInit] diffusers not installed – Flux editing disabled.")

try:
    from mmpose.apis import init_model as init_pose_model, inference_topdown
    from mmdet.apis import init_detector, inference_detector
    from mmpose.structures import merge_data_samples  # noqa: F401 (re-exported for callers)
    from mmdet.utils import register_all_modules as register_all_mmdet_modules
    from mmpose.utils import register_all_modules as register_all_mmpose_modules

    register_all_mmdet_modules(init_default_scope=False)
    register_all_mmpose_modules(init_default_scope=False)

    HAS_MMPOSE = True
except ImportError:
    HAS_MMPOSE = False
    print("[FluxKontextPoseInit] mmpose/mmdet 1.x not installed – ViTPose disabled.")


# ──────────────────────────────────────────────────────────────────────────────
# Default checkpoint paths  (update to your local paths)
# ──────────────────────────────────────────────────────────────────────────────

_VITPOSE_CFG  = "./deps/rtmpose-l_8xb64-270e_coco-wholebody-256x192.py"
_VITPOSE_CKPT = "./deps/rtmpose-l_simcc-coco-wholebody_pt-aic-coco_270e-256x192-6f206314_20230124.pth"
_RTMDET_CFG   = "./deps/rtmdet_m_8xb32-300e_coco.py"
_RTMDET_CKPT  = "./deps/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth"


# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────────────

def expand_bbox(
    bbox_xyxy: Tuple[int, int, int, int],
    image_wh: Tuple[int, int],
    expand_w: float = 0.40,
    keep_full_height: bool = True,
    expand_h: float = 0.10,
) -> Tuple[int, int, int, int]:
    """Expand a bounding box horizontally (and optionally vertically)."""
    W, H = image_wh
    x1, y1, x2, y2 = bbox_xyxy
    bw, bh = x2 - x1, y2 - y1

    x1_new = max(0, int(x1 - bw * expand_w))
    x2_new = min(W, int(x2 + bw * expand_w))

    if keep_full_height:
        y1_new, y2_new = 0, H
    else:
        y1_new = max(0, int(y1 - bh * expand_h))
        y2_new = min(H, int(y2 + bh * expand_h))

    return x1_new, y1_new, x2_new, y2_new


def build_flux_prompt(action_verb: str, body_part: str, target_object: str) -> str:
    """Build a Flux.1-Kontext edit prompt for a given action."""
    verb_map = {
        "sit":   "sitting on",
        "stand": "standing next to",
        "lean":  "leaning against",
        "grab":  "reaching to grab",
        "place": "placing an object onto",
        "walk":  "walking toward",
        "lie":   "lying on",
        "kneel": "kneeling in front of",
    }
    part_map = {
        "gluteus": "with their back straight and weight on their seat",
        "back":    "with their back pressed against the surface",
        "thighs":  "with thighs resting on the surface",
        "L_Hand":  "with left hand making contact",
        "R_Hand":  "with right hand making contact",
        "L_Leg":   "with left foot planted firmly",
        "R_Leg":   "with right foot planted firmly",
        "feet":    "with both feet flat on the ground",
    }
    verb_phrase = verb_map.get(action_verb.lower(), f"{action_verb}ing near")
    part_phrase = part_map.get(body_part, "")

    return (
        f"Add a realistic full-body person {verb_phrase} the {target_object} "
        f"{part_phrase}. "
        f"The person must be fully visible from head to toe. "
        f"Preserve the original background, lighting, and the {target_object} exactly. "
        f"Photorealistic, natural human pose, no distortion."
    )


# ──────────────────────────────────────────────────────────────────────────────
# ViTPose 2D keypoint detector
# ──────────────────────────────────────────────────────────────────────────────

class ViTPoseDetector:
    """RTMDet person detection + ViTPose whole-body keypoint estimation (MMPose 1.x)."""

    def __init__(
        self,
        device: str = "cuda",
        mmpose_root: Optional[str] = None,
        det_config:  str = _RTMDET_CFG,
        det_ckpt:    str = _RTMDET_CKPT,
        pose_config: str = _VITPOSE_CFG,
        pose_ckpt:   str = _VITPOSE_CKPT,
    ):
        if not HAS_MMPOSE:
            raise RuntimeError("Run: pip install mmpose>=1.1.0 mmdet>=3.0.0")

        if mmpose_root:
            sys.path.insert(0, str(mmpose_root))

        from mmengine.registry import DefaultScope

        print("[ViTPoseDetector] Loading RTMDet...")
        with DefaultScope.overwrite_default_scope('mmdet'):
            self.det_model = init_detector(det_config, det_ckpt, device=device)

        print("[ViTPoseDetector] Loading ViTPose wholebody...")
        with DefaultScope.overwrite_default_scope('mmpose'):
            self.pose_model = init_pose_model(pose_config, pose_ckpt, device=device)

        self.device = device
        print("[ViTPoseDetector] Ready (MMPose 1.x Wholebody).")

    def detect(self, image_bgr: np.ndarray, output_dir_vitpose: str) -> Optional[str]:
        """
        Run detection + pose estimation on image_bgr.

        Returns the path to the saved vitpose_keypoints.json, or None if no
        person was detected or pose estimation failed.
        """
        from mmengine.registry import DefaultScope

        with DefaultScope.overwrite_default_scope('mmdet'):
            det_result = inference_detector(self.det_model, image_bgr)

        pred_instances = det_result.pred_instances
        bboxes = pred_instances.bboxes.cpu().numpy()
        scores = pred_instances.scores.cpu().numpy()
        labels = pred_instances.labels.cpu().numpy()

        # Filter for persons (label 0) with confidence > 0.3
        person_indices = np.where((labels == 0) & (scores > 0.3))[0]

        if len(person_indices) == 0:
            print("[ViTPoseDetector] No person detected – using full-image bbox.")
            H, W       = image_bgr.shape[:2]
            best_box   = np.array([0, 0, W, H], dtype=np.float32)
            best_score = 1.0
        else:
            best_idx   = person_indices[np.argmax(scores[person_indices])]
            best_box   = bboxes[best_idx]
            best_score = float(scores[best_idx])

        with DefaultScope.overwrite_default_scope('mmpose'):
            pose_results = inference_topdown(self.pose_model, image_bgr, bboxes=best_box[None, :])

        if not pose_results:
            print("[ViTPoseDetector] Keypoint estimation failed.")
            return None

        pred_pose = pose_results[0].pred_instances
        kpts_xy   = pred_pose.keypoints[0]       # [133, 2]
        kpts_sc   = pred_pose.keypoint_scores[0]  # [133]

        output = [{
            "keypoints": [
                [float(kpts_xy[i, 0]), float(kpts_xy[i, 1]), float(kpts_sc[i])]
                for i in range(len(kpts_xy))
            ],
            "bbox": [
                float(best_box[0]), float(best_box[1]),
                float(best_box[2]), float(best_box[3]),
                best_score,
            ],
        }]

        output_json = os.path.join(output_dir_vitpose, "vitpose_keypoints.json")
        Path(output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w") as fh:
            json.dump(output, fh, indent=2)

        print(f"[ViTPoseDetector] Keypoints → {output_json}")
        return output_json

    def release_gpu(self):
        """Move models to CPU and clear VRAM so DPoser can use it."""
        self.det_model.to('cpu')
        self.pose_model.to('cpu')
        del self.det_model, self.pose_model
        torch.cuda.empty_cache()
        print("[ViTPoseDetector] GPU released.")


# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class FluxKontextPoseInitializer:
    """
    Scene-grounded pose initialiser using Flux.1-Kontext + ViTPose + DPoserX.

    Args
    ----
    dposer_x            : DPoserX instance (shared with GeometricContactFitter)
    device              : 'cuda' | 'cpu'
    use_flux            : set False to skip Flux (raw crop → keypoints)
    skip_flux           : reuse an already-generated flux_generated.jpg from a
                          previous run (skips Steps 1 & 2; ViTPose + DPoserX still run)
    flux_model_id       : HF model id for Flux.1-Kontext
    flux_guidance_scale : Flux guidance scale
    flux_steps          : Flux inference steps
    flux_width / height : Flux output resolution
    mmpose_root         : optional mmpose source path
    det_config / ckpt   : RTMDet detector config + checkpoint
    pose_config / ckpt  : ViTPose wholebody config + checkpoint
    save_intermediates  : write intermediate files (crop, generated image, etc.)
    quantize_4bit       : load Flux transformer + T5 in 4-bit NF4 (saves VRAM)
    """

    def __init__(
        self,
        dposer_x: DPoserX,
        device: str = "cuda",
        use_flux: bool = True,
        skip_flux: bool = False,
        flux_model_id: str = "black-forest-labs/FLUX.1-Kontext-dev",
        flux_guidance_scale: float = 2.5,
        flux_steps: int = 28,
        flux_width: int = 1024,
        flux_height: int = 1024,
        mmpose_root: Optional[str] = None,
        det_config:  str = _RTMDET_CFG,
        det_ckpt:    str = _RTMDET_CKPT,
        pose_config: str = _VITPOSE_CFG,
        pose_ckpt:   str = _VITPOSE_CKPT,
        save_intermediates: bool = True,
        quantize_4bit: bool = True,
    ):
        self.dposer_x            = dposer_x
        self.device              = device
        self.use_flux            = use_flux
        self.skip_flux           = skip_flux
        self.flux_model_id       = flux_model_id
        self.flux_guidance_scale = flux_guidance_scale
        self.flux_steps          = flux_steps
        # self.flux_width          = flux_width
        # self.flux_height         = flux_height
        self.save_intermediates  = save_intermediates
        self.quantize_4bit       = quantize_4bit

        self._flux_pipe: Optional[object] = None  # lazy-loaded

        if HAS_MMPOSE:
            self.vitpose = ViTPoseDetector(
                device=device,
                mmpose_root=mmpose_root,
                det_config=det_config,
                det_ckpt=det_ckpt,
                pose_config=pose_config,
                pose_ckpt=pose_ckpt,
            )
        else:
            self.vitpose = None
            print("[FluxKontextPoseInit] ViTPose unavailable – A-pose fallback.")

    # ── Public API ────────────────────────────────────────────────────────────

    def get_init_pose(
        self,
        scene_image_path: str,
        bbox_xyxy: Tuple[int, int, int, int],
        action_verb: str,
        body_part: str,
        target_object: str,
        output_dir: Path,
    ) -> torch.Tensor:
        """
        scene image + object bbox  →  body_pose [1, 63] CPU tensor, detached.

        Returns zeros (A-pose) at any failure point.
        Caller should:  pose.clone().to(device).requires_grad_(True)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_dir_flux = output_dir / "flux_kontext"
        gen_image_path  = str(output_dir_flux / "flux_generated.jpg")

        if self.skip_flux:
            # ── Steps 1–2 skipped: reuse the previously generated image ──
            print("\n[FluxKontextPoseInit] Steps 1–2 skipped (skip_flux=True) – using existing image.")
            if not os.path.exists(gen_image_path):
                print(f"  ❌ Expected image not found: {gen_image_path}  → A-pose.")
                return torch.zeros(1, 63)
            gen_bgr = cv2.imread(gen_image_path)
            if gen_bgr is None:
                print(f"  ❌ Could not read existing image: {gen_image_path}  → A-pose.")
                return torch.zeros(1, 63)
            print(f"  Loaded: {gen_image_path}")
        else:
            # ── Step 1: crop ──────────────────────────────────────────────
            print(f"\n[FluxKontextPoseInit] Step 1/4 – crop  bbox={bbox_xyxy}")
            try:
                crop_bgr = self._crop(scene_image_path, bbox_xyxy)
            except Exception as e:
                print(f"  crop failed: {e}  → A-pose.")
                return torch.zeros(1, 63)
            if self.save_intermediates:
                output_dir_flux.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output_dir_flux / "flux_crop_input.jpg"), crop_bgr)

            # ── Step 2: Flux edit ─────────────────────────────────────────
            print("[FluxKontextPoseInit] Step 2/4 – Flux edit")
            if self.use_flux and HAS_FLUX:
                prompt = build_flux_prompt(action_verb, body_part, target_object)
                print(f"  prompt: {prompt}")
                try:
                    gen_bgr = self._run_flux(crop_bgr, prompt)
                    if self.save_intermediates:
                        cv2.imwrite(str(output_dir_flux / "flux_generated.jpg"), gen_bgr)
                except Exception as e:
                    print(f"  Flux failed: {e}  → using raw crop.")
                    gen_bgr = crop_bgr
            else:
                print("  Flux disabled – using raw crop.")
                gen_bgr = crop_bgr

            # Free Flux VRAM before ViTPose + DPoser-X
            self.release_flux()

            # Ensure flux_generated.jpg always exists on disk for demo_fit
            if not os.path.exists(gen_image_path):
                output_dir_flux.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(gen_image_path, gen_bgr)

        # Load DPoser prior now that Flux has freed VRAM (or was skipped).
        # The prior is intentionally deferred so Flux and DPoser never
        # compete for the same GPU memory budget.
        self.dposer_x.load_prior_now()

        # Step 3 – ViTPose keypoints
        print("[FluxKontextPoseInit] Step 3/4 – ViTPose keypoints")
        if self.vitpose is None:
            print("  ViTPose unavailable – A-pose.")
            return torch.zeros(1, 63)

        output_dir_vitpose = output_dir / "vitpose"
        kpt_json = str(output_dir_vitpose / "vitpose_keypoints.json")
        try:
            ok = self.vitpose.detect(gen_bgr, output_dir_vitpose)
        except Exception as e:
            print(f"  ViTPose failed: {e}  → A-pose.")
            return torch.zeros(1, 63)

        try:
            self.vitpose.release_gpu()
        except Exception:
            pass

        if ok is None:
            print("  No person detected – A-pose.")
            return torch.zeros(1, 63)

        # Step 4 – DPoserX wholebody mesh recovery
        print("[FluxKontextPoseInit] Step 4/4 – DPoserX wholebody mesh recovery")
        print(f"  --img      {gen_image_path}")
        print(f"  --kpt_path {kpt_json}")
        dposer_out = output_dir / "dposerx_fit"
        try:
            body_pose = self.dposer_x.fit(
                image_path=gen_image_path,
                kpt_json=kpt_json,
                output_dir=str(dposer_out),
            )
        except Exception as e:
            print(f"  DPoserX.fit failed: {e}  → A-pose.")
            body_pose = torch.zeros(1, 63)

        if self.save_intermediates:
            np.save(str(output_dir / "body_pose_init.npy"), body_pose.numpy())

        print(f"[FluxKontextPoseInit] Done.  norm={body_pose.norm():.4f}")
        return body_pose.detach().cpu()

    # ── Flux helpers ──────────────────────────────────────────────────────────

    def _load_flux(self):
        """Lazy-load Flux.1-Kontext pipeline (optionally with 4-bit quantisation)."""
        if self._flux_pipe is not None:
            return

        print(f"[FluxKontextPoseInit] Loading Flux: {self.flux_model_id}")

        if self.quantize_4bit:
            t5_config = TransformersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            transformer_config = DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            pipeline_quant_config = PipelineQuantizationConfig(
                quant_mapping={
                    "text_encoder_2": t5_config,
                    "transformer":    transformer_config,
                }
            )

            # Patch missing set_submodule on older T5EncoderModel versions
            if not hasattr(T5EncoderModel, "set_submodule"):
                def set_submodule(model_instance, target, module):
                    if "." not in target:
                        setattr(model_instance, target, module)
                    else:
                        parent_name, child_name = target.rsplit(".", 1)
                        parent = model_instance.get_submodule(parent_name)
                        setattr(parent, child_name, module)
                T5EncoderModel.set_submodule = set_submodule

            self._flux_pipe = FluxKontextPipeline.from_pretrained(
                self.flux_model_id,
                quantization_config=pipeline_quant_config,
                torch_dtype=torch.bfloat16,
            )
            self._flux_pipe.enable_model_cpu_offload()
        else:
            self._flux_pipe = FluxKontextPipeline.from_pretrained(
                self.flux_model_id,
                torch_dtype=torch.bfloat16,
            )
            self._flux_pipe.to(self.device)

        print("[FluxKontextPoseInit] Flux ready.")

    def _run_flux(self, crop_bgr: np.ndarray, prompt: str, seed: int | None = None) -> np.ndarray:
        from PIL import Image as PILImage
        self._load_flux()
        H0, W0   = crop_bgr.shape[:2]
        crop_pil = PILImage.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

        generator = None
        if seed is not None:
            # cuda generator matches the pipeline execution device; if the
            # cpu-offload path raises a device error, fall back to a cpu generator.
            try:
                generator = torch.Generator(device=self.device).manual_seed(int(seed))
            except Exception:
                generator = torch.Generator().manual_seed(int(seed))

        with torch.no_grad():
            out = self._flux_pipe(
                image=crop_pil, prompt=prompt,
                guidance_scale=self.flux_guidance_scale,
                num_inference_steps=self.flux_steps,
                width=W0, height=H0,
                generator=generator,          # ← added
            )
        gen = out.images[0]
        return cv2.cvtColor(np.array(gen), cv2.COLOR_RGB2BGR)

    def release_flux(self):
        """Delete the Flux pipeline and free VRAM."""
        if self._flux_pipe is not None:
            del self._flux_pipe
            self._flux_pipe = None
            torch.cuda.empty_cache()
            print("[FluxKontextPoseInit] Flux VRAM released.")

    # ── Crop helper ───────────────────────────────────────────────────────────

    def _crop(
        self,
        image_path: str,
        bbox_xyxy: Tuple[int, int, int, int],
        expand_w: float = 0.40,
        keep_full_height: bool = True,
    ) -> np.ndarray:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read: {image_path}")
        H, W = img.shape[:2]
        x1, y1, x2, y2 = expand_bbox(bbox_xyxy, (W, H), expand_w, keep_full_height)
        print(f"  ({x1},{y1})→({x2},{y2}) from {W}×{H}")
        return img.copy()
        # return img[y1:y2, x1:x2].copy()