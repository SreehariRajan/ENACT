#!/usr/bin/env python3
"""
Grounded-SAM Wrapper: Text-prompted object segmentation
Wraps src/Grounded-Segment-Anything/ with clean CLI interface
"""

import os
import sys
import argparse
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import time
# Add src paths (only GroundingDINO needed, segment_anything is already installed)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / "src/Grounded-Segment-Anything/GroundingDINO"))

import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util import box_ops
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict
from groundingdino.util.inference import annotate, load_image, predict
from segment_anything import build_sam, SamPredictor
from huggingface_hub import hf_hub_download


def load_grounding_dino(device='cpu', bert_path=None, gdino_checkpoint=None):
    """Load Grounding DINO model from HuggingFace or local path"""
    repo_id = "ShilongLiu/GroundingDINO"
    filename = "groundingdino_swinb_cogcoor.pth"
    config_filename = "GroundingDINO_SwinB.cfg.py"

    cache_config = hf_hub_download(repo_id=repo_id, filename=config_filename)
    args = SLConfig.fromfile(cache_config)

    # Set local BERT path if provided
    if bert_path and Path(bert_path).exists():
        print(f"Using local BERT model from: {bert_path}")
        args.bert_base_uncased_path = str(Path(bert_path).resolve())

    model = build_model(args)
    args.device = device

    # Use local checkpoint if provided, otherwise download
    if gdino_checkpoint and Path(gdino_checkpoint).exists():
        print(f"Using local Grounding DINO checkpoint: {gdino_checkpoint}")
        cache_file = str(Path(gdino_checkpoint).resolve())
    else:
        print("Downloading Grounding DINO checkpoint from HuggingFace...")
        cache_file = hf_hub_download(repo_id=repo_id, filename=filename)

    checkpoint = torch.load(cache_file, map_location='cpu')
    model.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)
    model.eval()
    return model


def overlay_mask(mask, image, color=None):
    """Overlay mask on image with transparency"""
    if color is None:
        color = np.array([30/255, 144/255, 255/255, 0.6])

    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)

    image_pil = Image.fromarray(image).convert("RGBA")
    mask_pil = Image.fromarray((mask_image.cpu().numpy() * 255).astype(np.uint8)).convert("RGBA")

    return np.array(Image.alpha_composite(image_pil, mask_pil))


def main():
    parser = argparse.ArgumentParser(description='Grounded-SAM: Text-prompted object segmentation')
    parser.add_argument('-i', '--image', required=True, help='Input image path')
    parser.add_argument('-t', '--text', required=True, help='Text prompt (e.g., "black chair")')
    parser.add_argument('-o', '--output', required=True, help='Output directory')
    parser.add_argument('--box-threshold', type=float, default=0.3, help='Detection box threshold')
    parser.add_argument('--text-threshold', type=float, default=0.25, help='Text matching threshold')
    parser.add_argument('--sam-checkpoint', default='sam_vit_h_4b8939.pth', help='SAM checkpoint path')
    parser.add_argument('--bert-path', default='deps/bert-base-uncased', help='Local BERT model path (optional)')
    parser.add_argument('--gdino-checkpoint', default='deps/GroundingDINO/groundingdino_swinb_cogcoor.pth', help='Grounding DINO checkpoint path')
    parser.add_argument('--device', default='cuda:0', help='Device (cuda:0, cpu)')

    args = parser.parse_args()

    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create output directory
    image_name = Path(args.image).stem
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Grounded-SAM: Object Segmentation")
    print(f"{'='*60}")
    print(f"Image:       {args.image}")
    print(f"Text prompt: '{args.text}'")
    print(f"Output:      {output_dir}")
    print()

    # Load models
    print("Loading Grounding DINO...")
    gdino = load_grounding_dino(device=device, bert_path=args.bert_path, gdino_checkpoint=args.gdino_checkpoint)
    gdino.to(device)

    print("Loading SAM...")
    sam = build_sam(checkpoint=args.sam_checkpoint)
    sam.to(device)
    sam_predictor = SamPredictor(sam)

    # Load image
    print(f"Loading image...")
    image_source, image_transformed = load_image(args.image)
    H, W = image_source.shape[:2]
    print(f"Image size: {W}x{H}")

    # Save source
    Image.fromarray(image_source).save(output_dir / "source_image.png")

    # Run detection
    run_seconds = 0
    print(f"\nRunning Grounding DINO detection...")
    if device.type == 'cuda': torch.cuda.synchronize()
    _t0 = time.perf_counter()
    boxes, logits, phrases = predict(
        model=gdino,
        image=image_transformed,
        caption=args.text,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        device=device
    )
    if device.type == 'cuda': torch.cuda.synchronize()
    run_seconds += time.perf_counter() - _t0

    if len(boxes) == 0:
        print(f"❌ No objects detected matching '{args.text}'")
        print("Try lowering --box-threshold or --text-threshold")
        return

    print(f"✓ Detected {len(boxes)} objects: {phrases}")

    # Annotate with boxes
    annotated = annotate(image_source=image_source, boxes=boxes, logits=logits, phrases=phrases)
    annotated = annotated[...,::-1]  # BGR to RGB
    Image.fromarray(annotated).save(output_dir / "annotated_boxes.png")

    # Run SAM segmentation  ── RUN (image encoder) ──
    print(f"\nRunning SAM segmentation...")
    if device.type == 'cuda': torch.cuda.synchronize()
    _t0 = time.perf_counter()
    sam_predictor.set_image(image_source)
    if device.type == 'cuda': torch.cuda.synchronize()
    run_seconds += time.perf_counter() - _t0

    boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes) * torch.Tensor([W, H, W, H])
    
    boxes_xyxy_np  = boxes_xyxy.cpu().numpy().astype(int)  # [N, 4]
    np.save(str(output_dir / "boxes_xyxy.npy"), boxes_xyxy_np)
    print(f"✓ Saved boxes_xyxy.npy  ({len(boxes_xyxy_np)} detections)")
    
    transformed_boxes = sam_predictor.transform.apply_boxes_torch(boxes_xyxy, image_source.shape[:2]).to(device)

    # ── RUN (mask decoder) ──
    if device.type == 'cuda': torch.cuda.synchronize()
    _t0 = time.perf_counter()
    masks, _, _ = sam_predictor.predict_torch(
        point_coords=None, point_labels=None,
        boxes=transformed_boxes, multimask_output=False,
    )
    if device.type == 'cuda': torch.cuda.synchronize()
    run_seconds += time.perf_counter() - _t0
    print(f"  [timing] Grounded-SAM (run only): {run_seconds:.2f}s")
    
    import json
    with open(output_dir / "timing_run.json", "w") as f:
        json.dump({"stage": "gsam", "name": "Grounded-SAM",
                   "run_seconds": round(run_seconds, 2)}, f, indent=2)

    print(f"✓ Generated {len(masks)} masks")

    # Save mask with overlay
    mask_overlay = overlay_mask(masks[0][0].cpu(), annotated)
    Image.fromarray(mask_overlay).save(output_dir / "annotated_with_mask.png")

    # Save binary mask (most important output)
    binary_mask = masks[0][0].cpu().numpy()
    mask_image = Image.fromarray(binary_mask)
    mask_image.save(output_dir / "target_object_mask.png")

    print(f"\n{'='*60}")
    print(f"✓ Saved outputs to: {output_dir}")
    print(f"  - source_image.png")
    print(f"  - annotated_boxes.png")
    print(f"  - annotated_with_mask.png")
    print(f"  - target_object_mask.png  ← Main output")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
