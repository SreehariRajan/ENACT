#!/usr/bin/env python3
"""
Download VLM models from HuggingFace for local inference
Recommended: Qwen3-VL-8B-Instruct for best spatial scene reasoning
"""

import argparse
from pathlib import Path


def download_model(model_name, output_dir="deps"):
    """Download VLM model from HuggingFace"""
    from huggingface_hub import snapshot_download

    # Save directly to deps/ with model name
    model_folder = model_name.split("/")[-1]
    output_path = Path(output_dir) / model_folder
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Downloading VLM: {model_name}")
    print(f"Output: {output_path}")
    print(f"{'='*60}\n")
    print("This will download several GB of data...")
    print("(First time only - cached for future use)\n")

    snapshot_download(
        repo_id=model_name,
        local_dir=str(output_path),
        local_dir_use_symlinks=False
    )

    print(f"\n{'='*60}")
    print(f"✓ Model downloaded: {output_path}")
    print(f"{'='*60}\n")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='Download VLM models for local inference')
    parser.add_argument(
        '--model',
        default='Qwen/Qwen3-VL-8B-Instruct',
        help='Model to download (default: Qwen/Qwen3-VL-8B-Instruct)'
    )
    parser.add_argument(
        '-o', '--output',
        default='deps',
        help='Output directory (default: deps)'
    )

    args = parser.parse_args()

    print("\n" + "="*60)
    print("VLM Model Downloader")
    print("="*60)
    print("\nRecommended models for scene-based spatial reasoning:")
    print("  1. Qwen/Qwen3-VL-8B-Instruct    (8B params, best spatial reasoning)")
    print("  2. moonshotai/Kimi-K2.5          (multimodal, good reasoning)")
    print("  3. llava-hf/llava-1.5-7b-hf      (7B params, lightweight)")
    print()

    download_model(args.model, args.output)

    # Get the final model path
    model_folder = args.model.split("/")[-1]
    final_path = Path(args.output) / model_folder

    print("\nUsage:")
    print(f"  python enact/modules/vlm_action_parser.py \\")
    print(f"      -t 'walk to chair, sit down' \\")
    print(f"      -i scene.jpg \\")
    print(f"      --provider local \\")
    print(f"      --model {final_path} \\")
    print(f"      --device cpu")
    print()
    print("Or use in end-to-end pipeline:")
    print(f"  python enact/scripts/run_end_to_end.py \\")
    print(f"      -i scene.jpg \\")
    print(f"      -t 'walk to chair, sit down' \\")
    print(f"      -o outputs/demo \\")
    print(f"      --vlm-model {final_path} \\")
    print(f"      --device cpu")
    print()


if __name__ == "__main__":
    main()
