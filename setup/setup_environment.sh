#!/bin/bash
# ============================================================
# ENACT — environment setup (conda + pip)
# Run from the repository root:  bash setup/setup_environment.sh
# Third-party repos are fetched into src/ by setup/fetch_thirdparty.sh
# ============================================================

set -e

if [ ! -f "requirements.txt" ]; then
    echo "Error: run this script from the repository root"
    exit 1
fi

# Third-party sources are not redistributed with ENACT; fetch them first.
missing=()
for d in Grounded-Segment-Anything MoGe GVHMR DPoser-X kimodo; do
    [ -d "src/$d" ] || missing+=("$d")
done
if [ ${#missing[@]} -gt 0 ]; then
    echo "Error: missing third-party sources in src/: ${missing[*]}"
    echo "Run:   bash setup/fetch_thirdparty.sh"
    exit 1
fi

ROOT="$(pwd)"

# ── conda environment ─────────────────────────────────────────────────────────
read -p "Create a new conda environment 'enact'? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    conda create -y -n enact python=3.10
    conda activate enact
fi

pip install --upgrade pip

# ── PyTorch ───────────────────────────────────────────────────────────────────
echo "1) CUDA 11.8   2) CUDA 12.1   3) CUDA 12.4   4) CPU   5) macOS (MPS)"
read -p "Enter choice (1-5): " cuda_choice

case $cuda_choice in
    1)
        conda install cuda -c nvidia/label/cuda-11.8.0
        pip install torch==2.4.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        ;;
    2)
        conda install cuda -c nvidia/label/cuda-12.1.0
        pip install torch torchvision torchaudio
        ;;
    3)
        conda install cuda -c nvidia/label/cuda-12.4.0
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
        ;;
    4)
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
    5)
        pip install torch torchvision torchaudio
        ;;
    *)
        pip install torch torchvision torchaudio
        ;;
esac

pip install -r requirements.txt

# ── Grounding DINO + Segment Anything + MoGe ──────────────────────────────────
pip install -e "$ROOT/src/Grounded-Segment-Anything/GroundingDINO" --no-build-isolation
pip install -e "$ROOT/src/Grounded-Segment-Anything/segment_anything" --no-build-isolation
pip install -e "$ROOT/src/MoGe" --no-build-isolation

# ── DPoser-X ──────────────────────────────────────────────────────────────────
(cd "$ROOT/src/DPoser-X" && python download_models.py body wholebody)
pip install ml-collections
pip install pytorch_lightning==2.6.1
pip install torchgeometry==0.1.2

# ── ViTPose / RTMPose stack ───────────────────────────────────────────────────
pip install -U openmim
pip install mmengine
pip install mmcv==2.1.0
pip install "mmdet>=3.0.0"
pip install "mmpose>=1.1.0"
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.3/index.html --no-build-isolation
pip install numpy==1.26.4
pip install pyrender
pip install plyfile

pip install fvcore iopath
export FORCE_CUDA=1
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation

# torchgeometry ships boolean subtractions that newer torch rejects
python - << 'PATCH'
import torchgeometry as tgm
import os
import re

file_path = os.path.join(os.path.dirname(tgm.__file__), 'core/conversions.py')
print(f'Patching: {file_path}')

with open(file_path, 'r') as f:
    content = f.read()

new_content = re.sub(r'\(1\s*-\s*(mask_[a-zA-Z0-9_]+)\)', r'(~\1)', content)
new_content = re.sub(r'1\s*-\s*(mask_[a-zA-Z0-9_]+)', r'~\1', new_content)

if new_content != content:
    with open(file_path, 'w') as f:
        f.write(new_content)
    print('Patch applied.')
else:
    print('Already patched.')
PATCH

pip install -U mmpretrain

# Detector + wholebody pose checkpoints
mim download mmdet  --config rtmdet_m_8xb32-300e_coco                 --dest ./deps
mim download mmpose --config rtmpose-l_8xb64-270e_coco-wholebody-256x192 --dest ./deps

# ── Kimodo (motion infill) ────────────────────────────────────────────────────
pip install -e "$ROOT/src/kimodo" --no-deps
pip install boto3
pip install "peft>=0.18"
pip install scenepic
pip install "av>=16.1.0"
pip install bvhio
# Kimodo weights are gated — run `huggingface-cli login` before first use

# ── GVHMR ─────────────────────────────────────────────────────────────────────
pip install -e "$ROOT/src/GVHMR"
(cd "$ROOT/src/GVHMR" && python downlaod_models.py)
pip install hydra-zen
pip install wis3d
pip install ultralytics==8.2.42
pip install pycolmap
pip install lapx

# ── InteractVLM / SAM3D ───────────────────────────────────────────────────────
# Required. Run after this script finishes — each builds its own conda env, so
# they cannot be sourced from here:
#   bash src/InteractVLM/setup.sh
#   bash src/sam-3d-objects/setup.sh

# ── Rendering / metrics / viewer ──────────────────────────────────────────────
pip install "aitviewer[all]"
pip install rtree
pip install pysdf
pip install viser
pip install open3d
pip install imageio-ffmpeg

# ── SAM checkpoint ────────────────────────────────────────────────────────────
mkdir -p deps
if [ ! -f "deps/sam_vit_h_4b8939.pth" ]; then
    wget -O deps/sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
fi

mkdir -p outputs

# ── verify ────────────────────────────────────────────────────────────────────
python - << 'VERIFY'
import sys
try:
    import torch, torchvision, cv2, numpy, trimesh, matplotlib, PIL
    import transformers, diffusers, supervision
    print("All core packages imported.")
    print(f"PyTorch: {torch.__version__}  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA: {torch.version.cuda}")
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)
VERIFY

echo ""
echo "Setup complete."
