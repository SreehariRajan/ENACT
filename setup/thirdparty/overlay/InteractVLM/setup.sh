#!/usr/bin/env bash
# InteractVLM environment setup for ENACT.
# Run from anywhere: the script cd's to its own directory first.
set -eo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

# `conda activate` is a shell function; make it available in a non-interactive shell.
eval "$(conda shell.bash hook)"

# 1. Create and activate conda environment (idempotent: skip if it exists)
if ! conda env list | awk '{print $1}' | grep -qx "interactvlm"; then
    conda create -n interactvlm python=3.10 -y
fi
conda activate interactvlm

# 2. Install PyTorch with CUDA 12.1
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# # 3. Clone the repository
# git clone https://github.com/saidwivedi/InteractVLM.git
# cd InteractVLM

# 4. Install system dependencies via conda
conda install -c conda-forge gcc=12.2.0 gxx=12.2.0 ffmpeg x264 -y
pip install "numpy<2"
# 5. Install Python dependencies
grep -v "pytorch3d" requirements.txt | pip install -r /dev/stdin
pip install pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt210/download.html

pip install bitsandbytes==0.41.3 --break-system-packages

# 6. Install flash-attn (10-20 mins, compiles from source)
pip install flash-attn --no-build-isolation

# 7. Install DeepSpeed
DS_BUILD_FUSED_ADAM=1 pip install deepspeed==0.15.1

# 8. Set CUDA env vars
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}