#!/usr/bin/env bash
# SAM 3D Objects environment setup for ENACT.
# Run from anywhere: the script cd's to its own directory first.
set -eo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

# `conda activate` is a shell function; make it available in a non-interactive shell.
eval "$(conda shell.bash hook)"

# Create and activate environment (idempotent: skip if it exists)
if ! conda env list | awk '{print $1}' | grep -qx "sam3d-objects"; then
    conda env create -f environments/default.yml
fi
conda activate sam3d-objects

# for pytorch/cuda dependencies
export PIP_EXTRA_INDEX_URL="https://pypi.ngc.nvidia.com https://download.pytorch.org/whl/cu121"

# install sam3d-objects and core dependencies
pip install -e '.[dev]'
pip install -e '.[p3d]' # pytorch3d dependency on pytorch is broken, this 2-step approach solves it

# for inference
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
pip install -e '.[inference]'

# patch things that aren't yet in official pip packages
./patching/hydra # https://github.com/facebookresearch/hydra/pull/2863

pip install 'huggingface-hub[cli]<1.0'

TAG=hf
hf download \
  --repo-type model \
  --local-dir checkpoints/${TAG}-download \
  --max-workers 1 \
  facebook/sam-3d-objects
mv checkpoints/${TAG}-download/checkpoints checkpoints/${TAG}
rm -rf checkpoints/${TAG}-download