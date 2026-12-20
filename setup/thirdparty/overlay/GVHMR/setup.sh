#!/usr/bin/env bash
# GVHMR install for ENACT. Run from anywhere: cd's to its own directory first.
# Assumes the target conda env is already active.
set -eo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

pip install -e .
python downlaod_models.py
pip install hydra-zen
pip install wis3d
pip install ultralytics==8.2.42
pip install pycolmap
pip install lapx
