#!/bin/bash
#SBATCH --job-name=dgz-ref
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
# Reference run of the AUTHORS' deepgozero.py (work/deepgozero, patched in three places: the unused dgl import is
# removed, the broken nn.BatchNorm is nn.LayerNorm as at the time of the preprint, terms.pkl instead of
# terms_zero_10.pkl) on one aspect, to compare its per-epoch validation loss with ours.
# usage: sbatch ibex_ref_deepgozero.sbatch ROOT ASPECT EPOCHS
set -euo pipefail
ROOT=${1:?root}; ASPECT=${2:?aspect}; EPOCHS=${3:?epochs}
cd "$ROOT/ref"
nvidia-smi --query-gpu=name --format=csv,noheader
"$ROOT/env/bin/python" deepgozero_ref.py --data-root data --ont "$ASPECT" --epochs "$EPOCHS" --device cuda:0 2>&1 | tr '\r' '\n' | grep -v "^\[#*-*\]" 
