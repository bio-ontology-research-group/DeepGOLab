#!/bin/bash
#SBATCH --job-name=pf-embed2
#SBATCH --partition=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:09:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/fri2/deps" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
srun "$PYTHON" -u fri2/fri2_embed.py fri2/fridata "$@"
