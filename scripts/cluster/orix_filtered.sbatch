#!/bin/bash
#SBATCH --job-name=pf-tale
#SBATCH --partition=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:06:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/python" OMP_NUM_THREADS=4
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
mkdir -p "$TMPDIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun "$PYTHON" -u scripts/tale.py "$1" "$2" --recipe recipes/tale/filtered.yaml --data ../protfunc-tale-20261227/data --out filtered --budget "${3:-180}"
