#!/bin/bash
#SBATCH --partition=freecycle
#SBATCH --requeue
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:09:30
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR=$PWD/tmp PYTHONPATH=$PWD/python:${PYTHONPATH:-}
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=3 POLARS_MAX_THREADS=3
mkdir -p "$TMPDIR"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 >"logs/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun "${PYTHON:-python}" -u -m deepgolab.reproduce "$@" --stage train
date -Is
