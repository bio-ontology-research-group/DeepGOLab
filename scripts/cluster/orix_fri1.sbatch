#!/bin/bash
#SBATCH --job-name=pf-fri1
#SBATCH --partition=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=00:09:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" MPLCONFIGDIR="$PWD/tmp/mpl-$SLURM_JOB_ID"
export PYTHONPATH="$PWD/fri1/env:$PWD/fri1:$PWD/python" TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=1
export TF_GPU_THREAD_MODE=gpu_private TF_GPU_THREAD_COUNT=2
export TF_NUM_INTRAOP_THREADS=6 TF_NUM_INTEROP_THREADS=4 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for dir in "$PWD"/../protfunc-embed/env/lib/python3.12/site-packages/nvidia/*/lib; do
    export LD_LIBRARY_PATH="$dir:${LD_LIBRARY_PATH:-}"
done
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun python3 -u fri1/fri1_train.py fri1 "$@"
