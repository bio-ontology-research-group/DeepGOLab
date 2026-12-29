#!/bin/bash
#SBATCH --job-name=pf-fri2fit
#SBATCH --partition=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:09:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/python:$PWD/fri2/deps:$PWD/fri2/tools"
export MPLCONFIGDIR="$TMPDIR/mpl" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
if [[ ${2-} != --check ]]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu-$SLURM_JOB_ID.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
stage=${STAGE:-sequence}
srun "$PYTHON" -u -m deepgolab.methods "recipes/methods/deepfri2-$stage.yaml" train \
    --root fri2 --out "fri2/branches/$stage" --aspect "$@"
