#!/bin/bash
#SBATCH --job-name=pf-fri2seqs
#SBATCH --partition=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=40
#SBATCH --mem=224G
#SBATCH --time=00:09:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/python:$PWD/fri2/deps:$PWD/fri2/tools"
export MPLCONFIGDIR="$TMPDIR/mpl" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
if [[ ${1-} != --check ]]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu-$SLURM_JOB_ID.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
fi
pids=()
for aspect in mf cc bp; do
    "$PYTHON" -u -m deepgolab.methods recipes/methods/deepfri2-sequence.yaml train \
        --root fri2 --out fri2/branches/sequence --aspect "$aspect" "$@" \
        > "logs/seqs-$SLURM_JOB_ID-$aspect.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
