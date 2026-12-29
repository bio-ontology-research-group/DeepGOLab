#!/bin/bash
#SBATCH --job-name=pf-dgg
#SBATCH --partition=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=40G
#SBATCH --time=00:09:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/python" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 > "logs/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
run_member() {
    "$PYTHON" -u -m deepgolab.methods recipes/methods/deepgraphgo.yaml train \
        --root dgg --out runs/dgg --member "$1" --aspect "${@:2}"
}
pids=()
aspects=("$1")
if [[ $1 == paired ]]; then
    aspects=(cc bp)
fi
shift
for aspect in "${aspects[@]}"; do
    for member in 1 2 3; do
        run_member "$member" "$aspect" "$@" > "logs/dgg-$SLURM_JOB_ID-$aspect-$member.log" 2>&1 &
        pids+=("$!")
    done
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
