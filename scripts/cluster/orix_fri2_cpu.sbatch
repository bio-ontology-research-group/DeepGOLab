#!/bin/bash
#SBATCH --job-name=pf-fri2-cpu
#SBATCH --partition=cpu-only
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:09:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/python:$PWD/fri2/deps:$PWD/fri2/tools"
export MPLCONFIGDIR="$TMPDIR/mpl" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PROTFUNC_FRI2_DEVICE=cpu
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
out=fri2/branches/sequence
if [[ ${2-} == --pilot ]]; then out="fri2/cpu-pilot-$SLURM_JOB_ID"; fi
lscpu | grep 'Model name'
time srun "$PYTHON" -u -m deepgolab.methods recipes/methods/deepfri2-sequence.yaml train \
    --root fri2 --out "$out" --aspect "$@"
