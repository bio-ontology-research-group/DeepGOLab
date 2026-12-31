#!/bin/bash
#SBATCH --account=pi-hohndor
#SBATCH --output=logs/%x-%A-%a.out
#SBATCH --time=00:55:00
#SBATCH --mem=32G
set -euo pipefail
export TMPDIR=$PWD/tmp PYTHONPATH=$PWD/python:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
date -Is
hostname
args=()
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then args+=(--trial "$SLURM_ARRAY_TASK_ID"); fi
exec "${PYTHON:-python}" -u -m deepgolab.reproduce "$@" "${args[@]}"
