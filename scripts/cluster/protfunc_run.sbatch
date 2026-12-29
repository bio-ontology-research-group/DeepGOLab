#!/bin/bash
# Run one step of a recipe on a Slurm cluster (written for KAUST IBEX) and bring the predictions
# back through the content-addressed cache.  See docs/recipes.md, "Running on a cluster".
#
#   sbatch --job-name=cafa3_cnn --time=12:00:00 \
#          --export=ALL,RECIPE=recipes/deepgoplus_cafa3.yaml,ONLY=deepgocnn,OUT=runs/cafa3_cnn \
#          scripts/cluster/protfunc_run.sbatch
#
# Required in the environment of the job: PROTFUNC_ROOT (the checkout, with .venv built there) and
# PROTFUNC_DATA (the data root that holds cache/ and resources/).  Both default to the layout the
# README of this directory describes.
#SBATCH --account=pi-hohndor
# No --partition: on IBEX the `gpu` partition may not be named directly; asking for a GPU and a
# time limit routes the job to gpu4 (<= 4 h), gpu24 (<= 24 h) or gpu72 (<= 72 h) by itself.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -eu
: "${PROTFUNC_ROOT:=/ibex/scratch/projects/c2014/protfunc/deepgoplus/repo}"
: "${PROTFUNC_DATA:=/ibex/scratch/projects/c2014/protfunc/deepgoplus/data}"
: "${ONLY:=}"
export PROTFUNC_DATA
export TMPDIR="${TMPDIR:-$PROTFUNC_ROOT/../tmp}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PROTFUNC_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$TMPDIR"
cd "$PROTFUNC_ROOT"
echo "host $(hostname)  job ${SLURM_JOB_ID:-none}  $(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
ARGS=(run "$RECIPE" --out "$OUT")
[ -n "$ONLY" ] && ARGS+=(--only "$ONLY")
# `deepgolab run` exits 1 when a target misses its tolerance; the predictions are written either way
set +e
.venv/bin/python -m deepgolab.cli "${ARGS[@]}"
rc=$?
set -e
echo "deepgolab exit $rc  $(date -Is)"
du -sh "$PROTFUNC_DATA/cache/prediction" 2>/dev/null || true
