#!/bin/bash
# Copy the prediction cache of the cluster jobs back and evaluate a recipe on the workstation WITHOUT training.
# usage: scripts/cluster/deepgose_collect.sh ROOT RECIPE OUT_DIR      (ROOT as in deepgose_run.sbatch, with host prefix)
#   e.g. scripts/cluster/deepgose_collect.sh ibex:/ibex/scratch/projects/c2014/protfunc/deepgose recipes/deepgose_baselines.yaml runs/deepgose
# PROTFUNC_NO_TRAIN=1 makes the runner stop with the name of any neural predictor whose entries are still missing.
set -euo pipefail
ROOT=${1:?remote root, e.g. ibex:/ibex/scratch/projects/c2014/protfunc/deepgose}; RECIPE=${2:?recipe}; OUT=${3:?out dir}
: "${PROTFUNC_DATA:?set PROTFUNC_DATA}"
mkdir -p "$PROTFUNC_DATA/cache/prediction"
rsync -a "$ROOT/data/cache/prediction/" "$PROTFUNC_DATA/cache/prediction/"
PROTFUNC_NO_TRAIN=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} python -c "from deepgolab.cli import main; main()" run "$RECIPE" --out "$OUT"
