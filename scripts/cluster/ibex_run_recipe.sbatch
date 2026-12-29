#!/bin/bash
#SBATCH --job-name=pf-run
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|v100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.log
# Run one predictor of a recipe for one aspect on a GPU of IBEX (see docs/recipes.md, "Running on a cluster").
# (IBEX refuses an explicit --partition=gpu: --gres=gpu:1 alone routes the job to a GPU node; the constraint keeps
# it off the 11 GB GTX 1080 Ti nodes, whose queue is the same but which are 3-4 times slower)
# usage: sbatch [--time=..] [--job-name=..] ibex_run_recipe.sbatch ROOT RECIPE PREDICTOR ASPECT [EPOCHS]
#   ROOT       /ibex/scratch/projects/c2014/protfunc/<area>  (code/, data/, env/ as set up by ibex_setup_env.sbatch)
#   EPOCHS     optional: replace `epochs: N` of the recipe (timing tests only; the cache key changes with it)
# The trained predictions are written to the content-addressed cache ROOT/data/cache/prediction/ and the run
# directory (metrics of this predictor, manifest with the fit history) to ROOT/runs/<recipe>-<aspect>[-test].
set -euo pipefail
ROOT=${1:?root}; RECIPE=${2:?recipe path relative to ROOT/code}; PRED=${3:?predictor id}; ASPECT=${4:?aspect}; EPOCHS=${5:-}
export PROTFUNC_DATA=$ROOT/data PYTHONPATH=$ROOT/code/python TMPDIR=$ROOT/tmp OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT/code"
OUT=$ROOT/runs/$(basename "$RECIPE" .yaml)-$ASPECT
if [ -n "$EPOCHS" ]; then
  sed "s/epochs: [0-9]*/epochs: $EPOCHS/" "$RECIPE" > "$TMPDIR/$(basename "$RECIPE" .yaml)-e$EPOCHS.yaml"
  RECIPE=$TMPDIR/$(basename "$RECIPE" .yaml)-e$EPOCHS.yaml; OUT=$OUT-test
fi
mkdir -p "$ROOT/runs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date
# exit status 1 only means "a published target was not reached (or was not run)", which is expected here
"$ROOT/env/bin/python" -c "import logging,sys; logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s'); \
from deepgolab.cli import main; main()" run "$RECIPE" --only "$PRED" --aspect "$ASPECT" --out "$OUT" || [ $? -eq 1 ]
date
