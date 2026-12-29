#!/bin/bash
#SBATCH --job-name=pfg-run
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:1   # no --partition: IBEX rejects "gpu" here and routes GPU requests itself
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.log
# Train/predict ONE predictor of a recipe for ONE aspect on an IBEX GPU (docs/recipes.md, "Running on a cluster").
# usage: sbatch [--time=..] [--job-name=..] deepgose_run.sbatch ROOT RECIPE PREDICTOR ASPECT [EPOCHS]
#   ROOT    /ibex/scratch/projects/c2014/protfunc/<area>  (code/, data/, env/, runs/)
#   RECIPE  path relative to ROOT/code
#   EPOCHS  optional: replace `epochs: N` of the recipe (timing test only; changes the cache key, run dir gets -test)
# The score matrices go to the content-addressed cache ROOT/data/cache/prediction/<hash>/, the run directory
# (metrics of this predictor, manifest with the fit history) to ROOT/runs/<recipe>-<predictor>-<aspect>.  Copy the cache
# entries to $PROTFUNC_DATA/cache/prediction/ on the workstation and run the recipe there: it reads them.
set -euo pipefail
ROOT=${1:?root}; RECIPE=${2:?recipe}; PRED=${3:?predictor id}; ASPECT=${4:?aspect}; EPOCHS=${5:-}
export PROTFUNC_DATA=$ROOT/data PYTHONPATH=$ROOT/code/python TMPDIR=$ROOT/tmp OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$ROOT/code"
OUT=$ROOT/runs/$(basename "$RECIPE" .yaml)-$PRED-$ASPECT
if [ -n "$EPOCHS" ]; then
  sed "s/epochs: [0-9]*/epochs: $EPOCHS/" "$RECIPE" > "$TMPDIR/$(basename "$RECIPE" .yaml)-e$EPOCHS.yaml"
  RECIPE=$TMPDIR/$(basename "$RECIPE" .yaml)-e$EPOCHS.yaml; OUT=$OUT-test
fi
mkdir -p "$ROOT/runs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date
# only this aspect and its targets (the recipe is validated first, so a typo fails before any data is touched)
"$ROOT/env/bin/python" - "$RECIPE" "$PRED" "$ASPECT" "$OUT" <<'PY'
import logging, sys
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
from pathlib import Path
from deepgolab.recipe import Recipe
from deepgolab.run import run_recipe
recipe, pred, aspect, out = sys.argv[1:5]
r = Recipe.load(Path(recipe))
r = r.model_copy(update={"aspects": [aspect], "targets": [t for t in r.targets if t.aspect == aspect]})
run_recipe(r, Path(out), only=[pred], force=False, use_cache=True, log=print)  # raises on any failing step
PY
date
