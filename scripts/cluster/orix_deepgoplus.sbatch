#!/bin/bash
#SBATCH --job-name=pf-cnn
#SBATCH --partition=batch
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:59:00
#SBATCH --output=logs/%x-%j.out
# Train and export only. Evaluate on CPU using --predictions-from and the saved seed recipe.
set -euo pipefail
export TMPDIR="$HOME/tmp/pf-$SLURM_JOB_ID" PYTHONPATH="$PWD/python" PROTFUNC_DATA="$PWD/data"
export PROTFUNC_THREADS=8 OMP_NUM_THREADS=8 RAYON_NUM_THREADS=8
mkdir -p "$TMPDIR"
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 >"logs/gpu-$SLURM_JOB_ID.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
srun "$PYTHON" -u - "$1" <<'PY'
import logging
import os
import sys
from pathlib import Path

import torch
from deepgolab.recipe import Recipe
from deepgolab.run import run_recipe

logging.basicConfig(level=logging.INFO)
assert torch.cuda.is_available()
seed = int(sys.argv[1])
pilot = os.environ.get("PILOT") == "1"
r = Recipe.load(Path("controls") / f"seed-{seed}.yaml")
if pilot:
    next(p for p in r.predictors if p.id == "deepgocnn").params["trainer"]["epochs"] = 1
# The full recipe is retained in controls for local CPU evaluation.
r.metrics.clear()
r.targets.clear()
out = Path("runs") / ("pilot" if pilot else f"seed-{seed}")
run_recipe(r, out, only=["deepgocnn"])
assert len(list((out / "predictions").glob("deepgocnn__*.npz"))) == 6
PY
