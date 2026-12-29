#!/bin/bash
#SBATCH --account=pi-hohndor
#SBATCH --job-name=pf-control
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:55:00
#SBATCH --output=logs/%x-%A-%a.out
# Submit from the comparison directory with the generated YAMLs under controls/.
set -euo pipefail
arms=(order keras_adam keras)
arm=${arms[$SLURM_ARRAY_TASK_ID]}
export TMPDIR="$HOME"/tmp/"pf-$SLURM_JOB_ID" PROTFUNC_DATA="$PWD/data" PYTHONPATH="$PWD/python"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" PROTFUNC_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$TMPDIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u - "$arm" <<'PY'
import logging
import sys
import torch
from pathlib import Path
from deepgolab.run import run_recipe

logging.basicConfig(level=logging.INFO)
assert torch.cuda.is_available(), "GPU required"
arm = sys.argv[1]
report = run_recipe(Path("controls") / f"{arm}.yaml", Path("runs") / arm)
assert len(report.targets) == 18 and all(t.obtained is not None for t in report.targets)
print(f"{len(report.targets) - len(report.failed_targets)} of 18 scores within tolerance")
PY
