#!/bin/bash
#SBATCH --job-name=pf-score-tale
#SBATCH --partition=cpu-only
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/python" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
for rule in equation script; do
    dest="audit/retrained-$rule-$SLURM_JOB_ID.json"
    srun "$PYTHON" benchmarks/score_tale.py audit/eval --runs runs --hits audit --no-hit "$rule" "$@" > "$dest.partial"
    mv "$dest.partial" "$dest"
    cat "$dest"
done
