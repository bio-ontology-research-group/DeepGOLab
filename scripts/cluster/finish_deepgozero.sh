#!/bin/bash
# After the IBEX jobs of the two DeepGOZero recipes have finished: copy the trained predictions back and evaluate.
# usage (from the worktree root, with .venv and PROTFUNC_DATA set):
#     scripts/cluster/finish_deepgozero.sh [/ibex/scratch/projects/c2014/protfunc/deepgozero]
# Writes runs/deepgozero_swissprot/ and runs/deepgozero_swissprot_zeroshot/ (metrics.md, reproduction.md, manifest.json).
# A cache miss aborts (PROTFUNC_NO_TRAIN), so nothing is trained here.
set -uo pipefail
ROOT=${1:-/ibex/scratch/projects/c2014/protfunc/deepgozero}
: "${PROTFUNC_DATA:?set PROTFUNC_DATA}"
export PROTFUNC_NO_TRAIN=1
scripts/cluster/ibex_collect.sh "$ROOT" runs/cluster
for r in deepgozero_swissprot deepgozero_swissprot_zeroshot; do
  .venv/bin/deepgolab run recipes/$r.yaml --out runs/$r   # exit status 1 = some published target missed: expected
done
