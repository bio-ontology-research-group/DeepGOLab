#!/bin/bash
# Invoke once from the checkout on the CPU scoring host. No training or job submission.
set -euo pipefail
audit=${1:?directory containing gear and fri2 scoring roots}
remote=${ORIX_RUN:?ORIX run directory with host prefix}
out="$audit/dec29"
mkdir -p "$out"
export TMPDIR="$HOME/tmp" PROTFUNC_NO_TRAIN=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export RSYNC_RSH="ssh -q -o BatchMode=yes -o ConnectTimeout=12"
exec 9>"$out/lock"
flock -n 9 || exit 0
date
# Fetch small outputs only. A successful training record is required before scoring.
rsync -a --include='*/' --include='history.csv' --include='architecture.json' \
    --include='params.json' --include='best.h5' --include='final.h5' \
    --exclude='*' "$remote/fri1/merged-relu-mf/" "$out/fri1/mf/" --mkpath
for a in cc bp; do
    rsync -a --include='model.*' --include='predictions.npz' --include='train-*.json' \
        --exclude='*' "$remote/fri2/branches/sequence/$a/" "$out/sequence/$a/" --mkpath
done
if [[ -s "$out/fri1/mf/final.h5" && ! -s "$out/fri1/done" ]]; then
    dir="$out/fri1/mf"
    (
        export TF_NUM_INTRAOP_THREADS=6 TF_NUM_INTEROP_THREADS=2 OMP_NUM_THREADS=6
        export PYTHONPATH="$audit/../legacy" TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2
        "${TF_PYTHON:?}" -u benchmarks/fri_gearnet.py "${DEEPFRI_REPO:?}" "${FRI_MODELS:?}" \
            "$audit/../GeneOntology.zip" "$dir" --aspects mf --weights "$dir/best.h5"
    )
    .venv/bin/deepgolab method recipes/methods/deepfri-merged-relu.yaml score \
        --aspect mf --root "$audit/gear" --out "$out/fri1"
    cp "$dir/scores.json" "$out/fri1/done"
fi
for a in cc bp; do
    dir="$out/sequence/$a"
    if [[ -s "$dir/predictions.npz" && ! -s "$dir/done" ]]; then
        .venv/bin/python - "$dir" <<'PY'
import hashlib, json, sys
from pathlib import Path
import numpy as np
path = Path(sys.argv[1])
run = json.loads(max(path.glob("train-*.json")).read_text())
meta = json.loads((path / "model.json").read_text())
if not run["completed"] or run["options"].get("pilot") or meta["recipe"] != run["recipe"]:
    raise ValueError("Expected a completed production fit")
if hashlib.sha256((path / "model.pth").read_bytes()).hexdigest() != meta["sha256"]:
    raise ValueError("Incomplete model transfer")
with np.load(path / "predictions.npz") as predictions:
    if json.loads(str(predictions["recipe"])) != meta["recipe"]:
        raise ValueError("Predictions belong to another run")
PY
        .venv/bin/deepgolab method recipes/methods/deepfri2-sequence.yaml score \
            --aspect "$a" --root "$audit/fri2" --out "$out/sequence"
        cp "$dir/scores.json" "$dir/done"
    fi
done
