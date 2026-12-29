#!/bin/bash
#SBATCH --job-name=pf-score-pair
#SBATCH --partition=cpu-only
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:12:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp" PYTHONPATH="$PWD/python" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=4
PYTHON=${PYTHON:-/mnt/data/u/hohndor/protfunc-embed/env/bin/python}
key=$1
job=$2
if test -f "runs/$key/result.json"; then
    srun "$PYTHON" benchmarks/score_paired.py . "$key"
    exit
fi
test -f "runs/$key/progress.pt"
# Each segment resumes an epoch boundary. Larger branches may need more
# than two segments. No follow-up without sustained GPU activity.
stage=${3:-0}
if ((stage >= 5)); then echo "Incomplete after five continuations" >&2; exit 1; fi
python3 - "$job" "$key" <<'PY'
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

with open("logs/gpu-" + sys.argv[1] + ".csv") as f:
    rows = list(csv.reader(f))[2:]  # Header and the startup measurement
# Saving the checkpoint can run past the last 30-second boundary. Discard
# only readings timestamped after the last validation batch finished.
end = float((Path("runs") / sys.argv[2] / "compute_end").read_text())
def timestamp(row):
    return datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
rows = [r for r in rows if timestamp(r) <= end]
samples = [int(r[2].strip(" %")) for r in rows]
print("Pilot usage (%)", samples)
if len(samples) < 2 or min(samples) < 75 or len({r[1] for r in rows}) != 1:
    raise SystemExit("GPU utilisation check failed")
PY
next=$(sbatch --parsable -J "pf-resume-$key" --time=00:59:00 scripts/cluster/orix_paired.sbatch "$key" 3200)
echo "$next"
sbatch --dependency=afterok:"$next" --kill-on-invalid-dep=yes scripts/cluster/orix_paired_followup.sbatch "$key" "$next" "$((stage + 1))"
