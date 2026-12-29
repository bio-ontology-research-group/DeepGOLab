#!/bin/bash
#SBATCH --job-name=pf-fri-gate
#SBATCH --partition=cpu-only
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:04:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export TMPDIR="$PWD/tmp"
branch=${1:?aspect}
pilot=${2:?pilot job}
test -s "fri1/pilot3-$branch/best.h5"
test -s "fri1/pilot3-$branch/final.h5"
python3 - "$pilot" "$branch" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

pilot, branch = sys.argv[1:]
root = Path("fri1") / ("pilot3-" + branch)
cfg = json.loads((root / "params.json").read_text())
if not cfg["pilot"] or cfg["ontology"] != branch:
    raise SystemExit("Wrong pilot")
with (root / "history.csv").open() as f:
    rows = list(csv.DictReader(f))
if len(rows) != 4 or not all(math.isfinite(float(r[k])) for r in rows for k in ("loss", "val_loss")):
    raise SystemExit("Incomplete pilot or non-finite losses")
with open(f"logs/gpu-{pilot}.csv") as f:
    readings = list(csv.reader(f))[2:]  # CSV header and initial allocation sample
samples = [int(row[2].strip(" %")) for row in readings]
print("Pilot GPU utilisation (%)", samples)
if len(samples) < 2 or min(samples) < 75 or len({row[1] for row in readings}) != 1:
    raise SystemExit("Not eligible for ORIX training")
PY
test ! -d "fri1/pdb-$branch"
sbatch --parsable --time=00:59:00 -J "pf-fri1-$branch" scripts/cluster/orix_fri1.sbatch "$branch" "fri1/pdb-$branch"
