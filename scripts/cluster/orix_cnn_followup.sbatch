#!/bin/bash
#SBATCH --job-name=pf-check-cnn
#SBATCH --partition=cpu-only
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:03:00
#SBATCH --output=logs/%x-%j.out
# Submit with --dependency=afterok:<pilot>. No GPU requested for the decision.
set -euo pipefail
pilot=${1:?pilot job id}
test -s runs/pilot/manifest.json
test -s "logs/gpu-$pilot.csv"
# Exclude the startup sample and samples without a resident model.
python3 - "$pilot" <<'PY'
import csv
import json
import sys
from pathlib import Path

pilot = sys.argv[1]
run = json.loads(Path("runs/pilot/manifest.json").read_text())
elapsed = run["wall_time_s"]
if elapsed * 12 > 3300:
    raise SystemExit(f"Pilot took {elapsed:.1f}s. Check timing before a longer job.")
with open(f"logs/gpu-{pilot}.csv") as f:
    samples = list(csv.reader(f))[1:]
active = [int(row[2].strip(" %")) for row in samples[1:] if int(row[3].strip(" MiB")) > 0]
if len(active) < 2 or min(active) < 75:
    raise SystemExit(f"Review GPU usage before launching: {active}")
print(f"Pilot {pilot}, {elapsed:.1f}s, GPU samples {active}")
PY
for seed in 1 2; do
    test ! -e "runs/seed-$seed/manifest.json" || continue
    test ! -e "logs/submitted-seed-$seed" || continue
    id=$(sbatch --parsable --job-name="pf-cnn-$seed" --export=ALL,PILOT=0 \
      ${prev:+--dependency=afterok:$prev} scripts/cluster/orix_deepgoplus.sbatch "$seed")
    echo "$id" | tee "logs/submitted-seed-$seed"
    prev=$id
done
