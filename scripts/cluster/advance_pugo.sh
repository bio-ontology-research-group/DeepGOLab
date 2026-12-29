#!/bin/bash
# Prefix each ensemble with its completed seed-zero trial. One GPU per branch.
set -euo pipefail
for a in mf bp cc; do
    receipt="logs/pugo-$a-ensemble"
    if test -s "$receipt" || test -d "runs/pugo-$a-1"; then continue; fi
    if ! test -s "runs/pugo-$a-0/bce.json" || ! test -s "runs/pugo-$a-0/pu_ranking_multi.json"; then continue; fi
    case "$a" in
        mf) id=606376 ;;
        bp) id=606413 ;;
        cc) id=$(cat logs/cc-pilot-receipt) ;;
    esac
    if ! sacct -X -n -j "$id" -o State --parsable2 | grep -qx COMPLETED; then continue; fi
    if ! python3 - "logs/gpu-$id.csv" <<'PY'
import csv
import sys
with open(sys.argv[1]) as f:
    rows = list(csv.reader(f))[2:]
usage = [int(r[2].strip(" %")) for r in rows]
print("Seed-zero utilisation", usage)
if not usage or min(usage)<75 or len({r[1] for r in rows})!=1:
    raise SystemExit("GPU usage below floor or insufficient evidence")
PY
    then continue; fi
    if job=$(sbatch --parsable --time=00:28:00 -J "pf-ten-$a" scripts/cluster/orix_pugo.sbatch "$a" 1 9); then
        echo "$job" | tee "$receipt"
    fi
done
