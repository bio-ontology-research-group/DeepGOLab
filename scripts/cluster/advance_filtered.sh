#!/bin/bash
# One bounded GPU job per invocation, gated on the previous pilot. Keep the unfiltered run intact.
set -euo pipefail
for key in mf-1 cc-1 mf-3 cc-2 mf-2 cc-3; do
    test ! -s "filtered/$key/test.npy" || continue
    receipt="logs/filtered-$key"
    aspect=${key%-*}
    member=${key#*-}
    if ! test -s "$receipt-pilot"; then
        if id=$(sbatch --parsable -J "pf-filter-$key" scripts/cluster/orix_filtered.sbatch "$aspect" "$member" 180); then
            echo "$id" | tee "$receipt-pilot"
        fi
        exit
    fi
    if test -s "$receipt-final"; then exit; fi
    if test -s "$receipt-main"; then
        pilot=$(cat "$receipt-main")
        stage=final
    else
        pilot=$(cat "$receipt-pilot")
        stage=main
    fi
    if ! grep -q '^checkpointed ' "logs/pf-filter-$key-$pilot.out"; then exit; fi
    if ! python3 - "logs/gpu-$pilot.csv" <<'PY'
import csv
import sys
with open(sys.argv[1]) as f:
    rows = list(csv.reader(f))[2:]
usage = [int(r[2].strip(" %")) for r in rows]
print("Filtered TALE pilot", usage)
if len(usage)<2 or min(usage)<75 or len({r[1] for r in rows})!=1:
    raise SystemExit("GPU usage below floor or insufficient evidence")
PY
    then exit; fi
    if squeue -h -u "$USER" -o "%i" | grep -qx "$pilot"; then exit; fi
    if ! sacct -X -n -j "$pilot" -o State --parsable2 | grep -qx COMPLETED; then exit; fi
    if id=$(sbatch --parsable --time=00:59:00 -J "pf-filter-$key" \
        scripts/cluster/orix_filtered.sbatch "$aspect" "$member" 3300); then
        echo "$id" | tee "$receipt-$stage"
    fi
    exit
done
