#!/bin/bash
# Run once from the project root. Copy only finished results. Never re-fit on the workstation.
set -euo pipefail
root=${1:?local audit directory}
remote=${ORIX_USER:?}@orix-login.kaust.edu.sa
base=/mnt/data/u/$ORIX_USER
dense=$base/protfunc-finish-20261227
tale=$base/protfunc-tale-20261227
export TMPDIR="$HOME/tmp" PROTFUNC_NO_TRAIN=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4
export RSYNC_RSH="ssh -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10"
mkdir -p "$root/collected"
dest=$root/collected
exec 9>"$dest/lock"
flock -n 9 || exit 1
date
# In submission mode advance the filtered TALE run and retry the CC pilot.
# Persistent receipts prevent duplicate submissions across collections.
ssh -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 "$remote" bash -s -- "$dense" "$tale" "${2:-collect}" <<'REMOTE'
set -euo pipefail
cd "$1"
queue=$(squeue -u "$USER" -h -o '%i %j %t %S')
echo "$queue" | grep -E ' pf-| tale-' || true
for log in logs/gpu-*.csv "$2"/logs/gpu-600589.csv; do
    if test -f "$log"; then echo "$log"; tail -n 2 "$log"; fi
done
if test "$3" = submit-cc; then
    bash scripts/cluster/advance_filtered.sh
    bash scripts/cluster/advance_pugo.sh
fi
if test "$3" = submit-cc && ! test -e logs/cc-pilot-receipt && ! test -d runs/pugo-cc-0 &&
    ! grep -q ' pf-pugo-cc ' <<< "$queue"; then
    if id=$(sbatch --parsable -J pf-pugo-cc scripts/cluster/orix_pugo.sbatch cc 0); then
        echo "$id" | tee logs/cc-pilot-receipt
    fi
fi
REMOTE
rsync -a --include='retrained-*-606236.json' --exclude='*' "$remote:$tale/audit/" "$dest/"
rsync -a --include='*.json' --exclude='*' "$remote:$dense/audit/" "$dest/"
# The first SE-BP segment finished with a checkpoint write. Its original
# CPU dependency can run before the short final segment has produced a result.
# Reuse the local frozen data and validated recipe if that happens.
if ! test -s "$dest/se-bp.json"; then
    mkdir -p "$root/pair/runs/se-bp"
    if ! test -e "$root/pair/recipes"; then ln -s "$PWD/recipes" "$root/pair/recipes"; fi
    rsync -a --include='result.json' --include='test-*.npy' --exclude='*' "$remote:$dense/runs/se-bp/" "$root/pair/runs/se-bp/"
    if test -s "$root/pair/runs/se-bp/result.json"; then
        .venv/bin/python benchmarks/score_paired.py "$root/pair" se-bp
        cp "$root/pair/audit/se-bp.json" "$dest/"
    fi
fi
rsync -a --include='pugo-*-?/' --include='*.json' --include='*.npy' --exclude='*' "$remote:$dense/runs/" "$dest/"
rsync -a --include='*/' --include='run.json' --include='test.npy' --exclude='*' "$remote:$dense/filtered/" "$dest/filtered/"
.venv/bin/python benchmarks/compare_filtered.py work/next/tale-data "$dest/filtered" "$root/../tale-audit/build131" "$dest"
for a in mf cc bp; do
    arm="$dest/pugo-$a-0"
    if test -s "$arm/pu_ranking_multi.json" && test -s "$arm/bce.json" && ! test -s "$dest/pugo-$a.json"; then
        .venv/bin/python benchmarks/score_pugo_run.py "$root/pugo/data" "$root/pugo/frozen" "$arm" "$a" > "$dest/pugo-$a.partial"
        mv "$dest/pugo-$a.partial" "$dest/pugo-$a.json"
    fi
    ready=1
    for n in {0..9}; do
        for loss in pu_ranking_multi bce; do
            for ext in npy json; do
                if ! test -s "$dest/pugo-$a-$n/$loss.$ext"; then ready=0; fi
            done
        done
    done
    if test "$ready" = 1 && ! test -s "$dest/pugo-$a-ensemble.json"; then
        .venv/bin/python benchmarks/score_pugo_run.py "$root/pugo/data" "$root/pugo/frozen" "$dest" "$a" --ensemble > "$dest/pugo-$a-ensemble.partial"
        mv "$dest/pugo-$a-ensemble.partial" "$dest/pugo-$a-ensemble.json"
    fi
done
for file in "$dest"/*.json; do
    if test -f "$file"; then
        .venv/bin/python -m json.tool "$file" >/dev/null
        cp -n "$file" reports/
    fi
done
.venv/bin/python benchmarks/retraining_results.py
