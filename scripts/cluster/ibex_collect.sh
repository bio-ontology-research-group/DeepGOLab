#!/bin/bash
# Copy the trained predictions of a cluster run back to the workstation (see docs/recipes.md, "Running on a cluster").
# usage: scripts/cluster/ibex_collect.sh /ibex/scratch/projects/c2014/protfunc/<area> [local runs dir]
# Needs PROTFUNC_DATA.  Only the content-addressed prediction cache and the run directories (manifest, metrics,
# fit history) are copied; nothing is deleted on either side.
set -euo pipefail
ROOT=${1:?remote root}; RUNS=${2:-runs/cluster}
: "${PROTFUNC_DATA:?set PROTFUNC_DATA}"
mkdir -p "$PROTFUNC_DATA/cache/prediction" "$RUNS"
rsync -a --ignore-existing "ibex:$ROOT/data/cache/prediction/" "$PROTFUNC_DATA/cache/prediction/"
rsync -a "ibex:$ROOT/runs/" "$RUNS/"
