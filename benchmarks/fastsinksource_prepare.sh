#!/usr/bin/env bash
# Run inside a fresh working directory with the original Zenodo archive.
set -euo pipefail
archive=${1:-2020-fastsinksource-data.zip}
echo "883f35c6111af712ffc36aec1f449013  $archive" | md5sum --check -
mkdir core
unzip -p "$archive" '*/taxons/expc/expc-bp-taxons.txt' > core/taxa.tsv
unzip -p "$archive" '*/annotations/2019-10-15-go.obo' > core/ontology.obo
unzip -p "$archive" '*/annotations/expc/pos-neg-bp-20.tsv.gz' > core/labels.tsv.gz
unzip -p "$archive" '*/sequences/sp200-uniprot-mapping.tab.gz' | gzip -dc | awk -F '\t' 'NR==FNR {t[$1]=1; next} ($2 in t){print $1,$2}' core/taxa.tsv - > core/nodes.tsv
unzip -p "$archive" '*/networks/sp200-eval-e0_1-net.txt.gz' |gzip -dc |awk 'NR==FNR {t[$1]=1; next} ($1 in t && $2 in t) {print $1,$2,$3}' core/nodes.tsv - > core/edges.tsv
wc -l core/nodes.tsv core/edges.tsv
