#!/usr/bin/env bash
# Run from a checkout. Arguments are the DeepGraphGO split directory, GO OBO and a new work directory.
set -euo pipefail
data=$(realpath "$1")
ontology=$(realpath "$2")
mkdir "$3"
work=$(realpath "$3")
mkdir "$work/input"
input="$work/input"
# The annotation table includes proteins outside the sequence roster. Exclude them from all counts.
awk 'BEGIN {OFS="\t"} NR==FNR {keep[$1]=1; next} $1 in keep {print $1,$2,"NR"}' \
    "$data/mf_train_pid_list.txt" "$data/mf_train_go.txt" > "$input/annotations.tsv"
cut -f1-2 "$data/mf_valid_go.txt" > "$input/truth.tsv"
cp "$data/mf_valid_pid_list.txt" "$input/queries.txt"
ln -s "$ontology" "$input/go.obo"
diamond makedb -p 4 --in "$data/mf_train.fasta" --db "$work/train"
diamond blastp -p 4 -d "$work/train" -q "$data/mf_valid.fasta" --evalue 1 -k 100 \
    --outfmt 6 -o "$input/hits.tsv" --tmpdir "$work"
for name in blast2go wei2go; do
    deepgolab method "recipes/methods/$name.yaml" run --aspect mf --root "$input" --out "$work/$name"
done
