# Report: transfer predictors, post-processing, combiners (branch wp/transfer)

## Built
* `crates/pf-transfer/src/lib.rs`: Rust kernel `transfer()` (hits + training label CSR -> CSR scores). Norms
  `sum_over_weight_sum`, `sum_over_count`, `max`, `max_over_max`; duplicate policies keep/last/max/sum; per-query top-k;
  rayon over 512-query blocks; counting sort by query unless already sorted. 6 unit tests with hand-computed values.
* `crates/pf-py/src/transfer.rs`: `deepgolab._core.transfer.aggregate(...)` (GIL released, threads from `PROTFUNC_THREADS`).
* `python/deepgolab/predictors/`: `naive.py` (NaivePredictor), `alignment.py` (AlignmentTransfer with the four scores;
  registry names `alignment_transfer`, `diamond_score`, `blast_knn`, `cafa_blast`, `diamond_blast`, `golabeler_knn`),
  `knn.py` (EmbeddingKNN + `knn_search`), `_common.py` (label store, kernel call, save/load).
* `python/deepgolab/postprocess.py`: Propagate, TopK, Threshold, Calibrate (temperature / isotonic), TaxonConstraints (stub).
* `python/deepgolab/combine.py`: WeightedSum, LogisticStack, GBDTStack.
* `docs/predictors.md` (every mode with its source), `tests/transfer/**`, `tests/fixtures/transfer/**`.

## Decisions and deviations from docs/DESIGN.md
1. DeepGOPlus facts, read from the real code (not only the paper): training labels are the propagated annotations; Diamond
   output `qseqid sseqid bitscore`, default e-value 0.001; scores per (query, target) kept in a dict, so a duplicate row
   OVERWRITES (default `duplicates="last"` reproduces that); denominator = sum over all hits to training proteins; self hits
   are not removed (default `exclude_self=False`); `main.py` propagates the combined score with max and filters CNN scores
   < 0.01 (`min_score_second`, default off); alpha default 0.5. Details in docs/predictors.md.
2. `evaluate_diamondblast.py` divides by the max over ANNOTATED hits; the paper (eq. 2) by the max over all hits. I implemented
   the paper; identical whenever all training proteins have labels.
3. `knn_vote` with defaults is numerically identical to `bitscore_weighted` (same formula in GOLabeler/NetGO and DiamondScore).
   It differs by options (top-k, weighting) and by default duplicate policy (max). Stated in the docs.
4. Registry `blast_knn` follows DESIGN.md and is the CAFA BLAST baseline (`max_identity`), which is NOT GOLabeler's BLAST-KNN
   (registered separately as `golabeler_knn`). Extra names `alignment_transfer`, `cafa_blast`, `diamond_blast`, `top_k`, `threshold`.
5. CAFA BLAST baseline: no e-value filter (none given in the CAFA texts); e-value 1e-3 for the other three scores (stated in their papers).
   `max_evalue="paper"` selects the per-score default, `None` disables.
6. goPredSim score: RI(p) = (1/k) sum_{i<=l} 0.5/(0.5+d) (Eqn. 5), ties at the k-th distance included; verified on the PDF page
   (the text extraction garbles the formula). Default k = 1. Other weightings and cosine are our extensions, labelled as such.
7. Views must follow the protocol `get(ids)` of `ProteinSet.view`; a bare numpy array is not a view (tests use `ArrayView`).
8. Weights for `max`/`sum_over_count` must be <= 1 (kernel error); a duplicate `sum` merge that exceeds 1 is clamped to 1.
9. WeightedSum: exactly two components (alpha, 1-alpha, as DeepGOPlus); the default grid is `alphas.py` (0.40..0.69); the
   `find_alphas.py` grid/objective is reachable via arguments. Ties in the search go to the smaller alpha.
10. Calibrate only touches stored scores (an absent entry is score 0 and stays 0), so it cannot create predictions.
11. `ltr` combiner (listed in DESIGN.md) is not implemented (not in the task list).
12. `Cargo.lock` changed because `cargo add rayon` was run in pf-transfer (allowed); nothing else outside my files changed.

## NOT done / NOT verified
* torch and faiss backends of `knn_search` are written but were not run (neither is installed in my venv); the test skips them.
* TaxonConstraints derivation from GO taxon constraints + NCBI taxonomy is a stub (needs caller data), as the task said.
* No comparison against published numbers (no data downloaded). The DiamondScore formula is checked against hand values and a
  reference implementation, not against a DeepGOPlus run.
* Ontology: only a stand-in (`tests/transfer/transfer_standin.py`) was used; `Propagate` was not tested against the real `Ontology.propagate`.
* GBDTStack tested with lightgbm 4.x only on a synthetic AND task; LogisticStack against scikit-learn on planted data.
* Diamond's own default for targets per query is not set by this code (belongs to `tools.diamond.search`).

## Changes needed in files I may not edit
None required. Optional: `pyproject.toml` extra `ml` already lists scikit-learn and lightgbm (used by tests/GBDTStack); `knn` extra lists faiss-cpu.

## Tests (real output)
```
test tests::rejects_bad_weights ... ok
test tests::top_k_keeps_largest ... ok
test tests::max_and_max_over_max ... ok
test tests::weight_sum_by_hand ... ok
test tests::count_norm_and_duplicates ... ok
test tests::unsorted_queries_equal_sorted ... ok
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s
...........................................................              [100%]
59 passed in 3.47s
transfer tests collected: 55
```

Test content: hand-computed examples for every mode (3 queries, 4 training proteins, 5 terms; arithmetic in comments) in
`test_naive_alignment.py`; Rust vs dict reference on 10,000 random hits for 4 norms x 4 duplicate/top-k settings to 1e-6 and
HitTable end-to-end in `test_reference.py`; EmbeddingKNN vs float64 brute force (euclidean, cosine, k 1/5/17, ties, blocks),
goPredSim RI by hand in `test_embedding_knn.py`; calibration (planted temperature, PAV by hand and vs scikit-learn),
propagate/top-k/threshold in `test_postprocess.py`; planted-alpha recovery, spy metric (never sees non-validation proteins,
not called in `predict`), LogisticStack vs scikit-learn, GBDT in `test_combine.py`.

## Benchmark (`tests/transfer/bench_transfer.py`, synthetic, 56 cores, bitscore_weighted, duplicates="last")
100,000 queries, 500,000 training proteins x 50 terms (1.5M label entries), 1e8 hits and 5e7 hits:
```
labels nnz 1500000, hits 100000000
sorted by query: 0.9 s, 110.7 M hits/s, output nnz 5000000, stats {'n_hits': 100000000, 'ignored_query': 0, 'ignored_target': 0, 'merged_duplicates': 100134, 'dropped_top_k': 0, 'queries_with_hits': 100000}
shuffled: 5.5 s, 18.3 M hits/s, output nnz 5000000, stats {'n_hits': 100000000, 'ignored_query': 0, 'ignored_target': 0, 'merged_duplicates': 99704, 'dropped_top_k': 0, 'queries_with_hits': 100000}
peak RSS 2.5 GB
labels nnz 1500000, hits 50000000
sorted by query: 0.5 s, 98.5 M hits/s, output nnz 5000000, stats {'n_hits': 50000000, 'ignored_query': 0, 'ignored_target': 0, 'merged_duplicates': 25086, 'dropped_top_k': 0, 'queries_with_hits': 100000}
shuffled: 2.7 s, 18.6 M hits/s, output nnz 5000000, stats {'n_hits': 50000000, 'ignored_query': 0, 'ignored_target': 0, 'merged_duplicates': 25103, 'dropped_top_k': 0, 'queries_with_hits': 100000}
peak RSS 1.3 GB
end to end with string ids: 5000000 hits in 0.5 s (includes the view restriction), nnz 500045
peak RSS 2.1 GB
```
The 5e7-hit task benchmark: 0.5 s with hits grouped by query (DIAMOND's order), 2.7 s shuffled. Through
`AlignmentTransfer.predict` with string ids and a polars HitTable, 5e6 hits take 0.5 s (including the view restriction).
Peak memory 2.5 GB at 1e8 hits. Synthetic data with each query hitting 500 (5e7) or 1000 (1e8) random proteins: real tables have more skewed
label sets; the cost scales with hits x labels per hit.

## Lint
`ruff check` clean on my files; `cargo clippy -p pf-transfer -p pf-py` no warnings.
