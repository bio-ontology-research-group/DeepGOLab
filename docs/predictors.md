# Transfer predictors, post-processing and combiners

Code: `crates/pf-transfer` (Rust kernel), `python/deepgolab/predictors/`, `postprocess.py`, `combine.py`.
All predictors return float32 scores in [0, 1] (`kind="scores"`) on the TermSpace of the training labels, rows in
the order of `proteins.ids`. They use the training labels exactly as given: pass PROPAGATED labels to get the
published behaviour of the methods below (all of them transfer propagated annotations); propagate the scores
afterwards with `postprocess.Propagate`.

```python
from deepgolab.predictors import DiamondScore, NaivePredictor, EmbeddingKNN
pred = DiamondScore().fit(train_set, train_labels).predict(test_set)    # test_set has the view "hits:diamond"
```

## Naive (`naive`, `NaivePredictor`)
score(f) = N_f / N_train, the same for every protein (CAFA Naive; DeepGOPlus paper eq. 1).

## AlignmentTransfer (`alignment_transfer`; presets `diamond_score`, `blast_knn`/`cafa_blast`, `diamond_blast`, `golabeler_knn`)
Input: the view `hits:diamond` (a `HitTable`, queries against the TRAINING proteins). E = the hits of a query to
training proteins; T_s = labels of training protein s; I(f in T_s) = 1 if s carries f.

| `score=` | formula | source |
|---|---|---|
| `bitscore_weighted` | S(q,f) = sum_{s in E} bitscore(q,s) I(f in T_s) / sum_{s in E} bitscore(q,s) | DeepGOPlus "DiamondScore", eq. 3 (Kulmanov & Hoehndorf 2020) |
| `max_identity` | S(q,f) = max_{s in E, f in T_s} pident(q,s)/100 | CAFA BLAST baseline (Radivojac 2013, Methods: "maximum sequence identity between the target protein and any protein experimentally annotated with that term"; Jiang 2016, Zhou 2019: "the highest local alignment sequence identity among all BLAST hits annotated with the term") |
| `max_bitscore_norm` | S(q,f) = max_{s in E, f in T_s} bitscore(q,s) / max_{s in E} bitscore(q,s) | DeepGOPlus "DiamondBLAST", eq. 2 |
| `knn_vote` | S(q,f) = sum_{p in H} I(f,p) B(q,p) / sum_{p in H} B(q,p), H = hits with e <= 1e-3 (optionally top-k, other weights) | BLAST-KNN of GOLabeler (You 2018, 3.3.2) and NetGO (You 2019, 3.3.2) |

Notes on each, all checked against the real code (bio-ontology-research-group/deepgoplus `deepgoplus/main.py`,
`evaluate_deepgoplus.py`, `evaluate_diamondscore.py`, `evaluate_diamondblast.py`, `alphas.py`, `find_alphas.py`,
`run_diamond.sh`; `deepgozero/predict_diamond.py`, `run_diamond.sh`; `deepgo2/generate_data.sh`, `evaluate.py`):

* **bitscore_weighted** reproduces the DeepGOPlus scripts: Diamond output columns `qseqid sseqid bitscore`;
  `diamond blastp --more-sensitive` in `main.py` and `deepgozero/run_diamond.sh` (`run_diamond.sh` of deepgoplus:
  default sensitivity); the Diamond default e-value (0.001, also the value the paper states) is the only filter, so
  `max_evalue=1e-3` is applied here; the number of targets kept per query is a property of the search
  (`tools.diamond.search(max_target_seqs=...)`), not of this class. The denominator sums over ALL hits to training
  proteins, annotated or not. Hits are read into a dict `{query: {target: bitscore}}`, so a second row for the same
  (query, target) pair overwrites the first: `duplicates="last"` is the default and reproduces this
  (`"max"`, `"sum"`, `"keep"` are available). Self hits are not removed in the scripts (test proteins are never
  in the training database): `exclude_self=False` by default. The training annotations are the propagated ones
  (`prop_annotations`), and the scripts evaluate the raw score (no further propagation); `main.py` propagates the
  COMBINED scores with max, `deepgozero/predict_diamond.py` propagates the Diamond scores with max: both are
  `postprocess.Propagate`. DeepGOZero/DeepGO-SE add the validation proteins to the training database before
  searching the test set (a recipe decision, not a predictor option). In `deepgo2` Diamond
  (`--very-sensitive`, `bitscore pident`) is only used to compute training-protein similarities for the data
  generation, there is no Diamond predictor.
* **max_identity**: the CAFA papers give no e-value cut-off for the BLAST baseline, so none is applied by default
  (`max_evalue=None`); the identity is the local alignment identity of the hit (`pident` / 100). If a term is hit
  several times the highest identity is kept (`duplicates="max"`). The CAFA1 paper notes that the same baseline with
  bitscores performed slightly better (that is `max_bitscore_norm`). The name `blast_knn` of the registry follows
  docs/DESIGN.md and is this baseline, NOT the BLAST-KNN of GOLabeler (`golabeler_knn`).
* **max_bitscore_norm**: formula of the paper. The script `evaluate_diamondblast.py` divides by the maximum over the
  hits that carry at least one annotation (`sim / np.max(sim)`); the two agree whenever every training protein
  has labels, which is the case in the DeepGOPlus data. Here the denominator is the maximum over all hits.
* **knn_vote** with the defaults is numerically the same formula as `bitscore_weighted` (GOLabeler's "BLAST-KNN" and
  DiamondScore are the same sum; the papers differ in the aligner: BLAST 2.3.0+ vs Diamond). Options: `k` (top-k hits by
  weight, ties to the smaller target index), `weighting` in `bitscore` (default), `identity`, `uniform`.
  Duplicates are merged with the maximum (best HSP).

Per-query results are exact sums in float64, cast to float32. Hits to proteins that are not training proteins (and
rows with a query that is not in the requested set) are ignored; their number, and the number of rows removed by the
e-value filter / self filter / duplicate merging / top-k, are in `result.meta` (`hits_ignored_non_training_target`,
...). A query without hits gets an empty row (`queries_without_hits`). Weights must be finite and >= 0; for the
`max` and `sum_over_count` normalisations they must be <= 1 (the kernel raises otherwise); a merged duplicate sum can
exceed 1 and is clamped to 1.

Rust kernel (`deepgolab._core.transfer.aggregate`): hits as int32 query/target positions plus float32 weights, label
CSR in, CSR scores out; rayon over blocks of 512 queries, per-thread dense accumulators; hits are grouped by query
with a counting sort unless they are already sorted. Normalisations: `sum_over_weight_sum`, `sum_over_count`,
`max`, `max_over_max`. Thread count: env `PROTFUNC_THREADS`.

## EmbeddingKNN (`embedding_knn`)
goPredSim (Littmann et al. 2021, Methods). View `embedding:<id>` gives float `[n, d]`. The k nearest training proteins
by Euclidean distance (their Eqn. 4); ALL annotations of ALL hits are transferred; ties at the k-th distance are all
included ("for a given k, more than k proteins might be considered"); the score of a term p is the reliability
index (Eqn. 5, checked against the PDF because the text extraction garbles it):

    RI(p) = (1/k) * sum_{i=1..l} 0.5 / (0.5 + d(q, n_i))

k = number of hits (ties included), l = number of hits annotated with p, d(q, n_i) the Euclidean distance. A query
identical to a neighbour (d = 0, k = 1) gets RI = 1. The paper reports k = 1 as best on Fmax (k = 2..10 within its
confidence interval); k defaults to 1. Variants (ours, not in the paper): `metric="cosine"` (distance 1 - cos),
`weighting` in `gopredsim` (above), `uniform`, `similarity` (w = 1/(1+d), divided by the sum of weights), `max`.
`exclude_self=True` drops a neighbour with the query's own id. Search: exact, blocked float32 products
(`|q|^2 + |b|^2 - 2 q.b`, `query_block` x `base_block`), candidates re-measured in float64; backends `torch` and
`faiss` are used if installed (no ties, no `exclude_self`). The label transfer is the same Rust kernel
(`sum_over_count`, `sum_over_weight_sum`, `max`).

## postprocess (`@register("postprocess", ...)`, callables ProteinTermMatrix -> ProteinTermMatrix)
`Propagate(ontology, mode="max")` (uses `ontology.propagate`), `TopK(k)`, `Threshold(t)` (keeps score >= t),
`Calibrate(ontology, method="temperature"|"isotonic")` (`fit(valid_scores, valid_labels)`, per aspect from
`ontology.namespace`; only stored scores are calibrated, zeros stay zero), `TaxonConstraints` (STUB: needs
`forbidden` and `taxa` supplied by the caller, raises `NotImplementedError` otherwise). Each records itself in
`meta["postprocess"]`.

## combine (`@register("combiner", ...)`, each is a `Predictor`)
Weights are fitted on VALIDATION data only; `fit(train, labels, valid, valid_labels)` fits the components on train
(unless `fit_components=False`), predicts the validation proteins with them, then fits the weights. Alternative:
`Combiner.from_scores(valid_scores, valid_labels, ...)` on precomputed matrices, then `combine(scores)`.
The result lives on the union of the components' term lists (release must be equal).

* `WeightedSum(components, ontology=, metric=, grid=DEEPGOPLUS_GRID)`: S(f) = alpha[ns(f)] * S_first(f) +
  (1 - alpha[ns(f)]) * S_second(f), the DeepGOPlus weighted sum (`main.py`, `evaluate_deepgoplus.py`). alpha is searched
  per aspect on the validation set: `metric(pred, truth)` (higher is better; `maximize=False` flips it) is evaluated on
  the validation proteins restricted to the aspect's terms for alpha in `grid`. Default grid = `alphas.py`
  (0.40..0.69, step 0.01), selecting the maximal metric (their metric there: Fmax over thresholds 0.10..0.29);
  `find_alphas.py` uses 0.45..0.74 and minimises `smin/norm - fmax - aupr` (pass `grid=` and such a metric with
  `maximize=False`). `min_score_second=0.01` reproduces `main.py` dropping neural scores below 0.01; default off.
  `default_alpha=0.5` is the `--alpha` default of `main.py` for aspects without a tuned value. Exactly two components.
* `LogisticStack`: L2 logistic regression (Newton) of the label on the component scores over candidate pairs (some
  component has a score), one model per aspect; pairs without any score stay 0.
* `GBDTStack`: LightGBM (optional) on the scores, per-protein maxima and optionally log term frequency; per aspect.
Not implemented: `ltr` (listed in docs/DESIGN.md).
