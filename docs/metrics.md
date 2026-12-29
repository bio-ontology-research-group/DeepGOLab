# metrics

`deepgolab.metrics` scores a prediction (`ProteinTermMatrix`, `kind="scores"`) against a ground
truth (`kind="labels"`) of the same ontology release.  Three protocols that are often all called
"Fmax" live side by side, because they give **different numbers on the same data**:

| function | protocol | reference |
|---|---|---|
| `cafa_eval`, `cafa_curves` | CAFA / CAFA-evaluator | Piovesan et al. 2024; de Paolis Kaluza et al. 2026 for partial knowledge |
| `deepgo_eval` | DeepGOPlus / DeepGOZero / DeepGO-SE `evaluate*.py` | Kulmanov & Hoehndorf 2020, 2022; Kulmanov et al. 2024 |
| `flat_fmax`, `pair_aupr`, `macro_aupr`, `term_centric` | DeepFRI / GearNet / TorchDrug | Gligorijević et al. 2021; TorchDrug `metrics` |

There is no metric called plain `Fmax`.  The registry names are `cafa.fmax`, `cafa.wfmax`,
`cafa.smin`, `deepgo.fmax`, `deepgo.smin`, `deepgo.aupr`, `term.auroc_macro`, `term.aupr_macro`,
`flat.fmax`, `pair.aupr_micro`; each resolves to a callable
`(pred, truth, ontology=None, **kw) -> dict[str, float]` keyed by aspect, or `{"all": value}`
for the metrics that have no aspect.

## Common handling of the inputs

* **Rows.**  The benchmark set is `truth`.  `pred` is reordered onto `truth.proteins`; a protein
  of `truth` that is missing from `pred` becomes an all-zero row ("no prediction"), a protein of
  `pred` that is not in `truth` is dropped.
* **Columns.**  The evaluated term space is the union of `truth.terms` and `pred.terms`.  Terms
  that occur in neither contribute nothing to any statistic, so this is equivalent to evaluating
  over the whole ontology, which is what CAFA-evaluator does.  Both objects must carry the same
  `TermSpace.ontology` release id; otherwise `OntologyMismatch` is raised.
* **Propagation.**  `propagate_truth=True` and `propagate_pred="max"` call
  `Ontology.propagate(m, mode=...)` before anything else.  Max-propagation and thresholding
  commute (an ancestor reaches score >= tau exactly when one of its descendants does), so
  propagating once up front gives the same term sets as DeepGOPlus's propagate-inside-the-loop.
  Pass `propagate_pred=False` for an already-propagated prediction, or `"fill"` for
  CAFA-evaluator's `-prop fill`.
* **Aspects.**  Every column gets the namespace of its term (`Ontology.namespace`); columns whose
  term the ontology does not know are excluded.  `per_aspect=False` merges everything into one
  row named `all`.
* **Information accretion.**  `ia` is an input array, by default aligned with `truth.terms`; use
  `ia_terms=` to give it over any other term list (e.g. the full `Ontology.term_space()`).  Terms
  missing from it get 0, and NaN/±inf become 0 (CAFA-evaluator's `nan_to_num`).  **IA is not
  assumed to be zero on unannotated terms**: the CAFA `ia.py` gives a never-annotated term
  `log2(n_parents + 1)` because of its pseudocount, so such a term is a legitimate source of
  misinformation and is kept whenever its IA is > 0.

## `cafa_eval` / `cafa_curves` — the CAFA conventions

Verified against `cafaeval` 1.3.0 (PyPI, GPL-3.0; used as a test oracle only, no code copied)
to 1e-6 on the fixture ontology and on `go-basic_2016-06-01.obo` with 2,000 synthetic proteins,
with and without IA, with and without root exclusion, and for the partial-knowledge case.

1. **Threshold grid**: `np.arange(0.01, 1.00, 0.01)` — 99 thresholds; 0 and 1 are *not* in it.
   The grid is used exactly as given (including its floating-point values).
2. **Comparison**: a term is predicted at threshold `tau` when `score >= tau` (not `>`).
3. **No score rounding.**  CAFA-evaluator parses the scores as float64 and compares them as they
   are; we compare the float32 values of the matrix promoted to float64.  (The CAFA submission
   *format* asks for two decimals, but the evaluator does not round.)
4. **Benchmark proteins of an aspect** (`n_proteins`, the denominator `ne`): every protein with
   at least one truth term of that aspect — *including* a term that is excluded from scoring,
   such as the root.  CAFA-evaluator gets this for free because it builds one ground-truth matrix
   per namespace and normalises by its number of rows.  A protein with predictions in an aspect
   but no truth in that aspect does not exist for that aspect at all.
5. **Terms of interest.**  `exclude_roots=True` (the default) drops the three aspect roots
   (`Ontology.namespaces()`); this is CAFA-evaluator's `-no_orphans`, which drops every term
   without a parent inside its namespace — the same set in GO.  `exclude_roots=False` is
   CAFA-evaluator's default, which scores the roots too.
6. **Terms of interest, weighted.**  The IA-weighted metrics use the terms with `IA > 0`, and
   that set is *not* intersected with the root exclusion — exactly as CAFA-evaluator builds
   `toi_ia` from `nonzero(ia > 0)` regardless of `-no_orphans`.  The roots have IA 0 anyway.
7. **Normalisation** (`normalization="cafa"`, the default): precision is averaged over the
   proteins that predict at least one term at that threshold, everything else over all `ne`
   benchmark proteins.  `"pred"` normalises everything by the predicting proteins, `"gt"`
   everything by `ne`.
8. `coverage = n / ne`, with `n` the number of predicting proteins.  **Rows with coverage 0 are
   removed before the best threshold is picked**, for Fmax, weighted Fmax and Smin alike (also
   when the weighted coverage would be non-zero).  If no row survives, the result columns are
   null.
9. `F = 2*pr*rc/(pr+rc)` (0 when `pr+rc == 0`); the reported threshold is the *first* one that
   reaches the maximum.  `smin = min_t sqrt(ru(t)^2 + mi(t)^2)` with `ru` the IA mass of the
   missed terms and `mi` the IA mass of the wrongly predicted ones, both averaged over `ne`.
   Without `ia`, `ru`/`mi` are plain term counts and `smin` is CAFA-evaluator's unweighted `s`.
10. **Terms outside the aspect** never interact: a molecular-function prediction is invisible to
    the biological-process numbers.
11. `cafa_curves` additionally reports the micro-averaged precision/recall
    (`tp/(tp+fp)`, `tp/(tp+fn)` over the summed confusion matrix).

### Partial knowledge (`known=`)

With `known` (the terms a protein was already annotated with at t0, propagated the same way) the
evaluation follows the CAFA-evaluator-PK fork: for each protein the known terms are removed from
*both* the prediction and the ground truth, so the evaluated term set becomes protein-specific.
Two quirks of the fork are reproduced on purpose:

* the recall/coverage denominator `ne` counts the proteins that still have a truth term *after*
  the removal, but the sums run over the proteins that had a truth term in the evaluated set
  *before* the removal — a protein whose entire ground truth was already known still contributes
  false positives but is not counted in `ne`;
* the fork derives the weighted `ne` from the proteins selected with the *unweighted* term set.
  That only matters when a term with IA > 0 is excluded from the unweighted set, i.e. when a root
  carries IA, which the CAFA `ia.py` never produces.  We do not reproduce this one; it is
  documented here because it is the only place where a disagreement with the fork is possible.

## `deepgo_eval` — how DeepGO differs from CAFA

Reproduced from `deepgo/metrics.py::evaluate_annotations` and `compute_metrics` of
[deepgo2](https://github.com/bio-ontology-research-group/deepgo2) (commit `58bb521c`), which is
the same function as in `deepgozero/evaluate.py` and `deepgoplus/evaluate_deepgoplus.py`.
Oracle-tested against the imported reference function.

| | `cafa_eval` | `deepgo_eval` |
|---|---|---|
| thresholds | `arange(0.01, 1.00, 0.01)`, 99 values | `t/100 for t in range(0, 101)`, 101 values, 0.0 and 1.0 included |
| comparison | `score >= tau` | `score >= tau` (same) |
| root | optional (`exclude_roots`) | always removed (`go_set.remove(FUNC_DICT[ont])`) |
| which proteins count | every protein with a truth term of the aspect, root included | only proteins whose truth is non-empty *after* removing the root (`if len(real_annots[i]) == 0: continue`) |
| recall denominator | `ne`, the benchmark proteins | `total`, the proteins kept by the line above |
| precision denominator | proteins predicting at that threshold | `p_total`, same thing — but restricted to the kept proteins |
| coverage filter | rows with coverage 0 are dropped before the maximum | no filter; the maximum runs over all 101 rows |
| Smin weights | information accretion (CAFA `ia.py`) | information *content* `ic(t) = log2(min_{p in parents} count(p) / count(t))` over the training + test annotations, 0 for terms never annotated |
| Smin normalisation | `ru`, `mi` divided by `ne` | `ru`, `mi` divided by `total`; false positives of skipped proteins are not counted at all |
| weighted Fmax | IA-weighted precision/recall, each with its own protein count | normalised IC (`ic/ic_max`); the weighted precision is divided by the *unweighted* `p_total` and the weighted recall by `total` |
| AUPR | not reported | `np.trapz(precisions, recalls)` over the threshold sweep after sorting the points by recall — an area under a *macro* PR curve, not a ranking AUPR |

Further details:

* `deepgo_eval` takes the IC array through the same `ia=` argument; computing it is the caller's
  (or the ontology package's) job, because it depends on the training annotations.
* DeepGOPlus's `evaluate_deepgoplus.py` sweeps `range(1, 101)` instead of `range(0, 101)`, which
  changes its AUPR; its other `evaluate_*.py` scripts use `range(101)`.  Pass the grid you want.
* `0/0` in the weighted recall is 0 here; `deepgozero/evaluate.py` raises `ZeroDivisionError` and
  `deepgo2` leaves the guarded term out of the weighted precision only.
* `deepgo_eval(..., dense_zero=True)` reproduces the DeepGOZero and DeepGO-SE convention
  for dense nonnegative output vectors. At zero, each submitted protein predicts every
  non-root term in its output vocabulary. Missing proteins and truth-only columns stay
  unpredicted. The library calculates the totals without creating a dense matrix. Use
  this only with the original output columns. Other recipes retain sparse scoring by default.
* DeepGOPlus propagates the thresholded term set to its ancestors inside the loop; we propagate
  the score matrix once (equivalent, see above).

## Flat, term-centric and pair-centric metrics

* `flat_fmax(pred, truth, thresholds=np.arange(0, 1.01, 0.01))` — protein-centric Fmax on the
  label matrix as it is: no ontology, no propagation, no aspects, **every row counted in the
  recall denominator** (also rows without any truth term).  With `thresholds=None` the threshold
  set is every distinct predicted score plus 0. TorchDrug's `metrics.f1_max` can split ties
  while the library groups them. Agreement on distinct scores is tested.
* `tale.fmax` and `tale.auprc` follow [TALE's evaluator](https://github.com/Shen-Lab/TALE/blob/13c0638989b340d1bffce3d1dcd751bcd5d16215/src/Utils/metric.py).
  Both exclude unlabelled rows. Fmax uses strict greater-than at 0.01 through 1.00 in float32.
  AuPRC integrates the flattened precision-recall curve by trapezoids, including implicit zeros.
* `flat.weighted_f1` takes **binary calls** as in [CLEAN](https://github.com/tttianhao/CLEAN/blob/f2bf2a4f497fa2cc87dac2a1bb314fee587c0a15/app/src/CLEAN/evaluate.py).
  Each label contributes its F1 in proportion to the number of true annotations for that label.
  Pass the selected enzyme classes as ones and all other entries as zeros.
* `pair_aupr(pred, truth)` — micro AUPR over all `n_proteins * n_terms` pairs, the implicit zeros
  included.  Equals `sklearn.metrics.average_precision_score(truth.ravel(), pred.ravel())` and
  DeepFRI's `micro_aupr`.  Tied scores are grouped (the scikit-learn rule); TorchDrug's
  `area_under_prc` instead depends on the sort order inside a tie, so the two agree exactly only
  when all scores are distinct — which is what the oracle test uses.
* `term_centric(pred, truth, min_pos=1)` — per-term `auroc` and `aupr` (average precision),
  identical to scikit-learn's `roc_auc_score` / `average_precision_score` per column, ties given
  mid-ranks.  `auroc` is null for a term that has no negatives.  `term_centric_macro` averages
  them over the terms where they are defined.
* `macro_aupr(pred, truth)` — DeepFRI's function-centric AUPR: the per-term average precision,
  averaged over the terms with at least one positive, i.e.
  `average_precision_score(..., average="macro")`.  The DeepFRI repository itself only ships
  `micro_aupr`; the macro form is the one reported in the paper and in the GearNet/DeepFRI
  benchmark tables.

## Bootstrap

`cafa_eval(..., n_bootstrap=B, seed=s)` adds `fmax_lo/_hi`, `wfmax_lo/_hi`, `smin_lo/_hi`
(2.5 / 97.5 percentiles by default, `ci=`).  It resamples **proteins**, not predictions, and does
so from per-protein per-threshold sufficient statistics: each replicate is one weighted sum of
the six numbers `(n, tp, fp, fn, pr, rc)` per protein and threshold, never a recomputation from
the matrices.  The resample indices are drawn once from `numpy.random.default_rng(seed)` and
shared by all aspects and all metrics, so two methods evaluated with the same seed are paired.

`bootstrap(fn, pred, truth, n, seed, **kw)` does the same for any other metric by re-evaluating
`fn` on resampled copies (duplicated proteins get a `#k` suffix so their ids stay unique) and
returns one row per replicate; it delegates to the fast path when `fn is cafa_eval`.

## Performance

The sweep lives in `crates/pf-metrics` and is called through `deepgolab._core.metrics`.  Per
protein the predicted scores are bucketed once by binary search over the threshold grid and the
buckets are turned into cumulative counts with one suffix sum, so the cost is
`O(nnz(pred) + nnz(truth) + n_proteins * n_aspects * n_thresholds)`; rayon parallelises over
proteins and the GIL is released.  Measured on 56 cores (see `reports/metrics.md`):
100,000 proteins x 40,000 terms with 3e7 predicted non-zeros, 99 thresholds, three aspects —
0.07 s unweighted, 0.12 s with IA, 0.40 GB peak RSS.

`tests/metrics/bench_cafa_eval.py` reproduces that number.


### Reproducing the DeepGOPlus zero threshold

A joint neural model can predict a subset of ontology terms and then propagate scores into the full ontology. Set `joint_zero_from: deepgocnn` in the `deepgo_eval` parameters to count the original neural outputs and their ancestors at zero. The runner uses the named joint predictor and its postprocessing steps to identify the term set. Search-only hits remain specific to individual rows of the combined prediction. The option assumes nonnegative scores, max propagation and a positive neural contribution. Keep positive thresholds at or above the score storage cutoff. This cannot restore missing contributions to blended scores at positive thresholds.

For per-term ranking metrics, small probabilities can affect the entire ranking. The neural predictor's `keep_terms` option retains the positive scores of listed classes below the normal storage cutoff. The [DeepGOZero recipe](../recipes/deepgozero_swissprot.yaml) shares the list with its Table 8 metric. Older saved scores cannot recover omitted values.
