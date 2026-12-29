# Report: metrics work package

Branch `wp/metrics`, worktree `/mnt/data2/leechuck/protfunc-wt/metrics`.

## What was built

| file | content |
|---|---|
| `crates/pf-metrics/src/lib.rs` | the threshold sweep: per-protein bucketing + suffix sums, rayon over proteins, per-protein sufficient statistics and the bootstrap row sum. 5 unit tests. |
| `crates/pf-py/src/metrics.rs` | pyo3 bindings `sweep_py`, `sweep_per_protein_py`, `resample_sum_py` (GIL released via `py.detach`). |
| `python/deepgolab/metrics.py` | `cafa_eval`, `cafa_curves`, `deepgo_eval`, `term_centric`, `term_centric_macro`, `flat_fmax`, `pair_aupr`, `macro_aupr`, `bootstrap`, and the ten registered metric names. |
| `tests/metrics/stub_ontology.py` | pure-Python stand-in for `Ontology` (OBO parse, ancestor closure, `propagate`, `namespace(s)`, `release_id`, `information_accretion`). Test-only. |
| `tests/metrics/conftest.py` | fixtures: the two fixture ontologies, go-basic, synthetic benchmarks, writers for the reference implementations' input files. |
| `tests/metrics/test_hand.py` | 12 hand-computed tests on 3 proteins x 6 terms, every expected value derived in a comment. |
| `tests/metrics/test_conventions.py` | 12 tests of the conventions that are easy to get wrong plus the registry contract. |
| `tests/metrics/test_oracle_cafaeval.py` | 8 oracle tests against `cafaeval` 1.3.0 and the PK fork. |
| `tests/metrics/test_oracle_deepgo.py` | 3 oracle tests against deepgo2's `evaluate_annotations`, imported from the clone. |
| `tests/metrics/test_oracle_flat.py` | 6 oracle tests against scikit-learn and against a numpy transliteration of TorchDrug. |
| `tests/metrics/bench_cafa_eval.py` | the benchmark (not collected by pytest). |
| `tests/fixtures/metrics/{tiny,synth}.obo` | 563 B and 59 kB. |
| `docs/metrics.md` | every convention, and the full CAFA vs DeepGO difference table. |

Shallow clones used as oracles live in `work/` (git-ignored, not committed):
`cafaup` (CAFA-evaluator `d09ba823`), `pk` (CAFA-evaluator-PK `e386b085`),
`deepgoplus` (`8e8dcb1b`), `deepgozero` (`4507529e`), `deepgo2` (`58bb521c`), plus
`work/refs/metric.py` (torchdrug `6066fbd8`) and `work/refs/utils.py` (DeepFRI `3bd6c7ea`).
`cafaeval==1.3.0` was installed from PyPI into `.venv` (GPL-3.0, test oracle only; no code copied,
and the package is already listed in the `dev` extra of `pyproject.toml`).

## Decisions

1. **Column space** is the union of `truth.terms` and `pred.terms`, not the whole ontology.
   Terms in neither contribute nothing to any statistic, so this is equivalent to CAFA-evaluator
   and avoids materialising 40,000 empty columns.
2. **`ia` alignment.** `DESIGN.md` does not say which term order `ia` follows. Default:
   `truth.terms`; added the optional keyword `ia_terms=` to give it over another list (e.g. the
   full `Ontology.term_space()`). Missing terms get IA 0, NaN/inf become 0.
3. **`smin` without `ia`** is the unweighted version (term counts), which is exactly
   CAFA-evaluator's `s` column. With `ia` it is the IA-weighted `s_w`. Documented.
4. **`exclude_roots`** is implemented as "drop the terms returned by `Ontology.namespaces()`",
   mapped onto CAFA-evaluator's `-no_orphans` ("drop terms without a parent in the namespace").
   In GO these are the same set; the oracle tests pass both ways.
   The weighted term set (`IA > 0`) is deliberately *not* intersected with it, because
   CAFA-evaluator does not do that either.
5. **Default `exclude_roots=True`** per `DESIGN.md`; CAFA-evaluator's own default is the
   opposite. Both are tested against the oracle.
6. **Partial knowledge** follows the CAFA-evaluator-PK fork, including its asymmetry between the
   `ne` denominator and the protein set that the sums run over (`GATE_PK` in the Rust crate).
   One quirk of the fork is *not* reproduced (the weighted `ne` derived from the unweighted term
   set); it can only differ when a root carries IA > 0, which the CAFA `ia.py` never produces.
   Both are written down in `docs/metrics.md`.
7. **`deepgo_eval` takes DeepGO's information *content*** through the `ia=` argument, since the
   signature in `DESIGN.md` has only one weight argument. Computing it needs the training
   annotations and the parent relation, neither of which the metrics package may touch.
8. **`deepgo_eval` reproduces deepgo2/deepgozero**, not `evaluate_deepgoplus.py`: same
   `evaluate_annotations`, but the threshold grid `range(0, 101)` instead of `range(1, 101)`.
   `DESIGN.md`'s default `np.arange(0, 1.01, 0.01)` matches deepgo2. The DeepGOPlus grid is
   reachable by passing it and is covered by a test.
9. **`flat_fmax(thresholds=None)`** added as TorchDrug's exact, threshold-free `f1_max`; the
   signature of `DESIGN.md` (a grid) is the default.
10. **Tie handling in `pair_aupr`/`term_centric`**: tied scores are grouped (the scikit-learn
    rule), so `pair_aupr` equals `average_precision_score` exactly. TorchDrug's
    `area_under_prc` breaks ties by position in the flattened dense tensor, which a sparse
    implementation cannot reproduce; the oracle test therefore uses a fully dense matrix with
    pairwise distinct scores, and the difference is documented.
11. **`bootstrap`** returns per-replicate rows for a generic `fn`, and delegates to
    `cafa_eval(n_bootstrap=...)` when `fn is cafa_eval`. Intervals are the 2.5/97.5 percentiles
    and are reported for `fmax`, `wfmax` and `smin` only.
12. `0/0` in DeepGO's weighted recall is 0 here; the reference raises `ZeroDivisionError`.
13. The stand-in ontology's `information_accretion` is a documented pseudocount approximation,
    *not* the CAFA `ia.py`; it only produces plausible IA inputs for the tests. Roots get 0
    there, as `ia.py` does. The metrics themselves never assume IA is 0 on unannotated terms,
    and there is a test (`test_ia_of_never_annotated_terms_is_used`) for exactly that.

## Deviations from DESIGN.md

* No signature was changed. Added optional keywords only: `ia_terms`, `normalization`, `ci`,
  `propagate_pred`/`propagate_truth`/`per_aspect` on `deepgo_eval`, `min_pos` on `macro_aupr`.
* `cafa_eval` returns the columns `DESIGN.md` lists plus `cov_max`, `wprecision`, `wrecall`,
  `ru`, `mi`; `cafa_curves` returns the listed columns plus `n`, `n_proteins`, `f`, `wf`,
  `wcoverage`, `s` and the three micro-averaged columns.
* `cafa_eval(..., n_bootstrap=B)` emits `fmax_lo/_hi`, `wfmax_lo/_hi`, `smin_lo/_hi`, not a
  `_lo`/`_hi` pair for every column.
* `flat_fmax` accepts `thresholds=None` in addition to a grid.

## Not done / not verified

* The reference `ia.py` is not reimplemented; IA is an input. The ontology package owns it.
* `deepgo_eval` is oracle-tested against `evaluate_annotations` and the restated threshold loop
  of `compute_metrics`; it is **not** tested against a published DeepGO result table, because the
  published numbers need the DeepGO data files and trained models, which were not downloaded.
* DeepFRI's repository (commit `3bd6c7ea`) contains no function-centric AUPR and no Fmax of its
  own; only `micro_aupr = average_precision_score(average="micro")`. `macro_aupr` is therefore
  anchored on scikit-learn's `average="macro"`, which is the definition used in the DeepFRI and
  GearNet papers, not on repository code. Said so in `docs/metrics.md`.
* `term_centric` loops over terms in Python (numpy per column). Fine at benchmark sizes, not
  benchmarked at 40,000 terms x 100,000 proteins.
* `normalization="pred"` and `"gt"` are implemented from CAFA-evaluator's `normalize` but only
  `"cafa"` is covered by an oracle test.
* The bootstrap of the partial-knowledge case gates on the unweighted protein set; not
  oracle-tested (the fork has no bootstrap).

## Changes needed in files I may not edit

None required. One optional note: `pyproject.toml`'s `dev` extra already lists `cafaeval` and
`pandas`; the oracle tests of this package additionally use `scikit-learn`, which is in the `ml`
extra, and all oracle tests skip when their dependency or clone is missing. If the supervisor
wants the oracle tests to run from the `dev` extra alone, add `scikit-learn` to it:

```
dev = ["pytest>=8", "pytest-xdist", "ruff", "maturin>=1.7,<2", "cafaeval", "pandas", "scikit-learn"]
```

## Test output (pasted)

```
$ cargo test -p pf-metrics
running 5 tests
test tests::known_terms_excluded ... ok
test tests::excluded_column ... ok
test tests::hand_computed_weighted ... ok
test tests::resample_sum_is_a_row_sum ... ok
test tests::hand_computed_sweep ... ok

test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s

$ cargo clippy -p pf-metrics -p pf-py
    Finished `dev` profile [optimized] target(s) in 7.25s          (no warnings)

$ .venv/bin/ruff check python/deepgolab/metrics.py tests/metrics
All checks passed!

$ .venv/bin/python -m pytest -q tests
45 passed, 17 warnings in 238.68s (0:03:58)
```

(`ruff check python tests` also reports 22 pre-existing findings in `python/deepgolab/types.py`,
`hits.py`, `registry.py`, `predictors_base.py` and `tests/test_types.py` — files this package may
not edit. They are all `UP035`/`UP037`/`F401` style findings from a ruff rule set wider than the
one `pyproject.toml` configures.)

The 45 tests include the two `@pytest.mark.slow` oracle runs against
`protfunc-data/ontology/go-basic_2016-06-01.obo` (43,970 terms, 2,000 synthetic proteins, with
and without IA), which agree with `cafaeval` to 1e-6 on all 99 thresholds of all three aspects
and take 3 min 43 s of those 4 minutes.

## Benchmark (pasted)

56 cores, 125 GB RAM. 100,000 proteins x 40,000 terms, 29,888,211 predicted non-zeros,
4,996,926 truth non-zeros, 3 aspects, 99 thresholds, already-propagated matrices:

```
$ .venv/bin/python tests/metrics/bench_cafa_eval.py
build               1.34 s   pred nnz 29,888,211  truth nnz 4,996,926
cafa_eval           0.12 s   bi fmax=0.0022  ce fmax=0.0021  mo fmax=0.0021
cafa_eval + IA      0.21 s   bi fmax=0.0022  ce fmax=0.0021  mo fmax=0.0021
peak RSS            0.40 GB
```

With 200 bootstrap replicates on the same data (per-protein sufficient statistics,
100,000 x 99 x 6 doubles per aspect):

```
$ .venv/bin/python tests/metrics/bench_cafa_eval.py --bootstrap 200
cafa_eval          12.23 s
cafa_eval + IA     26.70 s
peak RSS            2.91 GB
```

(The Fmax values are near zero because the benchmark data is uniform random noise; they only
show that the sweep ran.)
