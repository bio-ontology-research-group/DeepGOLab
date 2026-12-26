# Report: recipes, CLI and first reproductions

Branch `wp/recipes`, worktree `/mnt/data2/leechuck/protfunc-wt/recipes`.

## What was built

| file | content |
|---|---|
| `python/protfunc/recipe.py` | the pydantic recipe schema (`extra="forbid"` everywhere), the aspect/eval-block/relation constants, the default tolerances, and `Recipe.load/parse`. Every registry name is resolved during validation. |
| `python/protfunc/run.py` | `run_recipe`: dataset, one ontology release, label matrices per aspect, fit on the fitting folds only, predict valid+test, combine (weights tuned on the validation fold), post-process, evaluate, check the targets, write the run directory. |
| `python/protfunc/cli.py` | click group: `run`, `data fetch|build`, `eval`, `list`, `split`, `rebase`. |
| `python/protfunc/_recipe/weights.py` | `information_accretion` and DeepGO's `calculate_ic` as `deepgo_information_content`, both returning a report of what they could not compute. |
| `python/protfunc/_recipe/cache.py` | content-addressed cache (`sha256` of a canonical JSON description), atomic directory writes with a `.done` marker. |
| `python/protfunc/_recipe/predictors.py` | `naive_deepgo` (the Naive baseline as `evaluate_naive.py` computes it) and the `view` featurizer that feeds a dataset view to the neural predictor. |
| `recipes/deepgoplus_cafa3_baselines.yaml` | Naive, DiamondBLAST, DiamondScore on CAFA3, 27 targets from Table 2 of the DeepGOPlus preprint. |
| `recipes/deepgozero_swissprot_baselines.yaml` | Naive, DiamondScore and the InterPro MLP on Swiss-Prot, 18 targets from Tables 3-5 of the DeepGOZero preprint. |
| `tests/recipes/test_schema.py` | 35 tests: defaults, 22 invalid recipes, 6 invalid targets, placeholders, and that every committed recipe validates and every target cites a paper text. |
| `tests/recipes/test_cli.py` | 7 tests through click's `CliRunner`, with hand-derived expectations (the rebase rule counts are derived term by term from the two fixture ontologies). |
| `tests/integration/mini_dataset.py` | a 30-protein synthetic dataset on the fixture ontology, with a hand-made hit table. |
| `tests/integration/test_end_to_end.py` | 5 tests: a full recipe run whose Fmax (2/3), precision, recall, Smin and individual scores are computed by hand in the docstring, plus manifest completeness. |
| `tests/integration/test_runner_rules.py` | 6 tests: ontology mismatch, the spy predictor that proves test proteins never reach `fit`, the schema rejecting `test` as a fitting fold, a missing view failing loudly, and the cache. |
| `tests/integration/test_real_recipes.py` | 2 slow tests: the two real recipes reach their targets, or exactly the documented differences. |
| `tests/integration/probe_{ic,aupr}_deepgozero.py` | the two investigation scripts whose output is quoted in `docs/reproductions.md` (not collected by pytest). |
| `tests/metrics/test_prediction_subspace.py` | regression test for the `metrics.py` fix below. |
| `docs/recipes.md`, `docs/reproductions.md` | schema and CLI reference; the reproduction tables and the investigations. |

## Reproductions

Full tables in `docs/reproductions.md`; the run directories carry the same tables with the source
line of every published number.

**CAFA3 / DeepGOPlus: 27 of 27 targets within tolerance**, 22 exact to three decimals (101 s,
2.9 GB peak).  Fmax 0.290 / 0.357 / 0.562 (Naive), 0.431 / 0.399 / 0.505 (DiamondBLAST),
0.509 / 0.427 / 0.557 (DiamondScore) for MF / BP / CC, against published 0.290 / 0.357 / 0.562,
0.431 / 0.399 / 0.506, 0.509 / 0.427 / 0.557.

**Swiss-Prot / DeepGOZero (DiamondScore): Fmax exact for all three aspects** (0.623 / 0.444 /
0.581), Smin within tolerance for MF (10.133 vs 10.145) and CC (11.090 vs 11.092); two groups of
targets miss (81 s, 5.6 GB peak).

### Failed targets and their causes

1. **BP Smin 44.989 vs 45.040 (difference 0.051, tolerance 0.05).**  Smin is decided by the
   information content.  Computing it exactly from the authors' per-aspect pickles
   (`tests/integration/probe_ic_deepgozero.py`) and scoring the same prediction gives **45.008**,
   inside the tolerance.  The 0.02 that remains is our dataset builder resolving alternative ids
   and dropping terms that are obsolete in the pinned release, which changes a few counts.  A
   difference in the data preparation, not in the metric.  Getting this far needed the two
   schema options below; before them MF Smin was 10.913 instead of 10.133.
2. **AUPR 0.325 / 0.268 / 0.288 vs published 0.380 / 0.313 / 0.352.**  Their `evaluate.py` scores
   a *dense* vector over `terms.pkl`, so the threshold-0 point predicts the whole term space for
   every protein (MF: precision 0.001630 at recall 1.0) and `np.trapz` adds a trapezoid worth
   about 0.055 of the AUPR.  A sparse score matrix cannot hold explicit zeros, so our curve starts
   at the terms that were actually scored.  `tests/integration/probe_aupr_deepgozero.py`
   reconstructs their curve and substitutes only that one point: **AUPR 0.3805 against the
   published 0.380**; the other 100 points agree.  The published number is an artefact of scoring
   a dense vector of mostly-zero scores, so it was not reproduced on purpose.  Fmax is unaffected
   (that point has F = 0.003).
3. **The MLP on InterPro domains (9 targets).**  See "What is not done".

Nothing was tuned to hit a number and no tolerance was loosened.

## Decisions

1. **`naive` is the code, `naive_paper` is Equation 1.**  `evaluate_naive.py` normalises a term's
   training frequency by the frequency of the most frequent term of the aspect; the paper divides
   by the number of training proteins.  Both are registered and both are run; the targets are on
   the code version, which is what the published AUPR matches (0.130 vs 0.158 for MF).
2. **`labels.fit_proteins: fold|labelled`** (new schema option).  The published DIAMOND transfer
   divides by the summed bitscore of all retrieved training proteins, including those with no
   annotation in the aspect.  Restricting the training set to annotated proteins inflated the
   scores and cost about 0.06 AUPR.
3. **`weights.scope: aspect|dataset`** (new schema option).  `calculate_ic` counts whole-protein
   annotation lists, and a `part_of` parent may be in another aspect, so the counts have to come
   from all three aspects' labels of this aspect's fold proteins.
4. **Non-primary terms are dropped by the runner, not by the dataset.**  `terms.pkl` of
   DeepGOZero contains alternative ids (17 MF, 25 BP, 3 CC).  Changing the dataset builder would
   change the published term counts that `docs/datasets.md` documents, so the runner drops them
   from the fitted and predicted term space and records the count in the manifest as
   `non_primary_terms_dropped`.
5. **A skipped predictor fails its targets.**  With `--only`, targets of the predictors that were
   not run are reported with no value and count as failures, so a partial run can never look
   like a successful reproduction.

## Changes made in other parts

1. `python/protfunc/metrics.py`, two lines (`_Aligned.__init__` and `_align_flat`):
   `pred.select_terms(cols, missing="error")` -> `missing="empty"`.  `cols` is the union of the
   prediction's and the truth's term spaces, so a column the prediction lacks is a term only the
   truth has; the score for it is 0, not an error.  Before the fix, evaluating a predictor that
   scores a subset of the truth's terms raised `KeyError: 21 terms not present`, which is a real
   defect: predicting fewer terms than the benchmark contains is normal.  Regression test:
   `tests/metrics/test_prediction_subspace.py` (3 tests, hand-computed).
2. `tests/annot/stub_ontology.py` renamed (`git mv`) to `tests/annot/annot_stub_ontology.py`, with
   the import in `tests/annot/conftest.py` updated.  Two test areas had a module with this
   basename, and under pytest's default prepend import mode the metrics tests imported the
   annotations area's stub.  This broke the whole suite (24 errors, 15 failures) before any of my
   code was involved.
3. `tests/metrics/conftest.py` and `tests/ontology/conftest.py` register themselves under the
   names `metrics_conftest` / `ontology_conftest`, and the six test files that said
   `from conftest import ...` now import those names.  Same cause: six `conftest.py` files are all
   imported as `conftest`.
   No public signature was changed by any of this.

## Needed but not made (listed instead of changed, as COMMON.md requires)

* `pyproject.toml`: nothing new is needed to run the recipes, but `ruff check python tests` is not
  clean repository-wide - 247 findings, all pre-existing in other parts' files (233 x E501 line
  too long, 8 x E402, 2 x E731, 1 x E741, 2 x F401, 1 x I001).  Either the line-length setting or
  those files need a pass; my files are clean.
* `python/protfunc/datasets/deepgozero.py`: its `term_space` keeps the alternative ids of
  `terms.pkl` (45 across the three aspects) instead of resolving them to the primary term.
  Resolving them would change the documented term counts, so the runner works around it
  (decision 4).  The residual 0.02 of the BP Smin is this.

## What is not done

* **The InterPro MLP of DeepGOZero (9 of the 18 targets).**  Training on 56 CPU cores is slow:
  the run was started in the background on 2026-12-26 at 00:01 and was still in the MF aspect
  after a quarter of an hour, so the full three-aspect run is a matter of hours, not minutes.  As
  the task allows, it is reported as "where it stands" rather than waited for.  The recipe,
  the featurizer and the targets are in place; `protfunc run
  recipes/deepgozero_swissprot_baselines.yaml` completes it, and the two DIAMOND/Naive predictors
  come from the cache.  The numbers in `docs/reproductions.md` for that dataset therefore come
  from `--only diamond_score --only naive`.
* The combiner path (`combiner:` in the schema, weights tuned on the validation fold) is
  implemented and covered by the schema tests, but no committed recipe uses it, so it has no
  end-to-end test on real data.
* `protfunc split` is covered by a test that needs DIAMOND (`-m tools`), not by a pure-Python one.
