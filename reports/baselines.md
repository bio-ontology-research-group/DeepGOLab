# Report: the baseline catalogue

Branch `wp/baselines`, worktree `/mnt/data2/leechuck/protfunc-wt/baselines`.

Goal: every baseline definition that the protein-function-prediction literature compares against,
available as a named, parameterised predictor, so that any paper's baseline table can be rebuilt and
every baseline can be run on every benchmark.

## What was built

| file | content |
|---|---|
| `docs/baselines.md` | **the catalogue**: nine families, one row per distinct definition, each with the formula in one line, the card keys of the papers that use it, the sentence that defines it, the required view and the status. |
| `python/deepgolab/predictors/hit_transfer.py` | `HitTransfer`, the general alignment transfer: pluggable weight (`bitscore`, `identity`, `uniform`, `neglog_evalue`), filters (e-value, identity, query/target coverage, bit-score, top-k by any column, self hits), aggregation (`sum`/`max` over `weight_sum`/`count`/`query_max`/`none`), `rescale`, and `fallback="prior"`. Nine registered parameterisations (`top_hit`, `top_hit_bitscore`, `max_bitscore`, `gotcha_iscore`, `topblast`, `argot_weight`, `identity_transfer`, `knn_vote_uniform`, `knn_vote_identity`). |
| `python/deepgolab/predictors/mapping.py` | `MappingTransfer`: signature -> term transfer, either from a published `*2go` file (`read_mapping`) or from a mapping estimated on the training labels (`p(f \| d)`, the FunFams rule), combined per protein with `max`, `mean` or `noisy_or`. |
| `python/deepgolab/predictors/network.py` | `Graph` (a graph view, buildable from an edge table or from a `HitTable`), `NeighbourVoting` (NetGO's Net-KNN) and `LabelPropagation` (local-and-global consistency, with SPROF-GO's weighted-Jaccard option). |
| `python/deepgolab/predictors/linear.py` | `LinearProbe` (one logistic regression or ridge classifier per GO term on any vector view: LR-InterPro, LR-3mer, linear probes on embeddings), `VectorKNN` (cosine k-NN on any dense or sparse view) and `KmerCounts` (the 8,000-dimensional trigram view of GOLabeler's LR-3mer). |
| `python/deepgolab/tools/blast.py` | `makedb`, `blastp`, `psiblast` -> `HitTable`, same twelve columns as the DIAMOND wrapper. |
| `python/deepgolab/tools/hmmer.py` | `phmmer`, `jackhmmer` and the `--domtblout` reader. |
| `python/deepgolab/tools/foldseek.py` | `foldseek easy-search`, with `fident` rescaled to a percentage and an optional `tmscore` column. |
| `python/deepgolab/tools/__init__.py` | (additive) binary lookup under `$PROTFUNC_DATA/tools/<package>/bin` as well as `PATH`, plus the version commands of the five new binaries. |
| `recipes/baselines/*.yaml` | the three cross-table runs (CAFA3/DeepGOPlus, Swiss-Prot/DeepGOZero, DeepFRI-GO) under both `deepgo_eval` and `cafa_eval`. |
| `docs/reproductions/baselines.md` | the cross tables and what they show. |
| `tests/predictors/`, `tests/tools/test_blast_hmmer_foldseek.py` | 53 new tests, all against hand-computed or reference values. |

## Results

The catalogue lists **55 distinct baseline definitions** drawn from the 428 method cards of the
library.  46 of them (sections 1-7) are implemented and registered; of those, 6 need data that is
not on disk (STRING, AlphaFold DB, the CATH FunFam HMM library, `nr`, the eggNOG database) and are
unit-tested on toy inputs instead.  The remaining 9 (section 8) cannot be rebuilt from the public
information: their defining equations are in supplementary files the library does not hold, or are
not given at all.  `docs/baselines.md` has one row for each, with the sentence that defines it and
the card key of every paper that uses it.

Every implemented baseline that needs only sequences, alignment hits or the published InterPro
membership was run on all three datasets this library can build, under both evaluation conventions
— except where the dataset's hit table lacks the column the formula needs (see "Changes I need",
items 1 and 1b): CAFA3 runs 10 of the 17, DeepGOZero and DeepFRI 17 each.  The full cross tables
(baseline x aspect x metric x convention) are `docs/reproductions/baselines.md`; the run directories
are `runs/baselines_{cafa3_deepgoplus,deepgozero_swissprot,deepfri_go}`.

**Targets: 12 of 12 within tolerance, no miss.**

| dataset | targets | result | largest deviation |
|---|---|---|---|
| `cafa3_deepgoplus` | 9 (Naive, DiamondBLAST, DiamondScore Fmax x 3 aspects, DeepGOPlus Table 2) | 9/9 PASS | 0.001 Fmax (DiamondBLAST, CC: published 0.506, obtained 0.505) |
| `deepgozero_swissprot` | 3 (DiamondScore Fmax x 3 aspects, DeepGOZero Tables 3-5) | 3/3 PASS | 0.000 Fmax |
| `deepfri_go` | 0 (no paper reports a baseline on this split) | — | — |

The one non-zero deviation is the rounding of the published table; nothing was tuned and no
tolerance was loosened.

What the cross tables show (full argument in `docs/reproductions/baselines.md`):

* **"The BLAST baseline" spans 0.26 Fmax.**  On CAFA3 MF, from the *same* DIAMOND hit table:
  0.253 (DeepGO 2018: top hit, all its terms at score 1), 0.415 (GOLabeler's unnormalised `BLAST`),
  0.431 (DeepGOPlus DiamondBLAST), 0.509 (DiamondScore / GOLabeler BLAST-KNN).  That spread is
  wider than most of the method-vs-baseline gaps the same papers report, which is the reason this
  catalogue exists.
* **DiamondScore and GOLabeler's BLAST-KNN are one predictor**, written twice in the literature;
  they agree to 0.001 Fmax on CAFA3 and are identical on the other two datasets.
* **The two Naive normalisations are a monotone transform of each other**: identical Fmax and
  coverage everywhere, only the threshold moves.
* **What a baseline does for proteins without a hit matters more than its formula.**  Giving
  DiamondScore the Naive prior as a fallback raises CAFA3 Fmax from 0.509/0.427/0.557 to
  0.542/0.462/0.587 and `cafa_eval` coverage from 0.705 to 0.953 (MF) — a bigger gain than any
  change of the transfer formula.
* **InterPro domains beat every alignment baseline on DeepGOZero MF** (0.641 vs 0.623 Fmax) using
  only the published membership and the training labels.
* **Top-1 transfer has no usable AUPR** (every transferred term scores exactly 1.0, so the PR curve
  is one point and `deepgo_eval` reports 0.000).

Cost (8 threads, this workstation, warm cache): CAFA3 28 s / 2.3 GB peak, DeepGOZero 266 s / 7.3 GB,
DeepFRI 13 s / 1.4 GB, for 10, 17 and 17 baselines x 3 aspects x 2 evaluation conventions.

## Decisions

1. **Unbounded published scores are divided by one global constant.**  Three definitions
   (GOLabeler's `BLAST`, ProteInfer's BLASTp confidence, GOtcha's TOPBLAST) publish a raw bit-score
   or e-value as the score.  The library contract is scores in [0, 1].  `rescale="global_max"`
   divides every weight of a `predict` call by the largest one.  This is multiplication by one
   constant: no (protein, term) ranking and no precision-recall point changes, only the threshold at
   which it is reached, so `Fmax`, `AUPR` and the PR curve are unaffected up to the 0.01 threshold
   grid.  The alternative — leaving the scores unbounded — would break every metric in the library.
2. **The paper presets are parameterisations, not classes.**  `HitTransfer` is one class with
   fourteen parameters; each published baseline is a `preset(...)` line that fixes them and carries
   the paper's sentence in its docstring.  Two papers get the same registry name when the formula
   *and* the filters agree (TALE's DIAMONDScore is DeepGOPlus's `diamond_score`; SPROF-GO's,
   DeepGraphGO's and NetGO's BLAST-KNN are one row).  `golabeler_knn` keeps its own name even though
   its formula equals `diamond_score`, because the only difference is the search tool — which is a
   property of the `hits:` view, and every NetGO-family table calls it BLAST-KNN.
3. **`top_k` is selected by a column, not by the weight.**  DeepGO 2018 takes "the protein with the
   highest alignment score" and then gives *all* its terms the same score.  Selecting the top hit by
   the scoring weight would be wrong for every uniform-weight definition, so `top_k_by`
   (`bitscore` by default, also `evalue`, `pident`, `tmscore`) is a separate parameter.  Hits of the
   same (query, target) pair are collapsed to the best one before `top_k`, so "the top hit" is a
   protein, not an HSP.
4. **Non-training targets are dropped before `top_k` and before `rescale`.**  A hit to a protein
   that is not in the training set carries no labels; leaving it in would let it win the top-1
   selection and produce an empty prediction.
5. **`fallback="prior"` is a parameter, not a separate baseline.**  Papers that report coverage
   1.00 for an alignment baseline give the queries without a hit the Naive prediction; papers that
   report coverage 0.91 do not.  Both are the same formula with one switch.
6. **No training on this workstation.**  `LinearProbe` is the only predictor here that trains.  It
   is implemented and tested on toy data (an oracle test against a plain scikit-learn one-vs-rest
   fit) and it is *not* in any of the three recipes.  LR-InterPro on the DeepGOZero data is
   53,285 proteins x 26,406 features x 21,357 terms, i.e. 21,357 logistic regressions per aspect:
   a cluster job.  Nothing was trained here and no number for it is reported.
7. **No data above the budget was downloaded.**  STRING, AlphaFold DB, the CATH FunFam HMM library,
   `nr` and the eggNOG database stay out; the predictors that need them are implemented and
   unit-tested on toy inputs and marked "needs data not on disk" in `docs/baselines.md`.  The three
   binaries that were installed (BLAST+ 2.17.0+, HMMER 3.4, Foldseek) live only under
   `$PROTFUNC_DATA/tools` and total 769 MB.

## Changes in other parts

* `python/deepgolab/predictors/alignment.py` — **bug fix**: `AlignmentTransfer._weights` now raises a
  clear `ValueError` naming the missing column when `pident` (or `bitscore`) is absent or null.
  Before, the `NaN` reached the Rust kernel, which only said *"hit weights must be finite and >= 0"*
  — the error one gets when running the CAFA BLAST baseline on the published DeepGOPlus CAFA3 hit
  files, which hold `query`, `target`, `bitscore` only.  Regression test:
  `tests/predictors/test_hit_transfer.py::test_missing_identity_column_is_a_clear_error`.
  No signature changed.
* `python/deepgolab/tools/__init__.py` — additive: `tool_root()` and a binary search under
  `$PROTFUNC_DATA/tools/*/bin`, the five new binaries in `_BINARIES`/`_VERSION_CMD`, `version()`
  now runs the resolved executable (it previously ran the bare name, which fails for a binary that
  is not on `PATH`), and the HMMER version is read from the `# HMMER 3.4` banner of `-h`.
  Tests: `tests/tools/test_blast_hmmer_foldseek.py`.

## Changes I need in files I may not edit

1. `python/deepgolab/datasets/cafa3.py` — the CAFA3 dataset exposes only the published
   `test_diamond.res` / `valid_diamond.res`, which have `query`, `target`, `bitscore` and nothing
   else.  **The CAFA baseline itself (maximum identity) therefore cannot be computed on the CAFA3
   benchmark of this library**, nor can any e-value baseline.  Please add a second view,
   `hits:diamond_full`, produced by `deepgolab.tools.diamond.search(test+valid vs train_data.fa)`
   with the library's own 12-column output, next to the published one (the published view must stay,
   because the DeepGOPlus reproduction depends on it).  One line: in `cafa3.py`, after the existing
   `views["hits:diamond"] = hits`, add
   `views["hits:diamond_full"] = _diamond_hits(ids, seqs, fold_of, threads)` in the style of
   `datasets/deepfri.py:247`.
1b. `python/deepgolab/datasets/deepgozero.py` — the same problem, one column further on: the
   per-aspect `hits:diamond_<aspect>` tables of `deepgozero_swissprot` carry `query`, `target`,
   `bitscore`, `pident` but **no `evalue`**.  The three e-value baselines (`gotcha_iscore`,
   `topblast`, `argot_weight`) therefore cannot run on that dataset and are left out of its recipe;
   they run only on `deepfri_go`, whose hit table keeps the e-value.  Keeping the `evalue` column
   when that view is built would complete the cross table at no cost.
2. `snapshots/` — a lockfile entry for `interpro2go`
   (`https://ftp.ebi.ac.uk/pub/databases/GO/goa/external2go/interpro2go`, ~1.3 MB) and for
   `pfam2go`, so that `MappingTransfer(mapping=<file>)` can run the *published* mapping instead of
   the one estimated from the training labels.  Both are far below any budget.
3. `python/deepgolab/datasets/*.py` — a `kmer:3` view (or a registered `view` featurizer that a
   recipe may name) so that GOLabeler's LR-3mer can be run from a recipe.
   `deepgolab.predictors.linear.KmerCounts` already builds the matrix.
4. `python/deepgolab/ontology.py` — Lin semantic similarity (`Sim(i,j) = 2 IC(k)/(IC(i)+IC(j))`,
   `k` = the first joint parent) and a term IC from an annotation database.  Without them the
   Argot2 / Wei2GO **Total Score** (Eq. 7 of `reijnders2022_wei2go`) cannot be completed; only its
   weight and Internal Confidence (`argot_weight`) are implemented.

## What is not done / not verified

* **`linear_probe` was never fitted on real data** (no training on this workstation).  The cluster
  job is: rsync the worktree and the built DeepGOZero dataset to
  `/ibex/scratch/projects/c2014/protfunc/baselines/`, then one `sbatch` per aspect running
  `deepgolab run recipes/baselines/deepgozero_swissprot_lr.yaml --only lr_interpro`, and copy the
  run directory back.  That recipe is **not** written, because the runner has no way yet to accept
  predictions trained elsewhere (see below).
* **Running a recipe's training step remotely** was not implemented.  The task allowed "the smallest
  clean thing"; after reading `run.py` the smallest clean thing is still a change to the runner's
  cache key handling (`_recipe/cache.py`) and to `run_recipe`, which are not files of this work
  package.  No baseline of this catalogue needs it except `linear_probe`, so it was left out rather
  than half-done, and `docs/recipes.md` was not touched.
* **Structure baselines were not run.** The Foldseek wrapper and the parser are implemented and
  tested, but no dataset here carries coordinates (the DeepFRI builder keeps PDB chain ids only),
  and AlphaFold DB is far above the data budget.  `test_foldseek_parser_scales_fident_to_a_percentage`
  checks the only part that can be checked without structures.
* **Network baselines were not run on a real network.**  STRING is above the budget;
  `NeighbourVoting` and `LabelPropagation` are checked on a hand-computed seven-node graph.
  `LabelPropagation` *can* run without extra data via `Graph.from_hits`, but no paper defines a
  pure homology-diffusion baseline on the datasets here (SPROF-GO diffuses its own model's
  predictions), so it is not a row of the recipes.
* **PSI-BLAST deviates from CAFA1**: the wrapper iterates on the target database, not on `nr`.
  Recorded in `tools/blast.py` and in `docs/baselines.md`.
* **The repository is not `ruff`-clean with the installed ruff** (`ruff 0.14`, the project's own
  `pyproject.toml` config: `select = [E, F, I, W]`, line length 110).  `ruff check python tests`
  reports 248 findings, 235 of them `E501`, spread over 40 pre-existing files (most in
  `datasets/cafa3.py`, `datasets/deepgozero.py`, `combine.py`, `nn/predictor.py` and the data
  tests).  The eleven files added or changed by this work package report **0**; the pre-existing
  findings were left alone, as COMMON.md asks.
* The CLEAN row of the catalogue is taken from the paper's abstract, the only CLEAN text in the
  library; ATGO's SAGP, PPIGP and NGP are defined only in supplementary files that are not in the
  library (`docs/baselines.md` §8).

## Tests

```
$ .venv/bin/python -m pytest -q tests
398 passed, 5 skipped, 23 warnings in 547.32s (0:09:07)

$ .venv/bin/python -m pytest -q tests/predictors tests/tools
67 passed, 5 warnings in 49.43s

$ .venv/bin/python -m pytest -q tests/integration/test_real_recipes.py
2 passed in 267.16s (0:04:27)
```

403 tests are collected; the 5 skips are tests whose binary or optional dependency is absent.
**53 of them are new**: 43 predictor tests (`tests/predictors/`: 15 for `HitTransfer`, 7 for
`MappingTransfer`, 9 for the graph predictors, 12 for `LinearProbe` / `VectorKNN` / `KmerCounts`)
and 10 tool tests (`tests/tools/test_blast_hmmer_foldseek.py`, marked `tools`, each skipping when
its binary is absent).  The 14 pre-existing tool tests still pass.

Every new predictor test checks a hand-computed number, not that the code runs.  The toy fixture is
the four-protein, five-term hit table of `tests/fixtures/transfer/`; for example `test_gotcha_iscore`
asserts `I(T1) = (50 + 20) / (50 + 20 + 5) = 14/15` for a query with three hits at E = 1e-50, 1e-20
and 1e-5.  `test_linear_probe_matches_sklearn_term_by_term` is an oracle test against a plain
scikit-learn one-vs-rest fit, and `test_label_propagation_one_step_by_hand` checks the seven-node
graph by hand (`0.8/sqrt(1.5 * 0.8) = 0.7302967`).

The tool tests run the real binaries on `tests/fixtures/splits/swissprot_215.fasta` (215 Swiss-Prot
sequences) and check biology, not exit codes: that a `phmmer` search with human beta-globin
`P68871` returns gorilla beta-globin `P02024` and puts `P68871` itself among the top three (several
primate beta-globins in the fixture are identical to it, so the self hit cannot be required to be
strictly first), that `jackhmmer` finds a superset of the `phmmer` hits, that the `--domtblout`
reader returns the full-sequence bit-score 70.1 and E-value 1.5e-20 of a hand-written row while
taking the coordinates from the best-scoring domain, and that Foldseek's `fident` is rescaled to a
percentage.

Benchmark (8 threads, this workstation, warm cache, wall time and peak RSS as the runner reports
them):

| recipe | baselines x aspects x conventions | wall time | peak RSS |
|---|---|---|---|
| `baselines_cafa3_deepgoplus` | 10 x 3 x 2 | 27.7 s | 2.3 GB |
| `baselines_deepgozero_swissprot` | 17 x 3 x 2 | 265.8 s | 7.3 GB |
| `baselines_deepfri_go` | 17 x 3 x 2 | 12.7 s | 1.4 GB |

`cargo clippy --all-targets` is unchanged by this work package (no Rust file was touched); it still
emits the pre-existing `needless_range_loop` warnings in `crates/pf-transfer/src/lib.rs`.

