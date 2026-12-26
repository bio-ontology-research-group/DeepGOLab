# reproductions

Two published baselines are reproduced here from the authors' own data and their own evaluation
code's conventions, and the same predictions are additionally scored under the official CAFA
conventions.  The second number is a new result: it has no published counterpart, and it shows how
much of a reported value is the method and how much is the protocol.

Both papers are read from the **bioRxiv preprint text**, not from the journal version:
`/mnt/data2/leechuck/gspa/literature/pfp_library_2026_12/txt/`.  Every target in the recipes
quotes the table and the line it comes from; the peer-reviewed versions may carry different
numbers.

* "paper metric" = `protfunc.metrics.deepgo_eval`, which follows `evaluate*.py` of DeepGOPlus /
  DeepGOZero: threshold grid `t/100` for `t` in `0..100`, the aspect root always removed, only
  proteins with a non-empty ground truth counted, Smin weighted by `ic(t) = log2(min over parents
  of count(parent) / count(t))` computed from the training **and** test annotations, and
  `AUPR = trapz(precision, recall)` over the threshold curve.
* "CAFA metric" = `protfunc.metrics.cafa_eval`, which follows CAFA-evaluator: grid
  `0.01 .. 0.99`, roots excluded, proteins without a prediction counted in the recall but not in
  the precision, and information accretion from the **training** labels only.  `cafa_eval` has no
  AUPR, so the weighted Fmax is given on the AUPR rows instead, marked `(wFmax)`.

Reproduce with:

    export PROTFUNC_DATA=...
    protfunc run recipes/deepgoplus_cafa3_baselines.yaml
    protfunc run recipes/deepgozero_swissprot_baselines.yaml

## CAFA3 (DeepGOPlus, Kulmanov & Hoehndorf 2020)

`cafa3_deepgoplus`, split `time_cafa3` (60,156 train / 6,685 valid / 3,328 test), trained on
train+valid as their `train_data.pkl` is.  **All 27 targets are within tolerance**, 22 of them
exact to three decimals; run time 101 s, peak memory 2.9 GB.

`naive` is the Naive baseline as their `evaluate_naive.py` computes it — the score of a term is
its training frequency divided by the frequency of the *most frequent* term of the aspect.  The
paper's Equation 1 instead divides by the number of training proteins.  `naive_paper` is that
second version; it gives the same Fmax and Smin (both are threshold-maximised over a rescaling)
but a different AUPR.  The published AUPR matches the code, not the equation.


| predictor | aspect | metric | published | ours (paper metric) | ours (CAFA metric) |
|---|---|---|---|---|---|
| naive | mf | fmax | 0.290 | 0.290 | 0.290 |
| naive | mf | smin | 10.733 | 10.733 | 11.294 |
| naive | mf | aupr | 0.130 | 0.130 | 0.213 (wFmax) |
| naive | bp | fmax | 0.357 | 0.357 | 0.357 |
| naive | bp | smin | 25.028 | 25.028 | 19.116 |
| naive | bp | aupr | 0.254 | 0.254 | 0.283 (wFmax) |
| naive | cc | fmax | 0.562 | 0.562 | 0.562 |
| naive | cc | smin | 8.465 | 8.465 | 7.486 |
| naive | cc | aupr | 0.456 | 0.456 | 0.396 (wFmax) |
| naive_paper | mf | fmax | – | 0.290 | 0.290 |
| naive_paper | mf | smin | – | 10.733 | 11.294 |
| naive_paper | mf | aupr | – | 0.158 | 0.213 (wFmax) |
| naive_paper | bp | fmax | – | 0.357 | 0.357 |
| naive_paper | bp | smin | – | 24.993 | 19.116 |
| naive_paper | bp | aupr | – | 0.273 | 0.283 (wFmax) |
| naive_paper | cc | fmax | – | 0.562 | 0.562 |
| naive_paper | cc | smin | – | 8.465 | 7.486 |
| naive_paper | cc | aupr | – | 0.465 | 0.396 (wFmax) |
| diamond_blast | mf | fmax | 0.431 | 0.431 | 0.431 |
| diamond_blast | mf | smin | 10.233 | 10.238 | 10.670 |
| diamond_blast | mf | aupr | 0.178 | 0.177 | 0.416 (wFmax) |
| diamond_blast | bp | fmax | 0.399 | 0.399 | 0.399 |
| diamond_blast | bp | smin | 25.320 | 25.293 | 20.172 |
| diamond_blast | bp | aupr | 0.116 | 0.116 | 0.360 (wFmax) |
| diamond_blast | cc | fmax | 0.506 | 0.505 | 0.505 |
| diamond_blast | cc | smin | 8.800 | 8.779 | 7.907 |
| diamond_blast | cc | aupr | 0.142 | 0.142 | 0.428 (wFmax) |
| diamond_score | mf | fmax | 0.509 | 0.509 | 0.509 |
| diamond_score | mf | smin | 9.031 | 9.031 | 9.309 |
| diamond_score | mf | aupr | 0.340 | 0.340 | 0.483 (wFmax) |
| diamond_score | bp | fmax | 0.427 | 0.427 | 0.427 |
| diamond_score | bp | smin | 22.860 | 22.860 | 17.565 |
| diamond_score | bp | aupr | 0.267 | 0.267 | 0.391 (wFmax) |
| diamond_score | cc | fmax | 0.557 | 0.557 | 0.557 |
| diamond_score | cc | smin | 8.198 | 8.198 | 7.236 |
| diamond_score | cc | aupr | 0.335 | 0.335 | 0.472 (wFmax) |


## UniProtKB/Swiss-Prot (DeepGOZero, Kulmanov et al. 2022)

`deepgozero_swissprot`, splits `identity50_{aspect}`, DIAMOND database = train+valid as
`run_diamond.sh` builds it.  **Fmax is exact for all three aspects and Smin passes for MF and CC;
BP Smin misses by 0.001 over its tolerance and the three AUPR values are too low.**  Both
differences were traced to their cause (below).  The paper has no Naive row, so Naive is reported
without a target.


| predictor | aspect | metric | published | ours (paper metric) | ours (CAFA metric) |
|---|---|---|---|---|---|
| naive | mf | fmax | – | 0.326 | 0.326 |
| naive | mf | smin | – | 14.791 | 15.227 |
| naive | mf | aupr | – | 0.191 | 0.270 (wFmax) |
| naive | bp | fmax | – | 0.312 | 0.312 |
| naive | bp | smin | – | 49.814 | 38.184 |
| naive | bp | aupr | – | 0.216 | 0.255 (wFmax) |
| naive | cc | fmax | – | 0.598 | 0.598 |
| naive | cc | smin | – | 12.203 | 10.946 |
| naive | cc | aupr | – | 0.476 | 0.411 (wFmax) |
| diamond_score | mf | fmax | 0.623 | 0.623 | 0.623 |
| diamond_score | mf | smin | 10.145 | 10.133 | 10.362 |
| diamond_score | mf | aupr | 0.380 **✗** | 0.325 | 0.581 (wFmax) |
| diamond_score | bp | fmax | 0.444 | 0.444 | 0.444 |
| diamond_score | bp | smin | 45.040 **✗** | 44.989 | 34.224 |
| diamond_score | bp | aupr | 0.313 **✗** | 0.268 | 0.399 (wFmax) |
| diamond_score | cc | fmax | 0.581 | 0.581 | 0.581 |
| diamond_score | cc | smin | 11.092 | 11.090 | 9.916 |
| diamond_score | cc | aupr | 0.352 **✗** | 0.288 | 0.471 (wFmax) |

The MLP on InterPro domains of Tables 3–5 is part of the same recipe
(`protfunc run recipes/deepgozero_swissprot_baselines.yaml`); see `reports/recipes.md` for where
that run stands.

### Why the BP Smin is 44.989 and not 45.040

Smin is entirely determined by the information content, and the information content is a count
over annotation lists.  Two things had to be matched before MF and CC agreed:

1. `calculate_ic` takes the minimum over **all** parents of a term, including `part_of` parents in
   another aspect, and counts them in whole-protein annotation lists.  Our per-aspect label matrix
   has only this aspect's terms.  `weights.scope: dataset` fixes that; it moved MF Smin from
   10.913 to 10.133 against a published 10.145.
2. The counts come from train + valid + test, as `evaluate.py` does.

What is left is the term space itself.  `tests/integration/probe_ic_deepgozero.py` recomputes the
information content directly from the authors' per-aspect pickles and scores the same prediction
with it: BP Smin 45.008, i.e. inside the 0.05 tolerance.  The residual 0.02 between 44.989 and
45.008 is our dataset builder resolving alternative ids to their primary term and dropping terms
that are obsolete in the pinned GO release, which changes a few counts.  This is a difference in
the data preparation, not in the metric, and it is not worth changing the dataset for: the dataset
module documents the published term counts, and changing them would break its own tests.

### Why the AUPR values are too low

`evaluate.py` builds a **dense** score vector over all of `terms.pkl` for every protein and scores
it at thresholds `0.0, 0.01, ... 1.0`.  At threshold 0.0 the comparison `score >= 0.0` is true for
every term, so the first point of the curve predicts the entire term space for every protein:
for MF that is precision 0.001630 at recall 1.000000.  `np.trapz` then adds a trapezoid that
stretches to recall 1 and contributes about 0.055 of their AUPR.

Our predictions are sparse matrices, and a sparse matrix cannot hold an explicit zero: a term that
received no score is simply absent, so the threshold-0 point covers only the terms a predictor
actually scored.  `tests/integration/probe_aupr_deepgozero.py` reconstructs their curve and
replaces that one point: **AUPR 0.3805 against a published 0.380**.  The remaining 100 points of
the curve agree.

This is a representational difference, and the published value is an artefact of evaluating a
dense vector of mostly-zero scores.  We did not add the artificial point to our own numbers.  The
Fmax is unaffected because that first point has an F of 0.003.

### Observation: the two protocols agree on Fmax and disagree on Smin

In every row above the CAFA Fmax equals the DeepGO Fmax to three decimals.  The two
protocols differ in the threshold grid and in how a protein without a prediction is handled, and
on these benchmarks neither matters: every test protein has a non-empty truth and every predictor
scores something for nearly every protein.  Smin, by contrast, differs by up to 11 units in BP
(44.99 vs 34.22), purely because of the weights: DeepGO's information content is computed from the
test annotations as well and is not the information accretion of CAFA.  A Smin is only comparable
between papers that use the same weighting.

### Why the MLP on InterPro domains missed all nine targets

The first version of the `mlp` predictor in `recipes/deepgozero_swissprot_baselines.yaml` reached
MF Fmax 0.631 against a published 0.657 and MF Smin 10.445 against 9.857, and missed in all three
aspects.  Reading `deepgozero/deepgopro.py` against the recipe line by line found four
differences, none of them in the architecture itself:

1. **Dropout 0.1 instead of 0.3.**  `MLPBlock` takes `dropout=0.3` as its default and
   `DGPROModel` never overrides it.
2. **No learning-rate schedule.**  `train_deepgopro.py` wraps the Adam optimiser in
   `MultiStepLR(milestones=[1, 3], gamma=0.1)`: the learning rate drops from 1e-3 to 1e-4 after
   the second epoch and to 1e-5 after the fourth.  Without it the model never settles.
3. **Early stopping after 6 epochs without improvement.**  They do not early-stop at all: they run
   all 256 epochs and keep the state with the lowest validation loss.  The recipe now sets
   `patience: 256`, which is the same thing expressed in our trainer.
4. **Output layer over all propagated terms instead of over `terms.pkl`.**  Their output layer has
   one unit per term of `terms.pkl`.  The new per-predictor `terms: paper` option says so.

Batch size 37, 256 epochs, Adam at 1e-3 and the residual block were already right.
`tests/recipes/test_published_hyperparameters.py` pins all of these against the authors' code, so
a later edit of the recipe cannot silently drift away from them again.

## CAFA3: DeepGOCNN and DeepGOPlus (Kulmanov & Hoehndorf 2020, Table 2)

`recipes/deepgoplus_cafa3.yaml`.  Targets are lines 349-350 of the preprint text:

    DeepGOCNN   0.420  0.378  0.607    9.711  24.234  8.153    0.355  0.323  0.616
    DeepGOPlus  0.547  0.470  0.625    8.660  22.514  7.804    0.489  0.405  0.631

### Their predictions under our metric: exact on all nine numbers

Before training anything, `tests/integration/probe_published_deepgoplus.py` scores the authors'
own `predictions.pkl` (shipped inside `data-cafa.tar.gz`) with `protfunc.metrics.deepgo_eval`.
Nothing of our dataset builder, our featurisers, our models or our training code takes part; only
the ontology reader and the metric do.  The result is Table 2 line 349 **to three decimals in all
nine cells** (n = 1137 MF / 2392 BP / 1265 CC test proteins):

| | MF | BP | CC |
|---|---|---|---|
| Fmax | 0.420 | 0.378 | 0.607 |
| Smin | 9.711 | 24.234 | 8.153 |
| AUPR | 0.355 | 0.323 | 0.616 |

`tests/integration/test_real_recipes.py::test_published_deepgocnn_predictions_reproduce_table_2`
asserts this.  Any remaining difference in our own DeepGOCNN row is therefore a difference in
training or in the data, never in the evaluation.

### Their weights in our model: the architecture is exactly theirs

`tests/integration/probe_keras_weights_deepgoplus.py` goes one step further than the prediction
probe.  It reads the authors' trained checkpoint `model.h5` (654 MB, inside the same tarball) as
plain HDF5 -- 16 convolution kernels of shape `(k, 21, 512)` for k = 8, 16, ..., 128 and a
`dense_out` kernel of shape `(8192, 5220)`, which is our `deepgocnn` encoder and our `flat` scorer
exactly -- transposes each array into the PyTorch layout and runs OUR forward pass on the test
sequences encoded by OUR one-hot featuriser:

    64 test proteins x 5220 terms
    max abs diff 1.669e-06   mean abs diff 2.915e-08
    correlation  1.00000000

against their own `predictions.pkl`.  That is float32 round-off.  The architecture, the kernel
sizes and the order they are concatenated in, the pooling, the output layer, the term order and
the sequence encoding are therefore all theirs, and any difference in a DeepGOCNN row trained here
is a difference in the **training run** alone.  The library has no Keras and does not need one:
the file is only read as arrays.  `model.h5` is not in the snapshot's `members` (it would cost
654 MB in every checkout); the probe extracts it on demand from the pinned tarball.

### Propagation has to leave the aspect

The first run of the probe reproduced MF and CC exactly but missed BP (0.375 instead of 0.378,
AUPR 0.307 instead of 0.323).  Cause: `utils.Ontology.get_anchestors` follows every
`relationship:` line of `go.obo`, so the ancestors of an MF or CC term include BP terms through
`part_of`, `regulates` and `occurs_in`.  Their `evaluate_cafa3.py` propagates a protein's whole
prediction set at once and only afterwards splits by aspect, so those cross-aspect ancestors enter
the BP prediction.  Propagating inside a single aspect's term space drops them: 1,734 of 930,673
predicted (protein, term) pairs at threshold 0.01 were missing.  Propagating over
`Ontology.term_space()` — all three namespaces — made BP exact as well.

This is why `postprocess.Propagate` gained a `full` flag and why the recipe sets
`propagate: {mode: max, full: true}`.  DiamondScore on the same dataset is the control: with
`full: true` it still gives 0.509 / 0.427 / 0.557 Fmax, 9.031 / 22.860 / 8.198 Smin and
0.340 / 0.267 / 0.335 AUPR, i.e. the published DiamondScore row unchanged
(`test_deepgoplus_cafa3_diamond_score_is_unchanged_by_full_propagation`).

### The alpha of DeepGOPlus is not the alpha in their evaluation script

The preprint gives only `S = alpha * S_DiamondScore + (1 - alpha) * S_DeepGOCNN` and no value.
Two values exist in the repository: `alphas.py` / `find_alphas.py` grid-search alpha over
0.40 .. 0.69 by validation Fmax, while `evaluate_cafa3.py` hardcodes mf 0.63 / bp 0.68 / cc 0.48.
Scoring their own predictions at the hardcoded values does **not** give Table 2:

| alpha | MF Fmax | BP Fmax | CC Fmax |
|---|---|---|---|
| 0.45 | 0.546 | 0.467 | 0.624 |
| 0.50 | **0.547** | 0.469 | 0.622 |
| 0.55 | 0.544 | **0.470** | 0.620 |
| 0.63 / 0.68 / 0.48 (their script) | 0.542 | 0.465 | 0.623 |
| published Table 2 | 0.547 | 0.470 | 0.625 |

The published row corresponds to roughly 0.50 (MF), 0.55 (BP), 0.45 (CC) — inside the grid of
`alphas.py` but not equal to the constants of `evaluate_cafa3.py`.  The recipe therefore follows
the code that chooses alpha rather than the code that hardcodes it: it tunes alpha per aspect on
the validation fold over the same 30-value grid, with the validation DiamondScore transferred from
the `train` fold alone (`valid_fit_folds: [train]`), which is what `valid_diamond.res` is.  No
alpha was picked by looking at the test numbers.

### DeepGOCNN trained here

Trained on IBEX (one GTX 1080 Ti, 89 min for the 12 epochs over 60,156 training sequences;
this workstation has no usable GPU and is not allowed to train).  First run, with the `flat`
scorer's own PyTorch initialisation:

| | MF | BP | CC |
|---|---|---|---|
| Fmax (published 0.420 / 0.378 / 0.607) | 0.386 | 0.377 | 0.588 |
| Smin (published 9.711 / 24.234 / 8.153) | 9.995 | 23.992 | 8.278 |
| AUPR (published 0.355 / 0.323 / 0.616) | 0.316 | 0.320 | 0.584 |

BP reproduces (Fmax 0.3766 against 0.3776, inside the 0.005 tolerance); MF and CC are 0.034 and
0.019 of Fmax short.  Two parts of the difference were measured separately.

**The score floor costs AUPR, not Fmax.**  A sparse score matrix cannot hold an explicit zero, so
the recipe drops scores below `floor: 0.01`.  Applying the same floor to the authors' own
predictions (`work/ref/floor_effect.py`, a throw-away script) changes nothing at all in Fmax or
Smin and lowers AUPR from 0.355 / 0.323 / 0.616 to **0.348 / 0.315 / 0.612**.  Against that
floored reference our BP AUPR of 0.320 is not low at all; MF and CC remain short.

**The output layer was initialised differently.**  `create_model` gives `dense_out` no
`kernel_initializer`, so Keras uses `glorot_uniform` with a zero bias, while `nn.Linear` uses
Kaiming-uniform weights and a uniform bias; for the 8,192 -> 5,220 output layer the two differ by
about a factor of two in scale, which matters in a 12-epoch run.  `FlatScorer` gained an `init`
option and the recipe now asks for the Keras one.
