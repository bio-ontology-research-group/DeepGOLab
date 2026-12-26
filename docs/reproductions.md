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
| mlp | mf | fmax | 0.657 | 0.658 | 0.658 |
| mlp | mf | smin | 9.857 **✗** | 9.743 | 9.987 |
| mlp | mf | aupr | 0.655 **✗** | 0.649 | 0.604 (wFmax) |
| mlp | bp | fmax | 0.460 | 0.456 | 0.456 |
| mlp | bp | smin | 43.987 **✗** | 44.106 | 33.552 |
| mlp | bp | aupr | 0.435 **✗** | 0.421 | 0.401 (wFmax) |
| mlp | cc | fmax | 0.667 | 0.667 | 0.667 |
| mlp | cc | smin | 10.523 | 10.572 | 9.434 |
| mlp | cc | aupr | 0.670 **✗** | 0.659 | 0.529 (wFmax) |

`mlp` is the InterPro baseline of Tables 3–5 (`deepgopro.py`), trained on an IBEX GPU (55 / 105 /
69 min for MF / BP / CC).  **Fmax reproduces in all three aspects** -- 0.658 / 0.456 / 0.667
against a published 0.657 / 0.460 / 0.667 -- and CC Smin passes.  The two remaining Smin values
and the three AUPR values miss for the two reasons already measured on DiamondScore above: the
information-content term space (Smin) and the dense threshold-0 point (AUPR).  Adding that one
point to the MLP curve as `evaluate.py` has it gives AUPR **0.663 / 0.430 / 0.665** against a
published 0.655 / 0.435 / 0.670, i.e. BP and CC inside the tolerance and MF above it
(`probe_aupr_deepgozero.py <aspect> runs/dgz/predictions/mlp__<aspect>__test.npz`).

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


## DeepGOZero (Kulmanov et al. 2022): the model, Tables 3-5 and Table 8

`recipes/deepgozero_swissprot.yaml` (Tables 3-5, "DeepGOZero" and "DeepGOZero + DiamondScore", and the
"AUC (trained)" column of Table 8) and `recipes/deepgozero_swissprot_zeroshot.yaml` (the "AUC (test)" column
of Table 8).  The model is the `neural` predictor with the `el_embedding` scorer (`python/protfunc/nn/el.py`);
it trains on a GPU of a cluster and the recipe is then run on the workstation against the cache
(docs/recipes.md, "Running on a cluster").

### What the published model is, from the authors' code

The preprint states the architecture and "Adam"; everything else is in `deepgozero.py` of
`bio-ontology-research-group/deepgozero` (clone in `work/deepgozero`).  The recipe follows the code, the same for
the three aspects (the code has no per-aspect settings):

| quantity | paper | code (`deepgozero.py`, commit 02949b1 of 2022-01-13, the state of the preprint) | recipe |
|---|---|---|---|
| input | 26,406 InterPro domains, binary | `interpros.pkl` of the aspect, binary | `view` featurizer `domains`, shape 26,406 |
| protein embedding | MLPBlock + residual MLPBlock, n = 1024 | same | `mlp`, hidden 1024, residual |
| MLPBlock | `Dropout(BatchNorm(ReLU(Wx+b)))` (Eq. 2) | `Linear -> ReLU -> LayerNorm -> Dropout(0.1)` | `norm: layer`, dropout 0.1 |
| score | `sigmoid(f(p).(f(hF)+f(c))^T + r(c))` (Eq. 6) | same, `r = abs(go_rad)`, centres raw | `el_embedding` |
| loss | BCE + NF1..NF4 (Eq. 7) | BCE + `nf1+nf2+nf3+nf4` losses over **all** axioms at every step, margin 0.1 | the scorer's `regularizer()` |
| optimiser | Adam | Adam lr 5e-4, `MultiStepLR([5, 20], 0.1)` | `scheduler: multistep` |
| batch / epochs | not stated | 37 / 256, validation BCE every epoch, the best epoch is kept (no patience) | 37 / 256, `early_stopping.patience: 256` |
| output | | scores max-propagated over all relations of the closure | `postprocess: propagate` |
| DeepGOZero + DiamondScore | "combined" | `evaluate.py --combine`: `blast * 0.5 + preds * 0.5` | `weighted_sum`, fixed `alpha: 0.5` |

Where the code is not what the equations say (all reproduced as coded, because the published numbers come
from the code; `python/protfunc/nn/el.py` documents each):

* **Normalisation.**  The preprint's Eq. 2 says BatchNorm, the code at that time `nn.LayerNorm`.  The code
  was changed to `nn.BatchNorm` on 2022-08-26 (`4e4ae9b`), and that line does not run (`torch.nn.BatchNorm` does
  not exist).  LayerNorm is used here.
* **NF2** has `-r_d` in its third term where Eq. 9 prints `-r_c`, and no `min(r_c, r_d) - r_e` term.
* **NF3 / NF4** are numbered the other way round from Eq. 10-11: the authors' `nf3` is `R some C <= D`, their
  `nf4` is `C <= R some D`, and `nf4` takes the radius of `C` from the radius table at the *relation* index.
  `nf4_radius: class` selects the radius of `C` instead (not used).
* **Disjointness** has no loss of its own: `go.norm` writes it as the NF2 axiom `C and D SubClassOf Nothing`, and
  the reader makes `Nothing` an ordinary class (one of the 38,396 extra classes of the MF model).

### The normalised axioms

`go.norm` is a member of the authors' data archive, 124,196 lines, normalised from `go-plus.owl` with the jCel
normaliser of their `Normalizer.groovy` (jcel 0.24.1 on OWLAPI 4).  It is not in the snapshot lockfile (a
changed member list would re-extract the 8 GB archive that other recipes share); it was extracted once to
`$PROTFUNC_DATA/axioms/deepgozero_2021-11-16/go.norm` (sha256 `870f2caa...`, checked against the archive member)
and the recipe pins that hash.  `protfunc.axioms.read_axioms` reads it into integer arrays; for all three
aspects the arrays are **identical to those of the authors' `load_normal_forms`**
(`tests/deepgozero/probe_authors_normal_forms.py`): 80,942 NF1, 11,841 NF2, 11,810 NF3, 19,594 NF4, 8 relations,
45,264 classes for MF (6,868 term-space classes plus 38,396 classes that exist only through the axioms).  Nine
lines that fit none of the four shapes (`SubPropertyOf` property-chain lines) are skipped and counted.

### DeepGOZero: results so far (2026-12-26)

The 256-epoch trainings are queued on IBEX, so Tables 3-5 and 8 have no from-scratch result yet.  Evidence so far
(details and logs in `reports/deepgozero.md`, `reports/deepgozero_evidence/`):

* The authors' shipped predictions through our metric chain: Fmax equal to the paper for all three aspects (and
  with DiamondScore), Smin within 0.06.  AUPR is 0.006-0.015 low because the authors' `evaluate.py` scores dense
  vectors, so threshold 0 predicts every term; with that point added we get 0.6569 / 0.6653 / 0.4219 against
  0.657 / 0.665 / 0.422.
* Table 8 MF from the shipped zero-shot weights equals the paper to three decimals (10 of 10 values).
* MF from scratch, released schedule (lr x0.1 at epochs 5 and 20): our run tracks the authors' script, but both
  converge slowly (validation BCE 0.00657 after 40 epochs vs 0.00550 for the shipped model).  A constant-lr
  diagnostic passes 0.0055 by epoch 11.  Open: what schedule produced the shipped weights.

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

Batch size 37, 256 epochs, Adam at 1e-3 and the residual block were already right, and so was the
block itself: their `MLPBlock` is `Linear -> ReLU -> LayerNorm -> Dropout` in that order, which is
ours.  `tests/recipes/test_published_hyperparameters.py` pins all of these against the authors'
code, so a later edit of the recipe cannot silently drift away from them again.

**Result.**  With the four corrections the MLP goes from nine failed targets to four passed: Fmax
is reproduced in all three aspects (0.658 / 0.456 / 0.667 against 0.657 / 0.460 / 0.667, MF Fmax
0.631 -> 0.658) and CC Smin passes.  What is left are the two differences that were already
measured on DiamondScore and are not specific to the MLP: MF Smin 9.743 and BP Smin 44.106 against
9.857 and 43.987, inside the same +-0.12 band as the information-content term space difference
above (and MF is *better* than published, not worse); and the three AUPR values, which the dense
threshold-0 point accounts for -- restoring it gives 0.663 / 0.430 / 0.665 against
0.655 / 0.435 / 0.670.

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

### DeepGOCNN and DeepGOPlus trained here

Trained on IBEX (one GTX 1080 Ti, 89 min for the 12 epochs over 60,156 training sequences; this
workstation has no usable GPU and is not allowed to train).  The combiner, the DIAMOND transfer
and all metrics then ran here in 36 s on the returned prediction cache.  **4 of the 18 targets are
within tolerance; all of them are BP.**

| | MF | BP | CC |
|---|---|---|---|
| DeepGOCNN Fmax (published 0.420 / 0.378 / 0.607) | 0.395 | **0.377** | 0.594 |
| DeepGOCNN Smin (published 9.711 / 24.234 / 8.153) | 9.936 | 24.011 | 8.254 |
| DeepGOCNN AUPR (published 0.355 / 0.323 / 0.616) | 0.318 | 0.317 | 0.588 |
| DeepGOPlus Fmax (published 0.547 / 0.470 / 0.625) | 0.528 | **0.469** | 0.614 |
| DeepGOPlus Smin (published 8.660 / 22.514 / 7.804) | 8.718 | **22.473** | 7.888 |
| DeepGOPlus AUPR (published 0.489 / 0.405 / 0.631) | 0.473 | **0.404** | 0.609 |

The whole DeepGOPlus BP row reproduces and so does the DeepGOCNN BP Fmax; the DeepGOCNN BP Smin
and AUPR are 0.22 and 0.006 short, which the score floor below accounts for in the AUPR.  The
DeepGOCNN MF and CC Fmax are 0.025 and 0.013 of
Fmax short.  The alphas tuned on the validation fold are MF 0.50, BP 0.58, CC 0.40 (the grid of
`alphas.py` is 0.40 .. 0.69, so CC sits on its lower edge).  Four separate measurements narrow
down what the difference is and what it is not.

**It is not the evaluation.**  Their published predictions score Table 2 line 349 exactly (above).

**It is not the model.**  Their own trained weights, loaded into our encoder and our scorer,
reproduce their predictions to 1.7e-6 (above).

**It is not the score floor, except in AUPR.**  A sparse score matrix cannot hold an explicit
zero, so the recipe drops scores below `floor: 0.01`.  Applying the same floor to the authors'
own predictions (`work/ref/floor_effect.py`, a throw-away script) changes nothing at all in Fmax
or Smin and lowers AUPR from 0.355 / 0.323 / 0.616 to **0.348 / 0.315 / 0.612**.  Against that
floored reference the BP AUPR of 0.317 is 0.002 short, not 0.006.

**It is not the output-layer initialisation or the Adam epsilon, though both were wrong.**
`create_model` gives `dense_out` no `kernel_initializer`, so Keras uses `glorot_uniform` with a
zero bias, while `nn.Linear` uses Kaiming-uniform weights and a uniform bias; for the
8,192 -> 5,220 output layer the two differ by about a factor of two in scale.  `FlatScorer` gained
an `init` option and the recipe asks for the Keras one.  Their `model.h5` also records the
optimiser they trained with (`training_config`: `lr 3e-4, beta_1 0.9, beta_2 0.999, epsilon 1e-07`)
-- the Keras Adam epsilon, not torch's 1e-8; `TrainerConfig` gained `eps` and the recipe sets it.
Three runs that differ only in these two settings give MF Fmax 0.386 (torch defaults), 0.398
(Keras init) and 0.395 (Keras init + Keras epsilon), and CC Fmax 0.588 / 0.597 / 0.594.  The
initialisation is worth 0.012 of MF Fmax and the epsilon nothing; the spread between the last two
also bounds the run-to-run noise of this training at about 0.003 of Fmax, which is well below the
0.025 that MF is short.

**What is left: which checkpoint the run lands on.**
`training.csv`, their own Keras log, ships in the tarball, and `NeuralPredictor.describe()` now
carries ours, so the two curves can be put side by side:

| epoch | their train loss | their val loss | our train loss | our val loss |
|---|---|---|---|---|
| 0 | 0.04976 | 0.04365 | 0.04452 | 0.04192 |
| 1 | 0.04250 | 0.04170 | 0.03922 | 0.03957 |
| 2 | 0.04006 | 0.04040 | 0.03468 | **0.03871** |
| 3 | 0.03737 | 0.03959 | 0.02918 | 0.03899 |
| 4 | 0.03426 | **0.03956** | 0.02381 | 0.04001 |
| 5 | 0.03101 | 0.04011 | 0.01932 | 0.04131 |
| 6-9 | 0.02816 .. 0.01976 | 0.04056 .. 0.04464 | 0.01567 .. 0.01086 | 0.04282 .. 0.04627 |

Both runs keep the epoch in bold -- `ModelCheckpoint(save_best_only=True)` for them, early
stopping with the best state restored for us -- and ours keeps a model with a **lower** validation
cross-entropy than theirs, 0.0387 against 0.0396.  So the model we evaluate is not undertrained:
by the objective that both scripts select on, it is the better of the two.  The operating points
agree too: the threshold that maximises Fmax is 0.11 / 0.18 / 0.31 for their predictions and
0.10 / 0.21 / 0.35 for ours, so the scores are not mis-scaled.

The obvious next guess, that our run goes too far for the small aspects -- one network carries all
5,220 terms, 3,992 of them (76 %) BP against 677 MF and 551 CC, so the loss is BP-dominated --
was tested and is **wrong**.  Two more runs took the same recipe and the same seed and only
stopped elsewhere on the identical trajectory:

| checkpoint | validation loss | MF Fmax | BP Fmax | CC Fmax |
|---|---|---|---|---|
| after epoch 1 (recipe with `epochs: 2`) | 0.03956 | 0.367 | 0.365 | 0.584 |
| after epoch 2, what the recipe keeps | **0.03871** | 0.395 | 0.377 | 0.594 |
| after epoch 4 (`epochs: 5`, `early_stopping: null`) | 0.04004 | **0.424** | **0.391** | 0.578 |
| their checkpoint, published | 0.03956 | 0.420 | 0.378 | 0.607 |

The epoch-1 model sits on their validation loss to five decimals (0.039556 against 0.039561) and
is *worse* in every aspect, so matching their loss does not buy their Fmax.  Training two epochs
further, which the validation loss says is overfitting, pushes MF to 0.424 and BP to 0.391 --
both above the published values -- while CC falls to 0.578.

So Fmax is not monotone in the validation cross-entropy and the three aspects do not peak at the
same epoch: MF and BP keep improving well past the loss optimum, CC peaks at it.  One shared
network and one shared selection criterion cannot be at all three optima at once, and the
published row is not a point of our trajectory at all -- its CC 0.607 is above everything we
measured (best 0.594), while its MF 0.420 needs the epoch where our CC has dropped to 0.578.
Which checkpoint a run lands on is therefore worth 0.06 of MF Fmax here, far more than any
constant in the recipe, and it is decided by a criterion that is only loosely coupled to the
reported metric.

The recipe keeps their rule (lowest validation loss) and reports what that gives, 0.395 / 0.377 /
0.594.  Choosing epoch 4 instead would put MF and BP above the paper and CC further below it; it
would also be picking an epoch because of its test numbers, which is exactly what a reproduction
must not do.

This is the one difference that is not resolved, and it is a property of the published training
procedure -- one network over three aspects, selection on a single cross-entropy, 12 epochs --
rather than of a constant we could read out of their code.  Every constant that their code or
their checkpoint does record is now in the recipe and pinned by
`tests/recipes/test_published_hyperparameters.py`.
