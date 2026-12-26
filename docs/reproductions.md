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
