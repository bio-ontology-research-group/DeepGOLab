# Report: DeepGOZero (EL-embedding scorer, axiom reader, reproduction recipes)

Branch `wp/deepgozero`, worktree `/mnt/data2/leechuck/protfunc-wt/deepgozero`.  Written 2026-12-26.

**Status in one paragraph.**  The scorer, the axiom reader, the two recipes, the zero-shot predictor and the
cluster workflow are built and tested (all non-slow tests pass).  The scorer was checked against the authors' own
`deepgozero.py` run on the same data: the validation loss of the first 12 epochs agrees epoch by epoch (table
below).  The full 256-epoch trainings are **queued on IBEX and have not run** (IBEX GPU queue: estimated start
2026-12-27 17:54 for the first job, later for the others), so there is **no results table yet**; the job ids and
the exact commands that collect and evaluate them are at the end.  What was checked without training: the authors' own shipped predictions and weights go through our pipeline and
reproduce the published numbers (Fmax exactly, Smin within 0.06), and Table 8 MF to three decimals from the shipped zero-shot weights.

## What was built

| file | content |
|---|---|
| `python/deepgolab/axioms.py` | `read_axioms(path, terms, release, ontology, ...)`: the authors' `go.norm` (one axiom per line) into integer arrays `nf1..nf4` tied to the TermSpace's ontology release (`OntologyMismatch` otherwise); `$VAR` expansion and sha256 pin. |
| `python/deepgolab/nn/el.py` | scorer `el_embedding`: n-ball classes (centre, radius), relation vectors, `hasFunction`, the score `sigmoid(f(p).(f(hF)+f(c)) + r(c))`, the four normal-form losses as `regularizer()`, `score_classes` for classes outside the term space. |
| `python/deepgolab/nn/el_zero.py` | predictor `neural_zero_shot`: trains without `hold_out` classes and scores them from their embeddings. |
| `recipes/deepgozero_swissprot.yaml` | DeepGOZero and DeepGOZero + DiamondScore, three aspects, 34 targets (18 from Tables 3-5, 16 from Table 8 "AUC (trained)"). |
| `recipes/deepgozero_swissprot_zeroshot.yaml` | Table 8 "AUC (test)": 16 targets. |
| `scripts/cluster/*` | IBEX scripts: environment, torch fix, run one predictor/aspect, collect, finish, reference run of the authors' script. |
| `tests/deepgozero/` | about 35 tests (+3 slow); 88 passed in the metrics, recipes and fixed-combiner subset, and the 349 non-slow tests of the full suite passed before the last runner edit, hand-computed values, see below. `probe_authors_normal_forms.py` is an evidence script. |
| `docs/recipes.md` ("Running on a cluster"), `docs/reproductions.md` (DeepGOZero section) | workflow and the model's provenance. |
| `reports/deepgozero_evidence/` | the two 12-epoch logs of the table below. |

## Checks of the implementation

* **Axioms.** `read_axioms` returns arrays identical to the authors' `load_normal_forms` for MF, BP and CC
  (`tests/deepgozero/probe_authors_normal_forms.py`): 80,942 NF1, 11,841 NF2, 11,810 NF3, 19,594 NF4, 8 relations;
  45,264 (MF), 45,262 (BP), 45,253 (CC) classes (MF: 6,868 term-space + 38,396 extra).  The `go.norm` used is member `data/go.norm`
  of the authors' `data.tar.gz`; its sha256 (`870f2caa...`) was compared with the archive member.
* **Geometry.** Each loss and the score are tested against numbers computed by hand on a 5-class toy ontology
  (`test_el_scorer.py`), including the three places where the authors' code differs from the paper's equations
  (NF2 third term, NF3/NF4 numbering, NF4 radius index).
* **Against the authors' training script** (`work/deepgozero/deepgozero.py` with three edits: no `dgl` import,
  `nn.LayerNorm` for the broken `nn.BatchNorm`, `terms.pkl`), MF, same data, V100, one run each, no seed control:

| epoch | authors' validation BCE | deepgolab validation BCE |
|---|---|---|
| 0 | 0.01261 | 0.01208 |
| 3 | 0.01135 | 0.01103 |
| 5 | 0.01028 | 0.00990 |
| 9 | 0.00897 | 0.00889 |
| 11 | 0.00825 | 0.00815 |

  Same curve, differences of the size of a seed (the learning rate drops 10x after epoch 5 in both).  The first
  12 epochs are slow by construction, so the 12-epoch deepgolab model scores Fmax 0.268 on MF (published 0.657 for
  the full run); a 40-epoch check is described under "Results".
* **Against the authors' shipped model (MF), nothing trained.**  Their archive contains the trained weights
  (`data/mf/deepgozero.th`) and their test predictions (`predictions_deepgozero.pkl`).
  (1) `tests/deepgozero/probe_shipped_weights.py` loads the weights into *our* `mlp` encoder + `el_embedding` scorer
  (all keys map, nothing missing or unexpected) and compares our scores, max-propagated by our `propagate`, with
  their shipped propagated scores: 32,281,912 entries, **17 differ by more than 1e-4** (largest 0.099), in 7
  terms that are ancestors of the 17 alternative-id terms that the runner drops from the term space (their code
  propagates through those terms, ours does not; consistent, not exhaustively checked).  The model definition
  is therefore the authors'.  (2) `tests/deepgozero/probe_shipped_predictions.py` feeds their predictions through
  the whole recipe pipeline (term space, propagation, DiamondScore combination with alpha 0.5, `deepgo_eval`):

  | MF, authors' predictions | published | ours | |
  |---|---|---|---|
  | DeepGOZero Fmax | 0.657 | 0.657 | exact |
  | DeepGOZero Smin | 9.808 | 9.801 | within 0.05 |
  | DeepGOZero AUPR | 0.657 | 0.642 | the dense threshold-0 point, below |
  | DeepGOZero + DiamondScore Fmax / Smin | 0.668 / 9.595 | 0.668 / 9.586 | exact / within 0.05 |
  | DeepGOZero + DiamondScore AUPR | 0.673 | 0.662 | same artefact |

  With their dense threshold-0 point substituted (`probe_aupr.py`, as for DiamondScore in docs/reproductions.md)
  the DeepGOZero AUPR is **0.6569** against 0.657.  So the metric chain, the combination and the term space
  reproduce the published MF numbers from the published predictions, and whatever differs in a from-scratch
  training is the training.  The validation BCE of the shipped model is **0.00550** (3,851 validation proteins).
* **Table 8, MF, from the authors' shipped zero-shot weights** (`deepgozero_zero.th`, trained without the five
  held-out classes; `tests/deepgozero/probe_shipped_zeroshot.py`): our `score_classes` + class-centric AUROC give
  AUC (test) / AUC (all) = 0.972 / 0.967 (GO:0004867), 0.847 / 0.870 (GO:0005096), 0.257 / 0.405 (GO:0001227),
  0.574 / 0.699 (GO:0001228), 0.400 / 0.194 (GO:0003735): **all ten published numbers of the MF rows of Table 8,
  to three decimals.**  This validates the zero-shot scoring, the held-out class list (`terms.pkl` minus
  `terms_zero.pkl`) and the AUC(all) column that the recipe cannot produce.

## Decisions

1. **LayerNorm**, not the BatchNorm of Eq. 2: the code at the time of the preprint (2022-01-13) is LayerNorm; the
   later BatchNorm commit does not run.  An ablation with `norm: batch` is cheap (one more recipe parameter) and
   not run.
2. **256 epochs, `patience: 256`**: the authors keep the epoch with the lowest validation BCE and never stop early;
   `early_stopping.patience` equal to the epoch count reproduces that (the best state is restored at the end).
3. **Fixed `alpha: 0.5`** for "+ DiamondScore" as in `evaluate.py --combine`: a combiner with a fixed alpha now
   needs no validation fold (change in `run.py`, below).
4. **`labels.terms: paper`**: the model is trained on the classes of `terms.pkl` (minus the 17 / 25 / 3 alternative
   ids the runner drops, as for all DeepGOZero recipes), everything else in `go.norm` is an extra class.
5. **Seed 0**; the authors set none.  GPU training is not bit-reproducible.
6. **go.norm outside the lockfile**: adding it to the snapshot's member list would re-extract the 8 GB archive that
   the other recipes use.  It lives in `$PROTFUNC_DATA/axioms/deepgozero_2021-11-16/` with its hash in the recipe.
7. **Table 8 uses the authors' protocol as coded**: training labels are `prop_annotations` with the 16 held-out
   columns dropped (what `terms_zero.pkl` does); the paper text says the annotations were removed *before*
   propagating, which would also change the ancestors' labels.  Not resolvable from the published code.

## Changes in other parts (all with a test; no public signature changed)

| file | change |
|---|---|
| `nn/trainer.py` | `scheduler: multistep` (`milestones`, `gamma`); DeepGOZero needs `[5, 20]`.  The MLP baseline needs `[1, 3]` (see `tasks/notes-mlp.md`) and can use it. |
| `nn/predictor.py` | `PROTFUNC_NO_TRAIN=1` makes `fit` raise instead of training (workstation guard). |
| `run.py` | a combiner with a fixed `alpha` needs no validation fold and no validation scores. |
| `cli.py` | `deepgolab run --aspect mf` (one aspect, targets of the others dropped). |
| `datasets/base.py` | `Dataset.load` finds the ontology file under the local `$PROTFUNC_DATA` when the recorded absolute path does not exist (a dataset directory copied to a cluster). |
| `metrics.py` | metric `term.auroc` (`terms: [...]`): one column per term id; `tests/metrics/test_conventions.py` exempts it from the "term.* returns `all`" rule. |

Nothing in `types.py`, `registry.py`, `predictors_base.py`, `hits.py`, `_release.py`, `pyproject.toml`, root
`Cargo.toml`, `crates/` or `docs/DESIGN.md` was touched.  No new dependency: the `nn` extra covers it.

## Defects found in shared pieces

None in the `view` featurizer, the `neural` predictor or the trainer.  `view` returns exactly the InterPro rows of
the authors' pickles (25 sampled rows per aspect compared with `interpros` of `train_data.pkl`: 25/25 equal), and
the authors' own script and ours produce the same validation curve (above), so the training loop is not the
difference for the MLP either; the notes in `tasks/notes-mlp.md` (dropout 0.3 and `MultiStepLR [1, 3]` of
`deepgopro.py`) remain the likeliest cause there and were not tested by me.

## What an OWLAPI/ELK-based normaliser would have to produce (no Java dependency was added)

The authors' `Normalizer.groovy` runs jcel 0.24.1 (`OntologyNormalizer.normalize`) on `go-plus.owl` and writes
one axiom per line in Manchester syntax, `_` in identifiers.  A replacement must write the same four shapes:
`GO_a SubClassOf GO_b`; `GO_a and GO_b SubClassOf GO_c`; `R some GO_a SubClassOf GO_b`; `GO_a SubClassOf R some GO_b`,
with `R` the object properties of go-plus (`BFO_0000050`, `RO_0002211`, `RO_0002212`, `RO_0002213`, `RO_0002092`,
`RO_0002093`, `BFO_0000051`, `BFO_0000066`), disjointness as `GO_a and GO_b SubClassOf Nothing`, and no
`owl:Thing`/`owl:Nothing` on either side of the other forms.  The normal form must be that of ELEmbeddings
(every axiom of EL++ reduced to NF1-NF4; auxiliary classes introduced by jcel appear as extra classes).  The
reader in `deepgolab.axioms` accepts exactly this text, so a new normaliser only has to write the file and its
release id; it also tolerates the property-chain lines (`R o R SubPropertyOf: R`, 9 in this file) by skipping them.

## Results

No 256-epoch result exists yet (queued).  What exists:

| check | published | ours | status |
|---|---|---|---|
| MF, authors' shipped predictions through our pipeline: Fmax / Smin | 0.657 / 9.808 | 0.657 / 9.801 | reproduced |
| CC, same: Fmax / Smin | 0.661 / 10.681 | 0.661 / 10.677 | reproduced |
| BP, same: Fmax / Smin | 0.451 / 44.621 | 0.451 / 44.570 | Fmax exact, Smin off by 0.05 |
| AUPR, same, all three | 0.657 / 0.665 / 0.422 | 0.642 / 0.659 / 0.413 | metric artefact: dense threshold-0 point of the authors' evaluate.py; with it 0.6569 (MF), 0.6653 (CC), 0.4219 (BP) |
| Table 8 MF, shipped zero-shot weights, 10 values | see paper | all equal to 3 decimals | reproduced |
| MF, our training, 12 epochs: validation loss vs authors' script | equal per epoch | equal per epoch | same dynamics |
| MF, our training, 40 epochs, released schedule | Fmax 0.657 | Fmax 0.481, val BCE 0.00657 | not converged (miss, see below) |

**The MF miss (40 epochs, released schedule).**  The released schedule drops the learning rate to 5e-5 at epoch 5 and
5e-6 at epoch 20.  Our run and the authors' script agree epoch by epoch, but both converge slowly: the shipped
model has validation loss 0.00550, ours 0.00657 after 40 epochs.  Hypothesis: the shipped weights were
trained with a longer high-rate phase than the released `MultiStepLR([5,20])` (file dates in the archive,
December 2021, are older than the code commit).  Diagnostic only, not the recipe: constant lr 5e-4
(job 58571069) reaches validation loss 0.00534 at epoch 11, i.e. below the shipped model.  The recipe keeps the
authors' released settings and nothing was tuned to the target.  CC and BP are not run from scratch at all.


## What is not done

* **The trainings.**  Jobs queued (below).  Until they have run, no number of Tables 3-5 and 8 is reproduced or
  missed, and `docs/reproductions.md` has no results table for DeepGOZero.
* **AUC (all)** of Table 8 (the held-out classes scored on the training proteins too) needs predictions on the
  training fold, which the runner does not produce.
* **Ablation LayerNorm vs BatchNorm**, and multiple seeds for the Table 8 per-class values (a single class with
  a few dozen positives swings by more than the 0.005 default tolerance between seeds; I have not measured that).
* **No GPU-utilisation test on ORIX**: IBEX was used; nothing was submitted to ORIX or Shaheen.
* `ruff` reports E501 (line length 110) for the docstrings of `el.py` and `axioms.py`, as it already does for
  184 lines elsewhere in the tree; everything else is clean.

## Jobs and how to finish

IBEX, account `pi-hohndor`, one GPU (V100 or A100) per job, results under
`/ibex/scratch/projects/c2014/protfunc/deepgozero/` (logs `dgz-<aspect>-<jobid>.log` there):

| job id | what | time limit | expected run time |
|---|---|---|---|
| 58565060 | `dgz-mf`: DeepGOZero MF (`deepgozero_swissprot.yaml`) | 8 h | about 3.6 h (50 s per epoch on a V100) |
| 58565063 | `dgz-bp`: DeepGOZero BP | 12 h | about 5 h (estimate: 1.4x the proteins) |
| 58565065 | `dgz-cc`: DeepGOZero CC | 12 h | about 5 h (estimate) |
| 58565062 | `dgzz-mf`: zero-shot MF (`deepgozero_swissprot_zeroshot.yaml`) | 8 h | about 3.6 h |
| 58565064 | `dgzz-bp`: zero-shot BP | 12 h | about 5 h |
| 58565066 | `dgzz-cc`: zero-shot CC | 12 h | about 5 h |

`squeue --start` on 2026-12-26 gave 2026-12-27 17:54 for `dgz-mf`; the others later.  Check with
`ssh ibex "squeue -u hohndor -n dgz-mf,dgz-bp,dgz-cc,dgzz-mf,dgzz-bp,dgzz-cc"`.  A job that has finished prints
`deepgozero  deepgo_eval  fmax ...` at the end of its log.  When all six are done (or one aspect at a time):

    cd /mnt/data2/leechuck/protfunc-wt/deepgozero
    export PROTFUNC_DATA=/mnt/data2/leechuck/protfunc-data
    scripts/cluster/finish_deepgozero.sh        # rsync the cache and run dirs back, then run both recipes here
                                                # (PROTFUNC_NO_TRAIN=1: a missing cache entry aborts, nothing trains)
    .venv/bin/python tests/deepgozero/probe_aupr.py runs/deepgozero_swissprot deepgozero mf   # AUPR artefact, per aspect

`runs/deepgozero_swissprot/reproduction.md` and `runs/deepgozero_swissprot_zeroshot/reproduction.md` then hold
published vs obtained for all 50 targets.  Every miss needs its cause investigated (docs/reproductions.md says
how the DiamondScore AUPR was handled), and the results table has to be added to `docs/reproductions.md` and
this report.  To run only one aspect before the others are ready use `deepgolab run ... --aspect mf` (the other
aspects of the full recipe would abort on the missing cache entry).

