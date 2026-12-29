# Report: DeepGO-SE dataset and baselines

## Built
* `snapshots/deepgo_se.yaml`: archive pinned (sha256 80cc5446...7a44, 7,062,285,322 bytes, checked twice), only
  go.obo / terms.pkl / interpros.pkl unpacked.
* `python/deepgolab/datasets/deepgozero.py` (`build_se`): streams the 3.7 GB aspect pickles from the tar (nothing on disk),
  writes the shipped `esm2` column into an EmbeddingStore (view `embedding:esm2_t36_3B`, 2560-d float32, 76,548 sequences,
  0 mismatches across aspects), optional `diamond: true` hit views. `base.py`: embedding views save/load, relocation of
  ontology path (same hunk as the deepgozero branch) and of the store; `SparseView.get` no longer copies the whole matrix.
* `recipes/deepgose_baselines.yaml` (18 targets), `recipes/deepgose_mlp_seeds.yaml`, `scripts/cluster/deepgose_*`,
  docs/datasets.md, docs/recipes.md ("Running on a cluster"), docs/reproductions/deepgose.md.
* `PROTFUNC_NO_TRAIN=1` guard in `run.py` (`NeuralPredictor.trains = True`) with a test: the workstation refuses to train.

## Results
See docs/reproductions/deepgose.md. Naive 9/9. InterPro MLP: MF Fmax and Smin pass, MF AUPR misses by 0.020
(0.0085 after the dense-threshold-0 correction, rest open). ESM2 MLP (no target) and DiamondScore (no target) reported.

## Findings
* Table 6 of the paper is wrong in the MFO and CCO split cells; real MF split 38,533/1,901/2,845, CC 52,072/2,964/4,221.
* The paper has no DiamondScore and no "MLP (ESM2)" row; "MLP" is the InterPro one.
* deepgo2's `train_mlp.py` has no LR schedule (unlike DeepGOZero's `deepgopro.py`); noted in tasks/notes-mlp.md.
* IBEX: `--partition=gpu` is rejected; default torch wheel (CUDA 13) falls back to CPU, needs the cu126 build.

## Changes in other parts
`run.py` (NO_TRAIN guard), `nn/predictor.py` (`trains = True`), `datasets/base.py`, `_convert.frame_columns(columns=)`.

## Not done / not verified
* **Pending jobs on IBEX** (results not in this report): InterPro MLP CC 58570428, BP 58570608; seed check 58574259, 58574261.
  Collect and evaluate: `export PROTFUNC_DATA=/mnt/data2/leechuck/protfunc-data;
  scripts/cluster/deepgose_collect.sh ibex:/ibex/scratch/projects/c2014/protfunc/deepgose recipes/deepgose_baselines.yaml runs/deepgose`
  (same with `recipes/deepgose_mlp_seeds.yaml`). Then fill the BP/CC rows in docs/reproductions/deepgose.md.
* neXtProt, group counts of Table 6, one seed only, ESM2 vectors not re-extracted (rest on code and dimension).
* The full suite passed (333 passed, 12 skipped) before the last small edits; the new tests were run separately.
* An accidental bare `git stash` was undone at once (applied by SHA, entry dropped); nothing lost.

## What the DeepGO-SE recipe will need
EL-embedding scorer with normal forms from `go.norm` / `go-plus.norm` (in the archive, add to `members`), hidden/embed
2560, Adam 5e-4, MultiStepLR [5, 20], 128 epochs, BCE + EL loss, 10 models per aspect (`-mi`), top 6 by validation loss,
avg/min/max combination (`evaluate_entailment.py`), `embedding:esm2_t36_3B` as input view, PPI graphs for the GAT variants.
