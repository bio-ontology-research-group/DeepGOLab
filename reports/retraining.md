# Why retrained protein function predictors differ

27 December 2026 · deepgolab

[Latest reproduction results and outstanding tests](reproduction-status.md)

**Scoring choices explained several discrepancies.** With the same predictions, the three DeepGOCNN and DeepGOPlus runs now match 17, 16 and 15 of 18 targets. DeepGOZero needs full rankings for its per-term scores. For TALE+, the similarity transfer baseline matches all six targets, while the neural and combined results still differ from the paper.

## Latest findings, 27 December at 22:30 Riyadh

I replayed saved outputs before changing the training settings. All comparisons use the existing targets and tolerances. Earlier sections below record intermediate results.

### TALE and TALE+

[Full comparison and repeatable commands](../benchmarks/TALE.md). All nine released networks passed a direct TensorFlow prediction check. Matching the DIAMOND database build and rounding after each hit reproduced 6 of 6 similarity scores. The two no-hit rules explain a further difference. Using Equation 6 with a zero similarity vector yields 4 of 6 published TALE+ scores with author weights. The release script's full neural weight on queries with no hits yields 0 of 6. The authors' own network weights reproduce 4 of 6 TALE scores. Retraining reproduces 2 of 8 available TALE and TALE+ scores. The biological process ensemble is unfinished.

### DeepGOCNN and DeepGOPlus

The [released evaluator](https://github.com/bio-ontology-research-group/deepgoplus/blob/8e8dcb1be7f1bfd5beed11893dacc4132213ea19/evaluate_cafa3.py) includes every CNN output at zero, then adds its ancestors. The old recipe dropped small scores before this step. Simply declaring every ontology term predicted at zero would also include thousands of terms the network cannot produce. The new metric setting `joint_zero_from: deepgocnn` uses the 5,220 output terms and their ancestors. For the blend it also includes the search hits outside that set for each protein. Other thresholds retain their original predictions.

| Run | [Earlier](deepgoplus-seeds.json) | [Corrected zero](deepgoplus-zero-corrected.json) | [Also fix blend weights](deepgoplus-fixed-weights.json) |
|---|---:|---:|---:|
| IBEX seed 0 | 14/18 | 17/18 | 13/18 |
| ORIX seed 1 | 12/18 | 16/18 | 12/18 |
| ORIX seed 2 | 12/18 | 15/18 | 12/18 |

All 18 precision–recall areas across the three runs now pass. Fmax and semantic distance changed by less than 0.000000000001. The mean of the three runs passes 17 of 18 targets. Thirteen targets pass in every run. The mean miss is DeepGOPlus molecular function Fmax at 0.54048 against 0.547. The seed comparison also changes GPU type between IBEX and ORIX.

I separately fixed the similarity coefficients to the authors' evaluation values of 0.63, 0.68 and 0.48 for molecular function, biological process and cellular component. That reduced the match count in all three runs. I kept the original validation selection as the main comparison. The library still propagates component scores before blending. Saved sparse outputs cannot recover score contributions below 0.01 for nonzero thresholds after blending. A further test would require raw unpropagated scores.

To repeat, set `PROTFUNC_NO_TRAIN=1` and use the original run recipe with the new `joint_zero_from` option in the `deepgo_eval` parameters. Import the corresponding original run with `--predictions-from`. The three sources here are `runs/controls-20261227/keras_adam`, `runs/cnn-20261227/score-1` and `runs/cnn-20261227/score-2`. The fixed-weight control replaces the combiner grid with the three fixed coefficients, keyed by full namespace name.

### DeepGOZero and the InterPro baseline

**29 December update.** The [journal replay](deepgozero-journal.json) supersedes the preprint comparison below for Table 8. All 16 trained rankings match the final publication. See the [version comparison](score-discrepancies.md#journal-table-8).

[Replaying the saved predictions](deepgozero-replay.json) reproduces all 9 protein-level targets for DeepGOZero and all 9 for its InterPro baseline. This checks the scoring procedure. The original retrained InterPro baseline matches 6 of 9, and the retrained DeepGOZero network still differs from the released network.

[Term ranking check](deepgozero-rank.json). The standard recipe used to discard scores under 0.01. That is safe for the positive thresholds of the standalone protein score. It creates ties in the ranking of proteins for each function. With the archived predictions, the number of matches for Table 8 rises from 0 of 16 after clipping to 13 of 16 with all scores retained. All five molecular function scores pass without clipping. For the structural constituent of ribosome, 59 of 4,712 proteins are positive. The authors’ predictions give 0.9395 with full precision and 0.8174 after clipping. Our original retrained result of 0.823 used clipped predictions. Its full ranking is unrecoverable from those files. The three remaining misses for archived predictions are biological process terms.

The standard recipe now keeps all positive scores for the 16 Table 8 terms. All 16 are leaves within their respective output vocabularies. Additional propagation made no difference on the archived predictions. The zero-shot predictor already preserves all positive scores in its held-out columns. I staged only the retention change for the pending standard IBEX runs and kept the previous cluster files under `ranking-fix-20261227/before`. For the completed molecular function run we have no retained model or low scores, so the historical term comparisons are provisional. A new run is needed.

For a repeat, use the [pinned release](../snapshots/deepgozero_swissprot.yaml), extract the three branches' predictions_deepgozero.pkl and predictions_mlp.pkl files preserving the directory structure, and supply the dataset cache built with published annotation counts. The rank check uses “raw” for the scores as shipped, which may already contain propagated values.

```bash
python benchmarks/deepgozero_rank.py "$ARCHIVE_DATA" "$PREDICTION_DATA"
python benchmarks/deepgozero_replay.py "$DGZ_DATASET" "$PREDICTION_DATA"
```

### DeepGO-SE

I checked the [reference annotation routine](https://github.com/bio-ontology-research-group/deepgo2/blob/58bb521c4199119f5410c55e6bd643077b85cfad/deepgo/metrics.py) against our InterPro predictions. With the same annotations and information-content weights, all nine [scores](deepgose-compare.json) agree within 0.000001. The test runs upstream code at the 100 positive thresholds and calculates the all-output zero point algebraically. It isolates scoring and shares the library's input preparation. Five of nine InterPro targets remain outside tolerance.

The upstream trainer averages validation losses by batch. The library averages them by protein. With batches of 37 the last batches contain 14, 21 and 4 proteins respectively. Thus a protein in the last cellular component batch receives about nine times as much weight as one in a full batch upstream. The old outputs lack per-batch validation losses for every epoch. We cannot infer whether the selected epoch would change. A controlled follow-up should record both validation summaries during one run and compare the selected epochs before looking at test labels.

```bash
python benchmarks/deepgose_compare.py work/deepgo2 "$SE_DATASET" runs/check-20261227/deepgose_baselines
```

## Evidence from the same predictions

| Evaluation | DiamondScore | InterPro network | Total |
|---|---|---|---|
| Original library | 5 of 9 | 4 of 9 | 9 of 18 |
| Restore the zero threshold | 8 of 9 | 6 of 9 | 14 of 18 |
| Also use original annotation counts | 9 of 9 | 6 of 9 | 15 of 18 |

I verified that the three comparisons used the same cached predictions. Both changes implement the [authors' evaluation](https://github.com/bio-ontology-research-group/deepgozero/blob/main/evaluate.py). At zero the authors include every term in their output vector. They count original annotations across categories to weight errors. The library now supports both choices explicitly. Test labels enter the historical scoring weights only. Model training and selection never use them. No target or tolerance changed.

The [remaining differences](../docs/reproductions.md#uniprotkbswiss-prot-deepgozero-kulmanov-et-al-2022) are molecular function precision–recall area and semantic distance for molecular function and biological process. [DeepGO-SE baselines](../docs/reproductions/deepgose.md) still match 13 of 18 after the zero-threshold correction. Neither comparison establishes the performance of the full ontology-aware model.

## Which training history belongs to DeepGOCNN?

The [audit](deepgoplus_training_audit.json) used the released weights, training labels and validation predictions. The test set played no part.

- The archive dates the model to 10 March 2019 and the log to 13 March. The best log entry is on the fifth pass, with validation loss 0.039561. The checkpoint has 5,640 optimizer steps. With 60,156 training proteins and batches of 32, there are 1,880 steps per pass, hence three passes. The previous library run also selected its third pass.
- The checkpoint reproduces all 5,220 output scores for each of 16 sampled validation proteins within 0.000002. The 6,685 saved validation rows give a mean binary cross-entropy of 0.038799, close to the library's 0.038707. The archived log does not establish which checkpoint the authors released.
- The [March 2019 generator](https://github.com/bio-ontology-research-group/deepgoplus/blob/4eafc390446e81f2442fc26662605e16f978be8e/deepgoplus.py#L273-L324) randomizes the row order once and repeats it. Its default batch size was 128. The saved Adam state supports an override to 32. For the output bias, the first moment is an exponential average of predicted probability minus label, divided by the output count. Adding the corresponding label average back must give a nonnegative probability. Among batch sizes 16, 32, 64, 128 and 256, only 32 passes this check under the fixed-order assumption. This is an inference, not a recovered command.
- All training and validation IDs match the original seeded partition in order. All sequences agree. The full file differs from the split files in five output labels on one training protein. All controls keep the same labels as the original library run.
- Matching the numeric epsilon alone did not reproduce the [TensorFlow 1.12 Adam rule](https://github.com/tensorflow/tensorflow/blob/v1.12.0/tensorflow/python/keras/optimizers.py#L466-L488). Its denominator uses the second moment before bias correction. The [Glorot initializer](https://github.com/tensorflow/tensorflow/blob/v1.12.0/tensorflow/python/ops/init_ops.py#L470-L480) also truncates at two standard deviations and compensates for the lost variance.

## Retraining comparisons

The starting point is the existing DeepGOCNN and DeepGOPlus recipe with 4 of 18 scores matched. Each row below adds one change to the preceding configuration. The initial seed, validation rule, stopping rule, scoring conventions and tolerances stay fixed. Each run evaluates the selected model in all three categories. The differences are conditional on that order of changes. A single seed cannot establish training variability.

| Added change | DeepGOCNN | DeepGOPlus | Total |
|---|---|---|---|
| Original library run | 1/9 | 3/9 | 4/18 |
| Repeat the archived training order | 5/9 | 7/9 | 12/18 |
| Match the historical Adam update | 6/9 | 8/9 | 14/18 |
| Use truncated Glorot for convolutions too | 6/9 | 5/9 | 11/18 |

Changing the order made the largest difference in these runs. Matching more details of the historical configuration gave mixed results. The second change still left three CNN scores outside tolerance and one combined score outside tolerance. The latter was the molecular-function precision–recall area of 0.483 against 0.489. Comparing variants to the same test table is exploratory. Keep all variants visible and use validation loss for epoch selection.

The library still drops CNN scores below 0.01 before combining predictions. This can affect area under the precision–recall curve and combined scores. The authors' script combines raw scores before propagating them to parent terms. The current recipe propagates components first. These are separate evaluation questions. The DeepGOZero zero-threshold setting cannot be applied blindly to a matrix expanded to the whole ontology.

### Reproduce and follow up

Run the audit with the library environment, the data root set and h5py installed. Generate the controls from the original recipe to keep its targets in sync.

```bash
.venv/bin/python tests/integration/probe_training_deepgoplus.py
.venv/bin/python scripts/deepgoplus_controls.py work/controls
```

IBEX array 58620976 uses the staged data and code under `/ibex/scratch/projects/c2014/protfunc/deepgoplus/controls-20261227`. Each task writes a complete comparison to `runs/<arm>/reproduction.md` and training history to the manifest. The submission script is [here](../scripts/cluster/deepgoplus_controls.sbatch). For the six existing DeepGOZero jobs, rescore returned predictions with the updated local recipes and training disabled. Their original cluster metrics predate these fixes.

For additional methods, first verify archived splits, label order, predictions and checkpoint behavior. Then compare training on identical inputs using validation-only selection. Record all seeds and report variability separately from the fixed paper tolerances. Track re-scoring, reusing weights and retraining as distinct results.

### 27 December, 12:00 Riyadh

All three IBEX allocations began at 11:54. The original data loaders stalled before the first training batch because the temporary Unix socket path exceeded the system limit. The job script now uses a short private directory under the user's scratch directory. At 12:00 I started the same commands with that correction as new Slurm steps in the existing allocations. The three GPUs showed 100%, 99% and 100% utilization at 12:00:15.

For these runs check the three `logs/resume-*.log` files, Slurm step 0 of each task and the three comparison directories. The original batch processes remain stalled and can reach their time limit even if the recovery steps finish successfully. Verify the completed score tables and manifests directly. The previous run on this GPU type took 89 minutes. The first DeepGOZero run had completed 161 of 256 passes at 11:59. The remaining five had estimated starts from late 28 December to the afternoon of 29 December.


### 27 December, 13:52 Riyadh

All three recovery steps completed successfully. After local collection and approval the three stalled allocations were released. The array records thus show cancellation while each step 0 shows completion. The original score tables are in `runs/controls-20261227/{order,keras_adam,keras}/reproduction.md`.

The first DeepGOZero run (58565060) finished in 3 hours 34 minutes. Its original partial run omitted the combination. The new dataset options changed the cache key, so the comparison imported the exported matrices explicitly with training disabled. The combined and standalone molecular-function results match 3 of 6 protein-level scores, including both Fmax values. The term-specific comparison matches 1 of 5. The largest gap is GO:0003735, at 0.823 against 0.940. The other five jobs remain queued. Use the explicit import for them too.

```sh
PROTFUNC_NO_TRAIN=1 deepgolab run recipes/deepgozero_swissprot.yaml --aspect mf \
  --predictions-from runs/ibex-dgz/deepgozero_swissprot-mf --out runs/dgz-mf-checked
```

On ORIX the DeepGOPlus follow-up uses `/mnt/data/u/hohndor/protfunc-cnn-20261227` and [this script](../scripts/cluster/orix_deepgoplus.sbatch). Pilot 600585 tests one epoch only. Earlier submission 600552 stopped on a missing import before training. Use 600585 for the timing check. The two proposed runs change the initialization seed to 1 and 2 on the fixed-order historical Adam recipe. CPU job 600595 depends on the successful pilot. It checks timing and GPU utilisation and submits the two runs sequentially only if both checks pass. Inspect its log and logs/submitted-seed-* to avoid duplicate submissions. Copy the seed folders back and pass each to `--predictions-from` with the matching full YAML in `controls/`. Report all seeds. The first seed ran on a different GPU type, so changes can also reflect hardware.

[TALE retraining and collection](../benchmarks/TALE.md) is tracked separately.

The PU-GO similarity archive is downloading from the authors' [Zenodo release](https://zenodo.org/records/11079886) to `/mnt/data1/leechuck/protfunc-data/pugo-11079885`. Check `verify.log` for the published MD5 and `members.txt` for the split contents before preparing a GPU trial. The other new methods have outstanding data or model requirements in [the queue](../benchmarks/next.yaml).

At 13:54 Riyadh the first two TALE training jobs had resumed from their pilots. The other seven were queued. All three trial configurations showed at least 95% utilisation during training. The [run notes](../benchmarks/TALE.md) give the ORIX paths and submitted jobs for monitoring. The short local regression suite passed 482 tests with 42 slow or GPU checks excluded.

### 27 December, 19:56 Riyadh

The two ORIX repeats completed in about 15 minutes each. Both reported temporary file cleanup warnings at exit. All six prediction matrices per run loaded successfully for local CPU scoring. I checked that the three full recipes were identical after removing the run name and initialization seed. The first run used IBEX and the repeats used ORIX, so hardware and seed both varied.

| Training run | DeepGOCNN | DeepGOPlus | Combined |
|---|---:|---:|---:|
| IBEX, seed 0 | 6/9 | 8/9 | 14/18 |
| ORIX, seed 1 | 6/9 | 6/9 | 12/18 |
| ORIX, seed 2 | 6/9 | 6/9 | 12/18 |

[Full precision results, means and sample standard deviations](deepgoplus-seeds.json) show 9 of 18 scores matched in every run. The three-run mean matches 14 of 18 targets. Three scores miss every time, all below the published precision–recall area. DeepGOCNN ranges from 0.34588 to 0.34972 against 0.355 for molecular function and 0.31314 to 0.31666 against 0.323 for biological process. DeepGOPlus ranges from 0.48109 to 0.48338 against 0.489 for molecular function. Random initialization alone has yet to explain those shortfalls. A reported match uses unrounded values.

The five remaining DeepGOZero jobs are pending on IBEX without scheduled start times. [TALE](../benchmarks/TALE.md) has seven completed runs on ORIX. The PU-GO archive passed its published checksum. The DeepFRI PDB archive contains all 30 training and three validation files. Neither DeepFRI release has entered training.
