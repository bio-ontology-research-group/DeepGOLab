# Recipe audit, 31 December 2026

The [catalogue](../reproductions/catalog.yaml) covers 24 experiment files and 30 method files. These include controls, split variants and stages of the same model. [Run instructions](../docs/reproduce.md) and a [score-by-score comparison](recipe-comparisons.csv) accompany this snapshot. The comparison file includes completed measurements only. Counts are individual metric comparisons, and several experiments reuse targets. Do not add the rows to estimate a fraction of papers reproduced.

## Fresh experiments

All 17 CPU experiment selections ran with rebuilt benchmarks and prediction caching disabled. The two mixed experiments initially selected only their non-neural predictors. Ten selections have no numerical targets for the predictors run. The seven others measured 105 targets, of which 72 passed their declared tolerances.

| Experiment | Matches | Evidence |
|---|---:|---|
| CAFA3 DeepGOPlus baseline panel | 9 of 9 | fresh |
| Swiss-Prot DeepGOZero baseline panel | 3 of 3 | fresh |
| Official CAFA3 limited knowledge | 5 of 24 | fresh |
| Official CAFA3 no knowledge | 10 of 24 | fresh |
| DeepGOPlus transfer and frequency | 27 of 27 | fresh |
| DeepGO-SE non-neural predictors | 9 of 9 | fresh |
| DeepGOZero non-neural predictors | 9 of 9 | fresh |

All 33 misses are in the two official CAFA3 evaluations. For the naive predictor, the official evaluation covered 93–97% of no-knowledge targets, while this run predicts for every target. The difference affects full-mode Fmax. The exact omitted proteins are unknown. The public training set is from September 2016 and the paper describes February 2017. That mismatch alone does not explain the BLAST differences. The molecular-function information weights and the remaining BLAST discrepancies are unresolved. See the [controlled comparisons](../docs/reproductions/cafa3official.md).

### Original DeepGO

The Swiss-Prot recipe prepared the archived data, trained all three branches on ORIX with learning rate 0.001 and scored the predictions separately. Five of 15 Table 1 values were within 0.005. The CSV preserves unrounded scores for these comparisons. The comparison to the [other reported learning rate](../docs/archive-benchmarks.md#deepgo-on-swiss-prot) comes from an earlier experiment.

| Branch | Published Fmax | Fresh Fmax | Matches across metrics |
|---|---:|---:|---:|
| Molecular function | 0.470 | 0.464754 | 1 of 5 |
| Biological process | 0.395 | 0.397581 | 3 of 5 |
| Cellular component | 0.633 | 0.647184 | 1 of 5 |

Both CAFA3 embedding classifiers also trained and scored on all three branches. ESM2 and ProtT5 here are new combinations without paper targets.

## Released artifacts

These results test the frozen data, the scoring protocol or inference with released weights. They cannot establish fresh training parity.

| Catalogue entry | Matches | Scope |
|---|---:|---|
| deepgo-released | 15 of 15 | Table 3 predictions |
| deepgose | 12 of 12 | released ensemble |
| deepgozero-table8 | 64 of 64 | term-level curves |
| deepfri2-sequence-released | 6 of 6 | sequence predictions |
| protnote | 2 of 2 | five released runs |
| clean-replay | 1 of 1 | saved distances |
| pfresgo-replay | 1 of 3 | saved predictions |
| tale-released | 14 of 18 | TALE 4/6, TALE+ 4/6, DIAMOND 6/6 |
| wei2go-paper | 9 of 9 | released curves |

The [discrepancy report](score-discrepancies.md) discusses PFresGO, TALE and the differences between saved outputs and fresh training.

## Partial evaluations and outstanding work

- The NetGO frequency component matches 3 of 3 Fmax values. Full NetGO and GOLabeler still lack historical ranker inputs. The Blast2GO and Wei2GO validation set checks transfer behavior on separate data.
- HiFi-NN ran on 83 examples and DPFunc on 32. DeepEC used the released demo. FastSinkSource measured one network with 355 evaluation pairs. InterPro2GO used a Swiss-Prot transfer evaluation. None establishes complete paper reproduction.
- Domain-PFP and goPredSim completed their feature-based runs on IBEX. The yeast cross-validation schedule includes GeneMANIA, calibrated GeneMANIA, deepNF and Mashup. It uses prepared networks or embeddings. Classifier validation does not retrain the embedding models.
- DeepGOPlus, DeepGOZero, the other neural baselines, TALE and its filtered variant, PU-GO, DeepGraphGO and the DeepFRI training recipes still require completed training or evaluation. The DeepFRI 2 sequence run already underway uses the original method recipe directly. Test and CAZy distance inputs are incomplete for the structure and fusion workflows.
- Training on ORIX uses short utilization tests. DeepGraphGO fell below the utilization threshold and its remaining members were submitted to IBEX. The presence of a job, partial checkpoint or recipe is never counted as a match.

The CPU baseline and method runs used clean source exports with the existing compiled extension and data stores. A subsequent wheel build was tested from a separate installation with the versioned checkout and existing dependencies. The cluster runs use staged data and Python environments. This leaves a clean-room rebuild of every external feature and runtime unverified.

## Verification

The selected tests passed in three groups. The locally installed wheel passed 322 tests, the separate DeepFRI coverage check passed on the original archive with DIAMOND and both model generations, and IBEX passed 48 tests that include model fitting. This is 371 checks across the groups. The full repository test suite was not run.

The installed wheel also repeated the 27 DeepGOPlus baseline comparisons with the same outcomes. Seven archive adapter checks produced the same results as the source export, excluding elapsed time. Those checks used NetGO frequency, Wei2GO curves, DeepEC, DPFunc, HiFi-NN, FastSinkSource and InterPro2GO.
