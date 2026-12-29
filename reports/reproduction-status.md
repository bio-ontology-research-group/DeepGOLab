# Protein function reproduction audit

28 December 2026, 15:33 Riyadh

[Why the scores differ](score-discrepancies.md) and [current comparisons](retraining-results.md). All five outstanding DeepGOZero trials passed on ORIX. Continuations use the saved training state. The earlier IBEX reservations are still pending.

The library can reproduce some published scores from released predictions and weights. **No general claim of reproduction from scratch is justified.** A matching score here means an absolute difference of at most 0.005 for Fmax or precision–recall area. Targets for semantic distance allow 0.05. These are the existing library tolerances.

## 1. Evaluation

Replaying the authors’ [DeepGOZero and InterPro outputs](deepgozero-replay.json) passes all 18 protein-level comparisons. For the 16 term rankings, preserving all scores recovers [13 of 16](deepgozero-rank.json). The [journal version](deepgozero-journal.json) resolves the three biological process discrepancies and matches 64 of 64 Table 8 values from archived files. DeepGO-SE’s [reference evaluator](deepgose-compare.json) agrees to within 0.000001 on the same predictions.

The nine released [TALE networks](../benchmarks/TALE.md) pass a direct TensorFlow comparison. Their ensemble matches four of six TALE targets. With the equation in the paper, TALE+ also matches four of six. With the code's fallback on proteins without hits, TALE+ matches none. DIAMOND alone matches six of six. The ORIX scorer independently replayed the two complete retrained branches using both conventions. The result with the paper's equation agrees with the previous local calculation within double-precision rounding.

### PU-GO

The [similarity-split archive](https://zenodo.org/records/11079885) contains ten PU-GO and ten ordinary neural network checkpoints per branch. All 60 loaded into the library’s existing residual network and linear scorer. The archive numbers the ten models 1 through 10. The inference script requests 0 through 9. We used the ten present in the archive, with equal weights. Test sets have 2,595, 3,538 and 3,565 proteins in the table order. All inputs have 5,120 values. The train, validation and test identifiers are disjoint within each branch.

Fmax is the best protein-level F1 over the authors’ thresholds. Each cell shows the library score followed by the published score. The primary check averages the raw model probabilities, as in the released prediction code, before applying the evaluation thresholds. It uses full precision without rounding the text export.

| Branch | PU-GO | Baseline | PU-GO after propagation per model |
|---|---:|---:|---:|
| [Molecular function](../benchmarks/pugo-mf.json) | 0.53291 / 0.5317 | 0.51268 / 0.5079 | 0.53973 |
| [Biological process](../benchmarks/pugo-bp.json) | 0.43743 / 0.4365 | 0.42926 / 0.4279 | 0.44182 |
| [Cellular component](../benchmarks/pugo-cc.json) | 0.72224 / 0.7210 | 0.70942 / 0.7091 | 0.72420 |

All six direct averages pass. The training script also assigns each function’s score to its ancestors. Doing that separately before averaging passes only one of three PU-GO targets. The supplied result files include both possible orders. We cannot infer the exact paper pipeline from these scores alone. [Direct checks](../benchmarks/pugo-parity.json) against the pinned network give identical logits and loss values on one batch per branch, 104 proteins in total.

## 2. Retraining

**DeepGOPlus.** The corrected mean passes [17 of 18 targets](deepgoplus-zero-corrected.json). At the validation-selected weights, restoring every discarded CNN probability below 0.01 cannot by itself close the molecular function Fmax gap. The mean is 0.540479 and its [optimistic upper bound](deepgoplus-bound.json) is 0.541814. The lower tolerance boundary is 0.542 for the published 0.547. This holds for the same validation choices and the current order of operations.

The [bound calculation](../benchmarks/deepgoplus_bound.py) first reconstructs the saved blend exactly. A retained positive CNN maximum dominates any discarded score. For a missing CNN score at a similarity hit, allow the largest possible discarded score, 0.01. With no similarity hit the weighted contribution cannot reach the first positive threshold on its own. Propagate the upper limits, then raise only true pairs to their upper limit. This can add correct calls but cannot create false positives. The zero threshold uses fixed support and is unchanged. Changing the weights or blending before propagation requires a separate experiment.

**TALE.** All nine original runs finished. The [paper equation](retrained-equation-606236.json) gives one of six TALE matches and two of six TALE+ matches. The [script fallback](retrained-script-606236.json) gives zero of six TALE+ matches. The revised protocol improves TALE+ [molecular function](filtered-mf-equation.json) from one to two matches, while [cellular component](filtered-cc-equation.json) falls from one to zero. Across the same two branches the overall match count stays at two of eight. Revised biological process training has not run.

The [training-state audit](../benchmarks/TALE.md) gives a new hypothesis. All nine original graphs clip probabilities before computing binary cross-entropy. All nine have unused embedding rows for nonstandard residues. After excluding long and nonstandard training sequences, four recoverable optimizer step counts match 66, 76, 51 and 41 full epochs exactly. Those four models show the biggest [individual score losses](../benchmarks/tale-member-controls.json) in the earlier 100-epoch retraining. The other five step counts cannot be recovered. The [revised recipe](../recipes/tale/filtered.yaml) tests these changes together. Its first pilot sustained 96–97% GPU use. The exact original training IDs and stopping rule are unknown.

**DeepGOZero and DeepGO-SE.** The paired runs use the published batch size of 37, all 256 epochs, the library network and the original schedule. Each run records both validation means, one weighted by proteins and one weighted by batches. Both chosen epochs are determined before test-label access. The GPU code uses resident tensors, captured CUDA steps and fused Adam. These details can affect rounding and random numbers across runs. The comparison within one run holds the entire training trajectory fixed. The molecular function DeepGOZero run preserves full scores for ranking. These DeepGO-SE training runs cover the InterPro baseline. The separate [released ensemble](deepgose-ensemble.json) matches 12 of 12 Swiss-Prot scores after the [archive correction](score-discrepancies.md#deepgo-se-released-ensemble). The remaining standard and zero-shot DeepGOZero runs have moved to ORIX.

Both validation rules select the same epoch in all four runs, which rules out this choice as the cause of their discrepancies. The DeepGO-SE InterPro baseline selects epoch 1 and matches four of nine preprint targets and [one of nine journal targets](deepgose-versions.json), two each in [molecular function](se-mf.json) and [cellular component](se-cc.json) and none in [biological process](se-bp.json). [DeepGOZero molecular function](zero-mf.json) selects epoch 92 and matches four of five per-term rankings and none of the three protein-level scores.

**PU-GO.** All 60 training runs finished. We paired the two losses on identical inputs, initial weights and schedules for seeds 0 through 9. We selected the first maximum of the rounded pooled validation F1 using five epochs of patience and averaged ten probability matrices before scoring. PU-GO matches all three Fmax targets. The baseline exceeds all three published values beyond tolerance and scores slightly higher than PU-GO on [molecular function](pugo-mf-ensemble.json), [biological process](pugo-bp-ensemble.json) and [cellular component](pugo-cc-ensemble.json). These runs do not reproduce the published benefit of the loss. The difference between the released baseline training settings and this paired control requires investigation.

## 3. Which parts of the 11 methods are reusable?

[Shared score recipes](../recipes/benchmarks/scores.yaml) run through [one loader](../python/deepgolab/replay.py). A prediction file must contain every test identifier. An explicit empty row represents abstention. Protein order may differ. The scorer checks the ontology release, finite probabilities and binary truth. The loader does not verify the biological split, model weights or provenance by itself. The full model training interfaces for these methods are still incomplete.

| Method | Evidence | Outstanding work |
|---|---|---|
| TALE and TALE+ | Released models, retraining | Explain remaining gaps |
| CLEAN | [149 real calls and a distance control](../benchmarks/clean-distance-check.json) | 392-enzyme inference |
| PFresGO | [Six data files](../benchmarks/checks.json), strict cutoffs | Residue vectors and weights |
| PU-GO | Ten-model retraining | Resolve baseline discrepancy |
| ProteInfer | [Parent expansion on 456 records](../benchmarks/proteinfer-checks.json) | Original random test set |
| DeepGraphGO | [Network indexing and similarity search](../benchmarks/deepgraphgo-hits.json) | Graph convolution training |
| GearNet-Edge | [Test archive and evaluator](../benchmarks/gearnet-checks.json) | TorchDrug parsing and training |
| DeepFRI 1 | [3,415 test structures](../benchmarks/DeepFRI.md) | Match input parsing and checkpoint |
| deepFRI2 | [6 of 6 sequence scores](../benchmarks/deepfri2-sequence.json) | Locate test structures |
| ProtNote | [Description and seed aggregation](../benchmarks/protnote.py) | Real logits and labels |
| ProtBoost | [Fold integrity checks](../benchmarks/protboost.py) | Real fold logs and private truth |

**DeepGraphGO.** All seven parts match the pinned Git objects. The graph and domain matrix align with 189,065 proteins and 41,311 domain features. Direct coverage is 286 of 426 molecular function, 638 of 925 biological process, and 446 of 1,224 cellular component test proteins. The control transfers labels from training neighbours and counts every test row. It has no learned graph layers. Adding the top hit from a one-iteration PSI-BLAST search raises network coverage to 418 of 426, 902 of 925 and 1,202 of 1,224, respectively. The Fmax values change from [0.338, 0.258 and 0.344](../benchmarks/deepgraphgo-direct.json) to [0.411, 0.302 and 0.677](../benchmarks/deepgraphgo-hits.json). A graph assignment alone does not guarantee a labelled training neighbour.

**GearNet.** The archive matches the TorchDrug checksum. Its 3,415 test structures have identifiers and nonempty labels in all three branches before structure parsing. One listed chain has no structure. The pinned TorchDrug CPU evaluator and the new metric gave identical results on all 59 defined test cases. In five additional heavily tied cases both implementations returned an undefined value. Grouping equal scores can alter Fmax by 0.03225 on these artificial cases.

**DeepFRI 1.** The [external GearNet comparison](../benchmarks/DeepFRI.md) misses the molecular function target at 0.557 against 0.465. For biological process and cellular component, the original CPU evaluator and our implementation both return an undefined result on tied scores. Grouping ties gives 0.450 and 0.486 against 0.399 and 0.460. These alternative values are diagnostic. The [second checkpoint and full-sequence tests](../benchmarks/DeepFRI-runs.md) also miss the reported numbers. The exact reference structure parsing and checkpoint remain unresolved.

**deepFRI2.** On 28 December the [sequence replay](../benchmarks/DeepFRI.md) on ORIX matched all six published scores using released weights. Root exclusion and incomplete propagation explained the main scoring gap. The library now matches CAFA-evaluator 1.2.1 on all three unweighted scores. The [coverage audit](../benchmarks/fri-coverage.json) reproduces the test denominators. Training and test IDs are distinct. The chronological test contains exact training sequences under other IDs for 29 of 704 molecular function proteins, 84 of 1,466 biological process proteins and 28 of 634 cellular component proteins. This matters for judging generalisation. The linked report also scores the subset excluding these rows. The archive omits the residue features and raw predictions.

**ProteInfer.** On the Price control, scoring seed calls against expanded enzyme labels gives 0.159 pooled F1. Expanding predicted labels to parents as well gives 0.638. The original random test set and single model are absent from the pinned checkout. This control cannot verify the reported 0.977.

**ProtNote.** The original model averages description probabilities and re-expresses them as logits. The evaluation code scores each of five models separately. An independent TorchEval check found that a term with no positives contributes zero to macro average precision. The ordinary library metric drops it, so the ProtNote recipe explicitly includes it. The synthetic checks distinguish averaging scores before evaluation from averaging final metrics.

## Verification and collection

The CPU suite passed 518 tests, with 8 skipped and 47 slow or GPU tests excluded. Separate real-data checks covered TALE, CLEAN, PFresGO and the deepFRI2 archive. All five independent Pi reviews used Google AI Ultra on the workstation.

The [collector](../scripts/cluster/collect_retraining.sh) finished the first round at 10:35 Riyadh on 28 December. It checks the additional DeepGOZero results every 15 minutes until 22:50 Riyadh on 28 December. It verified the input hashes, seed and validation selection for the PU-GO ensemble members. The [results table](retraining-results.md) links to individual score files.

## Repeating the checks

From the library root, with the project environment active, use the following commands. The paths point to the pinned checkouts, the unpacked PU-GO data directory, the GearNet zip and a scratch directory.

```sh
python benchmarks/pugo.py "$PU"
python benchmarks/prepare_pugo.py "$PU" "$FROZEN"
python benchmarks/check_pugo.py "$PU_REPO" "$PU" "$FROZEN"
python benchmarks/check_gearnet.py "$TORCHDRUG" --archive "$GEAR_ZIP"
python benchmarks/deepgraphgo.py "$DGG" --hits "$DGG_HITS"
python benchmarks/score_matrix.py clean calls.npz truth.npz
python benchmarks/deepgoplus_bound.py "$CAFA_DATASET" "$CONTROL0" "$CONTROL1" "$CONTROL2"
```

The matrices for the common scorer are stored using `ProteinTermMatrix.save`. Apply method-specific preprocessing first. For instance, CLEAN expects binary calls, ProteInfer expects parent-normalized probabilities, and ProtBoost needs information accretion weights for its CAFA proxy. No public proxy is reported as a leaderboard reproduction.
