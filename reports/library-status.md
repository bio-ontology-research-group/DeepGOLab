# Protein function library status, 30 December 2026

See the [2 January recipe validation](recipe-validation.md) for the current training and replay checks. The table below records the earlier results.

All seven core areas have implementations and tests. The [recipe guide](../docs/methods.md) distinguishes training, released-weight inference and saved predictions. The [full design](../docs/LIBRARY_OUTLINE.md) still has gaps. A method counts as reproduced from training only when a fresh run meets its published targets under a comparable protocol.

## What works

| Area | Implemented | Remaining limits |
|---|---|---|
| Ontology | Graph operations and propagation | Taxon rules need a supplied mask |
| Annotations and datasets | 6 dataset builders | Some methods prepare data separately |
| Evaluation | 19 named metrics | Protocols differ across papers |
| Splits and tools | Split and leakage checks | BLAST+, HMMER and Foldseek checks passed |
| Predictors and transfer | 26 names including presets and aliases | Names overcount distinct methods |
| Neural models | Four standard encoders and dedicated graph and attention models | Some stages require the upstream backend |
| Recipes and command line | 24 standard recipes and 30 method recipes | 12 standard recipes have targets |

The [five recipes using precomputed features](../docs/precomputed-methods.md) cover Domain-PFP, goPredSim, InterPro2GO, HiFi-NN and DPFunc. All ran on real inputs. Domain-PFP matched nine published values from released weights. Two of three goPredSim scores matched at published precision. The other three runs are evaluations on different splits or samples. No new training recovery is claimed.

[Ten additional recipes](../docs/reference-methods.md) cover transfer from sequence and domain hits, network methods, ranking, DeepGO and DeepEC. The earlier method recipes cover DeepGO-SE, DeepGOZero Table 8, TALE with TALE+, PU-GO, CLEAN, PFresGO, DeepGraphGO, both DeepFRI generations and ProtNote. These files include split variants and separate model stages. ProtNote currently accepts saved predictions only. The ProteInfer-style encoder and residue Transformer can be exchanged in a standard experiment. The original ProteInfer benchmark, general text encoders and a general fine-tuning workflow remain open.

## Verification

The [tutorial](../docs/tutorial.md) recomputed the DeepGOPlus preprint baselines from the archived CAFA3 alignments with prediction caching disabled. All 27 targets passed, including 22 matches at three decimal places. The tutorial also reconstructs the hybrid recipe without training the network. [Lesson 5](../docs/tutorial.md#5-build-deepgozero-with-mowl) checks the mOWL variant of DeepGOZero with two archived domain vectors, 6,846 supervised molecular function terms and five held-out classes. These checks use untrained weights.

The [benchmark migration](benchmark-migration.md) rebuilt all 41 definitions and checked the earlier recipes. The regular suite passed 817 tests, including 15 [study, plugin and tutorial checks](../tests/bench/test_study.py) and the [model registry and inference checks](../tests/recipes/test_pretrained.py). The three checks requiring mOWL were skipped in the base environment and passed separately with the optional dependencies. The latest regular run excluded 47 slow or GPU checks. The previous separate run passed 47 slow checks. The latter covered real datasets, upstream releases, cached recipe runs, embedding checks and five small training workflows on IBEX. After installing missing dependencies and updating the shuffled DeepGOPlus regression for the corrected zero threshold, the affected tests passed on rerun. All 46 Rust tests passed. These counts do not establish that every GPU training run reproduces its target.

The previous ten additions passed their small worked examples in Python and through the recipe runner. The [additional checks](../docs/reference-methods.md#checks-on-real-inputs-from-deepgraphgo) cover two sequence-transfer recipes on 490 validation proteins and four network computations on 512 proteins. The [archive benchmarks](../docs/archive-benchmarks.md) cover DeepGO retraining, yeast network validation, the published FastSinkSource test population, the NetGO frequency baseline, DeepEC example inference and the Wei2GO curve replay. The two complete rankers remain open. None of the ten adds weights to the public model registry.

## What the experiments establish

Counts use each study’s own metrics and the tolerances in the [reproduction audit](reproduction-status.md). See the [retraining results](retraining-results.md) and [score analysis](score-discrepancies.md).

| Method | Result | Outstanding issue |
|---|---|---|
| [Original DeepGO](deepgo-table3.json) | 15 of 15 Table 3 measures from archived predictions | [Score rounding](score-discrepancies.md#original-deepgo-and-score-rounding) explains four differences. [Fresh Table 1 training](deepgo-swiss.json) approaches the three main scores at the released learning rate |
| [Wei2GO](wei2go-tables.json) | 9 of 9 values from archived curves | Historical database rebuild |
| [NetGO](netgo-naive.json) | 3 of 3 frequency baseline Fmax values on a 0.01 grid | Full ranker and precision–recall area |
| [deepNF](yeast-mips.json) | 30.0% yeast level 1 exact accuracy versus 31.3% | Original random splits |
| [FastSinkSource](fastsinksource-core.json) | 355 of 355 species–term pairs, median Fmax 0.514 | Figure gives no exact numerical target for this condition |
| DeepGOPlus | 17, 16 and 15 of 18 across seeds | Shuffled baseline 5 of 18 |
| PU-GO | 3 of 3 ensemble Fmax targets | Ordinary training scored slightly higher on all three |
| TALE | 4 of 6 released, 1 of 6 retrained | Original training split |
| TALE+ | 4 of 6 released, 2 of 6 retrained | [No mixing weight fits both biological process targets on this replay](score-discrepancies.md#limits-on-changing-the-score-threshold-and-mixture) |
| DeepGOZero | [64 of 64 journal values from released files](deepgozero-journal.json) | Retraining matched 8 of 25 standard and 3 of 16 held-out checks |
| DeepGO-SE | [12 of 12 Swiss-Prot scores with corrected weights](deepgose-ensemble.json) | Fresh ensemble training unverified. [Historical InterPro inputs empty](score-discrepancies.md#deepgo-se-changed-between-versions) |
| [CLEAN](clean-split100.json) | Released weighted F1 of 0.49668 against 0.497 | Training remains unverified |
| [PFresGO](pfresgo-released.json) | 1 of 3 released Fmax targets | Original evaluator agrees on all 3 |
| [DeepGraphGO](deepgraphgo-mf.json) | 2 of 3 targets after retraining | [Averaging raises biological process Fmax](deepgraphgo-members.json) |
| [ProtNote](protnote-released.json) | 2 of 2 from released outputs | Training and text aggregation unverified |
| DeepFRI 1 | [Four PDB molecular function controls](deepfri-pdb-controls.json) | ReLU 0.442, merged ReLU 0.542, GearNet 0.465 |
| DeepFRI 2 | 6 of 6 released sequence scores | 1 of 6 after CPU retraining, AF3 test inputs missing |

ProteInfer, GearNet-Edge and ProtBoost have partial checks. These cover individual steps such as preparing inputs, splitting data or evaluating predictions.

### DeepFRI

The [controlled comparison](score-discrepancies.md#deepfri-1-controlled-retraining) used the same 3,415 test chains for every fit. On molecular function, the PDB-only score rose from 0.223 to 0.442 when the graph layers used the activation found in the released weights. Excluding padded positions fixed a batch-length dependency and scored 0.221 with ELU and 0.409 with ReLU. Neither change recovered GearNet’s 0.465. The [released model](deepfri-released-gearnet.json) scored 0.557.

The [earlier PDB-only results](deepfri-pdb-retrained.json) cover 3,415 structures. Fmax is the best balance of precision and recall across score thresholds. Higher is better.

| Prediction | Retrained Fmax | GearNet reference |
|---|---:|---:|
| Molecular function | 0.205 | 0.465 |
| Biological process | 0.274 | 0.399 |
| Cellular component | 0.291 | 0.460 |

Our first replay loaded ELU-trained weights into the ReLU architecture from a different release. Those [invalid results](deepfri-invalid-relu.json) are retained only for diagnosis. Restoring ELU in all three graph layers fixes the undefined biological process score and improves every branch. Each corrected score agrees with the original TorchDrug evaluation code. The remaining gap is open. An [exact sequence audit](deepfri-overlap.json) found no test duplicates and 285 training sequences in validation after combining the releases. The PDB-only fit differs from the merged training data associated with the released model. The exact weights used in the GearNet paper are unknown. See [the controlled comparison](score-discrepancies.md#deepfri-1-graph-activation).

The [merged molecular function run](deepfri-merged-mf.json) stopped at epoch 12 with epoch 7 selected. Both scorers returned an undefined Fmax on the 98 tied maxima. Grouping ties gives 0.211 against 0.205 for the PDB-only fit under the same rule. The [second merged run](deepfri-merged-relu-mf.json) used the released model's ReLU activation throughout. Validation selected epoch 10 of 15. The original evaluator and library agreed on Fmax of 0.542, exceeding the GearNet reference of 0.465. The exact reference weights remain unknown.

[DeepFRI 2 input preparation](../benchmarks/DeepFRI-runs.md) covers all 132,667 distinct training and validation proteins. The sequence and structure loaders passed forward checks. The molecular function and cellular component structure models each finished 20 epochs. A [new sequence fit on CPU](deepfri2-retrained-sequence.json) matches one of six measures within 0.005. Running prediction again from the three saved models reproduced all probabilities exactly. The independent CAFA evaluator agrees on unweighted Fmax to within 0.000015. The remaining differences from published scores are unexplained. The original AlphaFold 3 test structures are still missing. See the [training log and scoring instructions](../benchmarks/DeepFRI-runs.md#handoff-at-0024-riyadh-on-29-december) for the merged and structure fits.
