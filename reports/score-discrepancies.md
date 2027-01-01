# Why published protein function scores differ

29 December 2026 • [Current retraining results](retraining-results.md)

Three questions need separate answers. Can we score saved predictions the same way? Can we reproduce a trained model's score from scratch? Does it retain its advantage over another model when training conditions are matched? PU-GO shows why all three matter.

## Original DeepGO and score rounding

The [Swiss-Prot Table 1 experiment](../docs/archive-benchmarks.md#deepgo-on-swiss-prot) isolates a separate learning rate discrepancy. With fixed initialization and training order across rates, the three fresh networks had flat validation losses at the article's 0.01. At 0.001, the rate saved in each released model, all three Fmax scores for seed 1 were within 0.004 of the article. The archived checkpoints themselves score substantially lower. The Table 3 replay below uses a different dataset.

All 15 entries in [Table 3](https://academic.oup.com/bioinformatics/article/34/4/660/4265461) match to two decimal places on the [released predictions](deepgo-table3.json) with the [earlier evaluator's rounding rule](https://github.com/bio-ontology-research-group/deepgo/blob/da81f9528/evaluation.py#L79-L87). Using the [later evaluator](https://github.com/bio-ontology-research-group/deepgo/blob/7bf22d73fd2ee6210512a0e359b63d0911e26f22/evaluation.py#L141-L178) leaves four discrepancies on the same proteins.

| Branch | Proteins | Matches with rounding | Mismatches without rounding |
|---|---:|---:|---|
| Biological process | 580 | 5 of 5 | Precision and recall |
| Molecular function | 612 | 5 of 5 | Precision |
| Cellular component | 471 | 5 of 5 | Precision |

Rounding probabilities to hundredths before applying a strict threshold changes which calls are tied. For biological process the best threshold moves from 0.19 to 0.18. Precision changes from 0.31504 to 0.31111, so the printed result changes from 0.32 to 0.31. The area under the ROC curve uses unrounded probabilities in both cases. The original evaluator averages precision only for proteins with at least one correct call. Recall includes annotations outside the model vocabulary.

This controlled comparison identifies a sufficient explanation for the four differences. It cannot establish which script generated the published table or what a fresh training run will achieve. [Repeat the comparison](../docs/reference-methods.md#reproduce-original-deepgo-table-3).

## PU-GO reproduces the score but loses the reported advantage

[Journal Table 2](https://yiheng-zhu.github.io/Yiheng/papers/1/PU-GO.pdf#page=6) compares PU-GO with an ordinary binary cross-entropy network on the same similarity split. The six archived ensembles all match their published Fmax within 0.005. The new training comparison uses the same inputs, initialization, order, learning-rate schedule and validation rule for each pair. Ten seeds per branch are averaged before scoring. The published commands in the [repository](https://github.com/bio-ontology-research-group/PU-GO/tree/7e6bce9c27ccf48e5f6860af4a815525f7d82) describe PU-GO. We used those settings for both losses. I could not establish that the published baseline used those settings.

Fmax is the best protein-level F1 across score thresholds. A positive difference below favours PU-GO. Individual wins count paired initializations. The ensemble differences are calculated on the averaged prediction matrices.

| Branch | Published difference | Retrained difference | PU-GO wins |
|---|---:|---:|---:|
| [Molecular function](pugo-pairs-mf.json) | +0.02380 | −0.00153 | 3 of 10 |
| [Biological process](pugo-pairs-bp.json) | +0.00860 | −0.00067 | 4 of 10 |
| [Cellular component](pugo-pairs-cc.json) | +0.01190 | −0.00062 | 4 of 10 |

The baseline rises by 0.02069, 0.00780 and 0.01228 over the paper. PU-GO changes by −0.00464, −0.00147 and −0.00024. **The higher baseline explains most of the missing margin.** This does not identify the original baseline settings or establish that one loss is better in general. The paired experiment holds the tuning fixed. It does not give each loss an independent tuning budget. These matches apply to Fmax only.

As a separate check, I applied the same three scoring choices to both sets of weights. I averaged raw predictions, assigned scores to parent functions before averaging, and assigned them after averaging. **The released PU-GO ensemble wins all nine comparisons. The retrained baseline wins all nine.** These are three ways of scoring the same ensembles. This rules out propagation order as the cause of the reversal in these runs. See the underlying [molecular function](pugo-mf-ensemble.json), [biological process](pugo-bp-ensemble.json) and [cellular component](pugo-cc-ensemble.json) scores. The [paired analysis](../benchmarks/pugo_pairs.py) checks the same seed and validation choice for each saved model.

## DeepGO-SE changed between versions

The previous 4 of 9 count refers to the InterPro baseline in the [September 2023 preprint](https://www.biorxiv.org/content/10.1101/2023.09.26.559473v1). I should have labelled that count explicitly. All three journal tables changed this row and added a separate ESM2 baseline. The journal InterPro class-ranking AUCs are 0.500, 0.499 and 0.500, near chance. The table below compares the same library outputs against both sets of Fmax values.

| Journal source | Preprint | Journal | ORIX InterPro |
|---|---:|---:|---:|
| [Molecular function](https://www.nature.com/articles/s42256-024-00795-w/tables/1) | 0.484 | 0.321 | 0.48210 |
| [Biological process](https://www.nature.com/articles/s42256-024-00795-w/tables/2) | 0.350 | 0.295 | 0.33608 |
| [Cellular component](https://www.nature.com/articles/s42256-024-00795-w/tables/3) | 0.623 | 0.620 | 0.62172 |

[Scoring both versions](deepgose-versions.json) with fixed tolerances gives 4 of 9 preprint and 1 of 9 journal InterPro matches across Fmax, semantic distance and precision–recall area. The ESM2 baseline matches 4 of 9 journal targets on saved predictions. These are separate baseline models.

The [historical loader](https://github.com/bio-ontology-research-group/deepgo2/blob/46f346fd6f7f1b6f35f91917fe3c2e1de4dc2c34/deepgo/data.py) read the InterPro cells without assigning a value. [Replaying both loaders](deepgose-archive.json) with the same domain lists produced zero nonempty rows in all three branches with the original code. With the [repair](https://github.com/bio-ontology-research-group/deepgo2/commit/58bb521c4199119f5410c55e6bd643077b85cfad), all input values agree with the library. The nonempty counts are 2,789 of 2,845, 3,132 of 3,275 and 4,044 of 4,221 respectively. Empty inputs are consistent with the journal's near-chance rankings. The precise code used for the journal training run is unknown. Giving every protein the same prediction as an empty input after training on populated rows yields only 1 of 9 journal matches.

### DeepGO-SE released ensemble

The [maintainers confirmed](https://github.com/bio-ontology-research-group/deepgo2/issues/16) a separate archive error. The original cellular component directory contained biological process networks. The three overlapping model numbers gave [identical file hashes](deepgose-archive.json) across directories. The original six models scored 0.33325 against 0.721. Replacing only those weights raised Fmax to 0.72026. The [recipe](../docs/methods.md#deepgo-se) now rejects those mislabeled files. The [replay](deepgose-ensemble.json) uses the published member lists and corrected weights. It matches 12 of 12 Swiss-Prot scores within tolerance. [Details](../docs/reproductions/deepgose.md) distinguish this check from retraining.

## DeepGOZero separates scoring from training

[Archived predictions](deepgozero-replay.json) reproduce all 18 protein-level comparisons across DeepGOZero and its baseline. The [journal molecular function values](https://pmc.ncbi.nlm.nih.gov/articles/PMC9235501/) also agree with the three reference values used here. The authors' saved scores give Fmax 0.65679 against 0.657. [Retraining](zero-mf.json) gives 0.65142, just 0.00058 beyond the tolerance boundary. Four of five class rankings match and the three protein scores miss.

Dropping scores below 0.01 destroys ranking information. [Keeping them](deepgozero-rank.json) restores 13 of 16 rankings on the archived data. For GO:0003735 the ranking AUC changes from 0.81743 to 0.93954 against 0.940. The retrained score still reaches only 0.91326. Both validation averages selected epoch 92 here and epoch 1 on all three DeepGO-SE branches. The remaining differences therefore persist with the same validation choices. One seed does not establish their cause.

### Journal Table 8

The seven trained biological process targets in the [journal](https://pmc.ncbi.nlm.nih.gov/articles/PMC9235501/) differ from the [preprint targets](deepgozero-rank.json). The earlier comparison used the preprint. This explains all three remaining misses in the archived ranking scores. It leaves the fresh training comparison at 8 of 25 standard checks and 3 of 16 held-out checks.

The [journal replay](deepgozero-journal.json) recovers all 64 numbers to three decimals. For each of 16 functions the release includes separate curves for the held-out model on test proteins and on the larger population. Integrating these gives the first 32 numbers. For the other 32, the library ranks test proteins directly using saved DeepGOZero and baseline predictions. Each of the 16 supervised DeepGOZero values agrees with the corresponding archived curve within 0.000000001. The maximum difference from any printed value is 0.00049973. The [recipe](../docs/methods.md#deepgozero) keeps these checks separate from training.

An example is GO:0046330. The trained model scores 0.904160. The preprint's trained column says 0.894 while the journal says 0.904. A separate held-out model scores 0.894150 on the larger population. The archive supports both numbers for distinct experiments. The reason for the preprint entry is unknown.

## TALE and TALE+ separate the network from similarity transfer

With the authors' network weights, the [paper equation](../benchmarks/TALE.md) gives 4 of 6 TALE+ matches and the prediction script gives 0 of 6. The script uses the full neural score when no similar protein is found. The equation still discounts the neural score. Identical inputs to the released networks give near-identical predictions in our implementation. The similarity component alone reproduces all six targets.

The revised training protocol uses evidence from saved optimizer states to change eligibility, stopping epochs and loss clipping together. In the two completed branches it gains one TALE+ match in molecular function and loses one in cellular component. It does not resolve the overall discrepancy. The exact original training IDs and checkpoint selection procedure are unknown. Biological process has only the original training comparison.

### Limits on changing the score threshold and mixture

I used the [published test counts, mixture and targets](https://yiheng-zhu.github.io/Yiheng/papers/1/TALE_Bioinformatics_2021.pdf) and the [released evaluator](https://github.com/Shen-Lab/TALE/blob/13c0638989b340d1bffce3d1dcd751bcd5d16215/src/Utils/metric.py). The input to these checks is the library replay of the authors' checkpoints with DIAMOND build 131. This fixes a specific collection of predictions. The individual search hits used for the paper are unknown.

* TALE molecular function reaches 0.554960 on the script's threshold grid. Testing every distinct score raises it to 0.555195, below the 0.578 target.
* TALE+ biological process at the published 50% neural weight gives Fmax 0.421464 and precision–recall area 0.285767. Even every distinct threshold gives Fmax only 0.421561. The targets are 0.459 and 0.326.
* Using 10% neural weight after inspecting the discrepancy gives Fmax 0.458630 and area 0.242398. This is a diagnostic. It provides no evidence that the paper used this weight.

**No single weight reproduces both biological process scores for these inputs.** With the original absolute tolerance of 0.005 the scores must reach at least 0.454 and 0.321, respectively. The [computed upper bounds](tale-bounds.json) rule this out for every weight under the paper's equation, with the script's 100 thresholds. These limits are rounded upwards. The weight intervals were chosen during diagnosis and cover the whole range.

| Neural weight | Measure bounded | Upper limit | Minimum needed |
|---|---|---:|---:|
| 0 to 0.5% | Fmax | 0.36123 | 0.454 |
| 0.5% to 25% | Precision–recall area | 0.31350 | 0.321 |
| 25% to 100% | Fmax | 0.45069 | 0.454 |

With the prediction script's separate rule for missing similarity hits, the full range has an Fmax upper bound of 0.44469. The distinction cannot explain both scores. This result applies to the fixed three-model average, the verified search hits, the listed test rows, the released metric definitions and float32 arithmetic. It cannot distinguish a different checkpoint, a different search or another evaluation protocol. A claim of error in the published scores would require further evidence.

The [bound calculation](../benchmarks/tale_bound.py) covers continuous intervals of weights. For Fmax it bounds each score by the two endpoint values with a rounding allowance. It lets every possible true prediction count and charges only unavoidable false predictions. An optional protein with a possible hit can contribute precision one, so including all such proteins gives an upper bound. For area, consider each positive prediction and all predictions tied with it. Count the positives that could rank at least as high as the group and the negatives that must rank higher. These counts bound precision before and after that group. Averaging these bounds over positives bounds the trapezoidal area, including ties. Dropping low-scoring negatives in this calculation makes the bound more generous. The [tests](../tests/recipes/test_methods.py) compare the bounds against direct evaluation on small matrices.

## What remains open

- DeepGOPlus matches [17 of 18](deepgoplus-zero-corrected.json). At the chosen validation weights, the [upper bound](deepgoplus-bound.json) rules out restoring discarded low probabilities alone as a complete fix.
- Five additional DeepGOZero runs finished on ORIX. The three zero-shot runs remove the held-out labels from training and validation, retain ontology axioms and score only the excluded labels directly. The [training comparison](retraining-results.md) counts each completed run once.
- [Protocol checks for the other methods](reproduction-status.md) range from synthetic examples to real predictions. Passing a protocol test does not show that the corresponding model can be retrained from scratch.

## DeepFRI 1 graph activation

The [training source](https://github.com/flatironinstitute/DeepFRI/blob/3bd6c7eae67894ccedbe1117e33b3abe544bca71/deepfrier/DeepFRI.py) applies ELU after every MultiGraphConv. Its digest on ORIX matched the local source. The three released MultiGraphConv HDF5 files all specify ReLU. Those functions have no trainable parameters, so Keras accepted the new weights in the old graph. The original batched versus single-chain test compared two instances of the same wrong architecture.

I repeated CPU inference using the same three validation-selected weight files, 3,415 input structures, term order and TorchDrug evaluator. Only the activation changed.

| Branch | Invalid ReLU replay | Correct ELU replay | GearNet reference |
|---|---:|---:|---:|
| Molecular function | 0.079 | 0.205 | 0.465 |
| Biological process | undefined | 0.274 | 0.399 |
| Cellular component | 0.110 | 0.291 | 0.460 |

[Old scores](deepfri-invalid-relu.json) and [corrected scores](deepfri-pdb-retrained.json) include the threshold controls. The biological process maximum went from 2,073 tied entries to one. Across the three corrected models the largest sampled batch versus single-chain discrepancy was below 0.0000002.

This was our implementation error. Released model replay still uses its own ReLU graph. New fits save their architecture with the weights. The [compatibility reader](../benchmarks/fri1_architecture.py) checks the label order, branch and dimensions for older runs. The scores remain below GearNet's comparison. Training on PDB alone cannot isolate the effect of additional SWISS-MODEL examples, and the exact reference checkpoint is unknown.

## DeepFRI 1 combined split

The [sequence audit](deepfri-overlap.json) compares each packed amino acid string with the original 3,416 test chains before GearNet's structure parser. All 3,416 sequences are distinct. Exact matches with either training set and either validation set are zero. The PDB and SWISS-MODEL training sets share 1,263 sequences. Combining the original partitions puts 145 PDB training sequences into SWISS-MODEL validation and 140 SWISS-MODEL training sequences into PDB validation. This could influence checkpoint selection. It does not establish test leakage. More distant homologues remain possible.

The [first merged molecular function fit](deepfri-merged-mf.json) ran for 12 epochs. Epoch 7 minimized validation loss. The CPU implementations of both TorchDrug's original scorer and the library returned an undefined Fmax. There were 98 equal maximum predictions. The upstream calculation sorts each row and the entire matrix separately. If the first globally sorted entry is not the entry marked first in its row, the initial precision divides by zero. The [direct check](deepfri-merged-mf.json) found exactly one initial zero denominator. A tied maximum alone does not guarantee this failure. Grouping all ties into one threshold gives 0.210549, compared with 0.205199 for PDB alone. This is a diagnostic comparison. It cannot be counted as a match to GearNet's 0.465.

The [ReLU fit](deepfri-merged-relu-mf.json) used the activation in the released weights throughout training and scoring. Epoch 10 had the lowest validation loss in 15 epochs. On the same 3,415 proteins and 489 terms the library and original evaluator both gave Fmax 0.542077. Grouping ties changed this by less than 0.000001. The difference from GearNet's 0.465 is +0.077. This rules out a persistent shortfall under the released architecture in this run. It does not identify the checkpoint used by GearNet or isolate the activation effect from run-to-run variation.

The recipe preserves the supplied partition. Use [the overlap check](../benchmarks/fri1_overlap.py) with the directory containing both packed datasets and the original test FASTA to repeat the audit. A split that removes the 285 shared sequences would be a separate control.

## DeepFRI 1 controlled retraining

[GearNet, Table 2 and Appendix](https://arxiv.org/pdf/2203.06125) reports the result of evaluating an official DeepFRI checkpoint. The paper does not identify the exact file or its checksum. Its 0.465 for molecular function is an external baseline. A PDB-only fit has a different training set from the released PDB and SWISS-MODEL network. See the [recipe guide](../docs/methods.md#deepfri-1) to run either experiment.

### What padding changes

A contact map filled out with zeros disconnects padded residues from the real protein. The graph layers still add self-loops, and the language model can produce nonzero features at these positions. The upstream sum includes them. During training the same protein can therefore receive a different score simply because another protein in the batch is longer. During evaluation we already compare the batched implementation to individual unpadded proteins.

The [paired check](deepfri-padding.json) used the first 32 proteins shorter than 320 residues in the first PDB validation shard. It took the weights from the 0.223 fit, held them fixed, and added 250 or 650 rows of zeros to each protein. Both padding lengths changed the highest-ranked function on 6 of 32 proteins. The largest change in any probability was 0.090512. Excluding padding before the graph sum reduced this to 0.00000012 and left all top functions unchanged. No test labels entered this check.

### Matched PDB fits

The [four molecular function fits](deepfri-pdb-controls.json) used seed 42, batches of 64 and the same PDB training shards. We compared the validation-selected weights against the original TorchDrug evaluator. All four predictions have identical test identifiers, term order and labels. The selected epoch in each run has the lowest validation loss across all restarts. Every fit stopped after five further epochs without improvement. Epochs below start at one.

| Graph layers | Padding in training sum | Selected / total epochs | GearNet Fmax |
|---|---|---:|---:|
| ELU | Included | 34 / 39 | 0.223071 |
| ELU | Excluded | 30 / 35 | 0.220919 |
| ReLU | Included | 26 / 31 | 0.441749 |
| ReLU | Excluded | 21 / 26 | 0.409373 |

Switching to the released checkpoint’s activation reduced the gap from 0.241929 to 0.023251 with the original sum. ReLU also outscored ELU when both excluded padding. Masking restored invariance to batch length but did not improve Fmax in either pair. These are single fits per setting. Restart timing, random batch order and numerical differences may also contribute. None is within 0.005 of 0.465. We retained each recipe and the published threshold rule. These controls cover molecular function only.

### Why the released weights still differ from GearNet

The [released-weight replay](deepfri-released-gearnet.json) used all 3,415 parsed chains in the 95% identity subset. TorchDrug and the library agree, including on undefined values. For biological process and cellular component, separate sorts of the tied predictions leave 41 and 4 leading entries respectively with no defined precision. Grouping every equal score into one threshold avoids that division by zero. It changes the evaluation rule, so the grouped values remain diagnostics.

| GO branch | GearNet | Grouped ties | Grouped after CSV export |
|---|---:|---:|---:|
| Molecular function | 0.465 | 0.557041 | 0.556084 |
| Biological process | 0.399 | 0.450216 | 0.433674 |
| Cellular component | 0.460 | 0.485738 | 0.434033 |

The [upstream CSV writer](https://github.com/flatironinstitute/DeepFRI/blob/3bd6c7eae67894ccedbe1117e33b3abe544bca71/deepfrier/Predictor.py) keeps scores of at least 0.1 and prints five decimal places. Restoring omitted entries as zeros leaves 221, 37 and 518 proteins respectively with no positive scores. All proteins remain in the denominator. Neither representation recovers the published values. The [earlier parser and checkpoint checks](../benchmarks/DeepFRI-runs.md#gearnet) also show that the original DeepFRI reader cannot consume most files in this test archive unchanged. Resolving the residual gap requires the exact checkpoint and preprocessing or per-protein predictions used for the table. These results do not establish an error in the paper.

## DeepFRI 2 checkpoint replay

[Reopening all three CPU sequence fits](deepfri2-retrained-sequence.json) and predicting again gave identical probabilities, accessions and term order. The independent CAFA evaluator differs from the library by at most 0.000015 on unweighted Fmax. The published sequence weights reproduce all six measures within 0.005. Training again on CPU matches one of six. Numbers in each pair below give the paper first and the new fit second.

| Branch | Test proteins | Fmax | Weighted Fmax |
|---|---:|---:|---:|
| Molecular function | 704 | 0.772 / 0.773 | 0.709 / 0.697 |
| Biological process | 1,466 | 0.379 / 0.389 | 0.352 / 0.359 |
| Cellular component | 634 | 0.703 / 0.715 | 0.586 / 0.603 |

Training used seed 42, the combined training and validation set, and epoch 20. These checks isolate the difference to the fits or their inputs. They cannot separate training randomness from device precision or differences in the original training features. Structure and fusion still need the original AF3 test distances. CAZy is independent of this test.

## PFresGO

The [released model replay](pfresgo-released.json) uses 3,416 chains passing the 95% identity filter, including proteins with no labels in the assessed branch. Predictions came from regenerated ProtT5 vectors and the three released checkpoints. The [original evaluator](../benchmarks/pfresgo_compare.py) agrees within 0.0000001 on every branch. It removes the branch root after expanding functions along all relationships in the supplied GO release.

| Branch | Published Fmax | Replay Fmax | Best threshold |
|---|---:|---:|---:|
| Molecular function | 0.6917 | 0.7000 | 0.16 |
| Biological process | 0.5678 | 0.5683 | 0.09 |
| Cellular component | 0.6737 | 0.6516 | 0.04 |

Only biological process is within 0.005. As a conversion check, the pinned Keras model and library received identical 43-residue inputs with fixed synthetic features. The largest probability difference across all three models was below 0.000002. The [mean residue vectors](pfresgo-pooled.json) have a minimum cosine similarity of 0.999966 against the released per-protein vectors. Averaging loses position information. It cannot verify every original residue vector. The cause of the other two differences remains open. Compare the saved per-residue vectors or the original prediction files if they become available.

## CLEAN and DeepGraphGO

The [CLEAN example](clean-split100.json) reproduces the release's 0.497 weighted F1 rounded to three decimals. It evaluates split100 on the 392 proteins called new. The projected training examples come from the authors. The result says nothing about fresh optimization of the projection.

The [DeepGraphGO molecular function run](deepgraphgo-mf.json) uses three new fits. All 426 test proteins count, including eight that did not map to a network node. The original threshold sweep and the library give 0.622067 against 0.623. The comparison uses the average of the three predictions and the supplied time split. The three seeds were chosen locally. The [independent check](../benchmarks/compare_deepgraphgo.py) records each member's validation score.

| Branch | Published Fmax | Retrained ensemble | Mean of individual scores |
|---|---:|---:|---:|
| [Molecular function](deepgraphgo-mf.json) | 0.623 | 0.62207 | 0.61488 |
| [Biological process](deepgraphgo-bp.json) | 0.327 | 0.33811 | 0.32989 |
| [Cellular component](deepgraphgo-cc.json) | 0.692 | 0.68726 | 0.68168 |

Two of the three ensembles match within 0.005. All three biological process models individually meet the numerical tolerance, with Fmax between 0.3291 and 0.3311. Averaging predictions increases that score by 0.00822 over the mean of the individual scores. Restricting the test set to mapped proteins raises it further to 0.34238. These [controlled calculations](deepgraphgo-members.json) explain the sensitivity to combining models and excluding unmapped proteins. They cannot establish which combination produced the published number. The primary assessment follows the released bagging code and retains every test protein. To repeat the diagnostics, use [the member comparison](../benchmarks/deepgraphgo_members.py) with the original input and output roots.

## ProtNote

[Five sets of released logits](protnote-released.json) reproduce the supervised GO 2019 comparison. The input includes 43,575 proteins, 21,898 functions and 2,127,897 positive pairs. Across 10 measurements the largest absolute difference from the deposited table was below 0.0000001. Macro average precision was 0.601860 against 0.6018. Micro average precision was 0.904225 against 0.9042. The macro measure gives each term equal weight. The micro measure pools protein–term pairs.

The [scorer](../python/deepgolab/protnote.py) computes a histogram over distinct probabilities obtainable from the deposited half-precision logits. Equal probabilities enter together. The test compares this reduction with scikit-learn including tied values, empty columns and sigmoid saturation. The [guide](../docs/methods.md#protnote) describes which files to extract. The original description aggregation and the five training runs remain unverified.
