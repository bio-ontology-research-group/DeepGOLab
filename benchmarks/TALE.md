# TALE and TALE+ retraining

## Released score checks, 29 December 2026

All nine original training runs are complete. See the [ensemble results](../reports/retraining-results.md#tale-ensembles) and the [discrepancy analysis](../reports/score-discrepancies.md#tale-and-tale-separate-the-network-from-similarity-transfer). The timestamped reports below document earlier stages.

To repeat the [limits on score changes](../reports/tale-bounds.json), use the released networks and DIAMOND 0.9.30 hits prepared below. The script checks that the 50% weight reproduces the archived Fmax before testing other settings.

```sh
python benchmarks/tale_bound.py "$D" "$AUDIT/released" "$AUDIT/build131"
```

## Earlier retraining log, 27 December 2026

The target is [Cao et al., journal Table 3](https://academic.oup.com/bioinformatics/article/37/18/2825/6182677), on the authors’ own time split. We train three networks independently per branch with the settings stored in the nine released hyperparameter files. We average their probabilities to score TALE, then mix with DIAMOND for TALE+. Molecular function and cellular component are complete. Biological process is pending. An individual member does not establish either ensemble score.

## Evidence from the original training runs

[Inspecting the saved optimizer state](tale_training_audit.py) gives two clues about the training sets. In [all nine checkpoints](tale-optimizer.json), the second moments for the embedding rows for B, O, U, X and Z are exactly zero. The 20 standard residues were used. The saved Adam decay power also lets us recover four update counts exactly by repeated float32 multiplication. The other five have underflowed to zero.

| Training branch | Eligible / full | Batches per epoch | Recoverable updates |
|---|---:|---:|---|
| Molecular function | 34,344 / 38,323 | 1,073 | 70,818 and 81,548 |
| Cellular component | 46,552 / 52,257 | 1,454 | 74,154 and 59,614 |
| Biological process | 48,206 / 54,206 | 3,012 | Unknown |

Keeping only standard sequences of at most 1,000 residues and dropping the incomplete last batch makes the update counts exact multiples of the epoch size. This gives 66 and 76 epochs for molecular function members 1 and 3 and 51 and 41 for cellular component members 1 and 2. The full training sets do not fit those counts. Other subsets of the same size are possible. This cannot recover the original sequence IDs or the stopping criterion.

The [single-member scores](tale-member-controls.json) show a striking pattern. These four models lose 0.013 to 0.023 Fmax when retrained for 100 epochs on the full data. The other two models in those branches lose 0.0006 and 0.0038. This is retrospective evidence from six comparisons. New predictions will need to confirm the proposed explanation.

The saved TensorFlow graphs also clip probabilities to the interval from 1e-7 to 1 minus 1e-7 for binary cross-entropy. The original library control used raw logits. The [trial recipe](../recipes/tale/filtered.yaml) combines the clipping change with the inferred training filter and epoch counts. Unresolved models retain 100 epochs. This tests the combined changes and cannot isolate their individual effects. It leaves all test rows and the full DIAMOND database intact. Run `python benchmarks/tale_filter.py "$DATA" recipes/tale` to recreate the index arrays. The training script checks their hashes.

A [collector](compare_filtered.py) checks run metadata and records each single model against the released and unfiltered versions. Only complete groups of three are compared with published ensemble targets. The first trial is molecular function member 1. The revised biological process training is deferred pending results from the shorter runs.

## Ensemble comparison, 22:29 Riyadh

[Journal Table 3 and Equation 6](https://yiheng-zhu.github.io/Yiheng/papers/1/TALE_Bioinformatics_2021.pdf#page=4) specify the split, weights and targets. Below, each cell shows Fmax and precision–recall area. Matches use unrounded scores and an absolute tolerance of 0.005. All three networks contribute to each reported ensemble.

| Model and task | Paper | [Released weights](tale-released.json) | [Retrained](tale-retrained.json) |
|---|---|---|---|
| TALE molecular function | .578 / .514 | .555 / .509 | .540 / .497 |
| TALE biological process | .336 / .247 | .335 / .242 | Pending |
| TALE cellular component | .658 / .635 | .656 / .632 | .651 / .623 |
| TALE+ molecular function | .667 / .604 | .669 / .603 | .664 / .598 |
| TALE+ biological process | .459 / .326 | .421 / .286 | Pending |
| TALE+ cellular component | .677 / .643 | .675 / .640 | .674 / .633 |

The released weights match 4 of 6 scores for TALE and 4 of 6 for TALE+. The completed retrainings match 0 of 4 for TALE and 2 of 4 for TALE+. The network alone loses another .015 in molecular function Fmax and .005 in cellular component Fmax relative to the release. The first molecular function area is .508966 against .514 and misses by .005034. The remaining differences cannot all be attributed to retraining.

**Model implementation.** I verified the checkpoint files against the pinned Git blobs. I extracted the 80 trainable tensors from each of the [nine TensorFlow 1.13.1 checkpoints](tale-checkpoints.json), checked the ancestor arrays and edge indices against the training inputs, and disabled dropout at all 25 sites for inference. On the first batch of each model, 240 rows in total with repeat proteins across models, the largest probability difference between the original graph and library was 0.00000209. All test sequences fit the 1,000-residue window. These checks cover inference. They leave the stochastic training path unverified.

**Similarity transfer.** The archived search databases carry build number 131. I matched it with [DIAMOND 0.9.30](https://github.com/bbuchfink/diamond/releases/tag/v0.9.30). This identifies the database builder. The authors’ search executable version remains unknown. Matching that build alone still leaves all three areas outside tolerance. The [upstream code](https://github.com/Shen-Lab/TALE/blob/13c0638989b340d1bffce3d1dcd751bcd5d16215/src/predict.py#L129-L142) rounds to float32 after each hit. The old sparse product rounded once. Differences up to 0.000000358 break ties and move the precision–recall area appreciably.

| Search and summation | Molecular function area | Biological process area | Cellular component area |
|---|---:|---:|---:|
| Paper | .505 | .207 | .448 |
| [2.1.11, round once](tale-diamond.json) | .529 | .229 | .459 |
| [2.1.11, per hit](tale-diamond-current.json) | .517 | .215 | .445 |
| [0.9.30, round once](tale-build131-before.json) | .527 | .222 | .457 |
| [0.9.30, per hit](tale-released.json) | .507 | .210 | .446 |

**Queries without hits.** For 623 of 1,916 molecular function, 845 of 2,836 biological process and 697 of 2,084 cellular component queries there was no hit. [The script](https://github.com/Shen-Lab/TALE/blob/13c0638989b340d1bffce3d1dcd751bcd5d16215/src/predict.py#L69-L78) gives TALE full weight on these queries. Equation 6 with an all-zero similarity vector keeps the network coefficient constant. I recorded both conventions. Holding search results and author weights fixed, the [script](tale-script.json) matches 0 of 6 TALE+ targets and the [equation](tale-released.json) matches 4 of 6. I use the equation for the paper comparison. The published run's handling of missing hits is unconfirmed. Both variants were evaluated after seeing the original discrepancies.

Eight of nine ORIX runs are complete. At 22:29 the final run reached 29,000 of 338,700 steps at 23.47 steps per second with 97% GPU utilisation. Estimated finish is 02:09 Riyadh on 28 December.

## Earlier results with the script fallback and newer search, 19:55 Riyadh

Seven of nine models completed. The second biological process model was 44% through training with 96% GPU utilisation. At 23.7 steps per second, the last two runs should finish around 02:05 on 28 December if the last one starts promptly.

The [two completed ensembles](tale-mf-cc.json) miss all eight targets at the preset absolute tolerance of 0.005. Each cell shows obtained / published. The comparison uses all three networks per branch, with no selection by test score.

| Branch | Model | Fmax | Precision–recall area |
|---|---|---|---|
| Molecular function | TALE | 0.5399 / 0.578 | 0.4965 / 0.514 |
| Molecular function | TALE+ | 0.6451 / 0.667 | 0.6195 / 0.604 |
| Cellular component | TALE | 0.6513 / 0.658 | 0.6226 / 0.635 |
| Cellular component | TALE+ | 0.6706 / 0.677 | 0.6534 / 0.643 |

I passed the same dense truth arrays and prediction matrices to the authors’ [metric function](https://github.com/Shen-Lab/TALE/blob/13c0638989b340d1bffce3d1dcd751bcd5d16215/src/Utils/metric.py). Across all eight comparisons the largest absolute difference from the library was below 0.0000000002. The score gap arises before this evaluation step. Input preparation, prediction and training remain possible causes.

Adding similarity improves Fmax on both branches. Precision–recall area starts below the paper for TALE and ends above it for TALE+. The similarity baseline also exceeds the published area on both branches. Compare the released network weights and the original search results separately before changing the training recipe.

## What is verified

The preparation script reads only committed inputs from the [pinned source](https://github.com/Shen-Lab/TALE/tree/13c0638989b340d1bffce3d1dcd751bcd5d16215). It checks hyperparameters, fold sizes, sequences against their accompanying label arrays and ancestor rows against the released graph. The train and test sets share 7 molecular-function, 14 cellular-component and 15 biological-process accession strings, with **zero identical sequences across the two sets** in all branches. The recipe preserves the original row order, including repeated training accessions. Test labels stay local. Training uses the full released training set and the fixed 100 epochs without selecting checkpoints on test scores.

The [baseline checks](checks.json) match 6 of 6 Naive scores within 0.005. [DIAMOND 2.1.11](tale-diamond.json) matches all three Fmax values. The precision–recall areas are higher by 0.02375, 0.02246 and 0.01084 in molecular function, biological process and cellular component. The matched-build comparison above supersedes this initial search.

## Implementation limits

[TALE](../python/deepgolab/nn/tale.py) is a PyTorch port with a [dedicated training entry point](../scripts/tale.py) and [configuration](../recipes/tale/ours.yaml). The generic recipe command does not yet handle this joint label model. Its two evaluation metrics are registered with the library. We preserve the authors’ label input order even though it differs from the output column order. A small numerical test checks the convolution against direct SAME padding. The optimizer uses the library's historical Adam update with epsilon 1e-8. The release does not fix random seeds, so the three model seeds start at 20261227. Training takes random length-1000 windows. The published prediction script leaves long test sequences ambiguous. We use the first 1000 residues for inference. No test sequence exceeds this length.

## Reproduce the matched search and released-weight comparison

Start with the prepared data and pinned TALE checkout described below. Use the original database files and DIAMOND 0.9.30. The export needs TensorFlow CPU 2.16.2 in a separate environment. The replay uses the library environment with PyTorch. I ran it on ORIX with [the short replay script](../scripts/cluster/orix_tale_replay.sbatch), then transferred the prediction files for CPU scoring.

```bash
D=work/next/tale-data
R=work/next/TALE
mkdir -p "$AUDIT/build131"
for a in mf cc bp; do
    "$DIAMOND_0930" blastp -d "$R/data/ours/trainseq_$a.fasta.dmnd" -q "$D/$a-test.fa" \
      --outfmt 6 qseqid sseqid bitscore --tmpdir "$TMPDIR" --threads 4 -o "$AUDIT/build131/$a-hits.tsv"
done
"$TF_PYTHON" benchmarks/tale_tf_export.py "$R" "$D" "$AUDIT/export"
# On the allocated GPU
python benchmarks/replay_tale.py --data "$D" --export "$AUDIT/export" --out "$AUDIT/released" --recipe recipes/tale/ours.yaml
# On CPU
python benchmarks/score_tale.py "$D" --hits "$AUDIT/build131" --released --runs "$AUDIT/released"
python benchmarks/score_tale.py "$D" --hits "$AUDIT/build131" --released --runs "$AUDIT/released" --no-hit script
python benchmarks/score_tale.py "$D" --hits "$AUDIT/build131" --runs runs/tale --aspects mf cc
```

The two modes check different run metadata. Mixing released and retrained members fails validation.

## Prepare data, run the current search and collect

From the project root, prepare data on CPU and run the similarity baseline. The released TALE checkout used here is under `work/next/TALE`.

```bash
D=work/next/tale-data
python benchmarks/prepare_tale.py work/next/TALE "$D"
for a in mf cc bp; do
    diamond makedb --in "$D/$a-train.fa" -d "$D/$a-train" --threads 4
    diamond blastp -d "$D/$a-train" -q "$D/$a-test.fa" --outfmt 6 qseqid sseqid bitscore \
      --threads 4 --tmpdir "$TMPDIR" --out "$D/$a-hits.tsv"
done
python benchmarks/score_tale.py "$D"
```

The ORIX root is `/mnt/data/u/hohndor/protfunc-tale-20261227`. It has a copy of the Python sources, the [cluster script](../scripts/cluster/orix_tale.sbatch), the recipe saved as `ours.yaml` and just the three training arrays with their input hashes under `data/`. The test sequences are included for final inference. Checkpoints store optimizer state, shuffle order and GPU random state. The script's third argument controls the time budget in seconds. A value of zero runs to completion. Check the submitted job list before any restart.

```bash
# Example recovery on ORIX after verifying the old job stopped and the last checkpoint is usable
sbatch --time=01:30:00 scripts/cluster/orix_tale.sbatch mf 1 0
# On the workstation, collect only predictions and metadata once an ensemble finishes
mkdir -p runs/tale
rsync -a --include='*/' --include=run.json --include=test.npy --exclude='*' \
  orix:/mnt/data/u/hohndor/protfunc-tale-20261227/runs/ runs/tale/
python benchmarks/score_tale.py work/next/tale-data --runs runs/tale --aspects mf
```

The three pilot jobs were 600498, 600499 and 600500. Utilisation logs are in `logs/gpu-<job>.csv`. Ignore the initial sample before model loading. Each full run uses one H100. The next member of a branch waits for successful completion of the preceding member.

| Branch | Submitted members 1, 2, 3 | GPU during training | Time per model excluding queue |
|---|---|---|---|
| Molecular function | 600546, 600547, 600548 | 96–97% | 57 minutes |
| Cellular component | 600554, 600555, 600556 | 95–96% | 62 minutes |
| Biological process | 600587, 600588, 600589 | 96–98% | 4 hours |

The first models resume at steps 6164, 7738 and 4162, respectively. Members two and three start from independent initial weights. The first full molecular-function run resumed successfully and sustained 96–97% during the first few minutes. Estimates extrapolate from the trial throughput. All three biological-process models together need about 12 hours plus queuing. A submitted job is not a result.
