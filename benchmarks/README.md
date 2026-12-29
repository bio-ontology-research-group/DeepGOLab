# Eleven new tests for the recipe system

[Latest results and limits](../reports/reproduction-status.md). All eleven entries have scoring checks. Released PU-GO and baseline weights match six of six Fmax targets. The [TALE investigation](TALE.md) covers the released weights and two training protocols. Full retraining across the eleven methods is still incomplete.

[The queue](next.yaml) records each upstream repository and commit, benchmark, first target scores, paper table or code reference, and next step. These commits identify the code available for inspection. They may differ from the training versions. Paper keys and lines refer to the project's December 2026 paper collection. The queue is separate from runnable recipes. Scores from different rows answer different questions.

| Priority | Method | What varies | First comparison |
|---|---|---|---|
| 1 | [TALE+](https://github.com/Shen-Lab/TALE) | Sequence transformer, GO hierarchy and similarity search | Separate the network from the similarity blend |
| 2 | [CLEAN](https://github.com/tttianhao/CLEAN) | Contrastive learning and enzyme class centres | Recompute class calls from distances |
| 3 | [PFresGO](https://github.com/BioColLab/PFresGO) | Attention between residues and GO terms | Verify residue vectors and ancestor expansion |
| 4 | [PU-GO](https://github.com/bio-ontology-research-group/PU-GO) | Positive and unlabelled examples | Vary only the loss on the same ESM-2 vectors |
| 5 | [ProteInfer](https://github.com/google-research/proteinfer) | Dilated convolutions on sequence | Verify enzyme label hierarchy and single-model scores |
| 6 | [DeepGraphGO](https://github.com/yourh/DeepGraphGO) | Protein interaction network and domains | Audit proteins missing from the graph |
| 7 | [GearNet-Edge](https://github.com/DeepGraphLearning/GearNet) | Three-dimensional positions and angles | Match chain selection and evaluation |
| 8 | [DeepFRI 1](https://github.com/flatironinstitute/DeepFRI) | Residue contacts and language features | Check coverage on the deepFRI2 test set |
| 9 | [deepFRI2](https://github.com/Tomasz-Lab/deepFRI2) | Sequence, structure and learned combination | Sequence scores match. Check structure and fusion |
| 10 | [ProtNote](https://github.com/microsoft/protnote) | Protein sequences and written descriptions | Average short and long descriptions before scoring each of five models |
| 11 | [ProtBoost](https://github.com/btbpanda/CAFA5-protein-function-prediction-2nd-place) | Combining predictions from many models | Check that each training prediction comes from a fold that excluded that protein |

## What already works

[Raw control results](checks.json) are reproducible with the command below.

**TALE.** The released training plus validation counts, test counts and label widths match [journal Table 1](https://academic.oup.com/bioinformatics/article/37/18/2825/6182677). The local preprint has different counts and targets. The library's frequency predictor used all training rows. The two registered metrics follow the released evaluator. All six results fall within the library's usual absolute tolerance of 0.005, with three matching at the reported precision. The largest difference is 0.000924. The remaining differences are unexplained.

| GO branch | Test proteins | Fmax, ours / journal | Precision-recall area, ours / journal |
|---|---:|---:|---:|
| Molecular function | 1,916 | 0.406571 / 0.407 | 0.328644 / 0.329 |
| Biological process | 2,836 | 0.281806 / 0.281 | 0.197484 / 0.198 |
| Cellular component | 2,084 | 0.599216 / 0.599 | 0.545924 / 0.545 |

The [comparison row in Table 3](https://academic.oup.com/bioinformatics/article/37/18/2825/6182677) is Naive. The label-only check uses row indices. The [preparation check](TALE.md) verified the accession overlap and sequence rows before training. The [released training script](https://github.com/Shen-Lab/TALE/blob/13c0638989b340d1bffce3d1dcd751bcd5d16215/src/train.py#L265-L290) loads the test files into validation variables. Keep test results out of epoch selection. Choose the schedule on the original validation split or freeze it in advance.

**CLEAN.** The [392-protein replay](../reports/clean-split100.json) scored 0.496681 against 0.497. For all 149 Price entries the library and an independent scikit-learn calculation gave weighted F1 of 0.49473945 using the released class calls. The separate [example score](https://github.com/tttianhao/CLEAN/blob/f2bf2a4f497fa2cc87dac2a1bb314fee587c0a15/README.md#L248-L279) of 0.497 covers 392 other enzymes. These values cannot be compared.

**PFresGO.** All six released GO files match [our DeepFRI snapshot](../snapshots/deepfri.yaml) by SHA-256. They cover the sequences, annotations, three partitions and test identity flags. The released evaluator selects the 95% column and expands GO terms using its own graph. The [replay](../reports/pfresgo-released.json) checks all branches with the original evaluation code. One matches the published target.

**DeepGraphGO.** All nine fresh fits finished. The three-member ensembles match two of the three Fmax targets. [See the independent comparisons](../reports/score-discrepancies.md#clean-and-deepgraphgo).

**ProtNote.** [Five deposited score matrices](../reports/protnote-released.json) reproduce both supervised average precision targets. The input already contains combined description scores.

**DeepFRI 1 and deepFRI2.** [Checks and shared targets](DeepFRI.md) cover the original model's label order, all nine deepFRI2 checkpoints, and both versions' scores in the authors' tables.

## How to decide whether a recipe works

1. Freeze protein IDs, term order, release, split membership, feature versions and evaluation rules. Report duplicates and exclusions. Check a cheap baseline on that exact split.
2. Score the same saved outputs with both evaluators when available. Compare per-protein calls before summary scores. Then run author weights through the library. Record missing weights or reference files explicitly.
3. Freeze training settings and seed list before touching the test results. Start with one branch. For stochastic methods repeat independently and report the individual scores, mean, spread and gap against the matching table. Keep single models, ensembles and alternative splits separate.
4. Count a method as retrained only when the recipe trains from the specified inputs and the target protocol and tolerance are satisfied. Log which parts were reused, which required extensions and which steps still require upstream code.

GearNet and DeepFRI share a [published comparison](https://github.com/DeepGraphLearning/GearNet) in GearNet Table 6. Keep that external comparison separate from the original DeepFRI study and the deepFRI2 test set. Check [the existing overlap audit](../docs/reproductions/deepfri.md), coordinate availability and tied scores first. ProtBoost's private leaderboard score stays historical unless the exact evaluation data can be verified.

## Rerun the three checks

From the library root with its environment active, supply local upstream Git repositories containing the pinned objects. Each argument can be used independently. The command reads committed files and performs no training.

```sh
python benchmarks/check.py --tale "$TALE_REPO" --clean "$CLEAN_REPO" --pfresgo "$PFRESGO_REPO"
```

With those three variables exported, `python -m pytest tests/integration/test_benchmark_controls.py` compares new outputs against the saved checks and the TALE baseline targets.
