# DeepFRI 1 and deepFRI2

Both versions are in the [reproduction queue](next.yaml). The checks below cover the released files and model implementations. We scored the released DeepFRI 1 graph weights on the separate GearNet benchmark. The released deepFRI2 sequence model reproduced all six shared test scores. See the [follow-up](DeepFRI-runs.md) for the two checkpoint comparisons, training runs and rebuilt inputs.

## Shared accuracy targets

The [deepFRI2 data release](https://zenodo.org/records/25486510) reports both versions on one test benchmark. The table shows the authors' unweighted Fmax, the best F1 score across prediction thresholds. The [extracted targets](deepfri-targets.json) also include weighted Fmax and coverage.

| Released model | Molecular function | Biological process | Cellular component |
|---|---:|---:|---:|
| DeepFRI 1 | 0.467 | 0.257 | 0.569 |
| deepFRI2 sequence | 0.772 | 0.379 | 0.703 |
| deepFRI2 structure | 0.708 | 0.315 | 0.642 |
| deepFRI2 combined | 0.773 | 0.382 | 0.704 |

In the same order, the authors report DeepFRI 1 coverage of 84.2%, 94.0% and 91.5%. The deepFRI2 models cover 100% in each branch. Compare coverage and evaluation denominators before interpreting differences. The test sequence file contains 1,863 distinct IDs. The evaluator may use fewer proteins per branch.

The source is the `test_fmax` column in `data/source_data/supplementary_tables/suppl_cafa_summary_table_{MF,BP,CC}_{False,True}.csv`. Keep the original DeepFRI study, the GearNet comparison and [earlier library baselines](../docs/reproductions/deepfri.md) separate. They use different splits.

## DeepFRI 1

The [original release](https://github.com/flatironinstitute/DeepFRI) supplies [weights and training data](https://users.flatironinstitute.org/~renfrew/DeepFRI_data/). [Checkpoint inspection](deepfri-checks.json) confirmed that all three Gene Ontology output orders match the [library snapshot](../snapshots/deepfri.yaml), with 489, 1,943 and 320 labels respectively. The enzyme model has 538 outputs. Its label order remains unchecked.

Use the archived configurations when rebuilding the models. They specify a pretrained LSTM, three 512-unit MultiGraphConv layers and a 10 Å contact threshold. The biological process model has a 2,048-unit dense layer. The other two use 1,024 units. Confirm the checkpoint, contact maps and evaluation settings used for the reported deepFRI row before scoring. A PDB-only training run is a control. The combined model also requires SWISS-MODEL training inputs.

### External comparison on GearNet structures

The GearNet paper says it used an official DeepFRI checkpoint. It does not identify the exact weight file or the input preprocessing. The [CPU replay](fri_gearnet.py) uses the original graph model, loads the archived weights with Keras and reads observed alpha carbons in the TorchDrug test structures. It corrects column shifts for multi-character chains. One of the 3,416 test IDs has no structure in this archive. Label order matches the model parameters for all three branches. Using the official single-protein network on three examples per branch checked our masked batches against the same inputs. The maximum absolute difference was below 0.0000003. This does not establish equivalence of the input parsers.

| Branch | GearNet paper | TorchDrug on CPU | Group tied scores |
|---|---:|---:|---:|
| [Molecular function](fri-gear-mf.json) | 0.465 | 0.55704 | 0.55704 |
| [Biological process](fri-gear-bp.json) | 0.399 | Undefined | 0.45022 |
| [Cellular component](fri-gear-cc.json) | 0.460 | Undefined | 0.48574 |

The [scorer](score_fri_gearnet.py) calls the pinned TorchDrug function and the library on the same predictions. Both return an undefined value on two of the three branches. There are 2,102 and 164 ties for the top score, respectively. Two independent sorts can place a second call before that protein's first call, giving a zero precision denominator. The alternative groups all identical scores into one threshold. It agrees with the library threshold sweep on the molecular function and cellular component predictions. None of the three grouped results matches the corresponding paper score. This comparison cannot validate training.

## deepFRI2

The [inference code](https://github.com/Tomasz-Lab/deepFRI2) and [training code](https://github.com/Tomasz-Lab/deepFRI2-trainer) loaded all nine sets of weights with strict parameter checks. [Raw outputs](deepfri2-checks.json) matched exactly for two synthetic inputs per model, including one with padding. This exercises the model forward pass only.

| Branch | Training IDs | Validation IDs | Ordered labels |
|---|---:|---:|---:|
| Molecular function | 67,668 | 7,518 | 858 |
| Biological process | 75,359 | 8,383 | 3,994 |
| Cellular component | 81,674 | 9,075 | 615 |

All training and validation IDs have sequences. The partitions and test file share no exact IDs within a branch. The [coverage audit](fri-coverage.json) found no training and validation clusters split across both partitions. Of the 1,863 test structure IDs, 704, 1,466 and 634 have scored annotations in the three branches. Exactly 29, 84 and 28 of these have a sequence identical to a training example under another ID. The temporal test set permits such overlap. The main comparison keeps the published split. Excluding identical sequences changed Fmax by less than 0.0013 in each branch. Do not discard ground truth labels absent from the model output vocabulary. The supplementary coverage measures predictions at the chosen threshold, which differs from the fraction of IDs present in the input files. The checkpoint label maps match the deposited training indices.

### Sequence results on real proteins

One ORIX H100 regenerated ESM-2 features and applied the three released sequence models to all 1,863 sequences. The [full results](deepfri2-sequence.json) use the pinned July 2025 ontology. Both the unweighted and information-weighted scores round to the authors' values. The independent CAFA-evaluator 1.2.1 run confirmed the unweighted scores to within 1e-12. The weighted comparison uses the deposited information-accretion table and the published scores.

| Branch | Library Fmax | Weighted Fmax | Fmax excluding exact training sequences |
|---|---:|---:|---:|
| Molecular function | 0.771525 | 0.708810 | 0.772719 |
| Biological process | 0.379072 | 0.352203 | 0.378952 |
| Cellular component | 0.703424 | 0.585923 | 0.704627 |

The earlier recipe on these same probabilities scored 0.731610, 0.341405 and 0.664430. It excluded ontology roots and propagated only inside each input's label set. The reference counts the roots and expands to ancestors within each branch. Including roots alone recovered most of the gap. The full comparison also reproduces a quirk in the reference traversal. When a child connects to the same parent by both `is_a` and `part_of`, the evaluator counts one child and decrements the count twice. This can process the parent early. A normal closure changed one predicted entry in cellular component and one predicted and two true entries in biological process at the optimal thresholds. The [shared scoring recipe](../recipes/benchmarks/scores.yaml) opts into that traversal. The library's default ontology operations stay unchanged.

The [input reconstruction](DeepFRI-runs.md) covers all 132,667 training and validation distance maps and both test sequence stores. The matching test structure files are still missing.

## Repeat the checks

Use the commits and archive hashes in [the queue](next.yaml). Activate the library environment with PyTorch and h5py. Set the variables below to local copies of the files and clean upstream Git checkouts.

```sh
export DEEPFRI_MODELS="$V1/trained_models"
export DEEPFRI_ANNOTATIONS="$SNAPSHOT/nrPDB-GO_2019.06.18_annot.tsv"
export DEEPFRI2_REPO="$SOURCES/deepFRI2"
export DEEPFRI2_TRAINER="$SOURCES/deepFRI2-trainer"
export DEEPFRI2_DATA="$V2/data.zip"
python -m pytest -q tests/integration/test_deepfri_releases.py
python benchmarks/fri_coverage.py "$DEEPFRI2_DATA" "$DEEPFRI2_REPO" "$DEEPFRI2_TRAINER" \
    --v1-models "$DEEPFRI_MODELS" --diamond-threads 4
# The following replay requires TensorFlow 2.16, tf-keras 2.16, Biopython and h5py.
python benchmarks/fri_gearnet.py "$DEEPFRI_REPO" "$DEEPFRI_MODELS" "$GEAR_ZIP" "$OUT"
python benchmarks/score_fri_gearnet.py "$OUT" --torchdrug "$TORCHDRUG"
```

For sequence replay, install `cafaeval==1.2.1` in the CPU scoring environment. Use a fresh working directory in `$OUT2`. Copy only its `stage/` contents into `fri2/` in the ORIX project. The GPU environment needs the cached Hugging Face ESM-2 650M model, PyTorch and Transformers.

```sh
python benchmarks/fri2_sequence.py prepare "$OUT2" --repo "$DEEPFRI2_REPO" --archive "$DEEPFRI2_DATA"
# On ORIX after copying the stage, with logs/ and tmp/ already present
sbatch scripts/cluster/orix_fri2_sequence.sbatch
# Copy fri2/predictions.npz back to $OUT2 before CPU scoring
python benchmarks/score_fri2_sequence.py "$OUT2" --repo "$DEEPFRI2_REPO" --output "$OUT2/report.json"
```

The first test checks all 24 score targets against the archived tables. The other three repeat the release checks when their inputs are present. The model comparison executes upstream Python code from the pinned repositories.
