# Building and checking a protein function predictor

Start with the [hands-on tutorial](tutorial.md) to build and compare predictors on the same proteins.

See [Building a benchmark](benchmarks.md) for release selection, similarity thresholds, changing ontologies and custom annotations.

Start with the [results and limitations](../reports/library-status.md). To reproduce a number, identify the table, test proteins, label vocabulary, training split and metric before choosing a model. A score from a different split is a new experiment.

## Choose an entry point

| Task | Command | What runs |
|---|---|---|
| [Use DeepGO Lab weights on new proteins](models.md) | `deepgolab predict` | Verified download and CPU inference |
| [Compare folds or later releases](experiments.md) | `deepgolab run` | One prediction per held-out protein and an optional independent test |
| [Build a new method in Python](plugins.md) | `deepgolab run --trust-plugins` | User-defined components in a recipe |
| Change one component in a standard experiment | `deepgolab run` | Dataset, split, model, evaluation and target report |
| Run an original protocol with special inputs | `deepgolab method` | One named stage at a time |
| [Use domains, residue or protein vectors](precomputed-methods.md) | Five recipes and six verified inputs | Published comparisons and examples |
| [Run one of ten additional methods](reference-methods.md) | `deepgolab method … run` | One recipe on prepared inputs |
| Check predictions supplied by another program | `python benchmarks/score_matrix.py` | Evaluation only |

Use the source checkout for the method command. Its Python adapters call scripts in this tree. Set `--source` to the checkout if working elsewhere. The first two commands share the library's neural and evaluation components. Method recipes keep the original data formats, training environments and member numbering. Their stages intentionally run in different jobs.

### Install and test

Use Python 3.12, Rust and a writable data disk. Install the package in an environment with a PyTorch build appropriate to the training machine. The external tools are optional for the core tests. The full tool tests require DIAMOND, MMseqs2, BLAST+, HMMER and Foldseek on the search path.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -e '.[dev,nn,ml,replay]'
deepgolab list encoders
deepgolab method --help
python -m pytest -q -rs -m 'not slow and not gpu'
cargo test --workspace --locked
```

To forbid fitting on an evaluation machine, export `PROTFUNC_NO_TRAIN=1`. A fresh cluster training job must leave it unset. Use verified upstream releases. Several original training packages read Python pickles, which must come from a trusted source.

### Build an experiment from parts

[DeepGOPlus](../recipes/deepgoplus_cafa3_keras_adam.yaml) and [DeepGOZero](../recipes/deepgozero_swissprot.yaml) are examples of the standard [recipe format](recipes.md). The [residue comparison](../recipes/comparisons/residue_models_deepfri.yaml) changes just the encoder on the same DeepFRI split. Run this on a training node.

```sh
deepgolab run recipes/comparisons/residue_models_deepfri.yaml --aspect mf --out runs/residues
```

The `proteinfer` featurizer encodes 20 amino acids and a final validity channel. It substitutes cysteine for U, represents B and Z as equal mixtures, and maps O and X to uniform probabilities. A gap is a zero vector at a valid position. Empty, overlength or unsupported sequences fail explicitly. Both encoders ignore padding in pooling. The dilated residual encoder follows the released ProteInfer layer widths and dilation schedule. The Transformer uses sinusoidal position features and a padding mask. The comparison uses the same training budget for both. ProteInfer's original random enzyme split, bucketed batches, learning schedule and 650,000 training steps are outside this comparison.

## Run a method

Use separate output directories for released weights, training runs and protocol variants. Each invocation writes a JSON record under the output's aspect directory, including the recipe, arguments, input location, scheduler job when present and elapsed time. A completed stage means the code ran. Scoring writes the original measures to `scores.json` and a table with published targets, differences and the number within 0.005 to `comparison.md`. The stage record also includes those differences in machine-readable form. An undefined score counts as unknown. Keep predictions with the matching snapshot. Do not reuse test data for model selection.

```sh
recipe=recipes/methods/deepgraphgo.yaml
# ROOT contains the unpacked benchmark data. OUT is a new run directory.
deepgolab method "$recipe" prepare --root "$ROOT" --out "$OUT" --aspect mf
deepgolab method "$recipe" train --check --root "$ROOT" --out "$OUT" --aspect mf
# In a GPU allocation, train all three members or select --member 1, 2 or 3.
deepgolab method "$recipe" train --root "$ROOT" --out "$OUT" --aspect mf
# Back on a CPU machine with the original test labels and saved outputs.
deepgolab method "$recipe" score --root "$ROOT" --out "$OUT" --aspect mf
```

For a training environment without the compiled core, use `python -m deepgolab.methods` with the same arguments and the checkout's `python` directory on `PYTHONPATH`. Use the full installation for scoring. The [source inventory](../benchmarks/next.yaml) pins upstream revisions and target values. The filename stems below refer to [method recipes](../recipes/methods).

| Recipe | Inputs under ROOT | Stage order |
|---|---|---|
| [deepgose](#deepgo-se) | Swiss-Prot dataset and GO-Plus axioms | prepare, train, predict, score or score with `--released` |
| deepgozero-table8 | Archived curves and prediction matrices | score with `--released` |
| tale, tale-filtered | TALE checkout and DIAMOND | prepare, train, score |
| pugo | Extracted similarity release under data | prepare, train, score |
| deepgraphgo | Network, domains, splits and similarity hits | prepare, train, score |
| protnote-fit | Annotated FASTA folds and description vectors | prepare, train, predict, score |
| protnote | Five saved score matrices, labels and reference table | score only |
| pfresgo-fit, clean-fit | Training, validation where applicable and full feature stores | prepare, train, predict, score |
| pfresgo | nrPDB labels, sequences, ProtT5 and released weights | prepare, predict, score |
| clean | ESM-1b, split100, new and released projection | prepare, predict, score |
| deepfri-pdb, deepfri-merged, deepfri-merged-relu | TFRecords, model configuration and language model | prepare, train, predict, score |
| deepfri2-sequence | Training release and residue embeddings | prepare, train, predict, score |
| deepfri2-structure, deepfri2-fusion | Distances and component weights | prepare, train, predict, score when test structures exist |

`mf`, `bp` and `cc` denote molecular function, biological process and cellular component. CLEAN uses `ec` for enzyme classes. Read the input notes below before staging a run.

### DeepGOCNN and DeepGOPlus

Use the published-order recipe for a new comparison. It uses the historical Adam update and the training order recovered from the archive. Keep the same seed for all three ontology branches because one network learns all 5,220 outputs. The [original library baseline](../recipes/deepgoplus_cafa3.yaml) shuffles training examples. Its scores are documented [separately](reproductions.md#deepgocnn-and-deepgoplus-trained-here).

```sh
recipe=recipes/deepgoplus_cafa3_keras_adam.yaml
# GPU. Train on the fixed split, restoring the minimum validation loss.
deepgolab run "$recipe" --out "$OUT"
# CPU. Read the saved predictions for the same seed into a separate scoring directory.
PROTFUNC_NO_TRAIN=1 deepgolab run "$recipe" --out "$SCORED" --predictions-from "$OUT"
```

The 18 targets are three metrics for two predictors on three branches. The [seed comparison](../reports/deepgoplus-zero-corrected.json) documents each target. The original seed 0 retraining matches 17. Keep the remaining discrepancy in the report. Running without `--predictions-from` can also use the local cache. For a fresh independent fit, use a separate data cache or `--force`.

### DeepGO-SE

The [ensemble recipe](../recipes/methods/deepgose.yaml) defines the split, protein features, network, ontology loss, optimizer, ensemble and evaluation. Each branch reads the 2,560-dimensional ESM2 vectors shipped with Swiss-Prot. A residual network projects each protein into the same space as GO classes. The training objective adds four logical constraints from GO-Plus to binary cross-entropy. The recipe pins the axiom file and the original parser, including its identifier-length rule. For the distinction between the published equations and the implementation, see the [scorer](../python/deepgolab/nn/el.py).

### Fit a new ensemble

First build the frozen dataset and extract just the normalized GO-Plus file on a data host. The full model archive is also the source of the axioms. Fitting does not read the saved networks. A previously built `deepgo_se` dataset in `$root/dataset` also works.

```bash
set -eu
root="$PROTFUNC_DATA/deepgose-fit"
mkdir -p "$root"
deepgolab benchmark build recipes/methods/deepgose.yaml --out "$root/dataset"
deepgolab benchmark verify "$root/dataset"
(
  cd "$root"
  curl -fLO https://bio2vec.net/data/deepgo/deepgo2/data.tar.gz
  echo '03c4ad26cb58a46e7617f9f3bbf56d5d8566ff3006f393a0d33c4cca56e092c2  data.tar.gz' | sha256sum -c -
  tar -xzf data.tar.gz --no-same-owner data/go-plus.norm
)
printf 'swissprot-go-se: %s\n' "$root" > se-inputs.yaml
deepgolab reproduce deepgose --inputs se-inputs.yaml --stage prepare --aspect mf --out runs
```

Run training on a compute node with the dataset and its embedding store mounted. Each invocation fits one member and saves the checkpoint with the lowest validation loss. The ten local seeds are reproducibility choices. The original authors did not supply a seed map for the released weights.

```bash
for member in $(seq 1 10); do
  deepgolab reproduce deepgose --inputs se-inputs.yaml --stage train --aspect mf --member "$member" --out runs
done
```

Run the last two stages on a CPU node with the same output directory. Prediction selects six completed fits by validation loss, propagates scores to ancestor terms within each model and averages the results. Scoring computes term ROC area before applying the score floor for the remaining measures. Repeat for `bp` and `cc`.

```bash
deepgolab reproduce deepgose --inputs se-inputs.yaml --stage predict --aspect mf --out runs
deepgolab reproduce deepgose --inputs se-inputs.yaml --stage score --aspect mf --out runs
```

For an ablation, change `network.regularizer_weight` to zero, or change `ensemble.propagation` to `max_after_combination`. Use [a separate run directory](reproduce.md) for each variant. The network uses the [component registry](plugins.md). A replacement encoder must expose its output width and a scorer must return logits with one column per GO term. Training requires the pinned axiom file whenever the scorer declares it.

### Score the released ensemble

Only this path reads the branch-specific checkpoint identifiers in `members`. The [released-weight comparison](reproductions/deepgose.md) covers [journal Tables 1–3](https://www.nature.com/articles/s42256-024-00795-w). The [maintainers' correction](https://github.com/bio-ontology-research-group/deepgo2/issues/16) replaces the mislabeled cellular component weights in the main archive. Keep the original term lists. Use an empty directory on a data disk with space for both downloads and extracted networks.

```bash
set -eu
root="$PROTFUNC_DATA/deepgose-journal"
mkdir -p "$root"
python -m deepgolab.datasets build deepgo_se --out "$root/dataset"
(
  cd "$root"
  base=https://bio2vec.net/data/deepgo/deepgo2
  curl -fLO "$base/data.tar.gz"
  curl -fLO "$base/deepgo2-cc-models.tar.gz"
  echo '03c4ad26cb58a46e7617f9f3bbf56d5d8566ff3006f393a0d33c4cca56e092c2  data.tar.gz' | sha256sum -c -
  echo '7cd657e30704141360b7bad1ed5b77a3  deepgo2-cc-models.tar.gz' | md5sum -c -
  tar -xzf data.tar.gz --no-same-owner --wildcards 'data/??/terms.pkl' \
    'data/mf/deepgozero_esm_plus_[012568].th' 'data/bp/deepgozero_esm_plus_[256789].th'
  tar -xzf deepgo2-cc-models.tar.gz --no-same-owner --wildcards \
    --transform='s,^\(.*/\)\?\(deepgozero_esm_plus_[0-9]*\.th\)$,data/cc/\2,' '*deepgozero_esm_plus_*.th'
)
for aspect in mf bp cc; do
  OMP_NUM_THREADS=6 deepgolab method recipes/methods/deepgose.yaml score --released \
    --aspect "$aspect" --root "$root" --out "$root/results"
done
```

The recipe checks term order, test counts and [inference tensor hashes](../benchmarks/deepgose-weights.json), then writes scores and a comparison per branch. Each hash covers the sorted parameter names, shapes, dtypes and values after retaining supervised GO rows and the final relation. This allows inference-only copies of the networks. See [model and input checks](reproductions/deepgose.md) for the replay protocol and remaining limits. Use `recipes/deepgose_baselines.yaml` to train the baseline models separately.

### DeepGOZero

Use `recipes/deepgozero_swissprot.yaml` and `recipes/deepgozero_swissprot_zeroshot.yaml` for [fresh training](reproductions.md#deepgozero-kulmanov-et-al-2022-the-model-tables-3-5-and-table-8). The standard recipe uses the journal's revised biological process ranking targets. Retain all probabilities for these terms, including those below 0.01.

To reproduce [journal Table 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC9235501/) from the [archived release](../snapshots/deepgozero_swissprot.yaml), use the original data.tar.gz. Check its SHA-256 before opening the archive. Use an empty output directory on a data disk. The snapshot's default extraction excludes the large predictions and the ROC curves.

```bash
set -e
echo "1ba1b70547b3ed5f620a001145f3bbe3cc5a9117935216a678a8dc78baecf9eb  $ARCHIVE" | sha256sum -c -
mkdir -p "$ROOT"
tar -xzf "$ARCHIVE" --no-same-owner -C "$ROOT" --wildcards \
  'data/*/terms.pkl' 'data/*/terms_zero.pkl' 'data/*/zero_GO:*_auc*.pkl' \
  'data/*/predictions_deepgozero.pkl' 'data/*/predictions_mlp.pkl'
for aspect in mf bp cc; do
  deepgolab method recipes/methods/deepgozero-table8.yaml score --released \
    --aspect "$aspect" --root "$ROOT/data" --out "$ROOT/table8"
done
```

The first two columns integrate the released ROC curves for the held-out functions on the test set and on all proteins. The last two rank test proteins from the supervised model and baseline predictions. The scorer checks held-out functions against the two term lists, checks protein and label alignment, and independently compares the supervised model's rankings with the saved curves. See [all 64 results](../reports/deepgozero-journal.json).

### TALE and TALE+

Place the pinned repository in `ROOT/TALE`. Preparation reads the committed data, verifies the parameter files, checks sequence overlap, generates the filtered training indices and runs DIAMOND. Keep the hits and truth files on the scoring side. The trainer needs the aspect's compressed arrays, JSON metadata and optional eligibility index. Both recipes fit three members per aspect. One training run supplies predictions for both methods.

The default `no_hit: equation` still multiplies the network score by its mixing weight if there is no hit. Set `no_hit: script` in a copy to evaluate the released script's rule on the same predictions. It keeps the full network score. Use `score --released` with the original recipe and converted checkpoints only. See [conversion and checks](../benchmarks/TALE.md) and the [limits of changing the mixing weight](../reports/score-discrepancies.md#limits-on-changing-the-score-threshold-and-mixture).

### PU-GO

Extract Zenodo 11079885 under `ROOT/data` with `go-basic.obo` and the three aspect folders. Preparation writes `ROOT/frozen/<aspect>` with ESM-2 features and the split hashes. The [network settings](../recipes/pugo/similarity.yaml) are embedded in those inputs. Rebuild them after edits. Training pairs each ranking loss with ordinary binary cross-entropy. Members 1 through 10 correspond to stored seeds 0 through 9. Scoring verifies the original files, order, validation choices and all ten members before reporting either ensemble. The published advantage is a separate claim from matching the model's Fmax.

### DeepGraphGO

Start with the extracted data from the pinned DeepGraphGO release. Supply `matched.tsv` with three whitespace-separated columns giving the query accession, network accession and bit score. Use one PSI-BLAST iteration with expectation cutoff 0.001 against the released PPI database. Only validation and test accessions absent from the graph need a match. Direct membership takes precedence. Check [reference coverage](../benchmarks/deepgraphgo-hits.json) before fitting.

The library selects the strongest 100 incoming edges after adding identity, resolves ties by higher index and preserves the released order of the two degree normalizations. It builds only the neighbourhoods needed for each batch and sums weighted InterPro embeddings. Two residual graph layers predict a training-only vocabulary. The reference training annotation files also contain accessions outside the FASTA. Their terms are excluded. Validation selects by maximum protein F1 over the original 101 cutoffs. Unmapped test proteins remain in the denominator.

The three seeds in this recipe are explicit local choices. The reference scripts number three models without fixing their random seeds. The network uses PyTorch in place of legacy DGL NodeFlow. Tests compare outputs and gradients to dense graph operations. To compare all three fresh fits with the archived evaluation code, run `python benchmarks/compare_deepgraphgo.py "$DEEPGRAPHGO_REPO" "$ROOT" "$OUT" mf "$OUT/mf/checked.json"` after scoring. Change the aspect for the other branches. The [results](../reports/score-discrepancies.md#clean-and-deepgraphgo) distinguish the fixed ensemble from single-model diagnostics.

### CLEAN

Use the [split100 example](https://github.com/tttianhao/CLEAN/tree/f2bf2a4f497fa2cc87dac2a1bb314fee587c0a15) and install `fair-esm==2.0.1`. Place `split100.csv`, `new.csv`, `split100.pth`, `100.pt` and `esm1b_t33_650M_UR50S.pt` together in ROOT. File digests are checked before use. The older ESM checkpoint is read with a restricted unpickler. Contact prediction is unused. Run the three stages with `--aspect ec`.

The release includes per-training-example representations grouped by enzyme class. The library averages each group to get 5,242 centres, projects the 392 new proteins using mean layer-33 embeddings and selects enzyme classes by maximum separation. Compare weighted F1 against 0.497. The separate Price example has only 149 proteins. No training score can be inferred from either replay.

The [replay](../reports/clean-split100.json) reached 0.496681. The pinned maximum-separation function returned the same 465 calls. Scikit-learn agreed on the 177 classes present in the test labels.

### ProtNote

For the supervised GO 2019 comparison, extract selected entries of `outputs.zip` from [the original deposit](https://zenodo.org/records/13897920). Its MD5 is `da3cbe3e9d0a8367109a872e90017d06`. ROOT is the resulting `outputs/results` folder. The needed files occupy about 17 GB. Use the five `test_1_logits_TEST_DATA_PATH_seed_replicates_v9_<seed>_sum_last_epoch.h5` files for seeds 12, 22, 32, 42 and 52, the corresponding seed 12 labels file with `labels` in place of `logits`, and `supervised_metrics_df.parquet`. Exclude zero-shot and enzyme classification files.

```sh
deepgolab method recipes/methods/protnote.yaml score --released --aspect go --root "$ROOT" --out "$OUT"
```

Each matrix has 43,575 proteins by 21,898 GO terms. The loader checks both axes against the shared label table and reads one group of columns at a time. It converts the half-precision logits to single-precision sigmoid probabilities and groups equal scores before computing average precision. Macro averages over terms, including zero for terms without positive labels. Micro ranks all protein–term pairs together. Both measures are averaged across five models. Use fewer workers for a smaller machine.

The [result](../reports/protnote-released.json) includes the largest discrepancy from the deposited reference table across the five models. This verifies the prediction-to-score step. The saved logits already include the authors’ description processing. The [description control](../benchmarks/protnote.py) tests aggregation separately. Neither step trains the text and protein encoders.

### PFresGO

Use the [pinned checkout](https://github.com/BioColLab/PFresGO/tree/43d7abe4752a1cf8afb22cc41b349379e6018284) as ROOT. Download the three `*_PFresGO_best_train_model.h5` files from the [weight deposit](https://huggingface.co/datasets/Biocollab/PFresGO) into ROOT. Preparation verifies the FASTA, the less than 95% test column, the term order and the Anc2Vec dictionary in Datasets. The library reads the fine-tuned residue encoder from each checkpoint. The original training script uses a separate autoencoder to initialize it.

Install h5py for prediction. Regeneration also uses transformers and sentencepiece. Choose the local snapshot directory of `Rostlab/prot_t5_xl_half_uniref50-enc` ending in `94a6abc029ae13029317b140b7424e012bf8dfbf` as SNAPSHOT. Run the extraction once on a GPU, or supply the original HDF5 file at the same path.

```sh
recipe=recipes/methods/pfresgo.yaml
for a in mf bp cc; do
    deepgolab method "$recipe" prepare --root "$ROOT" --out "$OUT" --aspect "$a"
done
python benchmarks/pfresgo_embed.py "$OUT/mf/inputs.npz" "$SNAPSHOT" "$ROOT/per_residue_embeddings.h5"
for a in mf bp cc; do
    deepgolab method "$recipe" predict --released --root "$ROOT" --out "$OUT" --aspect "$a"
    deepgolab method "$recipe" score --released --root "$ROOT" --out "$OUT" --aspect "$a"
done
# Optional independent CPU check, requiring obonet and networkx.
python benchmarks/pfresgo_compare.py "$ROOT" "$OUT" "$OUT/checked.json"
```

The 3,416 test chains have 489, 1,943 and 320 possible functions respectively. The model attends over GO vectors and then over residues. Padding contributes no signal. The biological process network has one decoder layer, the others have two. The original evaluator uses all relations in the supplied ontology, including regulation, and 99 strict thresholds. [The replay](../reports/pfresgo-released.json) uses regenerated residue features. There is no training stage in this recipe.

### DeepFRI 1

GearNet [evaluated an official checkpoint](https://arxiv.org/pdf/2203.06125#page=21). To check its table, start with `deepfri-released`. Use a new output directory for each method when calling `deepgolab method`. The reproduction catalogue creates those directories automatically.

| Catalogue entry | Training examples | Graph activation | Padded nodes in training sum |
|---|---|---|---|
| `deepfri-released` | Original weights | ReLU | Unknown |
| `deepfri-merged-relu` | PDB and SWISS-MODEL | ReLU | Included |
| `deepfri-merged` | PDB and SWISS-MODEL | ELU | Included |
| `deepfri-pdb` | PDB | ELU | Included |
| `deepfri-pdb-masked` | PDB | ELU | Excluded |
| `deepfri-pdb-relu` | PDB | ReLU | Included |
| `deepfri-pdb-relu-masked` | PDB | ReLU | Excluded |

To train with the released architecture on PDB alone, choose [deepfri-pdb-relu](../recipes/methods/deepfri-pdb-relu.yaml). To include the additional SWISS-MODEL data, choose [deepfri-merged-relu](../recipes/methods/deepfri-merged-relu.yaml). The [controlled results](../reports/score-discrepancies.md#deepfri-1-controlled-retraining) separate these choices from the padding fix.

Use `deepfri-merged.yaml` for the training source's ELU layers. The separate `deepfri-merged-relu.yaml` control changes all three graph layers to match the archived model's ReLU setting during training and inference. Keep separate output roots. A training pilot uses `train --pilot` and is ineligible for scoring. Give the method command the parent output directory, as it appends the aspect. When running `fri_gearnet.py` directly, pass the aspect directory itself.

Use a TensorFlow environment with legacy Keras, h5py and Biopython for preparation and inference. Put the DeepFRI checkout under `ROOT/deepfri`, TorchDrug under `ROOT/torchdrug` and the released MultiGraphConv model directory contents directly under ROOT. Add `PDB-GO.tar.gz`, `GeneOntology.zip` and, for merged training, `SWISS-MODEL-GO.tar.gz`. Preparation is shared across aspects. It needs substantial CPU time and disk space. The trainer checks shard completeness in `packed` and, for merged training, `swiss-packed`.

For example, point both keys in your local input map at the prepared directory. Run training on the GPU and the other stages on CPUs. Use the TensorFlow environment for prediction and the DeepGO Lab environment with PyTorch for scoring.

```bash
printf 'deepfri-gearnet: %s\ndeepfri-merged-gearnet: %s\n' "$ROOT" "$ROOT" > fri-inputs.yaml
args=(--inputs fri-inputs.yaml --aspect mf --out results)
python -m deepgolab.reproduce deepfri-released --stage predict "${args[@]}"
python -m deepgolab.reproduce deepfri-released --stage score "${args[@]}"

fit=deepfri-pdb-relu-masked
python -m deepgolab.reproduce "$fit" --stage train "${args[@]}"
python -m deepgolab.reproduce "$fit" --stage predict "${args[@]}"
python -m deepgolab.reproduce "$fit" --stage score "${args[@]}"
```

The [combined recipe](../recipes/methods/deepfri-pdb-relu-masked.yaml) sets `graph_activation: relu` and `mask_padding: true`. The latter multiplies the final residue vectors by a mask derived from the one-hot sequence before summation. Padding rows contain only zeros. Real residues, including unknown amino acids, retain their full contribution. Published-source controls keep the original sum. For inference, all variants use the equivalent of a single unpadded protein and check this against Keras.

To repeat the [fixed-weight check](../reports/deepfri-padding.json), first train `deepfri-pdb` and then run the following in the TensorFlow environment.

```bash
PYTHONPATH="scripts:${PYTHONPATH:-}" python benchmarks/fri1_padding.py \
    "$ROOT/deepfri" "$ROOT" results/deepfri-pdb/mf
```

Use `python benchmarks/fri1_overlap.py "$ROOT" "$ROOT/deepfri/preprocessing/data/nrPDB-GO_2019.06.18_test_sequences.fasta"` after merged preparation to measure exact sequence overlap.

Training writes the serialized model architecture, run parameters, history and validation-selected weights. Keep these together. Use `predict --released` only for original weights. The released graph uses ReLU and the training source uses ELU. They have matching parameter shapes. See the [controlled replay](../reports/score-discrepancies.md#deepfri-1-graph-activation). The GearNet comparison uses 3,415 chains and is distinct from the original mixed-structure experiment.

### DeepFRI 2

Training defaults to CUDA. For the sequence model on a CPU partition, set `PROTFUNC_FRI2_DEVICE=cpu`. This uses the upstream trainer's CPU autocast and records the device. Numerical equivalence to CUDA is unverified. To fit a queue time limit, run successive jobs with `PROTFUNC_FRI2_STOP_EPOCH` set to 7, 14 and 20 on the same output. Each resumes at the last saved epoch with the optimizer, data order and device random state. A paused job records the epoch it reached and leaves the training stage incomplete. The method command writes predictions at the final epoch if the test features exist. The reproduction catalogue runs prediction separately on CPU. Never switch devices mid-run. See [the CPU job](../scripts/cluster/orix_fri2_cpu.sbatch).

Place the pinned inference checkout at `ROOT/deepFRI2`, trainer checkout at `ROOT/trainer` and verified `data.zip` at ROOT. The prepare action stages released sequence weights, test sequences, label order, information weights and scoring truth. It is shared across aspects. For training, also unpack the archived training tree into `ROOT/data/source_data/training` and build `ROOT/fridata` using the [feature preparation instructions](../benchmarks/DeepFRI-runs.md). The loader verifies the released columns and train/validation partitions.

Use `predict --released` and `score --released` to replay the sequence networks. For retraining set `--out "$ROOT/branches/sequence"`, then use separate `structure` and `fusion` folders in the same parent. The fusion stage loads both completed fits for the same aspect and checks their hashes and label orders. Every stage uses the production union of train and validation, with the final epoch chosen in advance. Validation on that union cannot measure generalization. A pilot runs at most 900 steps for structure and 300 for the other models. A full run checkpoints at epoch boundaries. Scoring requires the matching stage, protein identifiers, terms and independent CAFA evaluation.

After sequence preparation, build the original inputs as follows. ESM_DIR must contain a local copy of `facebook/esm2_t33_650M_UR50D` at revision `08e4846e537177426273712802403f7ba8261b6c`. The work is shared across branches. Run each stage in the indicated allocation with the same data paths.

```bash
# CPU. Verify the archive before unpacking and retain the original chain identifiers.
PYTHONPATH=benchmarks python -c 'from pathlib import Path; import sys; from fri2_validate import unpack; unpack(Path(sys.argv[1]))' "$ROOT"
seq="$ROOT/data/source_data/training/sequences"
python benchmarks/fri2_splits.py "$ROOT/data.zip" "$seq"/*_over_ca.fasta "$ROOT/needed"
files=("$ROOT"/needed/*_over_ca.fasta "$seq"/*_test_AF3_ca.fasta "$seq"/*_cazy_uniprot_ca.fasta)
# CPU. Only structure and fusion need the local Foldseek AlphaFold v4 database prefix.
python benchmarks/fri2_foldseek.py "$AFDB" "$seq"/*_over_ca.fasta "$ROOT/v4.bin"
python benchmarks/fri2_distances.py "$ROOT/fridata" "${files[0]}" "$ROOT/v4.bin"
# GPU. Rerun with the identical input files to resume interrupted embedding.
python benchmarks/fri2_embed.py "$ROOT/fridata" "${files[@]}" --model "$ESM_DIR"
# CPU. Rebuild absolute paths after moving the store.
python benchmarks/fri2_embed.py "$ROOT/fridata" "${files[@]}" --index
deepgolab method recipes/methods/deepfri2-sequence.yaml train --check --root "$ROOT" --out "$ROOT/branches/sequence" --aspect mf
```

The catalogue separates `train`, `predict` and `score`. The following commands use a completed sequence fit. The fusion recipe reads both component models from the sibling catalogue outputs `deepfri2-sequence` and `deepfri2-structure`. For a fit outside the catalogue, use the method command with the same output parent used during training. Prediction verifies the saved weights, recipe, aspect and term order. Retain the input tree and the two component fits for fusion.

```bash
printf 'deepfri2: %s\n' "$ROOT" > fri2-inputs.yaml
args=(--inputs fri2-inputs.yaml --aspect mf --out results)
python -m deepgolab.reproduce deepfri2-sequence --stage predict "${args[@]}"
python -m deepgolab.reproduce deepfri2-sequence --stage score "${args[@]}"
```

The released training examples have usable AlphaFold v4 distances. Original AF3 test distances and CAZy structure inputs are missing. Structure and fusion runs can save fitted models without making a test claim. Once the original AF3 test distances are available, run `predict` and `score` on the saved models. CAZy distances are unnecessary for the main GO test. Substituting training-release coordinates would change the experiment.

## Cluster policy and verification

Prefer ORIX for GPU work. Keep preparation and independent scoring on CPUs. Check one short trial with the actual batch size and training path. Require sustained utilization of at least 75% on every GPU before committing a long job. Use IBEX for workloads that cannot keep the GPU busy. The [ORIX graph trial](../scripts/cluster/orix_interaction.sbatch) shares a GPU across independent seeds. The [DeepFRI 2 trial](../scripts/cluster/orix_fri2_train.sbatch) selects the branch with the STAGE environment variable. The [IBEX fallback](../scripts/cluster/ibex_fri2.sbatch) separates installation, embedding, indexing and training.

When results differ, first check release identifiers, label order, training membership, held-out counts, coverage and threshold conventions. Then compare fixed predictions under both evaluators. Test one changed assumption at a time with the same weights. Compare multiple fits before assigning a remaining gap to random initialization. Record unresolved causes explicitly.
