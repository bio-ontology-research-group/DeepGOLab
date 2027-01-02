# Reproducing a method from its recipe

Run these commands in a trusted DeepGO Lab checkout with the matching Python package. The [catalogue](../reproductions/catalog.yaml) names the model recipe, stages and inputs for each run. Some entries call Python adapters from this checkout. A separate [location file](../reproductions/inputs.example.yaml) maps input names to local files or directories. Relative paths start at the location file. You only need the keys for the selected run.

## Inspect or change a method

```bash
deepgolab reproduce deepgose --describe
deepgolab reproduce deepgose-released --describe
```

The plan selects stages and data inputs. The configuration supplies parameters to the components. The benchmark section expands the named dataset and split. Neither command opens the dataset. A single `run` stage can fit a classifier or perform a lookup. Check the method’s parameters and the [coverage guide](recipe-coverage.md). A comparison with archived predictions establishes scoring parity only.

Keep an edited copy under `recipes/` with the same file name so the catalogue can check its method and protocol. For example, to test a three-member DeepGO-SE ensemble, change `ensemble.keep` to 3 in the copy. Leave the training seeds alone to keep the same candidate set.

```bash
mkdir -p recipes/local
cp recipes/methods/deepgose.yaml recipes/local/deepgose.yaml
# Edit recipes/local/deepgose.yaml before continuing.
deepgolab reproduce deepgose --recipe recipes/local/deepgose.yaml --describe
deepgolab reproduce deepgose --recipe recipes/local/deepgose.yaml --inputs se-inputs.yaml \
  --out runs-three --stage prepare --aspect mf
```

Use the same override at every stage. The runner records the plan and configuration in `recipe.json` and refuses to mix different configurations, including parallel ensemble members, in the same run directory. For a different protocol, use the [method entry point](methods.md) or [build a new predictor](tutorial.md). Follow the [DeepGO-SE walkthrough](methods.md#deepgo-se) to prepare the inputs and run training.

## Start with a baseline

Install [from source](../README.md#install-from-source), including DIAMOND for this example. The command below builds the frozen benchmark from the recipe, runs the predictors without reading a cache of earlier predictions and checks the paper targets.

```bash
deepgolab reproduce --list
deepgolab reproduce deepgoplus_cafa3_baselines --out runs
cat runs/deepgoplus_cafa3_baselines/run/reproduction.md
```

Inspect the exact data in the benchmark manifest and the scores in the run directory. The outer record gives the number of measured targets and the number inside tolerance. A run with zero measured targets is an experiment without a published comparison. The exit code indicates whether the computation finished. A mismatch remains in the report.

## Train and evaluate DeepGOPlus

Build the benchmark on a CPU first. This example uses the original row order and Keras-compatible Adam. The other DeepGOPlus recipe is a separate comparison.

```bash
deepgolab benchmark build recipes/deepgoplus_cafa3_keras_adam.yaml --out data/ordered
deepgolab benchmark verify data/ordered
name=deepgoplus_cafa3_keras_adam
deepgolab reproduce "$name" --benchmark data/ordered --stage train --out runs
deepgolab reproduce "$name" --benchmark data/ordered --stage score --out runs
cat "runs/$name/score/reproduction.md"
```

Run the training command on a GPU and the scoring command on a CPU. Keep the same checkout, benchmark manifest and output directory across stages. When transferring results, include the outer training record and the training predictions directory. Scoring verifies their digests, runs the remaining predictors, tunes the mixture on validation proteins and evaluates on the test proteins. Running without a stage executes the stages in order.

For the standard neural trainer, repeating an interrupted training command resumes from the saved epoch including optimizer, scheduler, random state and validation selection. A different recipe or benchmark requires a fresh output directory. Use a fresh directory for independent replicates as well. The dense CUDA graph option in the catalogue uses GPU-resident frozen features and fused Adam. It is restricted to selected flat MLPs with binary cross entropy and requires CUDA. Floating point results can differ across devices. DeepGOZero additionally needs the [locked ontology axioms](reproductions.md). See [feature preparation](precomputed-methods.md) for methods using external matrices.

## Train a multi-member method

For TALE, prepare the source data according to the [method guide](methods.md). For example, if the location file is alongside the data directory it can contain just this line.

```yaml
tale-ours: data/tale
```

```bash
deepgolab reproduce tale --inputs inputs.yaml --stage prepare --aspect mf --out runs
for member in 1 2 3
do
  deepgolab reproduce tale --inputs inputs.yaml --stage train --aspect mf --member "$member" --out runs
done
deepgolab reproduce tale --inputs inputs.yaml --stage score --aspect mf --out runs
```

Here mf denotes molecular function. The other branches are bp for biological process and cc for cellular component. Omitting the member runs the whole ensemble. TALE scores include the neural model and the TALE+ mixture with DIAMOND. The filtered recipe needs the eligible training rows generated by preparation. The trainer checks the row digest. PU-GO has ten members with two losses each. DeepGraphGO has three. Use different output directories for independent attempts. Concurrent member jobs must use different member numbers.

For specialized methods use the [original input layouts](methods.md) or a compatible [frozen benchmark](benchmarks.md). Preparation can create files in the working data tree. Keep original archives read-only and use a writable working copy. Some methods also need an upstream checkout and its Python environment. DeepFRI 2 requires separate residue embedding and distance preparation before training. The sequence, structure and fusion recipes have different dependencies. The existence of a training recipe does not establish that the original test structures can be recovered.

## Replay or check a component

```bash
deepgolab reproduce protnote --inputs inputs.yaml --out runs
deepgolab reproduce clean-replay --inputs inputs.yaml --out runs
deepgolab reproduce deepgo-swiss --inputs inputs.yaml --out runs
deepgolab reproduce mashup-cv --inputs inputs.yaml --trial 0 --out runs
```

ProtNote consumes released logits. CLEAN replay consumes saved distances and inputs. Original DeepGO on Swiss-Prot prepares the archived split and trains from scratch. Mashup cross-validation fits classifiers on precomputed embeddings. Without a trial number the catalogue requests five Mashup trials or ten deepNF or GeneMANIA trials, each at three label levels. The calibrated GeneMANIA control estimates its sigmoid from held-out training rows.

The [archived benchmarks](archive-benchmarks.md) describe paper-specific inputs. Some examples cover only one component or a subset. In particular the NetGO frequency check cannot establish the full ranker result. The [audit](../reports/recipe-runs.md) lists remaining gaps.

## What the records establish

Each run writes a record per stage and selection, including the source fingerprint, expanded execution choices, recipe checksum, input locations and elapsed time. The runner hashes direct files, frozen manifests and imported prediction files. For raw directories, input integrity depends on the method adapter. The runner does not fingerprint every byte in an arbitrary external data tree. Keep its release, feature and weight manifests with the run. Only use trusted checkpoints, scripts and data.

Standard experiments also produce per-predictor metrics and comparisons. Method adapters can produce their own comparison tables. Archive scripts retain their printed reports as logs. Compare the same branch, split, evaluation convention and training mode across attempts. A released replay, a fresh fit and a sample result answer different questions.
