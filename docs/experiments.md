# Cross-validation, later releases and new methods

For a Python function that can run on a custom partition and later join a study, see [building a predictor](pfp.md).

A study recipe describes one historical training population, a fold assignment and an optional independent test. DeepGO Lab builds the benchmark once. It uses that assignment for every model and reports the performance of individual members and the ensemble separately.

## Try it on the small example

The [demo](../examples/experiments/demo.yaml) uses 20 labelled proteins, five folds and a frequency baseline. Run these commands from the source checkout. Choose new output directories for each run.

```bash
deepgolab benchmark build examples/experiments/demo.yaml --out runs/demo-data
deepgolab benchmark verify runs/demo-data
deepgolab run examples/experiments/demo.yaml --benchmark-dir runs/demo-data --out runs/demo
```

Omit `--benchmark-dir` to build and run in one command. The Python entry point is `deepgolab.bench.crossval.run_study(recipe, out, benchmark_dir=...)`. No experiment runs during the build stage. The frozen benchmark includes the exact protein groups in `folds.json`, both label snapshots for a temporal test, the ontology files and annotation changes. Verification checks the files, external feature rows and the resolved benchmark definition.

One label occurs on just one historical protein. Its held-out model cannot learn it. The pooled coverage therefore includes 20 of 21 positive annotations, although the union of the five models contains all four historical terms. The independent test has three positive annotations. One is entirely new, so even the ensemble covers only two. This is why the report includes both term counts and counts of positive protein–term pairs.

## DeepGOPlus on Swiss-Prot

The [complete recipe](../examples/experiments/deepgoplus.yaml) uses the following settings.

```yaml
name: deepgoplus_swissprot
method: deepgoplus
training:
  dataset: swissprot
  release: "2024_03"
  catalog: catalog.yaml
  ontology: go@2024-05
  annotations:
    type: go
    evidence: [EXP, IDA, IPI, IMP, IGI, IEP, TAS, IC]
  split:
    method: sequence_identity
    threshold: 0.85
    min_coverage: 0.8
    folds: 5
    seed: 42
evaluation:
  cross_validation:
    report: [per_fold, mean, std, pooled]
  independent_test:
    split: {method: temporal, from: "2024_03", to: "2026_01", mode: all}
    ontology: go@2026-01
    annotations:
      type: go
      evidence: [EXP, IDA, IPI, IMP, IGI, IEP]
    ensemble: mean
  metrics: [fmax, aupr, smin]
```

The dates use the last [UniProt release](https://www.uniprot.org/release-notes) available by each May 31 cutoff. Swiss-Prot 2024_03 appeared on May 29, 2024. Release 2026_01 appeared on January 28, 2026. The next release was June 10, after the requested cutoff. This interval cannot measure changes that first appeared in June.

Copy the recipe beside a [release catalog](../examples/benchmarks/swiss/catalog.yaml) with the local Swiss-Prot flat files and their SHA-256 digests. Quote release identifiers. The two ontology names above refer to local files named `go@2024-05.obo` and `go@2026-01.obo`. Use the historical GO graph available at each cutoff. These names are local aliases. DGL reads the actual version and hashes the file. You can instead specify `ontology: {name: obo, path: go.obo, relations: [is_a, part_of]}`. No historical files are downloaded automatically.

```bash
# CPU preparation only. Requires the data above and DIAMOND on PATH.
deepgolab benchmark build deepgoplus.yaml --out runs/swiss-data
# The following command starts fitting. Run it in the training environment.
deepgolab run deepgoplus.yaml --benchmark-dir runs/swiss-data --out runs/swiss-models
```

DeepGOPlus inherits the CNN, one-hot encoding, optimiser and per-branch mixing grid from the [standard recipe](../recipes/deepgoplus_cafa3.yaml). It derives the CNN vocabulary from the current fit rows, with 50 positives per term by default. DiamondScore uses the full fit vocabulary. Each transfer search uses only the fitting proteins and excludes self hits. For example, to set the number of DIAMOND threads for transfer and override the CNN training schedule, replace the method line with the following.

```yaml
method:
  name: deepgoplus
  diamond: {threads: 8}
  trainer: {epochs: 12, batch_size: 32}
  min_count: 50
```

The split search is separate. Use `training.split.params.threads` to control it. A study is a new experiment. It does not inherit the CAFA3 target numbers.

## What each fold measures

- Change `folds` to 10 for ten-fold cross-validation. Every historical protein with accepted labels belongs to exactly one group. Every eligible protein is scored once by a model that never used its group for fitting or tuning.
- With five groups and a method needing validation, one group is the outer test. Three groups fit a provisional model and the remaining group selects the stopping epoch and combination weights. DGL then refits on all four outer-training groups with the selected settings. DeepGOPlus therefore needs two CNN fits per outer fold. A baseline without model selection fits once per fold. Tuning requires at least three groups.
- The threshold and coverage in a study are fractions. At 0.85 identity and 0.8 coverage, hits meeting both criteria on both sequences stay together by connected component. The audit checks detected hits. A search can miss similarities. Large groups may produce unequal sizes. Empty groups cause an error. The standalone [benchmark split format](bench-partition.md) uses percentages.
- Other split methods include `random`, `taxon` and `structure`. For structure, supply the ordinary structure search settings under `params`. For a single validation split replace `folds` with `train: 0.9` and `valid: 0.1`. Validation scores in that mode may reflect model selection.
- Omit `independent_test` to run only cross-validation. To hold out a fixed fraction from the historical population, use `split: {method: holdout, fraction: 0.2}` under `independent_test`. It reserves complete groups using the same grouping rule before the rotation. Every member is evaluated on that same panel.
- A temporal panel tests annotation gains. A protein can occur at both dates. This panel has **no additional 85% identity restriction** against training. Earlier labels, renamed terms and changes due solely to ancestor relationships are masked. Select `mode: new` for first annotations, `additional` for gains on previously labelled proteins, or `all` for both. See [time semantics](benchmarks.md#what-time-means) for changed sequences and new accessions.

## Evidence and reporting

Training and temporal annotations have separate evidence allowlists. Omit the training list to accept all codes. The later release inherits training annotations if the entire annotations block is omitted. Specify `annotations: {type: go}` there to remove the filter. When the lists differ, DGL also applies the evaluation filter to the earlier release. It excludes prior knowledge from either filter when identifying gains, so a broader evaluation list cannot turn old evidence into a discovery. Known terms are masked after projection to the later graph.

For historical cross-validation, set `evaluation.cross_validation.evidence` to restrict scoring independently. For a fixed historical holdout set `evaluation.independent_test.annotations.evidence`. Evaluation keeps rows with at least one eligible truth label. An empty scoring fold is an error. These filters leave training labels unchanged.

`metrics.json` records the resolved model settings, recipe and benchmark digests, each fold's scores and label coverage, the arithmetic mean, population standard deviation, and pooled out-of-fold results. Pooling evaluates the concatenated predictions once. For GO, `fmax`, `aupr` and `smin` use DeepGO's aspect-specific evaluator on the supplied scores and propagated labels. Information accretion comes from historical labels. The pooled and independent summaries use the development population as reference. Flat tasks use protein-centric Fmax and pairwise AUPR. Registered metrics are also accepted.

Each fold directory records fitting, validation and held-out identifiers, its epoch and mixing choices, predictions and any supported model files. `out-of-fold.npz` contains only out-of-fold scores. The independent panel is scored separately by each member. Set `ensemble` to one of the following.

| Policy | Independent prediction |
|---|---|
| `mean` | Average all members, counting missing columns as zero |
| `available_mean` | Average over models with that output column |
| `max` | Largest member score for each term |
| `individual` | Report the members separately |
| `retrain` | Tune within development data, then fit one model on all development rows |

Use the [plugin guide](plugins.md) to implement another policy or a complete predictor.
