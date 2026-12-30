# Building a benchmark

For repeated folds, fold ensembles and independent test panels, see [experiment recipes](experiments.md). To implement a method, see [Python plugins](plugins.md).

A benchmark specifies the proteins, annotations, ontology and folds. A model recipe can reuse it with different features, predictors or metrics. Work from a source checkout. Each build needs a new output directory. Use a persistent cache to share feature rows across builds.

## Try a two-release benchmark

The small [Swiss-Prot example](../examples/benchmarks/swiss/interval.yaml) uses synthetic records and two different OBO graphs. It needs no downloads.

```bash
deepgolab benchmark build examples/benchmarks/swiss/interval.yaml --out runs/swiss
deepgolab benchmark verify runs/swiss
deepgolab benchmark run runs/swiss --predictor naive --out runs/swiss-naive
```

The example selects experimental molecular-function annotations. One protein gains its first function and one gains an additional function. A third has only electronic evidence and stays out of the evaluation. To use your own releases, replace the files and update the [catalog](../examples/benchmarks/swiss/catalog.yaml) with the matching SHA-256 values. Quote release IDs in YAML. Both the catalog and input paths resolve relative to the recipe. A catalog selects local files by release. It does not download historical releases.

For a single release, remove the entire `end` block. Replace the split with the following to run DIAMOND on your own data and group connected hits at 40% identity and 80% coverage.

```yaml
split:
  name: identity
  tool: diamond
  min_identity: 40.0
  min_coverage: 80.0
  fractions: {train: 0.8, valid: 0.1, test: 0.1}
  seed: 42
```

Install the selected search tool on your path. You can provide existing hits instead. The audit describes the search and checks the resulting folds against the hits found. A search can miss relationships. Indivisible groups can change realized fold sizes or make a split impossible. The [split guide](bench-partition.md) covers MMseqs2, BLAST, structure search, taxonomy, random assignment and predefined folds.

## Bring annotations independently of sequences

The [KEGG example](../examples/benchmarks/kegg.yaml) pairs FASTA with a two-column table of protein ID and KEGG Orthology ID. Repeat the ID for each positive. Use a tab between columns. This works with your own sequences and labels.

```bash
deepgolab benchmark build examples/benchmarks/kegg.yaml --out runs/ko
deepgolab benchmark run runs/ko --predictor naive --out runs/ko-naive
```

Choose `source.task` from `go`, `ec`, `kegg` and `custom`. Use `source.annotations` to supply external labels, including GAF for GO. GO aspect filtering uses GAF or Swiss-Prot. Preselect the aspect for a simple TSV. Set the top-level `aspect` to the output task name. Use a compatible ontology at each time point.

| Label system | Ontology name | Required data |
|---|---|---|
| GO or another OBO graph | `obo` | Dated OBO file |
| EC number hierarchy | `ec` | EC numbers in annotations |
| KEGG or custom identifiers | `flat` | Optional allowed terms |
| Custom hierarchy | `edges` | Child and parent TSV |

See the [source schema](bench-sources.md) and [label resolution rules](bench-labels.md) for evidence, alternative identifiers, obsolete terms and replacements.

## What time means

A time split compares two independently specified releases. Supply both ontologies, even if the same graph applies to both. The builder checks the order of conventional Swiss-Prot release IDs and ISO dates. For other release names, you supply the order.

- Only the first release determines training labels, propagated ancestors and model output columns. Both releases can contain the same accession.
- The later graph resolves aliases, replacements and an optional explicit mapping. Known labels and the ancestors they imply in the later graph are masked. Moving a term under a new parent alone creates no test positive.
- `mode: new` selects first annotations within the chosen task. `additional` selects gains on already annotated proteins. `all` includes both. Removed annotations are recorded separately. Retired terms without a mapping are counted separately from removals.
- Changed sequences are excluded from the test by default. Set `changed_sequences` to `start` or `end` to choose which sequence a predictor sees. Use `include_new_proteins: false` to require a sequence at the first date.
- The later direct annotations, eligible gains, removals, known terms and mappings are saved for inspection. Terms first appearing in the later release still count toward recall. The generic runner uses protein-centric Fmax at thresholds 0.01 through 1.00. Use the published recipe runner for paper-specific scoring rules.

## Feature reuse

```bash
deepgolab benchmark build examples/benchmarks/interval.yaml --cache runs/features --out runs/interval
deepgolab benchmark run runs/interval --predictor naive --out runs/interval-naive
```

The [custom example](../examples/benchmarks/interval.yaml) changes one of four sequences. The second release reuses three amino-acid composition rows and computes one. Sequence-based features use the sequence content and encoder settings. Pin a language model to a commit for reproducible downloads. A shared accession alone cannot justify reuse. Provide release-specific domain tables, networks or matrices in `end.features` when they change. Sparse test columns are projected onto the training vocabulary. The feature metadata records reused and computed rows, source hashes and feature digests. Keep the external embedding store with the build.

[Feature formats](bench-views.md) cover pooled and per-residue vectors, domains, matrices, networks and structure references. Check the historical availability of input features yourself. A later interaction network or model checkpoint can leak future information even with correct annotation dates.

## Rebuild a paper experiment

```bash
recipe=recipes/deepgoplus_cafa3_baselines.yaml
deepgolab benchmark build "$recipe" --cache runs/cache --out runs/cafa
deepgolab benchmark verify runs/cafa
deepgolab run "$recipe" --benchmark-dir runs/cafa --out runs/reproduction
```

The ordinary `deepgolab run` also works without a separate build. The [shared definitions](../benchmarks/datasets) select the original snapshot, ontology relations and split. The runner checks the snapshot and definition before using a frozen directory. Standard CAFA3 recipes preserve each paper's single assessment graph. The official training archive predates the challenge interval. Substituting reconstructed releases would change the comparison.

Specialized recipes specify the original files they require. Point `--root` at a directory containing those inputs. For example, the ProtNote saved-prediction replay needs the metadata parquet, one truth file and five logits files.

```bash
recipe=recipes/methods/protnote.yaml
deepgolab benchmark build "$recipe" --root "$PROTNOTE_RESULTS" --out runs/protnote-data
deepgolab method "$recipe" score --released --aspect go --root runs/protnote-data --out runs/protnote
```

These builds link large files in place. Keep the originals. The [source locks](../benchmarks/datasets/sources.json) hash the sorted mapping of relative filenames to file digests. Verification also covers generated files. Models, external repositories and training environments are separate. Some methods require additional preparation in their original layout. The [migration report](../reports/benchmark-migration.md) distinguishes rebuilt splits from prepared inputs, example data and saved predictions.

For compatible single-release datasets, `deepgolab benchmark export` converts dataset views into a method's input schema. The [adapter guide](bench-adapters.md) lists required modalities and restrictions. Separate releases currently use the generic runner. Changing data, task or scoring rules makes a new experiment.
