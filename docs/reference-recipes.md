# Editing a reference method

The 15 reference adapters implement specific algorithms. Their YAML files select the benchmark and set algorithm parameters. The selected Python module validates those parameters before opening the data. Use the [coverage guide](recipe-coverage.md) to identify which inputs a paper check actually uses.

## Example with DeepGO

Start with [the DeepGO recipe](../recipes/methods/deepgo.yaml). The default expects weights. To fit your own network, copy the file, keep the existing parameters and change these keys inside `params`.

```yaml
  train: true
  evaluate_only: false
  device: cuda
  architecture: journal
  optimizer: rmsprop
  learning_rate: 0.001
  batch_size: 128
  epochs: 20
  val_fraction: 0.2
```

Use the same vocabulary and column order for the query and training labels. For molecular function, the training archive `mf_train.npz` contains a label matrix and either sequences or encoded n-grams. Supply interaction vectors when the PPI input is enabled. The query data, term vocabulary and hierarchy are separate inputs. See the [reference method guide](reference-methods.md) for the layout.

```bash
deepgolab method my-deepgo.yaml run --root "$ROOT" --out "$OUT" --aspect mf
```

Setting `architecture` to `preprint` selects per-node layers. Their width comes from `node_dim`. The journal model uses `shared_dim`. The archived Swiss-Prot training job has its own [recipe](../recipes/methods/deepgo-swiss.yaml) because its pre-encoded inputs and output groups are fixed. The `deepgo-released` run reads the Table 3 predictions. Only the first two paths can fit new networks.

## Choosing the right input

* DeepEC, DPFunc and HiFi-NN also expose a training switch. Their small demonstration sets support the corresponding archive checks. A new fit requires the training split and features for all training proteins.
* GOLabeler and NetGO fit a ranker over the selected component scores. You can vary the ranking objective and regularization. A pretrained ranker must match the fitted parameters.
* GeneMANIA, Mashup and deepNF can use the shared yeast networks. The full adapters can change network processing. On prepared embeddings, the cross-validation studies expose the classifier search. FastSinkSource instead applies diffusion with the configured transition and negative-label rules.
* Blast2GO, Wei2GO and InterPro2GO use supplied matches or mappings. GoPredSim and Domain-PFP transfer labels from neighbors. Changing a search cutoff cannot recover hits already removed from the input files.

For an algorithm outside these adapters, use [a registered component](plugins.md). For archive comparisons inspect `deepgolab reproduce NAME --describe` first. A restricted check lists the settings it can change. Changing a frozen training option requires the full method.
