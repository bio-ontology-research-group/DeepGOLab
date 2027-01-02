# DeepGraphGO and ProtNote

## DeepGraphGO

The [recipe](../recipes/methods/deepgraphgo.yaml) selects sparse InterPro features, a protein interaction network and a table of homologs. A protein already present in the graph uses its own node. For a missing protein the adapter chooses the highest-scoring eligible hit. For a direct-membership control, set `inputs.homology` to `direct_only`.

The default adds self-loops, keeps the top 100 edges per row and applies the release’s asymmetric normalization. Change `inputs.top`, `normalization` or `self_loop` and repeat preparation to construct a different graph. Use `inputs.features: degree` or `identity` to replace the domain matrix. The graph encoder also exposes depth, width, activation, feature pooling, dropout and residual connections. Setting `model.depth` to zero tests the input features without message passing.

```bash
deepgolab method recipes/methods/deepgraphgo.yaml prepare --root "$ROOT" --out "$OUT" --aspect mf
deepgolab method recipes/methods/deepgraphgo.yaml train --check --root "$ROOT" --out "$OUT" --aspect mf
```

Run the same training command without `--check` to fit each seed. Use `--member 1` to fit just the first seed. The default selects the checkpoint with the best validation Fmax and averages predictions. Run `score` after all members finish. It verifies the input and member configurations. See the [method guide](methods.md#deepgraphgo) for the benchmark layout.

## ProtNote

The [replay recipe](../recipes/methods/protnote.yaml) scores five saved HDF5 logit matrices. It averages the five sets of metrics using half-precision lookup tables. To investigate aggregation, select `logit_mean` or `probability_mean` under `evaluation.aggregation`. Predictions in the release have already been averaged over descriptions. Changes to the sequence encoder, label projection or training objective require a new fit.

The [training example](../recipes/methods/protnote-fit.yaml) expects three annotated FASTA files and a NumPy file of text embeddings. Enter a protein identifier followed by space-separated term identifiers in each FASTA header. Supply distinct proteins for training, validation and testing.

```text
>P00001 GO:0003677 GO:0006355
MELKAVDLE
```

In `label_embeddings.npz`, store `terms` as a unique string vector and `embeddings` as floating-point rows in the same order. For multiple descriptions supply a term × description × feature array and set `inputs.descriptions_per_label`. The recipe consumes precomputed text vectors. It does not download an external text model.

The example trains a ProteInfer sequence encoder and two projections. For fixed protein vectors set both `inputs.sequence_features` and `model.sequence_encoder` to `precomputed`. Set `model.fusion` to `similarity` to use a similarity score or use a concatenation variant for a learned classifier. Available objectives include binary cross-entropy, weighted binary cross-entropy and focal loss.

```bash
deepgolab reproduce protnote-fit --describe
deepgolab reproduce protnote-fit --inputs locations.yaml --stage prepare --out runs
deepgolab reproduce protnote-fit --inputs locations.yaml --stage train --out runs
deepgolab reproduce protnote-fit --inputs locations.yaml --stage predict --out runs
deepgolab reproduce protnote-fit --inputs locations.yaml --stage score --out runs
```

Map `protnote-training` to the directory containing your inputs. The fit example has no published target. Its data and hyperparameters are user choices.
