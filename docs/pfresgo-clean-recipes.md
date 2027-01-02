# PFresGO and CLEAN

Use the three catalogue entries for each method to select the evidence you want. A release checkpoint fixes the architecture. A new fit can change the representation and training objective.

| Task | PFresGO | CLEAN |
|---|---|---|
| Train a network | [pfresgo-fit](../recipes/methods/pfresgo-fit.yaml) | [clean-fit](../recipes/methods/clean-fit.yaml) |
| Infer with released weights | [pfresgo](../recipes/methods/pfresgo.yaml) | [clean](../recipes/methods/clean.yaml) |
| Score saved outputs | pfresgo-replay | clean-replay |

The fit recipes set `training.enabled` to true and `inference.weights` to `trained`. The stage order is `prepare`, `train`, `predict`, `score`. Before fitting, try a single batch. Set `ROOT` to the input directory and `OUT` to an empty output location.

```bash
recipe=recipes/methods/pfresgo-fit.yaml
deepgolab method "$recipe" prepare --root "$ROOT" --out "$OUT" --aspect mf
deepgolab method "$recipe" train --check --root "$ROOT" --out "$OUT" --aspect mf
```

Use `--aspect ec` for CLEAN. Omit `--check` to train. Each fit records the weight checksum and configuration. Prediction and scoring check these against the saved files.

## PFresGO

Use the nrPDB sequence and annotation files, the split file names and identity cutoff in `split`, the GO ontology and aligned feature matrices. Per-residue ProtT5 vectors must cover the requested training and validation chains. A test-only feature download supports inference. The [embedding script](../benchmarks/pfresgo_embed.py) can prepare missing residues.

The model settings select the residue projection and GO query decoder. Change `model.num_layers` by GO aspect, `model.num_heads` and the hidden width together. Set `training.pretrain_autoencoder_epochs` above zero to initialize the projection with reconstruction training. Use `training.loss` to compare binary cross-entropy with focal loss. Set `inference.propagate` to true to propagate scores over the selected ontology relations before evaluation.

For custom GO query vectors use a numeric NumPy array in GO term order or a pickle-free NPZ archive with `terms` and `vectors`. Keep the published checksums for released artifacts. For a custom dataset remove the benchmark binding and set `features.verify_checksums` to false. Record your own input checksums.

## CLEAN

The fit starts with unprojected ESM-1b vectors. The release’s `100.pt` contains 128-dimensional cluster members after the learned projection. Fresh fits need the original 1,280-dimensional inputs. To reuse embeddings, set `features.backend` to `precomputed` and point `features.embeddings_file` at an NPZ archive containing `ids` and `embeddings`, or a directory of per-protein tensors.

Change the hidden dimension, output dimension and activation in `model`. The training section selects the objective, positive and negative sampling, adaptive hard negatives, optimizer and epochs. The calling rule under `inference.calling` turns distances into EC predictions. The default uses maximum separation. A probability-based call requires background distances and a fresh prediction stage.
