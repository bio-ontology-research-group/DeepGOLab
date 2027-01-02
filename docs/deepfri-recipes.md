# DeepFRI graph, sequence and structure recipes

The published implementation fixes the residue representation, graph normalization and pooling in Python. For a new graph model, see [the PyTorch Geometric example](pfp.md#a-graph-is-an-input-choice).

## DeepFRI 1

Start from [PDB training](../recipes/methods/deepfri-pdb.yaml) or [PDB with SWISS-MODEL](../recipes/methods/deepfri-merged.yaml). Both evaluate on GearNet95. Preparation reads TFRecords and the graph configuration. The training and inference paths use the authors’ DeepFRI layers and need the TensorFlow, legacy Keras and BioPython environment described in the [method guide](methods.md).

```bash
deepgolab reproduce deepfri-pdb --describe
for step in prepare train predict score; do
  deepgolab reproduce deepfri-pdb --stage "$step" --aspect mf --inputs locations.yaml --out runs
done
```

Run each stage on suitable hardware. Training uses a GPU. The recipe controls contact-map type and cutoff, sequence source, language model use, graph layer type and widths, activation, dense layers, dropout and L2 penalty. The training section specifies optimizer settings, batch size and validation patience. Inference has a separate batch size and term-alignment policy.

The standard graph uses ELU. The `-relu` recipes change the graph activation. The PDB `-masked` variants also exclude padding during graph pooling in training and validation. Keep output directories separate for these experiments. The prepacked SWISS-MODEL shards contain only the original C-alpha contacts at 10 Å. Other contact rules need the original distances. Changes to the activation or padding treatment require a matching fit.

The `deepfri-released` entry predicts from released networks. GearNet Fmax is the primary comparison. Grouped ties and flat Fmax provide additional checks. The exact checkpoint and preprocessing used for the GearNet paper remain uncertain.

## DeepFRI 2

Each branch has its own model recipe. Inspect all three before training fusion.

| Recipe | Input | Main controls |
|---|---|---|
| [Sequence](../recipes/methods/deepfri2-sequence.yaml) | Residue embeddings | Projection, pooling, temperature, token exclusion |
| [Structure](../recipes/methods/deepfri2-structure.yaml) | Distance matrices | Diagonal and antidiagonal windows, statistics and symmetry |
| [Fusion](../recipes/methods/deepfri2-fusion.yaml) | Compatible sequence and structure fits | Gate input and initial bias |

The released data use ESM2 layer 33 residue features and AFDB or AF3 distance matrices. Their target matrices support the annotation cutoff of 50. A different cutoff requires new target matrices. For fusion, train the two branches in the same catalogue output root first. Ensure their feature and encoder settings match the nested definitions in the fusion recipe.

The training configuration selects training folds, epoch count, loss, hierarchy penalties, gradient clipping and checkpoint policy. The release uses the last epoch on the combined training and evaluation sets. Validation-based selection requires an independent evaluation fold. A sequence run can be tested on CPU. Structure and fusion fits require a GPU. Use `deepgolab method` with `train --check` for a short model check.

The separate `deepfri2-sequence-released` run scores archived predictions. Its comparison covers ordinary and information-weighted CAFA Fmax. A successful comparison here establishes the scoring result only. New structure or fusion predictions require structures for the corresponding test proteins.
