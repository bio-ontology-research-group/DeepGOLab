# TALE, TALE+ and PU-GO

Each recipe covers preparation, training and scoring. Training also produces predictions. The original benchmark fixes the protein identifiers, annotation vocabulary and folds. To design a new split, start with the [benchmark builder](benchmarks.md).

## TALE and TALE+

Use [the original split](../recipes/methods/tale.yaml) or [the filtered split](../recipes/methods/tale-filtered.yaml). The filtered protocol removes long or nonstandard training sequences. It also changes other training settings. Compare the two descriptions before interpreting a score difference.

```bash
deepgolab reproduce tale --describe
deepgolab reproduce tale-filtered --describe
deepgolab reproduce tale --inputs locations.yaml --stage prepare --aspect mf --out runs
```

The model settings control sequence length, residue vocabulary, hidden width, attention heads, layers, feed-forward width, joint similarity filters and label embeddings. The recipe also gives the optimizer, learning rate, dropout and epoch count. Under `aspects`, each value of `regular_lambda` defines a member with a different hierarchy penalty. Fit the members on a compute node and score them together.

```bash
for member in 1 2 3; do
  deepgolab reproduce tale --inputs locations.yaml --stage train --aspect mf --member "$member" --out runs
done
deepgolab reproduce tale --inputs locations.yaml --stage score --aspect mf --out runs
```

TALE+ combines the neural ensemble with DIAMOND. Each branch’s `network_weight` is the neural contribution. Under `no_hit: equation`, a protein without a hit still gets the weighted network score. Under `no_hit: script`, it retains the full network score. The report includes TALE, TALE+ and DIAMOND separately.

The `tale-released` run consumes archived predictions and hits. The release fixes the model and training protocol. Use a fresh training directory for architecture changes. Small legacy recipes still read the historical protocol settings when they omit the full set of parameters.

## PU-GO

The [similarity recipe](../recipes/methods/pugo.yaml) pairs positive–unlabeled learning with a binary cross-entropy control. Each member trains both arms. The default data contain 5,120-dimensional ESM2 vectors. To use alternative vectors supply matching input matrices and update the feature shape. The adapter does not extract new language model features.

Change `network.encoder` to vary the residual MLP. Each branch declares the output vocabulary size, prior, margin and learning-rate range. The training section controls the optimizer, scheduler, patience and checkpoint selection. The default selects by pooled validation Fmax. The alternative `val_loss` minimizes validation loss.

Use `loss` and `baseline` to compare two objectives on the same split. The adapter also supports focal and asymmetric losses. Choose `raw_mean`, `mean_then_propagate` or `propagate_then_mean` for `propagation_mode`. The score table names the selected variant. A paper target for the default pair is a reference for the variant, not a published result for the new loss.

For a single member use `deepgolab reproduce pugo --stage train --member 1 --aspect mf --inputs locations.yaml --out runs` after preparation. Train every selected member before scoring. Use [the validation record](../reports/recipe-validation.md) to compare the earlier full runs with scores from the current code.
