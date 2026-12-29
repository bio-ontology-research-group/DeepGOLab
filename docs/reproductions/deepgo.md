# Original DeepGO (Kulmanov et al., 2018)

[Benchmark results, limitations and commands](../archive-benchmarks.md#deepgo-on-swiss-prot)

## Primary sources

- **Journal article**: Maxat Kulmanov, Mohammed Asif Khan, and Robert Hoehndorf (2018).
  *DeepGO: predicting protein functions from sequence and interactions using a deep ontology-aware
  classifier*. **Bioinformatics**, 34(4):660–668.
  DOI: [10.1093/bioinformatics/btx624](https://doi.org/10.1093/bioinformatics/btx624)
- **Preprint**: [arXiv:1705.05919](https://arxiv.org/abs/1705.05919)
- **Upstream repository**:
  [bio-ontology-research-group/deepgo](https://github.com/bio-ontology-research-group/deepgo)
  (journal architecture commit `e1c7adf5`; CLI predictor commit `7bf22d73`)
- **PPI knowledge-graph embedding method**: Mona Alshahrani et al. (2017), *Neuro-symbolic
  representation learning on biological knowledge graphs*, **Bioinformatics**, 33(17):2723–2730,
  DOI: [10.1093/bioinformatics/btx275](https://doi.org/10.1093/bioinformatics/btx275).

## Distinction from DeepGOPlus (2020)

Original DeepGO (`python/deepgolab/deepgo.py`, `recipes/methods/deepgo.yaml`) is architecturally
distinct from DeepGOPlus (Kulmanov & Hoehndorf 2020):

1. **Learned amino-acid trigram embeddings (not 21-channel residue one-hot + multi-filter MotifCNN)**:
   Sequences over the 20 canonical residues (`ARNDCQEGHILKMFPSTWYV`) up to 1,002 aa are tokenized
   into overlapping 3-mers (`1..8000` in lexicographical order, `0` = padding, length 1,000),
   mapped through a 128-d embedding table (dropout 0.2), and encoded by a single 1D convolution
   (32 filters, kernel length 128, ReLU) plus 1D max-pooling (pool length 64, stride 32) into an
   832-d vector (`26 * 32`).
2. **Cross-species STRING + eggNOG PPI knowledge-graph vector**:
   Each protein's 832-d sequence vector is concatenated with a 256-d pretrained knowledge-graph
   embedding (confidence $\ge 300$ STRING interactions bridged by eggNOG orthology relations; zeros
   when unmapped), giving a 1,088-d representation (`use_ppi: false` yields the `DeepGOSeq`
   sequence-only ablation).
3. **Hierarchical Gene Ontology classifier**
   The default `architecture: journal` follows sections 2.4–2.6 of the journal paper.
   A shared layer with 1,024 ReLU units receives the concatenated inputs. A sigmoid
   classifier for each term reads that layer. Each ancestor receives the maximum of
   its own score and its descendants' scores. Set `hierarchical: false` to skip the max step.
   Submit one branch per run. Use the actual ordered vocabulary for each checkpoint.
   The article lists 436 cellular component terms, while the archived Table 3 scores
   and labels have 439 columns. The scorer uses the matching archived term list.


## Preprocessing required

Prepare an input directory `ROOT` using `allow_pickle=False` NPZ archives (no untrusted Python
pickles are read):

1. **GO vocabulary and `is_a` hierarchy** (one of):
   - `<aspect>_terms.npz` (or embedded inside `<aspect>_weights.npz`) containing `terms` (1D string
     array of GO IDs excluding the sub-ontology root) and `is_a_edges` (`(E, 2)` int64 array of
     `[child_idx, parent_idx]` pairs within `terms`, plus optional custom `ngrams` string array), or
   - `<aspect>_terms.txt` (one GO ID per line) together with `go.obo` in `ROOT`.
2. **Protein sequences** (one of):
   - `<aspect>_inputs.npz` or `inputs.npz` containing `ids` (1D string array) and `sequences` (1D
     string array) or pre-tokenized `ngrams` (`(N, 1000)` int64), plus optional `ppi` (`(N, 256)`
     float32) and optional `labels` (`(N, M)` float32/uint8 for CAFA protein-centric $F_{\max}$
     evaluation), or
   - `<aspect>.fasta` or `sequences.fasta`.
   - Under `strict_sequences: true` (paper Section 2.1), sequences longer than 1,002 residues or
     containing ambiguous codes (`B, O, J, U, X, Z, *`) are excluded and counted in `summary.json`.
     Setting `strict_sequences: false` truncates sequences $> 1002$ aa to 1,002 aa (matching
     `predict_all.py --include-long-seq`).
3. **PPI embeddings** (optional when `use_ppi: true`):
   - Inline `ppi` inside `<aspect>_inputs.npz`, or `ppi.npz` (`ids`, `vectors` of shape `(K, 256)`)
     with optional two-column `ppi_mapping.tsv` (`query_id\tnetwork_id`, e.g. from top DIAMOND hit
     against the STRING reference database at bit score $\ge 60$ as in `predict_all.py`). Unmapped
     queries are zero-filled per Section 2.5.
4. **Weights**:
   - `<aspect>_weights.npz` (`allow_pickle=False`), `<aspect>_weights.pt` (`weights_only=True`), or
     legacy Keras `model_<aspect>.h5` (requires optional `h5py`).

## CLI and runnable Python example

CLI invocation (writes `predictions.npz`, `predictions.tsv`, and `summary.json` under `OUT/<aspect>`):

```sh
deepgolab method recipes/methods/deepgo.yaml run --root "$ROOT" --out "$OUT" --aspect mf
```

Runnable self-contained Python example on CPU using `$TMPDIR`:

```python
import os
import tempfile
from pathlib import Path
import numpy as np
from deepgolab.deepgo import (
    DeepGONetwork,
    build_hierarchy,
    build_trigram_vocab,
    encode_trigrams,
    fit_deepgo,
    run,
    save_weights_npz,
)

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    root = Path(tmp) / "root"
    out = Path(tmp) / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    terms = ["GO:0005488", "GO:0003824", "GO:0016740"]
    edges = np.array([[2, 1]], dtype=np.int64)  # GO:0016740 is_a GO:0003824
    hierarchy = build_hierarchy(terms, is_a_edges=edges)
    vocab = build_trigram_vocab(3)

    net = DeepGONetwork(
        hierarchy,
        vocab_size=len(vocab),
        max_ngrams=20,
        embedding_dim=8,
        conv_filters=4,
        conv_kernel=5,
        pool_length=4,
        pool_stride=2,
        ppi_dim=6,
        node_dim=8,
    )
    save_weights_npz(net, root / "mf_weights.npz")
    np.savez(
        root / "mf_inputs.npz",
        ids=np.array(["P00001", "P00002"]),
        sequences=np.array(["MKTAYIAKQRQISFVK", "ACDEFGHIKLMNPQRS"]),
        ppi=np.zeros((2, 6), dtype=np.float32),
    )

    summary = run(
        root,
        out,
        "mf",
        {
            "max_seq_len": 22,
            "max_ngrams": 20,
            "embedding_dim": 8,
            "conv_filters": 4,
            "conv_kernel": 5,
            "pool_length": 4,
            "pool_stride": 2,
            "ppi_dim": 6,
            "node_dim": 8,
            "threshold": 0.3,
        },
    )
    preds = np.load(out / "predictions.npz", allow_pickle=False)
    assert np.all(preds["scores"][:, 1] >= preds["scores"][:, 2])
    print(summary["valid_sequences"], preds["scores"].shape)
```

## Training API

To fit from the recipe, set `train: true` under `params` in a copy of the YAML.
Provide the query and term files as above, plus `<aspect>_train.npz` with a
one-dimensional string array `sequences` or an integer `ngrams` matrix, a binary
`labels` matrix in the term order, and optionally `ppi` in the same row order.
Use separate proteins for training and evaluation. Set `device: cuda` on a GPU node.
The run writes `<aspect>_weights.npz` and predictions. To reuse the weights,
place them in the input directory with the identical term and trigram vocabulary
and remove `train: true` from the recipe.

`fit_deepgo(model, train_ngrams, train_labels, ...)` trains `DeepGONetwork` with RMSprop
(default `batch_size=128`, `learning_rate=0.001`, `val_fraction=0.2`), propagates training and
validation labels upward along `is_a` edges before computing multi-output binary cross-entropy,
restores the minimum validation-loss epoch, and logs device and elapsed time. Setting
`PROTFUNC_NO_TRAIN=1` raises `RuntimeError` before any parameter update. Use an allocated compute node for training.

## Outputs

Under `out` (the aspect directory):

- `predictions.npz` (`allow_pickle=False`): `ids`, `terms`, `scores` (`float32` in `[0, 1]`),
  `binary_calls` (`uint8` at `threshold`), `ppi_mapped` (`bool`).
- `predictions.tsv`: tab-separated `protein_id`, `go_id`, `score` for calls $\ge$ `threshold`.
- `summary.json`: input/skip counts, PPI coverage, optional $F_{\max}$ metrics, hardware, timing,
  and limitations.

## Shortcomings and upstream discrepancies

- [All 15 values in Table 3](../reference-methods.md#reproduce-original-deepgo-table-3)
  match when rescoring the released CAFA3 predictions. Fresh training on the archived
  Swiss-Prot split approaches the main Table 1 scores. Exact recovery remains open.
- **Upstream padding inconsistency**: In upstream `nn_hierarchical_network.py`, training used
  `keras.preprocessing.sequence.pad_sequences(..., maxlen=1000)` which **left-pads** (`pad_mode: pre`),
  whereas `predict_all.py` fills `data[i, 0:L]` and **right-pads** (`pad_mode: post`). Both modes
  are exposed via `pad_mode` so checkpoints from either convention can be matched explicitly.
- [The preprint implementation](https://github.com/bio-ontology-research-group/deepgo/blob/da81f952865139c7f93c4f40aa8302abf1d9bd5f/nn_hierarchical_network.py#L245-L266)
  passes parent activations to separate 256-unit hidden layers (`architecture: preprint`).
  [The August version](https://github.com/bio-ontology-research-group/deepgo/blob/e1c7adf5ce8c0fb1b3b3ebd728f9bbf7bc1355f4/nn_hierarchical_network.py#L306-L325)
  has one shared layer like the journal model. Its learning rate is 0.001. The recipe
  uses 0.001 and left-padding. The article reports 0.01, which gave flat validation losses here. The 20-epoch budget is configurable.
  [The later training script](https://github.com/bio-ontology-research-group/deepgo/blob/7bf22d73fd2ee6210512a0e359b63d0911e26f22/nn_hierarchical_network.py#L96-L110)
  instead specifies three convolutions and two dense layers. Its checkpoints require
  that separate architecture. Keras loading here assumes named layers and the same
  term, parent and trigram order. Real checkpoint conversion remains unverified.
- **Transitive `max` consistency**: Upstream `get_layers` iterated `functions` once when attaching
  child `max` merges, which guarantees full transitive consistency only when `functions` happens to
  be ordered leaves-to-roots. `DeepGONetwork` traverses `rev_topo_order`
  (leaves to roots) so $P(\text{ancestor}) \ge P(\text{descendant})$ holds across all `is_a` paths
  regardless of input column ordering.
- **Length and vocabulary ceiling**: Proteins exceeding 1,002 residues are excluded (or truncated if
  `strict_sequences: false`), `part_of` and regulation relations are ignored by the classifier head,
  and rare GO terms below the sub-ontology annotation cutoffs cannot be predicted.
