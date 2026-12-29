# Original DeepEC (Ryu et al., 2019)

[Benchmark results, limitations and commands](../archive-benchmarks.md#deepec-and-blast2go)

## Primary sources

- **Journal article**: Jae Yong Ryu, Hyun Uk Kim, and Sang Yup Lee (2019).
  *Deep learning enables high-quality and high-throughput prediction of enzyme commission numbers*.
  **Proceedings of the National Academy of Sciences (PNAS)**, 116(28):13996–14001.
  DOI: [10.1073/pnas.1821905116](https://doi.org/10.1073/pnas.1821905116)
- **Upstream repository**:
  [kaistsystemsbiology/deepec](https://bitbucket.org/kaistsystemsbiology/deepec)
  (released checkpoints `Binary_class.h5`, `DeepEC_3d.h5`, `DeepEC_4d.h5` and inference pipeline
  `deepec/ec_prediction_dl.py`, `deepec/ec_prediction_seq.py`, `deepec/utils.py`)
- **Successor benchmark discussion**: Gi Bae Kim et al. (2023), *Functional annotation of
  enzyme-encoding genes using deep learning with transformer layers* (DeepECtransformer),
  **Nature Communications**, 14:7370,
  DOI: [10.1038/s41467-023-43216-z](https://doi.org/10.1038/s41467-023-43216-z).

## Architecture and 3-CNN cascade

Original DeepEC (`python/deepgolab/deepec.py`, `recipes/methods/deepec.yaml`) predicts Enzyme
Commission (EC) numbers with three sequential/hierarchical convolutional neural networks followed
by a homology fallback stage:

1. **Sequence filtering, sliding windows, and 21-channel one-hot encoding**:
   - Alphabet: 21 residue codes `ACDEFGHIKLMNPQRSTVWYX` (standard 20 amino acids in alphabetical
     order plus `X` at channel 20). Sequences shorter than 10 aa or containing codes outside this
     21-letter set (such as `U, O, B, Z, J, *`) are skipped.
   - Sequences of length $10 \dots 1000$ are right-padded to 1,000 positions with all-zero columns
     (`_` in the upstream encoder).
   - Sequences longer than 1,000 aa are split into overlapping windows of length 1,000 with stride
     100 (`range(0, len(seq) - 1000 + 1, 100)`).
2. **Multi-scale parallel CNN backbone (shared by CNN-1, CNN-2, and CNN-3)**:
   Verified directly from the Keras `model_config` headers of `Binary_class.h5`, `DeepEC_3d.h5`,
   and `DeepEC_4d.h5`:
   - Three parallel convolutions spanning all 21 residue channels with filter lengths **4, 8, and
     16** (`128` filters each, valid padding, stride 1, ReLU).
   - Global max-pooling over all valid sequence positions (`997`, `993`, and `985` positions
     respectively), flattened and normalized by per-branch `BatchNormalization` (`eps=0.001`,
     Keras `momentum=0.99` / PyTorch `momentum=0.01`).
   - Concatenation into a 384-d feature vector, followed by two blocks of `Dense(512)` $\to$
     `BatchNormalization` $\to$ `ReLU`, and a final `Dense(num_classes, activation='sigmoid')`:
     - **CNN-1** (`Binary_class.h5`): 2 sigmoid outputs (`[non-enzyme, enzyme]`); a window is
       called an enzyme when `score[1] > 0.5`.
     - **CNN-2** (`DeepEC_3d.h5`): 3-digit EC third-level sub-subclass outputs (216 classes in the
       upstream release); called when `score >= threshold` (default `0.5`).
     - **CNN-3** (`DeepEC_4d.h5`): 4-digit EC outputs (2,429 classes in the upstream release);
       called when `score >= threshold` (default `0.5`).
3. **Window union and 3d–4d consistency gate**:
   Window calls are combined by set union per query protein. A 4-digit EC prediction from CNN-3 is
   accepted if and only if **CNN-1 classifies the protein as an enzyme** AND **CNN-2 predicts the
   corresponding 3-digit parent EC**.
4. **Homology fallback for unclassified enzymes**:
   Proteins classified as **enzymes by CNN-1** that receive **zero** accepted 4-digit CNN calls
   are checked against precomputed sequence alignment hits (DIAMOND `blastp --id 50`, query
   alignment coverage $\ge 75\%$). The single hit with the highest alignment score assigns the
   fallback EC number. Non-enzymes predicted by CNN-1 are never sent to homology fallback.

## Preprocessing required

Prepare `ROOT` using `allow_pickle=False` NPZ or plain-text FASTA/TSV files (no pickled
`MultiLabelBinarizer` files are executed):

1. **Query sequences** (one of):
   - `inputs.npz` (`allow_pickle=False`) with `ids` and `sequences` (plus optional `labels_4d` of
     shape `(N, M_4)` for micro/macro precision, recall, and F1 evaluation), or
   - `sequences.fasta` (or `queries.fasta`).
2. **Model weights and EC vocabularies** (one of):
   - `cascade_weights.npz` (`allow_pickle=False`, bundling CNN-1, CNN-2, CNN-3 weights plus
     `terms_3d` and `terms_4d`), or
   - Upstream Keras `Binary_class.h5`, `DeepEC_3d.h5`, `DeepEC_4d.h5` (requires optional `h5py`)
     paired with plain-text `terms_3d.txt` and `terms_4d.txt` (one EC label per line in class
     column order, replacing `multilabelbinarizer_dl_*digit.pkl`).
3. **Precomputed homology hits** (optional, for the fallback stage):
   - `hits.tsv` in 8-column DIAMOND format (`qseqid sseqid evalue score qlen slen length pident`,
     where `sseqid` is `<accession>|<EC>` as in DeepEC's `ref_low_seq_db` or `<EC>`) or 6-column
     TSV (`query_id ec_number score pident qlen aln_len`), or
   - `hits.npz` (`allow_pickle=False`: `query_ids`, `ec_numbers`, `scores`, `pident`, `qlen`,
     `aln_len`).

To generate `hits.tsv` offline with DIAMOND before invoking `deepec`:

```sh
diamond blastp -d ref_low_seq_db.dmnd -q sequences.fasta -o "$ROOT/hits.tsv" \
  --id 50 --outfmt 6 qseqid sseqid evalue score qlen slen length pident
```

## CLI and runnable Python example

CLI invocation (writes `predictions.npz`, `DeepEC_Result.tsv`, and `summary.json` under `OUT/ec`):

```sh
deepgolab method recipes/methods/deepec.yaml run --root "$ROOT" --out "$OUT" --aspect ec
```

Runnable self-contained Python example on CPU using `$TMPDIR`:

```python
import os
import tempfile
from pathlib import Path
import numpy as np
from deepgolab.deepec import DeepECCNN, DeepECCascade, run, save_cascade_npz

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    root = Path(tmp) / "root"
    out = Path(tmp) / "out" / "ec"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    common = dict(window_len=32, conv_filters=4, kernel_sizes=(4, 8, 16), hidden_dim=8, hidden_layers=2)
    cascade = DeepECCascade(
        binary_cnn=DeepECCNN(2, **common),
        ec3_cnn=DeepECCNN(2, **common),
        ec4_cnn=DeepECCNN(2, **common),
        terms_3d=("EC:1.1.1", "EC:2.7.1"),
        terms_4d=("EC:1.1.1.1", "EC:2.7.1.1"),
    )
    save_cascade_npz(cascade, root / "cascade_weights.npz")
    np.savez(
        root / "inputs.npz",
        ids=np.array(["Q1", "Q2"]),
        sequences=np.array(["MKTAYIAKQRQISFVK", "ACDEFGHIKLMNPQRS"]),
    )

    summary = run(
        root,
        out,
        "ec",
        {
            "window_len": 32,
            "conv_filters": 4,
            "kernel_sizes": [4, 8, 16],
            "hidden_dim": 8,
            "hidden_layers": 2,
        },
    )
    preds = np.load(out / "predictions.npz", allow_pickle=False)
    print(summary["valid_queries"], preds["final_calls_4d"].shape)
```

## Training API

To train from a recipe, add `train: true` under `params` in a copy of the YAML.
Provide the usual query inputs and a separate `train.npz`. It must contain a
string vector `sequences`, ordered EC vocabulary vectors `terms_3d` and
`terms_4d`, and binary `labels_4d` with one row per training protein and one
column per four-level EC label. The optional arrays `labels_3d` and `is_enzyme`
specify coarser labels. Include non-enzymes for the binary stage. Use
`device: cuda` on a GPU node. The recipe writes `cascade_weights.npz` to the
output directory. For inference place this file beside the new query inputs
and remove `train: true`.

`fit_deepec_cnn` trains a single `DeepECCNN` and `fit_deepec_cascade` fits all three CNNs
(automatically projecting 4-digit EC annotations onto 3-digit parents when `labels_3d` is omitted)
using Adam and binary cross-entropy with logits, restoring the best validation-loss checkpoint.
Exporting `PROTFUNC_NO_TRAIN=1` blocks fitting immediately with `RuntimeError`. Use an allocated compute node for training.

## Outputs

Under `out` (the `ec` aspect directory):

- `predictions.npz` (`allow_pickle=False`): `ids`, `enzyme_scores`, `is_enzyme`, `terms_3d`,
  `scores_3d`, `calls_3d`, `terms_4d`, `scores_4d`, `dl_calls_4d`, `final_calls_4d`,
  `used_homology`.
- `DeepEC_Result.tsv`: tab-separated `Query ID`, `Predicted EC number`, `Score`, `Source`
  (`cnn` or `homology`).
- `summary.json`: query/window counts, cascade stage counts, optional micro/macro F1 metrics,
  hardware, elapsed time, and explicit limitations.

## Shortcomings and upstream discrepancies

- **No benchmark match claimed here**: The PNAS 2019 Swiss-Prot/TrEMBL training split (1,388,606
  sequences across 2,429 4-digit EC numbers) and the Bitbucket `.h5` / `.dmnd` artifacts have not
  been downloaded or benchmark-evaluated in this checkout.
- **Upstream 3d–4d substring bug**: Upstream `deepec/utils.py` checks 3-digit consistency via Python
  substring inclusion (`if each_digit_ec in predicted_ec`), which falsely matches e.g. `EC:1.1.1`
  against `EC:1.1.10.1` or `EC:1.1.12.1`. `deepec.py` defaults to `parent_match: exact` (comparing
  parsed 3-field EC tuples) while supporting `parent_match: substring` for verbatim historical
  replay.
- **C-terminal truncation on long proteins**: For sequences $> 1000$ aa, upstream `preprocessing`
  iterates `range(0, len(seq) - 1000 + 1, 100)`, dropping up to 99 C-terminal residues when
  `(len(seq) - 1000)` is not a multiple of 100. `deepec.py` matches this windowing and logs
  `c_terminal_remainder_queries` in `summary.json`.
- **Absence of EC class 7 (translocases) and rare classes in CNN-3**: The 2019 CNN vocabulary
  pre-dates EC 7 (introduced in August 2018 / adopted in later UniProt releases, as noted in
  DeepECtransformer 2023) and covers only EC classes meeting the minimum training sample count;
  rarer classes depend entirely on the homology fallback database and CNN-1's binary enzyme gate.
- **Pickle avoidance**: Upstream ships `scikit-learn` pickled `MultiLabelBinarizer` files
  (`multilabelbinarizer_dl_*digit.pkl`) constructed under Python 2/3.6. This implementation refuses
  pickle loading (`allow_pickle=False`) and reads explicit `terms_3d.txt` / `terms_4d.txt` or NPZ
  string arrays.
