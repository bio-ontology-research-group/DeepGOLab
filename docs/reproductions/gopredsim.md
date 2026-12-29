# goPredSim (Littmann et al. 2021)

## Sources and primary links

* **Primary paper**: Littmann, M., Heinzinger, M., Dallago, C., Olenyi, T. & Rost, B. (2021).
  *Embeddings from deep learning transfer GO annotations beyond homology.*
  Scientific Reports, 11, 1160.
  DOI: [10.1038/s41598-020-80786-0](https://doi.org/10.1038/s41598-020-80786-0)
* **bioRxiv preprint**: Littmann, M., Heinzinger, M., Dallago, C., Olenyi, T. & Rost, B. (2020).
  DOI: [10.1101/2020.09.04.282814](https://doi.org/10.1101/2020.09.04.282814)
* **Upstream reference repository**: [https://github.com/Rostlab/goPredSim](https://github.com/Rostlab/goPredSim)
* **Precomputed GOA/CAFA3 embeddings archive**: [https://doi.org/10.5281/zenodo.14260590](https://doi.org/10.5281/zenodo.14260590)
* **Web server**: [https://embed.protein.properties/](https://embed.protein.properties/)
* **Protein language model embeddings**:
  * SeqVec (ELMo bi-LSTM, 1,024-d mean-pooled first LSTM layer): Heinzinger, M. et al. (2019),
    *BMC Bioinformatics*, 20, 723. DOI: [10.1186/s12859-019-3220-8](https://doi.org/10.1186/s12859-019-3220-8)
  * ProtBert-BFD / ProtT5 (1,024-d mean-pooled last layer): Elnaggar, A. et al. (2022),
    *IEEE Trans. Pattern Anal. Mach. Intell.*, 44(10), 7112–7127.
    DOI: [10.1109/TPAMI.2021.3095381](https://doi.org/10.1109/TPAMI.2021.3095381)

DeepGO Lab provides an independent NumPy/SciPy implementation in `python/deepgolab/gopredsim.py`
with recipe `recipes/methods/gopredsim.yaml`. The [CAFA3 comparison](../precomputed-methods.md#gopredsim) covers GOA2017-100 with SeqVec. GOA2020 and GOA2022 remain open.

## Published distance and reliability rules

Given a lookup database of annotated proteins $\{(n_i, Y_{i,:})\}_{i=1}^{M}$ and a query protein
$q$, where $n_i, q \in \mathbb{R}^{D}$ are fixed-length pooled protein embeddings (for example,
residue embeddings averaged along sequence length to $D = 1024$) and $Y \in \{0, 1\}^{M \times T}$
is the binary GO annotation matrix for one ontology aspect (`mf`, `bp`, or `cc`):

1. The recipe uses a shared lookup across branches (`filter_unannotated_train: false`), corresponding to upstream `go_type=all`. An optional single-branch lookup (`true`) removes proteins with no positive labels in that branch.
2. **Pairwise embedding distance (`metric: "euclidean"`, default)**:
   * **Euclidean distance** (Littmann et al. 2021, Eqn. 4):
     $$d(q, n_i) = \sqrt{\sum_{j=1}^{D} (q_j - n_{i,j})^2},$$
     evaluated directly from coordinate differences in `float64` (`scipy.spatial.distance.cdist`)
     so identical embeddings satisfy $d(q, n_i) = 0$ exactly without dot-product cancellation.
   * **Cosine distance** (`metric: "cosine"`, optional upstream alternative):
     $$d_{\cos}(q, n_i) = 1 - \frac{q \cdot n_i}{\|q\|_2 \, \|n_i\|_2}
       = \frac{1}{2}\left\|\frac{q}{\|q\|_2} - \frac{n_i}{\|n_i\|_2}\right\|_2^2 \in [0, 2],$$
     requiring strictly non-zero embedding norms.
3. **Hit selection (`mode: "num"` or `mode: "dist"`)**:
   * **$k$-nearest neighbors** (`mode: "num"`, published default `k: 1`):
     Let $k_{\text{eff}} = \min(k, M)$ and let $d_{(k_{\text{eff}})}$ be the $k_{\text{eff}}$-th
     smallest distance from $q$ to the active lookup set. All lookup proteins achieving at most
     this distance are retained:
     $$H(q) = \{i \in \{1, \dots, M\} : d(q, n_i) \le d_{(k_{\text{eff}})}\}.$$
     When multiple lookup proteins tie at $d_{(k_{\text{eff}})}$, all tied hits are included
     ($|H(q)| \ge k_{\text{eff}}$), matching Littmann et al. (2021) Methods and upstream
     `FunctionPrediction.run_prediction_embedding_all`.
   * **Distance cutoff** (`mode: "dist"`):
     $$H(q) = \{i \in \{1, \dots, M\} : d(q, n_i) \le \text{distance\_cutoff}\}.$$
     Queries with $|H(q)| = 0$ receive score `0.0` across all terms.
4. **Per-term Reliability Index (Eqn. 5)**:
   Each selected neighbor's distance is mapped to a similarity weight $s(q, n_i) \in [0, 1]$:
   $$s(q, n_i) = \begin{cases}
     \dfrac{0.5}{0.5 + d(q, n_i)}, & \text{if } \text{metric} = \text{"euclidean"}, \\[8pt]
     \max\!\left(0,\, 1 - d_{\cos}(q, n_i)\right), & \text{if } \text{metric} = \text{"cosine"}.
   \end{cases}$$
   For $|H(q)| > 0$, the Reliability Index of GO term $t$ is normalized by the active hit count
   $|H(q)|$:
   $$RI(q, t) = \frac{1}{|H(q)|} \sum_{i \in H(q)} Y_{i,t} \, s(q, n_i) \in [0, 1].$$
   Identical embeddings ($d = 0$) yield $RI = 1.0$. Terms shared by more neighbors ($l = \sum_{i \in H(q)} Y_{i,t}$
   larger) receive proportionally higher $RI$ than terms present on a single neighbor. Setting
   `round_decimals: 2` optionally applies upstream CAFA 2-decimal rounding (`np.round(RI, 2)`);
   the Python option `round_decimals: null` preserves full floating-point Eqn. 5 scores.

## Feature and label NPZ schemas

All input and output archives are unpickled NumPy `.npz` files loaded with `allow_pickle=False`.
Any `object`-dtype or pickled entry is rejected. Valid `aspect` names are `mf`, `bp`, and `cc`.

### Input layout A: single archive `ROOT/{aspect}_inputs.npz`

| Key | Required | Shape | Dtype | Constraints |
| --- | --- | --- | --- | --- |
| `train_ids` | yes | `(N_train,)` | Unicode/UTF-8 `str` (`U` or `S`) | 1-D, non-empty, unique, non-blank, no leading/trailing whitespace |
| `train_x` | yes | `(N_train, D)` | real numeric (`float16`/`float32`/`float64`/int, not `bool`) | 2-D, `D >= 1`, all finite; non-zero L2 norms when `metric="cosine"` |
| `test_ids` | yes | `(N_test,)` | Unicode/UTF-8 `str` (`U` or `S`) | 1-D, non-empty, unique, non-blank; disjoint from `train_ids` unless `exclude_self=True` |
| `test_x` | yes | `(N_test, D)` | real numeric (not `bool`) | 2-D, same `D` as `train_x`, all finite; non-zero L2 norms when `metric="cosine"` |
| `terms` | yes | `(T,)` | Unicode/UTF-8 `str` (`U` or `S`) | 1-D, non-empty, unique GO term IDs |
| `train_y` | yes | `(N_train, T)` | binary (`uint8`/int/float/`bool`) | 2-D, values strictly in `{0, 1}`, finite, `sum(train_y) > 0` |
| `test_y` | optional | `(N_test, T)` | binary (`uint8`/int/float/`bool`) | 2-D, values strictly in `{0, 1}`, finite |

### Input layout B: split `ROOT/{aspect}_labels.npz` + `ROOT/{aspect}_features.npz`

Do not mix layout A and layout B in the same `ROOT` directory for the same `aspect`.

* `ROOT/{aspect}_labels.npz`:
  * Required keys: `train_ids`, `test_ids`, `terms`, `train_y`
  * Optional key: `test_y`
  * Must not contain `train_x` or `test_x`.
* `ROOT/{aspect}_features.npz` (supplied by an external pooled-embedding builder):
  * Required keys: `train_ids`, `train_x`, `test_ids`, `test_x`
  * **Exact order check**: `train_ids` in `{aspect}_features.npz` must match `train_ids` in
    `{aspect}_labels.npz` element-for-element in the exact same order, and `test_ids` in
    `{aspect}_features.npz` must match `test_ids` in `{aspect}_labels.npz` element-for-element
    in the exact same order. Any permutation or length mismatch raises `ValueError`.

### Output files in `OUT` (the existing aspect subfolder)

* `predictions.npz`:
  * `ids`: `str` array `(N_test,)` in exact `test_ids` order.
  * `terms`: `str` array `(T,)` in exact `terms` order.
  * `scores`: `float32` array `(N_test, T)` with Reliability Indices in `[0, 1]`.
  * `truth` *(written only when `test_y` is supplied)*: `uint8` array `(N_test, T)` in `{0, 1}`.
* `summary.json`: JSON-safe run metadata, counts, hardware, timing, limitations, and (when `test_y`
  is supplied) protein-centric CAFA full-mode `fmax`, `precision`, `recall`, `best_threshold`,
  `coverage`, and `micro_aupr`.

## Configuration (`recipes/methods/gopredsim.yaml`)

```yaml
method: gopredsim
protocol: reference
params:
  mode: num
  k: 1
  k_candidates: []
  distance_cutoff: 0.0
  metric: euclidean
  filter_unannotated_train: false
  exclude_self: false
  round_decimals: 2
  batch_size: 256
  evaluate_only: false
```

* Fitting and optional leave-one-out `k_candidates` selection check `PROTFUNC_NO_TRAIN` and raise
  `RuntimeError` if `PROTFUNC_NO_TRAIN` is set to a non-zero value.
* Passing `evaluate_only: true` scores an existing `predictions.npz` without touching `train_x` or
  `train_y`, which is permitted when `PROTFUNC_NO_TRAIN=1`.

## Minimal usage example

```python
import os
import tempfile
from pathlib import Path
import numpy as np
from deepgolab import gopredsim

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    root = Path(tmp) / "data"
    out = Path(tmp) / "runs" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    np.savez_compressed(
        root / "mf_labels.npz",
        train_ids=np.asarray(["P1", "P2"], dtype=str),
        test_ids=np.asarray(["Q1"], dtype=str),
        terms=np.asarray(["GO:0003677", "GO:0005524"], dtype=str),
        train_y=np.asarray([[1, 0], [0, 1]], dtype=np.uint8),
        test_y=np.asarray([[1, 0]], dtype=np.uint8),
    )
    np.savez_compressed(
        root / "mf_features.npz",
        train_ids=np.asarray(["P1", "P2"], dtype=str),
        train_x=np.asarray([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32),
        test_ids=np.asarray(["Q1"], dtype=str),
        test_x=np.asarray([[0.3, 0.4]], dtype=np.float32),
    )

    summary = gopredsim.run(root, out, "mf", {})
    print(summary["metrics"])
```

## Limitations

1. **External pooled-embedding extraction**: `deepgolab.gopredsim` consumes pre-pooled fixed-size
   protein vectors (`train_x`, `test_x`) and does not run SeqVec, ProtBert-BFD, or ProtT5 model
   inference internally.
2. **Pre-propagated term vocabulary and upstream leaf pruning**: Because no `.obo` ontology file is
   loaded by this adapter, callers must apply true-path ancestor closure (and remove root-only
   proteins if following Littmann et al. 2021) when building `train_y` and `test_y`. Because Eqn. 5
   is a non-negative convex sum of lookup label rows, ancestor-closed `train_y` automatically
   yields parent score $\ge$ child score in `scores`. Note that upstream `function_prediction.py`
   prunes predicted parent terms before writing CAFA text files (relying on CAFA max-propagation,
   which discards shared-ancestor $l > 1$ summation boosts when $k > 1$); `predictions.npz` stores
   the unpruned Eqn. 5 score matrix across all columns of `terms`.
3. **Sequence-length pooling and whole-protein transfer**: Averaging residue embeddings over the
   entire sequence into a single vector and transferring all annotations of neighbor protein(s)
   with one scalar weight can lose local functional domain specificity on multi-domain proteins.
4. **Uncomparable score scales across $k$**: Because Eqn. 5 divides by $|H(q)|$, Reliability
   Indices shrink when $k$ increases unless all $k$ neighbors carry the same GO term, so raw
   thresholds cannot be compared directly across runs with different $k$.
5. **No internal sequence-identity filtering**: Homology redundancy reduction (e.g., removing
   `PIDE = 100%` or `< 20%..90%` sequence-identity hits against test targets via CD-HIT / PSI-CD-HIT
   as in `GOA2017-100` and `GOA2020-20`) must be performed when constructing the split;
   `exclude_self: true` masks only exact string ID matches (`train_id == test_id`).
