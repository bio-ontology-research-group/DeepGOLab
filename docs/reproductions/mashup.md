# Mashup (Cho, Berger & Peng 2016)

## Sources

- **Primary paper**: Hyunghoon Cho, Bonnie Berger, Jian Peng (2016). "Compact Integration of Multi-Network Topology for Functional Analysis of Genes." *Cell Systems*, 3(6), 540–548.e5. DOI: [10.1016/j.cels.2016.10.017](https://doi.org/10.1016/j.cels.2016.10.017)
- **Single-network DCA precursor**: Hyunghoon Cho, Bonnie Berger, Jian Peng (2015). "Diffusion Component Analysis: Unraveling Functional Topology in Biological Networks." *RECOMB 2015*, LNCS 9029, 62–64. DOI: [10.1007/978-3-319-16706-0_9](https://doi.org/10.1007/978-3-319-16706-0_9)
- **Upstream reference site and MATLAB archive**: [https://groups.csail.mit.edu/cb/mashup/](https://groups.csail.mit.edu/cb/mashup/) (`https://cb.csail.mit.edu/mashup/mashup.tar.gz`)

**Benchmark status**: This module (`deepgolab.mashup`) and recipe (`recipes/methods/mashup.yaml`) implement the full Mashup multi-network diffusion fusion and One-vs-Rest LIBSVM pipeline verified numerically against the upstream mathematical equations on deterministic fixtures. Full yeast MIPS and human STRING v9.1 benchmark tables have **not** been executed in this checkout; no claim of matching published benchmark scores is made.

## Algorithm and upstream parity

Given $M$ weighted undirected networks $\{A^{(1)}, \dots, A^{(M)}\}$ over the same $n$ proteins:

1. **Adjacency normalization and Random Walk with Restart (`mashup.rwr`)**:
   Self-loops are zeroed; asymmetric edge tables are symmetrized via $A \leftarrow A + A^\top$; isolated nodes ($\sum_i A_{ij} = 0$) receive a unit self-loop $A_{jj} = 1$; and columns are degree-normalized into a column-stochastic transition matrix $P_{ij} = A_{ij} / \sum_{i'} A_{i'j}$. The equilibrium diffusion matrix is solved in closed form:
   $$Q^{(k)} = r \left(I_n - (1 - r) P^{(k)}\right)^{-1}, \qquad r = 0.5,$$
   so column $j$ of $Q^{(k)}$ is the stationary RWR distribution starting from protein $j$.
2. **Multi-network fusion (`svd_approx: true` or `false`)**:
   - **Log-diffusion SVD (`mashup.mashup_svd`, default `svd_approx: true`)**: Matches `mashup.m` by forming $R^{(k)} = \ln\!\left(Q^{(k)} + \frac{1}{n}\right)$, accumulating the $n \times n$ positive semi-definite matrix $G = \sum_{k=1}^M R^{(k)} (R^{(k)})^\top$, taking its top $d = \min(\text{ndim}, n)$ eigenpairs $(\lambda_m, u_m)$, and returning $X = U_d \Lambda_d^{1/4} \in \mathbb{R}^{n \times d}$.
   - **Multinomial KL-divergence L-BFGS (`mashup.mashup_lbfgs`, `svd_approx: false`)**: Matches `vector_embedding.m` by stacking $\bar{Q} = \frac{1}{M}[Q^{(1)}; \dots; Q^{(M)}] \in \mathbb{R}^{(Mn) \times n}$ and minimizing $\sum_{j=1}^n D_{\mathrm{KL}}(\bar{Q}_{:,j} \,\|\, P_{:,j})$ with $P_{uj} \propto \exp(x_u^\top w_j)$ via `scipy.optimize.minimize(..., method="L-BFGS-B")`.
3. **Feature scaling and multi-label SVM (`mashup.select_and_evaluate_svm`)**:
   Each embedding coordinate is min-max scaled across all $n$ proteins to $[0, 1]$ (`cross_validation.m`). Precomputed RBF Gram matrices $K_\gamma(u, v) = \exp(-\gamma \|u - v\|^2)$ are evaluated over $\gamma \in \{10^{-3}, 10^{-2}, 10^{-1}, 1\}$ and $C \in \{10^{-2}, 10^{-1}, 1, 10, 10^2\}$ using LIBSVM probability calibration (`sklearn.svm.SVC`), selecting $(C, \gamma)$ by validation micro-AUPR (when a validation split is supplied) or median inner-CV micro-AUPR.

## Required preprocessing

 Mashup operates on pre-aligned organism networks and flat label matrices; callers must prepare inputs before invoking `run`:

1. **Shared node roster**: Map all network edge lists and functional annotations to one deduplicated protein identifier list (`proteins`).
2. **Edge weight scaling and channel leakage control**: Scale raw confidence scores (e.g. STRING integer scores `0..1000` divided by `1000.0`) to non-negative floats. Exclude `textmining` (excluded in Cho et al. 2016) and, for strict leakage-free benchmarks, curated pathway `database` edges whose evidence post-dates or overlaps target GO annotations.
3. **Ontology propagation and specificity filtering**: Propagate training and evaluation GO annotations to ancestor terms over `is_a` and `part_of` relations before writing `<aspect>_labels.npz`. Cho et al. (2016) additionally binned human GO terms into `[11–30]`, `[31–100]`, and `[101–300]` annotated-gene ranges and removed pairs exceeding `0.1` Jaccard overlap (`filter_anno.m`); term subsetting is left to dataset preparation so evaluation vocabularies stay explicit.

## File inputs and outputs

All binary archives use NumPy `.npz` read and written with `allow_pickle=False` (Unicode string arrays and numeric tensors only).

### Inputs under `ROOT`

Provide **either** a single `networks.npz` bundle **or** `proteins.txt` + `networks/`:

- `ROOT/networks.npz`:
  - `proteins`: `str` array `(n,)` of unique protein IDs.
  - `adjacencies`: float array `(M, n, n)` (or `(n, n)` for one network) of non-negative weights, **or** sparse CSR triplets `net_0_data`, `net_0_indices`, `net_0_indptr`, ...
  - `network_names` *(optional)*: `str` array `(M,)`.
- Alternative plain-text / sparse directory layout:
  - `ROOT/proteins.txt`: one protein ID per line.
  - `ROOT/networks/*.npz` (SciPy CSR/CSC/COO sparse matrices) or `ROOT/networks/*.tsv` / `*.txt` (`protein_u  protein_v  [weight]`, supporting protein IDs or 1-based node indices).

Provide aspect annotations for `<aspect>` (e.g. `mf`, `bp`, `cc`) via **either**:

- `ROOT/<aspect>_labels.npz`:
  - `terms`: `str` array `(T,)` of term IDs.
  - `labels`: binary matrix `(n, T)` (or CSR `data`, `indices`, `indptr`).
  - Optional explicit split: `train_idx` or `train_ids`, optional `valid_idx` or `valid_ids`, and `test_idx` or `test_ids`. When omitted (or `split: cv`), `run()` performs $k$-fold cross-validation over positively annotated proteins.
- Alternative plain-text tables:
  - `ROOT/<aspect>_annotations.tsv` (`protein_id  term_id  [weight]`), optional `ROOT/<aspect>_terms.txt`, and optional `ROOT/<aspect>_split.tsv` (`protein_id  train|valid|test`).

### Outputs under `OUT/<aspect>`

- `embeddings.npz`: `proteins` `(n,)`, `network_names` `(M,)`, `embeddings` `(n, d)` (`float32`), `scaled_embeddings` `(n, d)` (`float32`).
- `predictions.npz`: `proteins` `(n_eval,)`, `terms` `(T,)`, `scores` `(n_eval, T)` (`float32`), `binary_predictions` `(n_eval, T)` (`uint8`), `labels` `(n_eval, T)` (`uint8`).
- `scores.json`: input counts, selected SVM hyperparameters, scalar metrics (`micro_aupr`, `macro_aupr`, `upstream_micro_aupr`, `upstream_macro_aupr`, `top3_f1`, `top1_acc`, `subset_acc`, `fmax`), runtime, and limitations.

## Runnable example

CLI invocation (run fitting in an allowed compute job without `PROTFUNC_NO_TRAIN=1`):

```sh
deepgolab method recipes/methods/mashup.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

Self-contained Python example on a deterministic two-network toy dataset:

```python
import tempfile
from pathlib import Path
import numpy as np
from deepgolab import mashup

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    proteins = np.asarray([f"P{i}" for i in range(12)], dtype=str)
    net1 = np.zeros((12, 12), dtype=np.float32)
    net2 = np.zeros((12, 12), dtype=np.float32)
    # Network 1 links proteins 0..5; Network 2 links proteins 6..11
    net1[:6, :6] = 1.0 - np.eye(6, dtype=np.float32)
    net2[6:, 6:] = 1.0 - np.eye(6, dtype=np.float32)
    np.savez_compressed(
        root / "networks.npz",
        proteins=proteins,
        network_names=np.asarray(["experimental", "coexpression"], dtype=str),
        adjacencies=np.stack([net1, net2]),
    )

    labels = np.zeros((12, 2), dtype=np.uint8)
    labels[:6, 0] = 1
    labels[6:, 1] = 1
    np.savez_compressed(
        root / "mf_labels.npz",
        terms=np.asarray(["GO:0003677", "GO:0016491"], dtype=str),
        labels=labels,
        train_idx=np.asarray([0, 1, 2, 3, 6, 7, 8, 9], dtype=np.int64),
        test_idx=np.asarray([4, 5, 10, 11], dtype=np.int64),
    )

    summary = mashup.run(root, out, "mf", {"ndim": 4, "cv_folds": 4, "seed": 42})
    print(summary["metrics"]["micro_aupr"], summary["artifacts"])
```

To score saved predictions on an evaluation-only machine with `PROTFUNC_NO_TRAIN=1`, pass `{"evaluate_only": True}` with `predictions.npz` present in `out` (or `<aspect>_predictions.npz` in `root`).

## Shortcomings relative to Cho et al. (2016)

1. **Transductive node vocabulary**: Both SVD and L-BFGS Mashup operate on a fixed $n$-node organism graph. Novel proteins absent from the network cannot be scored without adding sequence-homology edges and recomputing the diffusion decomposition.
2. **Dense $O(n^3)$ eigendecomposition and $O(M n^2)$ diffusion**: Exact dense RWR inversion and `eigh` scale cubically in the number of organism genes $n$ (typically $6{,}000$–$18{,}000$ for single-species interactomes, impractical for multi-million-protein sequence databases).
3. **Ontology-agnostic flat classifier**: Independent One-vs-Rest SVMs do not guarantee parent score $\ge$ child score; ontology post-processing must be applied externally if true-path-consistent probability tables are needed.
4. **Upstream PR integration ceiling**: Upstream `code/auc.m` integrates `(recall, precision)` without anchoring recall at `0`, capping the maximum attainable score for a term with $P$ test positives at $(P - 1)/P$ (`0.0` when $P = 1$). `scores.json` reports both standard anchored `micro_aupr`/`macro_aupr` and `upstream_micro_aupr`/`upstream_macro_aupr`.
5. **Genetic interaction and ontology reconstruction tasks omitted**: Cho et al. (2016) also applied Mashup embeddings to synthetic lethality pair features and data-driven ontology reconstruction (CliXO); `deepgolab.mashup` implements only the multi-label protein function prediction workflow.
