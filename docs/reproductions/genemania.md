# GeneMANIA

[Benchmark results, limitations and commands](../archive-benchmarks.md#yeast-network-benchmarks)

## Sources and references

* **Primary algorithm paper**: Mostafavi, S., Ray, D., Warde-Farley, D., Grouios, C. & Morris, Q. (2008).
  *GeneMANIA: a real-time multiple association network integration algorithm for predicting gene function.*
  Genome Biology, 9(Suppl 1), S4.
  DOI: [10.1186/gb-2008-9-s1-s4](https://doi.org/10.1186/gb-2008-9-s1-s4)
* **Simultaneous GO-branch network weighting (SW)**: Mostafavi, S. & Morris, Q. (2010).
  *Fast integration of heterogeneous data sources for predicting gene function with limited annotation.*
  Bioinformatics, 26(14), 1759–1765.
  DOI: [10.1093/bioinformatics/btq262](https://doi.org/10.1093/bioinformatics/btq262)
* **Prediction server paper**: Warde-Farley, D., Donaldson, S. L., Comes, O., Zuberi, K., Badrawi, R.,
  Chao, P., Franz, M., Grouios, C., Kazi, F., Lopes, C. T., Maitland, A., Mostafavi, S., Montojo, J.,
  Shao, Q., Wright, G., Bader, G. D. & Morris, Q. (2010).
  *The GeneMANIA prediction server: biological network integration for gene prioritization and predicting gene function.*
  Nucleic Acids Research, 38(suppl_2), W214–W220.
  DOI: [10.1093/nar/gkq537](https://doi.org/10.1093/nar/gkq537)
* **Upstream resources**: [https://genemania.org](https://genemania.org) and
  [https://github.com/GeneMANIA/genemania](https://github.com/GeneMANIA/genemania)

DeepGO Lab provides a clean-room Apache-2.0 Python/SciPy implementation in `python/deepgolab/genemania.py`
and recipe `recipes/methods/genemania.yaml`. **No published benchmark match is claimed**: no MouseFunc I,
yeast 15-network, or GeneMANIA server snapshot evaluation has been run in this repository.

## Algorithm implemented

GeneMANIA operates in two decoupled stages over $n$ genes/proteins and $D \ge 1$ functional association
networks $A^{(1)}, \dots, A^{(D)}$:

1. **Network normalization and weighted integration**:
   Negative entries and self-loops are removed, undirected edges are symmetrized via elementwise maximum
   (with optional top-$K$ neighbour retention `top_k > 0` followed by re-symmetrization), and each
   individual network is symmetrically degree-normalized (Mostafavi et al., 2008, Methods):
   $$W^{(h)} = (D^{(h)})^{-1/2} A^{(h)} (D^{(h)})^{-1/2}, \qquad D^{(h)}_{ii} = \sum_{j=1}^n A^{(h)}_{ij}.$$
   A non-negative weight vector $\alpha = (\alpha_1, \dots, \alpha_D)$ with $\sum_{h=1}^D \alpha_h = 1$
   combines the networks into $W^* = \sum_{h=1}^D \alpha_h W^{(h)}$. Supported `weighting` modes:
   * `auto` (default): uses pre-supplied `network_weights` if present in the input NPZ or config;
     otherwise uses `simultaneous` when multiple GO terms are predicted (`D > 1`), `class_ridge` for a
     single term, or `single_network` when `D == 1`.
   * `precomputed`: validates and normalizes user-supplied `network_weights`.
   * `simultaneous`: Mostafavi & Morris (2010) Simultaneous Weights (SW) constrained regression across all
     GO terms in the aspect, excluding negative–negative pairs and iteratively dropping negative weights.
   * `class_ridge`: Mostafavi et al. (2008) `GeneMANIAWS` per-term constrained ridge regression toward a
     uniform prior $\bar{\alpha}_h = 1/D$ with diagonal precision $S_{hh} = \text{reg\_scale}\cdot\text{tr}((W^{(h)})^T W^{(h)})$.
   * `class_mean_prior`: Mostafavi et al. (2008) `GeneMANIAEntry-2` per-term ridge regression toward the
     aspect-wide average of unregularized `class_ols` weights.
   * `class_ols`: Mostafavi et al. (2008) `GeneMANIAEntry-1` per-term unregularized constrained regression.
   * `equal`: non-adaptive uniform weights $\alpha_h = 1 / D$.

2. **Gaussian-field label propagation with class-imbalance bias**:
   For each GO term with $n^+$ positive training nodes ($V^+$) and $n^-$ negative training nodes ($V^-$),
   initial biases $y \in \mathbb{R}^n$ are set to $+1$ on $V^+$, $-1$ on $V^-$, and
   $$k = \frac{n^+ - n^-}{n^+ + n^-}$$
   on all unlabeled nodes $V^0 = V \setminus (V^+ \cup V^-)$. Discriminant values $f \in [-1, 1]^n$
   minimize $(f - y)^T(f - y) + f^T (D^* - W^*) f$ by solving the sparse symmetric positive-definite
   linear system
   $$(I + D^* - W^*) f = y$$
   via Jacobi-preconditioned conjugate gradient (`solver: cg`) or direct sparse LU (`solver: direct`).
   Because $(I + D^* - W^*)\mathbf{1} = \mathbf{1}$, the monotone affine map $p = (f + 1)/2 \in [0, 1]$
   (`score_scale: unit_interval`, default) is algebraically identical to solving $(I + D^* - W^*) p = p_0$
   with unlabeled prior $p_0 = n^+ / (n^+ + n^-)$, enabling `[0, 1]` threshold evaluators (`Fmax`) while
   preserving exact rankings; raw $[-1, 1]$ values are always saved alongside in `discriminants`.

## Required preprocessing

Before running `genemania`:

1. **Identifier harmonization**: Map all network node IDs, `train_ids`, and `test_ids` into a single
   canonical protein/gene namespace (e.g., UniProt accessions or Ensembl gene IDs for one organism).
2. **Profile-to-network conversion**: GeneMANIA takes non-negative pairwise association matrices, not raw
   gene-by-sample expression or binary domain tables. Continuous profiles must first be converted to
   pairwise similarities (e.g., positive Pearson correlation sparsified to top-50 neighbours per gene as in
   Mostafavi et al., 2008), and binary feature tables converted via the paper's $-\log(\beta)$ /
   $\log(1 - \beta)$ weighting before correlation.
3. **GO true-path propagation**: `train_labels` must already be closed under ontology ancestor relations
   (`is_a` / `part_of`) for the target aspect (`mf`, `bp`, or `cc`).

## File inputs and outputs (`allow_pickle=False`)

All NPZ files are read and written strictly with `allow_pickle=False` (Unicode string arrays `<U...` and
numeric arrays only; no Python `object` dtypes).

### Input directory (`--root INPUT_DIR`)

Either place a single per-aspect bundle `INPUT_DIR/<aspect>.npz` (or `INPUT_DIR/<aspect>/inputs.npz`), or
share `INPUT_DIR/networks.npz` (or `INPUT_DIR/networks.tsv`) across aspects alongside
`INPUT_DIR/<aspect>.npz`:

* `nodes`: `1D str` array `(N,)` of unique network node IDs.
* Network edges (choose one):
  * Sparse COO: `row` (`int64`), `col` (`int64`), `weight` (`float64`), plus optional `net_idx` (`int64`,
    `0..D-1`) for multiple networks;
  * Sparse CSR (single network): `adj_data`, `adj_indices`, `adj_indptr`;
  * Dense: `adjacency` `(N, N)` or `adjacencies` `(D, N, N)`.
* Optional `network_names`: `1D str` array `(D,)`.
* Optional `network_weights`: `1D float` array `(D,)` of pre-supplied non-negative network weights.
* `train_ids`: `1D str` array `(N_train,)` and `terms`: `1D str` array `(T,)`.
* `train_labels`: dense `(N_train, T)` (or sparse CSR `train_labels_data`, `train_labels_indices`,
  `train_labels_indptr`) with `1` for positive, `0` for other training proteins (treated as negatives when
  `negative_mode: all_other_train`), or explicit `-1` for curated negatives (`0` then means unlabeled).
* Optional `test_ids`: `1D str` array `(N_test,)` (defaults to graph nodes outside `train_ids`).
* Optional `test_labels`: dense `(N_test, T)` (or sparse CSR) for optional diagnostic metrics.

### Output directory (`OUTPUT_PARENT/<aspect>/`)

* `predictions.npz` (`allow_pickle=False`): `ids` `(N_test,)`, `terms` `(T,)`, `scores` `(N_test, T)`
  (`float32`), and `discriminants` `(N_test, T)` (`float32`, raw $[-1, 1]$ values).
* `network_weights.npz` (`allow_pickle=False`): `network_names` `(D,)`, `terms` `(T,)`,
  `weights` `(T, D)` (`float64`), and `mean_weights` `(D,)` (`float64`).
* `summary.json`: counts, effective weighting mode, per-network mean weights, CG iteration summary,
  hardware/timing metadata, optional metrics, and limitations.

## Runnable example

CLI invocation (once integrated with `deepgolab method`):

```sh
deepgolab method recipes/methods/genemania.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

Self-contained Python example using `$TMPDIR` (no workstation GPU or external downloads):

```python
import os
import tempfile
from pathlib import Path
import numpy as np
from deepgolab import genemania

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    # Two toy networks over 5 proteins: net 0 links positives, net 1 is uninformative cross-talk
    nodes = np.array(["p1", "p2", "p3", "q1", "q2"], dtype=str)
    row = np.array([0, 0, 3, 0, 1], dtype=np.int64)
    col = np.array([1, 3, 4, 2, 2], dtype=np.int64)
    weight = np.array([1.0, 0.9, 0.6, 1.0, 1.0], dtype=np.float64)
    net_idx = np.array([0, 0, 0, 1, 1], dtype=np.int64)

    np.savez_compressed(
        root / "mf.npz",
        nodes=nodes,
        row=row,
        col=col,
        weight=weight,
        net_idx=net_idx,
        network_names=np.array(["ppi", "noise"], dtype=str),
        train_ids=np.array(["p1", "p2", "p3"], dtype=str),
        test_ids=np.array(["q1", "q2"], dtype=str),
        terms=np.array(["GO:0003677", "GO:0005524"], dtype=str),
        train_labels=np.array([[1, 1], [1, 1], [0, 0]], dtype=np.int8),
    )

    summary = genemania.run(root, out, "mf", config={"weighting": "auto"})
    preds = np.load(out / "predictions.npz", allow_pickle=False)
    nw = np.load(out / "network_weights.npz", allow_pickle=False)
    print("Weights:", dict(zip(nw["network_names"].tolist(), nw["mean_weights"].tolist())))
    print("Scores shape:", preds["scores"].shape, "q1 > q2:", bool(np.all(preds["scores"][0] > preds["scores"][1])))
```

Set `PROTFUNC_NO_TRAIN=1` to forbid fitting on evaluation-only hosts (`run()` and `GeneMANIA.fit()` raise
`RuntimeError`).

## Shortcomings relative to the published papers

1. **Transductive single-graph scope**: Proteins absent from `nodes` receive no network diffusion and
   default to the class prior bias $k = (n^+ - n^-) / (n^+ + n^-)$. Unlike hybrid sequence+network
   pipelines, no BLAST/PLM fallback is attached automatically.
2. **Moving web-server corpus not bundled**: Warde-Farley et al. (2010) integrated 747 curated datasets
   across six organisms with an internal identifier-mapping and profile-building pipeline; users must
   supply a dated, preprocessed network snapshot.
3. **MouseFunc GO co-annotation networks omitted**: In `GeneMANIAEntry-2` (Mostafavi et al., 2008), the
   authors additionally constructed three leave-one-term-out GO co-annotation networks per organism. Constructing
   leak-free held-out GO co-annotation networks is left to upstream preprocessing to prevent test leakage.
4. **No ontology post-processing or Platt calibration**: Predictions are solved independently per GO term
   without post-hoc hierarchical reconciliation or multi-label Platt scaling.
