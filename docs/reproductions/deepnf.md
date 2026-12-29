# deepNF (Gligorijević, Barot & Bonneau 2018)

## Sources

- **Primary paper**: Vladimir Gligorijević, Meet Barot, Richard Bonneau (2018). "deepNF: deep network fusion for protein function prediction." *Bioinformatics*, 34(22), 3873–3881. DOI: [10.1093/bioinformatics/bty440](https://doi.org/10.1093/bioinformatics/bty440)
- **RWR + PPMI network preprocessing reference**: Shaosheng Cao, Wei Lu, Qiongkai Xu (2016). "Deep Neural Networks for Learning Graph Representations." *AAAI 2016*, 1145–1152. DOI: [10.1609/aaai.v30i1.10179](https://doi.org/10.1609/aaai.v30i1.10179)
- **Upstream repository**: [https://github.com/VGligorijevic/deepNF](https://github.com/VGligorijevic/deepNF) (data archive referenced in upstream README: `https://users.flatironinstitute.org/vgligorijevic/public_www/deepNF_data/`)

**Benchmark status**: This module (`deepgolab.deepnf`) and recipe (`recipes/methods/deepnf.yaml`) implement the full deepNF RWR + PPMI preprocessing, denoising Multimodal Deep Autoencoder (MDA) in PyTorch, and One-vs-Rest LIBSVM classifier verified numerically against the upstream diffusion/PPMI equations and toy multi-network fixtures. Full yeast MIPS/GO and human STRING temporal-holdout benchmark runs have **not** been executed in this checkout; no claim of matching published benchmark figures is made.

## Algorithm and upstream parity

Given $M$ weighted undirected networks $\{A^{(1)}, \dots, A^{(M)}\}$ over $n$ shared proteins:

1. **Finite-horizon RWR (`deepnf.rwr`)**:
   Self-loops are removed, asymmetric inputs are symmetrized ($A \leftarrow A + A^\top$), isolated nodes receive a unit self-loop, and rows are normalized to $\hat{A}$. Over $K = 3$ steps with parameter $\alpha = 0.98$:
   $$P^{(0)} = I_n, \qquad P^{(t)} = \alpha P^{(t-1)} \hat{A} + (1 - \alpha) I_n, \qquad M^{(j)} = \sum_{t=1}^{K} P^{(t)}.$$
   *Notation note*: Although Section 4.1 of Gligorijević et al. (2018) refers to $\alpha$ in prose as the "probability of restart", both Equation (3) ($\alpha = 1 \implies \sum_{k=1}^T \hat{A}^k$) and upstream `preprocessing/_preprocessing.py` (`P = alpha * np.dot(P, A) + (1. - alpha) * P0` with `alpha=0.98`) use $\alpha = 0.98$ as the **walk continuation weight** (restart weight $1 - \alpha = 0.02$). `deepgolab.deepnf` matches the equation and upstream code.
2. **Positive Pointwise Mutual Information (`deepnf.ppmi_matrix` and `deepnf.preprocess_networks`)**:
   Matching upstream `_scaleSimMat` + `PPMI_matrix` + `net_embedding.py`, the diagonal of $M^{(j)}$ is cleared (with unit self-loops on zero-sum columns), row $i$ is scaled by column sum $c_i$, and
   $$\mathrm{PPMI}_{uv}^{(j)} = \max\!\left(0,\, \ln \frac{D \cdot M'^{(j)}_{uv}}{r_u c_v}\right), \qquad D = \sum_{u,v} M'^{(j)}_{uv},$$
   followed by per-column min-max scaling to $[0, 1]$ so targets match the sigmoid reconstruction domain.
3. **Denoising Multimodal Deep Autoencoder (`deepnf.MultimodalAutoencoder`)**:
   Inputs are corrupted by additive Gaussian noise ($\tilde{X}^{(j)} = \mathrm{clip}(X^{(j)} + \eta \mathcal{N}(0, \sigma^2), 0, 1)$, default $\eta = 0.5, \sigma = 1.0$). Separate sigmoid encoder layers map each network $j$ to `branch_dim` (default `2000` for yeast; set `branch_dim: 2500, shared_dims: [9000], bottleneck_dim: 1200` for the 7-layer human configuration), concatenate across modalities, project into the shared sigmoid bottleneck (`bottleneck_dim`, default `600`), and symmetrically decode back to all $M$ networks under summed sample-wise binary cross-entropy with mini-batch SGD + momentum (`lr = 0.01`, `momentum = 0.9`) and validation early stopping (`patience = 5`, `min_delta = 1e-4`).
4. **Bottleneck scaling and One-vs-Rest SVM (`mashup.select_and_evaluate_svm`)**:
   Clean uncorrupted PPMI matrices are encoded through the trained bottleneck, column-wise min-max scaled to $[0, 1]$, and classified by per-term RBF/linear LIBSVM (`C` in `[0.1, 1.0, 10.0, 100.0]`, `gamma` in `[0.001, 0.01, 0.1, 1.0]`).

## Required preprocessing

1. **Unified protein order across all networks**: All $M$ adjacency matrices must share identical dimensions $(n, n)$ and node ordering (`proteins`).
2. **Channel selection and temporal alignment**: Upstream deepNF fused six STRING channels (`neighborhood`, `fusion`, `cooccurrence`, `coexpression`, `experimental`, `database`). Because `database` (and `textmining` if included) transfers curated pathway knowledge across train and test proteins, leakage-controlled evaluations must filter STRING channels and freeze network versions prior to the annotation `t0` cutoff.
3. **Temporal holdout vs cross-validation splits**: For temporal holdout (Gligorijević et al. 2018 Section 4.4, UniProt-GOA 2015 vs 2017), supply explicit `train_idx` (annotations unchanged $t_0 \to t_1$), `valid_idx` (annotated at $t_0$ and gained new annotations at $t_1$), and `test_idx` (unannotated at $t_0$, gained annotations at $t_1$), after propagating GO ancestors and filtering to evaluated term frequency ranges.

## File inputs and outputs

`deepgolab.deepnf` shares the exact same pickle-free (`allow_pickle=False`) input and output file layout as [`deepgolab.mashup`](mashup.md):

- **Inputs under `ROOT`**:
  - `ROOT/networks.npz` (`proteins`, `adjacencies` or sparse `net_<i>_*`, optional `network_names`) **or** `ROOT/proteins.txt` + `ROOT/networks/*.npz|*.tsv|*.txt`.
  - `ROOT/<aspect>_labels.npz` (`terms`, `labels` or CSR arrays, optional `train_idx`/`train_ids`, `valid_idx`/`valid_ids`, `test_idx`/`test_ids`) **or** `ROOT/<aspect>_annotations.tsv` (+ optional `<aspect>_terms.txt` and `<aspect>_split.tsv`).
- **Outputs under `OUT/<aspect>`**:
  - `embeddings.npz` (`proteins`, `network_names`, `embeddings`, `scaled_embeddings`, readable with `np.load(..., allow_pickle=False)`).
  - `predictions.npz` (`proteins`, `terms`, `scores`, `binary_predictions`, `labels`, readable with `np.load(..., allow_pickle=False)`).
  - `scores.json` (input counts, MDA training loss summary, selected SVM parameters, evaluation metrics including both subset accuracy and top-1 accuracy, runtime, and limitations).

## Runnable example

On a training node, unset `PROTFUNC_NO_TRAIN` and set `device: cuda` for GPU training.


```sh
deepgolab method recipes/methods/deepnf.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

Self-contained CPU Python example with a temporal-holdout-style `train` / `valid` / `test` split:

```python
import tempfile
from pathlib import Path
import numpy as np
from deepgolab import deepnf

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    proteins = np.asarray([f"P{i}" for i in range(12)], dtype=str)
    net1 = np.zeros((12, 12), dtype=np.float32)
    net2 = np.zeros((12, 12), dtype=np.float32)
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
        train_idx=np.asarray([0, 1, 2, 6, 7, 8], dtype=np.int64),
        valid_idx=np.asarray([3, 9], dtype=np.int64),
        test_idx=np.asarray([4, 5, 10, 11], dtype=np.int64),
    )

    summary = deepnf.run(
        root,
        out,
        "mf",
        {
            "branch_dim": 16,
            "bottleneck_dim": 8,
            "epochs": 40,
            "batch_size": 6,
            "optimizer": "adam",
            "learning_rate": 0.02,
            "patience": 20,
            "seed": 123,
        },
    )
    print(summary["metrics"]["micro_aupr"], summary["autoencoder"]["epochs_trained"])
```

## Shortcomings relative to Gligorijević et al. (2018)

1. **PyTorch backend vs legacy Keras/TensorFlow**: Upstream `VGligorijevic/deepNF` used Python 3.6 with legacy Keras/TensorFlow default `glorot_uniform` initializers and NumPy global RNG state, whereas `deepgolab.deepnf` uses deterministic PyTorch modules (`torch.nn.Linear` uniform Kaiming initialization and explicit `Generator` seeds). Exact weight-level trajectories therefore differ from legacy TensorFlow runs.
2. **Transductive fixed-graph design**: Because each MDA branch takes an $n$-dimensional PPMI vector over the organism's fixed node set, proteins absent from the graph cannot be embedded without retraining the entire autoencoder (addressed only in later cross-species/inductive methods such as NetQuilt or DeepGraphGO).
3. **$O(M n^2)$ dense PPMI memory**: Constructing and corrupting $M$ dense $n \times n$ PPMI tensors requires substantial RAM for large proteomes ($n \approx 1.9 \times 10^4$, $M = 6$).
4. **No ontology hierarchy constraint and no test-set bootstrap array**: Per-term SVMs do not enforce true-path consistency, and `run()` reports deterministic full-test metrics rather than the 1,000/10,000 resampled bootstrap score vectors generated in upstream `temporal_holdout`.
5. **Upstream `real_AUPR` origin omission**: As in Mashup, upstream `validation.py:real_AUPR` integrates trapezoidal PR area starting at `recall = 1/P` rather than `0`, bounding a perfect ranking at $(P - 1)/P$. Both anchored `micro_aupr`/`macro_aupr` and `upstream_micro_aupr`/`upstream_macro_aupr` are reported.
