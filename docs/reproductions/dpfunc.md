# DPFunc (Wang et al., 2025)

## Primary sources

- **Journal article**: Wenkang Wang, Yunyan Shuai, Min Zeng, Wei Fan & Min Li (2025). *DPFunc: accurately predicting protein function via deep learning with domain-guided structure information.* **Nature Communications**, 16, 70. DOI: [10.1038/s41467-024-54816-8](https://doi.org/10.1038/s41467-024-54816-8)
- **Upstream repository**: [https://github.com/CSUBioGroup/DPFunc](https://github.com/CSUBioGroup/DPFunc)
- **Zenodo software archive**: [https://zenodo.org/records/13843028](https://zenodo.org/records/13843028)

The [32-protein sample](../precomputed-methods.md#dpfunc) verifies one released molecular-function checkpoint with real residue, domain and structure features. Full benchmark and training comparisons remain open.

## Architecture and pure-PyTorch implementation

`deepgolab.dpfunc` implements DPFunc in pure PyTorch without requiring `dgl`, while preserving exact module hierarchy and parameter layout (`state_dict` compatibility) with `combine_inter_model` in upstream `CSUBioGroup/DPFunc/DPFunc/models.py`:

1. **InterPro domain encoder (`inter_embedding`)**:
   Sums active InterPro domain embeddings via `nn.EmbeddingBag(inter_size, inter_hid, mode="sum", include_last_offset=True)` followed by `ReLU` and two `Linear(inter_hid, inter_hid) -> Dropout(0.3) -> ReLU` layers (default `inter_size = 22369`, `inter_hid = 1280`).
2. **Residual structure GCN (`GNN.bn1`, `GNN.conv1`, `GNN.bn2`, `GNN.conv2`)**:
   Computes the initial protein-level residue average $\bar{x}_{\text{init}} = \frac{1}{L}\sum_{u=1}^L x_u$, then applies two pre-normalized residual symmetric graph convolution blocks over the $C_\alpha$ contact graph:
   $$h^{(k+1)} = h^{(k)} + \mathrm{Dropout}\!\left(\mathrm{ReLU}\!\left(\tilde{D}_{\text{in}}^{-1/2} A^{\top} \tilde{D}_{\text{out}}^{-1/2}\,\mathrm{BN}_k(h^{(k)})\,W_k + b_k\right)\right),$$
   where `GraphConvLayer` stores `weight` with shape `(in_feats, out_feats)` and `bias` with shape `(out_feats,)` matching `dgl.nn.GraphConv(..., norm="both")` directly.
3. **Domain-guided multi-head residue attention (`GNN.transformer_block`)**:
   Broadcasts the protein-level domain vector $H$ across the protein's $L$ residues. For each head $i \in \{1, \dots, 4\}$, projects $q_u = W_i^Q h_u^{\text{final}}$ (from residues), $k_u = W_i^K H$ (from domain representation), and $v_u = W_i^V h_u^{\text{final}}$ (bias-free linear layers), computes per-protein node softmax weights
   $$\alpha_{u,i} = \mathrm{Softmax}_{u \in \mathcal{V}(p)}\!\left(\frac{\langle q_u, k_u \rangle}{\sqrt{s}}\right),$$
   concatenates $\alpha_{u,i} v_u$ across heads, projects via bias-free `concat_trans`, applies two residual `LayerNorm` sublayers (`LayerNorm(concat + h_final)` and `LayerNorm(FFN(x) + x)` with width `2 * hidden_dim` ReLU FFN), and sums across residues (`readout = sum_u X_output[u]`, Eq. 9).
4. **Function classifier, last-$K$ epoch ensemble, and GO hierarchy post-processing (`classify`)**:
   Concatenates `cat([init_avg_h, readout])` (`2560`-d), applies `BatchNorm1d(2560)` and a `2560 -> 5120 -> 5120 -> C` ReLU/Dropout(0.3) MLP trained with `AdamW(lr=1e-4)` and `FocalLoss(gamma=2.0)`. Predictions from the last $K = 3$ epochs are sigmoid-transformed, averaged, and propagated upward over GO `is_a` and `part_of` relations via `max` (Eq. 12).

## Upstream weight compatibility

`DPFuncModel.state_dict()` matches every parameter key and tensor shape of upstream `combine_inter_model`:

- **Supported directly**:
  - Pickle-free `.npz` checkpoints written by `dpfunc.save_checkpoint_npz` (`DPFunc_<aspect>_<i>of3model.npz` or `<aspect>_weights.npz`).
  - `.safetensors` archives containing the `state_dict`.
  - Upstream PyTorch `.pt` / `.pth` checkpoints (`{pre_name}_{ont}_{0,1,2}of3model.pt`, storing `{'epoch': e, 'model_state_dict': ..., 'optimizer_state_dict': ...}` or a raw `state_dict`), loaded strictly via `torch.load(..., map_location="cpu", weights_only=True)` so no arbitrary pickled code can execute.
- **Explicit incompatibility with upstream pickled sidecar files**:
  - Upstream `DPFunc_pred.py` loads `mlb/{ont}_go.mlb` (a `joblib`-pickled `sklearn.preprocessing.MultiLabelBinarizer`), `data/inter_idx.pkl`, and pickled `dgl.DGLGraph` lists (`*_whole_pdb_part*.pkl`). DeepGO Lab forbids pickled inputs (`allow_pickle=False`). To use upstream `.pt` weights, extract `mlb.classes_` once into plain-text `<aspect>_terms.txt` (or `<aspect>_terms.npz`) and pack residue features, contact edges, and InterPro indices into the NPZ schema below.

## Feature schemas (pickle-free, `allow_pickle=False`)

Files are discovered under `ROOT/<aspect>/` or `ROOT/`:

### 1. Split feature archives (`<aspect>_test.npz` / `inputs.npz`, and `<aspect>_train.npz`, optional `<aspect>_valid.npz`)

| Key | Type & Shape | Required | Description |
|---|---|---|---|
| `ids` | `U*`, `(N,)` | Yes | Unique non-empty protein identifiers for the $N$ proteins in the split. |
| `node_ptr` | `int64`, `(N + 1,)` | Yes | CSR-style residue offset pointer (`node_ptr[0] == 0`, `node_ptr[i+1] - node_ptr[i] == L_i >= 1`, `node_ptr[-1] == R`). |
| `residue_features` | `float32`, `(R, D)` | Yes | Concatenated finite per-residue language-model embeddings across all proteins (`D = graph_size`, default `1280`). |
| `edge_ptr`, `edge_src`, `edge_dst` | `int64`, `(N + 1,)`, `(E,)`, `(E,)` | One of edges or `ca_coords` | Directed contact-graph edges per protein. Endpoints may be 0-based local residue indices `[0, L_i)` (or global `[node_ptr[i], node_ptr[i+1])`, normalized automatically). Include both `(u, v)` and `(v, u)` for undirected contacts. |
| `ca_coords` | `float32`, `(R, 3)` | Alternative to `edge_*` | 3D $C_\alpha$ coordinates in Å; builds directed contact edges `0 < \|\|c_u - c_v\|\|_2 <= contact_threshold` (default `12.0` Å, overridable by scalar `contact_threshold` key). |
| `domain_indptr`, `domain_indices` (optional `domain_data`, `inter_size`) | `int64` `(N + 1,)`, `int64` `(M_nnz,)`, `float32` `(M_nnz,)` | One of CSR or `domains` | Sparse InterPro annotations per protein with `0 <= domain_indices < inter_size` (default `22369`). Defaults `domain_data` to `1.0` when omitted. |
| `domains` | `float32`, `(N, inter_size)` | Alternative to CSR | Dense non-negative multi-hot / count InterPro matrix. |
| `labels` or (`label_indptr`, `label_indices`) | `float32` `(N, C)` or CSR `int64` | Required for `train`/`valid`; optional for `test` | Strictly binary `{0, 1}` GO annotations aligned to `terms`. |
| `terms` | `U*`, `(C,)` | Optional if `<aspect>_terms.*` supplied | Ordered GO term IDs corresponding to the $C$ output units. |
| `plddt` | `float32`, `(R,)` | Optional | Per-residue AlphaFold confidence scores (`0..100`) for active-site filtering (`detect_significant_residues`). |

### 2. Vocabulary, ontology, and checkpoints

- **GO vocabulary & DAG**: `<aspect>_terms.npz` (`terms`, optional `parent_edges` of shape `(E_go, 2)` with `[child_idx, parent_idx]`), or `<aspect>_terms.txt` (one GO ID per line) plus optional `go.obo` / `go-basic.obo` / `ontology.obo` for true-path propagation over `is_a` and `part_of`.
- **Checkpoints (when `train: false`)**: 1..$K$ files named `DPFunc_<aspect>_<i>of3model.{npz,safetensors,pt}` (or `<aspect>_weights.{npz,safetensors,pt}`) under `ROOT/<aspect>/`, `ROOT/save_models/`, or `ROOT/`.

### 3. Output schema (`OUT/<aspect>/predictions.npz`)

- `ids`: `U128` array of shape `(N,)`
- `terms`: `U32` array of shape `(C_out,)`
- `scores`: `float32` array of shape `(N, C_out)` with probabilities in `[0, 1]`
- `truth`: `uint8` array of shape `(N, C_out)` (written when test labels are provided)

## Runnable example

### CLI invocation

```sh
deepgolab method recipes/methods/dpfunc.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

### Self-contained Python inference example

```python
import os
import tempfile
from pathlib import Path
import numpy as np
import torch
from deepgolab import dpfunc

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "output" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    terms = ["GO:0003674", "GO:0003677", "GO:0003824"]
    np.savez(
        root / "mf_terms.npz",
        terms=np.asarray(terms, dtype="U32"),
        parent_edges=np.array([[1, 0], [2, 0]], dtype=np.int64),
    )

    torch.manual_seed(0)
    model = dpfunc.DPFuncModel(
        inter_size=8, inter_hid=4, graph_size=4, graph_hid=4, label_num=3, head=2, attention_scale=4.0
    )
    dpfunc.save_checkpoint_npz(model, terms, root / "mf_weights.npz")

    np.savez(
        root / "mf_test.npz",
        ids=np.array(["P1", "P2"], dtype="U16"),
        node_ptr=np.array([0, 3, 5], dtype=np.int64),
        residue_features=np.ones((5, 4), dtype=np.float32) * 0.25,
        edge_ptr=np.array([0, 2, 4], dtype=np.int64),
        edge_src=np.array([0, 1, 0, 1], dtype=np.int64),
        edge_dst=np.array([1, 0, 1, 0], dtype=np.int64),
        domain_indptr=np.array([0, 2, 3], dtype=np.int64),
        domain_indices=np.array([1, 4, 2], dtype=np.int64),
        inter_size=np.asarray(8, dtype=np.int64),
        labels=np.array([[0, 1, 0], [0, 0, 1]], dtype=np.float32),
        terms=np.asarray(terms, dtype="U32"),
    )

    summary = dpfunc.run(
        root,
        out,
        "mf",
        {
            "inter_size": 8,
            "inter_hid": 4,
            "graph_size": 4,
            "graph_hid": 4,
            "heads": 2,
            "attention_scale": 4.0,
            "batch_size": 2,
            "train": False,
        },
    )
    with np.load(out / "predictions.npz", allow_pickle=False) as pred:
        assert pred["scores"].shape == (2, 3)
        assert np.all(pred["scores"][:, 0] >= pred["scores"][:, 1])
```

## Limitations and paper-vs-code discrepancies

1. **Paper prose vs upstream code discrepancies**:
   - *Residue embeddings*: Paper Methods (p. 2, 9) state ESM-1b, whereas upstream `DataProcess/process_esm.py` and `build_data_demo.py` extract `esm2_t33_650M_UR50D` layer 31 (`1280`-d).
   - *Contact threshold and self-loops*: Paper Eq. (1) states $C_\alpha$ distance $< 10\,\text{\AA}$ with $\tilde{A} = A + I$, whereas upstream `Process_data.ipynb` and `build_data_demo.py` build graphs with distance $\le 12\,\text{\AA}$ and `uid != vid` (no self-loops). `graph_self_loops: false` matches upstream code and weights; `graph_self_loops: true` enables $\tilde{A} = A + I$.
   - *Query/Key roles and attention scaling*: Paper Eq. (5) writes $Q_i = H W_i^Q, K_i = X_{\text{final}} W_i^K$ (mathematically symmetric in the bilinear dot product), whereas `DPFunc/models.py` names `trans_q_list(residue_h)` and `trans_k_list(inter_h)` and hard-codes `/ sqrt(1280.0)` regardless of `hidden_dim` (preserved via `attention_scale: 1280.0`).
   - *Pre-BatchNorm & Dropout layers*: Upstream `DPFunc/models.py` applies `BatchNorm1d` and `Dropout(0.3)` in the domain encoder, before both `GraphConv` layers, and at the input of `classify`, which are omitted from Equations (1)–(11) in the paper.
   - *InterPro vocabulary dimension*: Upstream `DPFunc/data_utils.py` hard-codes `col_nodes = 22369` (`inter_idx.pkl`), whereas `DataProcess/Process_data.ipynb` also references `interpro_list_26203.pkl` (`26203`). Both are supported via `params.inter_size`.
2. **Last-$K$ epoch checkpointing**: Following `DPFunc_main.py`, training averages the last `ensemble_last_k` (default `3`) epochs rather than selecting checkpoints by validation $F_{\max}$.
3. **No raw sequence/PDB featurization at runtime**: Extraction of AlphaFold/PDB coordinates, ESM embeddings, and InterProScan hits must be performed offline during feature preparation.
