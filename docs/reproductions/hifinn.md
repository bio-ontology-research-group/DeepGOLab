# HiFi-NN (Ayres et al., 2025)

Hierarchically-Finetuned Nearest Neighbor search (`python/deepgolab/hifinn.py`,
`recipes/methods/hifinn.yaml`) for 4th-level Enzyme Commission (`aspect: ec`) annotation from
precomputed protein language model (PLM) vectors.

## Primary sources

- Gavin Ayres, Geraldene Munsamy, Michael Heinzinger, Noelia Ferruz, Kevin Yang, Bastiaan Bergman and Philipp Lorenz (2025). [Annotating the microbial dark matter with HiFi-NN](https://doi.org/10.1016/j.isci.2025.112480). *iScience* 28(6), 112480.
- [Upstream implementation](https://github.com/Basecamp-Research/HiFi-NN)
- [Zenodo release](https://doi.org/10.5281/zenodo.15013616), using the ModelData folder in HiFiNN.zip

## Architecture, contrastive loss, and k-NN confidence scoring

1. **ESM-2 650M input features**:
   Upstream extracts residue-level token representations from **layer 32** of `esm2_t33_650M_UR50D`
   with shape `(L, 1280)` (excluding BOS/EOS tokens). Mean-pooled `(1280,)` PLM vectors
   (`per_residue: false`) and pre-projected `(512,)` HiFi-NN metric vectors are also supported.
2. **Projection network (`HiFiNNProjector`)**:
   - **Per-residue Transformer block** (`per_residue: true`): a single pre-LayerNorm ESM-2 style
     self-attention layer (`embed_dim=1280`, `attention_heads=20`, `head_dim=64`, Rotary Position
     Embeddings / RoPE, attention pad-mask fill `-1e4`, FFN width `5120 = 4 * 1280`, exact
     `erf`-GELU), followed by `emb_layer_norm = LayerNorm(1280)` and masked mean pooling across
     non-padded residue positions.
   - **2-layer MLP head**: `Linear(1280, 1024) -> LayerNorm(1024) -> erf-GELU -> Linear(1024, 512)`
     with L2 unit-vector output normalization (`normalize: true`).
   - Parameter names (`per_residue_attention.*`, `emb_layer_norm.*`, `fc1.*`, `ln1.*`, `fc2.*`)
     match upstream `HifinnLayerNormResiduePL` 1-to-1 so released weights converted to
     `.safetensors` or `.npz` load without renaming.
3. **Hierarchical EC overlap contrastive objective (Paper Eqs. 1–2)**:
   - Each EC annotation `a.b.c.d` expands into its 4-element prefix set
     `{'a.', 'a.b.', 'a.b.c.', 'a.b.c.d.'}`; multi-functional proteins take the union over all
     assigned EC numbers.
   - Pairwise label similarity is the Szymkiewicz–Simpson overlap coefficient:
     $$y_{i,j} = \frac{|S_i \cap S_j|}{\min(|S_i|, |S_j|)}.$$
   - Training minimizes off-diagonal pairwise MSE between $\operatorname{clip}(\cos(z_i, z_j), 0, 1)$
     (`clip_cosine_in_loss: true`, matching upstream `OverlapLoss`; `false` uses unclipped cosine as
     written in Eq. 1) and $y_{i,j}$.
4. **Exact k-NN retrieval, softmax local-density confidence (Paper Eq. 6), and distance refusal**:
   - Exact flat cosine search computes $d(t, x) = 1 - \cos(t, x)$ against all lookup vectors and
     retrieves the top-$k$ neighbors $N_k(t)$ (default `k: 20`).
   - Each candidate EC label $l$ appearing in $N_k(t)$ receives:
     - **Minimum neighbor distance**: $d_{\min}(t, l) = \min_{x \in N_k(t),\, l \in Y(x)} d(t, x)$,
     - **Local-neighborhood softmax probability estimate** with temperature $T = 0.001$:
       $$p_{t,l} = \frac{\sum_{x \in N_k(t),\, l \in Y(x)} \exp(-d(t, x) / T)}{\sum_{x \in N_k(t)} \exp(-d(t, x) / T)},$$
       computed with shift-invariant stabilization $d(t, x) - \min_{x' \in N_k(t)} d(t, x')$ to
       prevent floating-point underflow (`0 / 0 -> NaN`) on distant dark-matter queries at $T = 0.001$.
   - **Refusal / distance cutoff**: candidate EC annotations with $d_{\min}(t, l) \ge \text{distance\_cutoff}$
     are filtered out (paper 75th-percentile refusal threshold `0.38`; upstream `annotate.yaml`
     permissive default `1.0`; `null` disables distance filtering). Binary calls additionally
     require $p_{t,l} \ge \text{confidence\_threshold}$ (default `0.5`).

## Pickle-free input feature schemas (`root`)

All `.npz` archives are opened strictly with `allow_pickle=False`. Pickled `.ckpt`, `.pt`, `.pth`,
`.pkl`, and `.pickle` files are rejected.

### 1. Query embeddings: `queries.npz` (or `inputs.npz`)

Required keys:
- `ids` (1D `U*` string array, length `N_q`, unique non-empty IDs)
- One of the following embedding representations, converted to float32 on load:
  1. **Packed variable-length per-residue PLM vectors** *(recommended for ESM-2 layer 32)*:
     - `residue_embeddings`: `float32` of shape `(sum_i L_i, D)` (default `D = 1280`)
     - `lengths`: `int64` of shape `(N_q,)` with `L_i >= 1` and `sum(lengths) == sum_i L_i`
       (or `offsets`: `int64` of shape `(N_q + 1,)`).
  2. **Padded 3D per-residue PLM vectors**:
     - `residue_embeddings` (or 3D `embeddings`): `float32` of shape `(N_q, L_max, D)`
     - Optional `lengths` (`int64`, `(N_q,)`) or `padding_mask` (`bool`, `(N_q, L_max)` where
       `True` marks padding; if omitted, all-zero trailing rows are treated as padding).
  3. **2D mean-pooled PLM vectors** (for `per_residue: false`):
     - `embeddings`: `float32` of shape `(N_q, D)`.
  4. **2D pre-projected HiFi-NN vectors** (skips neural projection for queries):
     - `hifinn_embeddings`: `float32` of shape `(N_q, output_dim)` (default `512`).

Optional query ground-truth EC labels (for automatic evaluation):
- Inside `queries.npz`: dense `labels` (`(N_q, M)`) + `terms` (`(M,)`), or CSR `labels_data` +
  `labels_indices` + `labels_indptr` + `terms`, or semicolon-separated `ec_numbers` (`(N_q,)`);
- Or sidecar `truth.json` (`{query_id: [ec, ...]}`) or `truth.tsv` (`query_id<TAB>ec1;ec2`).

### 2. Lookup reference database: `lookup.npz` (or `train.npz`)

- Same embedding schema as `queries.npz` (`ids` of length `N_lookup` plus `residue_embeddings` +
  `lengths`, 2D `embeddings`, or pre-projected `hifinn_embeddings`).
- Every lookup protein must have at least one EC number, supplied via:
  - `labels` + `terms`, CSR `labels_*` + `terms`, or `ec_numbers` inside `lookup.npz`, **or**
  - JSON sidecar `swissprot_all_ec_nums.json` / `id_to_annotation.json` / `lookup_annotations.json`
    mapping `{protein_id: ["1.1.1.1", ...]}`, **or**
  - TSV sidecar `lookup_annotations.tsv` (`protein_id<TAB>ec1;ec2`).

### 3. Released or trained projector weights (when inputs are unprojected PLM vectors and `train: false`)

- `projector_weights.safetensors` (or `model.safetensors` / `projector_weights.npz`).
- Offline one-time conversion of an upstream Lightning checkpoint (run in an offline prep step on a
  trusted machine, never inside `hifinn.run`):

```python
import torch
from safetensors.torch import save_file

ckpt = torch.load("swissprot_reduced30_epoch_150.ckpt", map_location="cpu", weights_only=True)
tensors = {k: v.contiguous() for k, v in ckpt["state_dict"].items()}
save_file(tensors, "projector_weights.safetensors")
```

### 4. Training inputs (only when `train: true` and `PROTFUNC_NO_TRAIN` is unset)

- `train.npz` (or `lookup.npz`) containing raw PLM embeddings (`residue_embeddings` + `lengths` or
  2D `embeddings`) and EC annotations, plus optional `val.npz`.

## Outputs (`out`, existing `ec` aspect directory)

- `predictions.npz` (`allow_pickle=False`):
  - `ids`: `(N_q,)` query protein IDs
  - `terms`: `(M,)` canonical EC vocabulary
  - `scores`: `(N_q, M)` `float32` distance-filtered Eq. (6) confidence scores in `[0, 1]`
  - `calls`: `(N_q, M)` `uint8` binary calls (`scores >= confidence_threshold`)
  - `raw_confidences`: `(N_q, M)` `float32` unfiltered Eq. (6) probabilities
  - `min_distances`: `(N_q, M)` `float32` minimum neighbor distance per retrieved EC
  - `closest_hit_distances`: `(N_q,)` `float32` distance to top-1 lookup hit
  - `neighbor_indices`: `(N_q, k_eff)` `int64` row indices into `lookup.npz`
  - `neighbor_distances`: `(N_q, k_eff)` `float32` distances to top-`k` neighbors
  - `refused_by_distance`: `(N_q,)` `bool` (`True` when all retrieved EC candidates had
    `min_distance >= distance_cutoff`)
  - `truth`: `(N_q, M)` `uint8` *(present when ground-truth query annotations are supplied)*
- `annotations.json`: upstream-compatible `{query_id: {ec: {"conf": float, "dist": float}}}`
- `projector_weights.npz`: written when `train: true`
- `summary.json`: counts, hyperparameters, metrics (`weighted_f1`, `sample_f1`, `micro_f1`,
  `macro_f1`, `fmax`, `pair_aupr`), hardware, elapsed seconds, and limitations.

## Runnable CPU example

```python
import os
import tempfile
from pathlib import Path
import numpy as np
from deepgolab.hifinn import HiFiNNProjector, run, save_projector_npz

with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
    root = Path(tmp) / "root"
    out = Path(tmp) / "out" / "ec"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    proj = HiFiNNProjector(
        embed_dim=16, attention_heads=4, ffn_embed_dim=32, hidden_dim=12, output_dim=8
    )
    save_projector_npz(proj, root / "projector_weights.npz")

    rng = np.random.default_rng(0)
    np.savez(
        root / "lookup.npz",
        ids=np.array(["L1", "L2", "L3"]),
        residue_embeddings=rng.normal(size=(12, 16)).astype(np.float32),
        lengths=np.array([4, 4, 4], dtype=np.int64),
        ec_numbers=np.array(["1.1.1.1", "1.1.1.1;2.7.7.6", "3.4.21.4"]),
    )
    np.savez(
        root / "queries.npz",
        ids=np.array(["Q1", "Q2"]),
        residue_embeddings=rng.normal(size=(9, 16)).astype(np.float32),
        lengths=np.array([5, 4], dtype=np.int64),
    )

    summary = run(
        root,
        out,
        "ec",
        {
            "embed_dim": 16,
            "attention_heads": 4,
            "ffn_embed_dim": 32,
            "hidden_dim": 12,
            "output_dim": 8,
            "k": 2,
            "distance_cutoff": 1.0,
        },
    )
    preds = np.load(out / "predictions.npz", allow_pickle=False)
    print(summary["counts"], preds["scores"].shape)
```

## Scope and limitations

- The [83-protein example](../precomputed-methods.md#hifi-nn) uses the released checkpoint and index. The standalone benchmark restricts loading to the pinned checkpoint and discards configuration metadata. Full paper benchmarks and retraining remain open.
- **Precomputed PLM vector boundary**: Following DeepGO Lab's separation of PLM feature extraction,
  raw FASTA embedding with `esm2_t33_650M_UR50D` is performed upstream into pickle-free `.npz`
  archives rather than invoking `esm/scripts/extract.py` via subprocess inside `hifinn.run`.
- **Pickle-free weights and lookup tables**: Upstream `swissprot_reduced30_epoch_150.ckpt` and
  per-protein `.pt` folders use Python pickle (`torch.load(..., weights_only=False)`); `hifinn.py`
  refuses pickled inputs and loads `.safetensors` or `allow_pickle=False` `.npz`.
- **Exact flat k-NN vs. FAISS binary index files**: `faiss-cpu` is an optional dependency in
  DeepGO Lab, and upstream FAISS `.index` files pair with separate JSON ID lists. `hifinn.py`
  computes exact L2-normalized cosine inner products and squared L2 distances directly in NumPy
  (mathematically identical to `faiss.IndexFlatIP` / `faiss.IndexFlatL2`, with deterministic
  ascending-index tie breaking), scaling as $O(N_{\text{lookup}} N_{\text{query}} d)$ without
  approximate HNSW/IVF indexing.
- **Upstream batched reshape bug corrected**: Upstream `HifinnLayerNormResiduePL.forward` reshapes
  `(B, L, D)` via `X.reshape(seq_len, b_size, dim)` rather than `X.transpose(0, 1)`, which mixes
  tokens across batch items whenever `B > 1` and `L > 1` (single-sequence inference `B = 1` is
  unaffected). `HiFiNNProjector.forward` uses `transpose(0, 1)` so batched and single-sequence
  projections agree identically.
- **Proprietary metagenomic lookup set unavailable**: The ~2,089,659 sequences from Basecamp
  Research's proprietary Nagoya-compliant metagenomic knowledge graph used to expand the lookup set
  in Figures 5–7 are not publicly released.
- **Paper vs. repository hyperparameter discrepancies**: STAR Methods specify `batch_size=16`,
  `lr=0.001`, `min_lr=0.00005`, `epochs=50` (150 for 30% Swiss-Prot), and dark-matter
  `distance_cutoff=0.38`, whereas upstream `configs/overlap_loss_config.yaml` and
  `configs/annotate.yaml` contain `batch_size=8`, `lr=0.0001`, `weight_decay=0.1`, `epochs=250`, and
  `distance_cutoff=1.0`. `recipes/methods/hifinn.yaml` defaults to the published paper settings and
  exposes every parameter explicitly.
