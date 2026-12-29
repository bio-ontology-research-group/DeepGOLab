# Domain-PFP (Ibtehaz, Kagaya & Kihara 2023)

## Primary sources and links

* **Paper**: Ibtehaz N, Kagaya Y, Kihara D (2023). "Domain-PFP allows protein function prediction using function-aware domain embedding representations." *Communications Biology*, 6, 1103. DOI: [`10.1038/s42003-023-05476-9`](https://doi.org/10.1038/s42003-023-05476-9).
* **Upstream repository**: [`https://github.com/kiharalab/Domain-PFP`](https://github.com/kiharalab/Domain-PFP) (GPL-3.0; inspected for mathematical and data-schema verification only — no upstream code copied).
* **Upstream data and model portal**: [`https://kiharalab.org/domainpfp/`](https://kiharalab.org/domainpfp/) (`saved_models.zip`, `probe_embeddings.zip`, `cafa3_predictions.zip`, `data.zip`, `blast_ppi_database.zip`).
* **External benchmarks referenced in paper**: PROBE ([`https://probe.kansil.org`](https://probe.kansil.org)) and CAFA3 ([`https://biofunctionprediction.org/cafa/`](https://biofunctionprediction.org/cafa/)).

Recipe: `recipes/methods/domainpfp.yaml`. Module: `python/deepgolab/domainpfp.py`.

---

## Algorithm overview

Domain-PFP predicts Gene Ontology (GO) annotations independently per sub-ontology (`mf`, `bp`, `cc`) from 256-dimensional self-supervised **DomainGO-prob** domain embeddings:

1. **DomainGO-prob self-supervised domain representations (Eqs. 1–3)**:
   * Separate 256-d domain embeddings $\phi(\text{domain}_i) \in \mathbb{R}^{256}$ and GO term embeddings $\psi(\text{GO}_j) \in \mathbb{R}^{256}$ are trained beforehand to regress empirical conditional co-occurrence probabilities $p(\text{GO}_j \mid \text{domain}_i)$ via a two-layer Hadamard MLP (`domaingo_prob_forward`):
     $$f\bigl(\phi(d_i), \psi(g_j)\bigr) = W_2\,\mathrm{ReLU}\!\Bigl(W_1\bigl(\phi(d_i) \odot \psi(g_j)\bigr) + b_1\Bigr) + b_2$$
   * Extracted domain weights $\Phi \in \mathbb{R}^{|\mathcal{V}_{\text{dom}}| \times 256}$ are column-wise min-max scaled to $[0, 1]$ across the domain vocabulary (`minmax_scale_domains: true`).

2. **Protein embedding construction from InterPro domain hits (Eq. 4 & Eq. 7)**:
   * Given a protein's unique known InterPro domains $d_{P_k} \subseteq \mathcal{V}_{\text{dom}}$, its sub-ontology embedding is the unweighted mean (`compute_protein_embeddings_from_domains`):
     $$D(P_k) = \frac{1}{|d_{P_k}|} \sum_{d \in d_{P_k}} \tilde{\phi}(d)$$
   * Training proteins with zero assigned domains are excluded from the KNN reference index (`drop_domainless_train: true`). Query proteins with no known domains receive the zero vector $\mathbf{0} \in \mathbb{R}^{256}$ (`unknown_query_policy: zero_embedding`, or zero scores with `zero_scores`).
   * For multi-aspect downstream benchmarks such as PROBE, the three 256-d sub-ontology vectors are concatenated into 768 dimensions and feature-wise mean-normalized (`concat_and_mean_normalize`, Eq. 7).

3. **Weighted Euclidean KNN function prediction (Eq. 5 / actual inverse-distance KNN)**:
   * Published neighbor counts tuned on the NetGO validation split (and reused unchanged on CAFA3): $K = 1000$ (`mf`), $K = 800$ (`bp`), $K = 1200$ (`cc`).
   * For query $p_i$ and its $K$ nearest training neighbors $K_{\text{neigh}}(p_i)$ under Euclidean ($L_2$) distance $d_{ik} = \|D(p_i) - D(p_k)\|_2$:
     $$S_D(p_i, \text{GO}_j) = \frac{\sum_{p_k \in K_{\text{neigh}}(p_i)} I(p_k, \text{GO}_j)\, w_{ik}}{\sum_{p_k \in K_{\text{neigh}}(p_i)} w_{ik}}, \qquad w_{ik} = \begin{cases} 1000.0 & d_{ik} = 0 \\ 1 / d_{ik} & d_{ik} > 0 \end{cases}$$

4. **Optional DIAMOND/BLAST and STRING PPI modality fusion (Eqs. 8–10)**:
   * When `use_blast: true` and/or `use_ppi: true`, bit-score weighted transfer $S_B$ (Eq. 8) and STRING edge-weight transfer $S_N$ (Eq. 9) are combined with $S_D$ using adaptive unweighted averaging over present modalities (Eq. 10):
     $$S(p_i, \text{GO}_j) = \frac{S_D(p_i, \text{GO}_j) + I_B(p_i) S_B(p_i, \text{GO}_j) + I_N(p_i) S_N(p_i, \text{GO}_j)}{1 + I_B(p_i) + I_N(p_i)}$$

---

## Manuscript vs. upstream implementation audit

Inspecting `kiharalab/Domain-PFP` (`DomainPFP/domain_embedding.py`, `DomainPFP/knn_model.py`, `predict_functions.py`) uncovered three concrete discrepancies relative to the printed paper:

| Component | Manuscript text (Ibtehaz et al. 2023) | Upstream `kiharalab/Domain-PFP` code | `deepgolab.domainpfp` behavior |
|---|---|---|---|
| KNN neighbor weight (Eq. 5) | Prints $\|D(p_i) - D(p_k)\|^2$ in numerator and denominator, which upweights *distant* neighbors and yields `0/0` on exact matches | Uses Euclidean (`minkowski`, `p=2`) inverse distance `1 / d` with `1000` when `d == 0` | Defaults to `knn_weighting: inverse_distance` (`zero_distance_weight: 1000.0`); `paper_eq5_literal` is available for auditing |
| Domain weight scaling | Eq. 4 averages $\phi(d)$ directly without mentioning post-extraction scaling | Applies `MinMaxScaler()` column-wise across all domain rows (rounded to 12 decimals) before averaging | Defaults to `minmax_scale_domains: true`, `rounding_decimals: 12` (both configurable) |
| Neighbor cutoff $K$ | Neighborhood of $K$ proteins ($1000, 800, 1200$) | `thresh = srted_dist[nneighs]` (0-indexed `(K+1)`-th sorted distance, selecting $K+1$ neighbors and failing if $K \ge N_{\text{train}}$) | The recipe uses `tie_policy: upstream` for the zero-based cutoff with ties, capped at the training size. The Python class also offers `exact_k` and `include_ties`. |

---

## Feature schemas and input/output contracts

**Security invariant**: All pickle formats (`.p`, `.pkl`, `.pickle`, `.pt`, `.pth`, raw binary/ASCII pickle streams, PyTorch ZIP archives containing `data.pkl`, and object-dtype NumPy files) are strictly rejected. Every `.npy`/`.npz` archive is opened with `np.load(..., allow_pickle=False)`.

### 1. Split and GO label archive (`<root>/<aspect>_inputs.npz` or `<root>/<aspect>_labels.npz`)

| Array key | Shape & dtype | Required | Description |
|---|---|---|---|
| `test_ids` (or `query_ids`) | `(N_test,)` Unicode `str` | Yes | Unique query protein IDs |
| `terms` | `(N_terms,)` Unicode `str` | Yes (unless `pretrained_knn` set) | Unique GO term IDs for `<aspect>` |
| `train_ids` | `(N_train,)` Unicode `str` | Yes (unless `pretrained_knn` set) | Unique training protein IDs |
| `train_labels` (or CSR `train_labels_{data,indices,indptr,shape}`) | `(N_train, N_terms)` binary `{0, 1}` | Yes (unless `pretrained_knn` set) | Propagated binary GO annotations for training proteins |
| `truth` / `test_labels` (or CSR `truth_{data,indices,indptr,shape}`) | `(N_test, N_terms)` binary `{0, 1}` | Optional | Ground-truth binary GO labels for evaluation and `predictions.npz` |

### 2. Feature input pathways (`feature_source: auto | embeddings | domains | released_vectors`)

* **Pathway A — Precomputed DomainGO-prob protein embeddings (`embeddings`)**:
  * Inline in `<aspect>_inputs.npz` as `train_embeddings` `(N_train, D)` and `test_embeddings` `(N_test, D)` (finite floats, default `D = 256`), **or**
  * `<root>/<aspect>_embeddings.npz` / `embeddings.npz` with `ids` (or `proteins`) and `<aspect>` / `embeddings` / `vectors`.
* **Pathway B — Generation from precomputed domain hits + domain embedding weights (`domains`)**:
  * **Domain weights**: `<root>/<aspect>_domain_weights.npz` (`domains` `(M,)`, `weights` `(M, D)`), or `<aspect>_domain_weights.npy` + `<aspect>_domains.(txt|json)`, or `<aspect>_domain_weights.(tsv|csv)` (`domain_id` + `D` float columns).
  * **Domain hits**: `<root>/interproscan.tsv` (standard 12+ column InterProScan 5 TSV: protein ID in column 0, `IPR...` in column 11, `-` ignored), `<root>/domain_hits.(tsv|csv)` (`protein_id\tIPR000001;IPR000002` or one row per hit), `<root>/protein_domains.json` (`{protein_id: [domain_id, ...]}`), or parallel edge arrays `domain_hit_proteins` / `domain_hit_domains` in `.npz`.
* **Pathway C — Safe adapter for released/exported feature vectors (`released_vectors`)**:
  * `load_released_feature_vectors` reads pickle-free `.csv`, `.tsv`, `.npy` (+ `proteins.txt` / `ids.json`), or `.npz` tables (e.g., `<root>/probe_embeddings.csv` or `<aspect>_released_vectors.tsv`).
  * When given 768-d concatenated `[MF(0:256), BP(256:512), CC(512:768)]` PROBE vectors and `embedding_dim: 256` (`released_vector_slice: auto` or `aspect`), automatically extracts the 256-d sub-ontology block for `<aspect>`.

### 3. Optional BLAST and PPI tables

* **DIAMOND/BLAST (`use_blast: true`)**: `<root>/<aspect>_blast_hits.tsv` (3/4-column `qseqid\tsseqid\tbitscore[\tpident]`, standard 12-column BLAST `--outfmt 6`, or inline `blast_query`, `blast_target`, `blast_bitscore` in `.npz`; finite `bitscore >= 0`).
* **STRING PPI (`use_ppi: true`)**: `<root>/<aspect>_ppi_edges.tsv` or `ppi_scores.tsv` (`protein1\tprotein2\tweight`, or inline `ppi_source`, `ppi_target`, `ppi_weight` in `.npz`; finite `weight >= 0`).

### 4. Output schema (written into existing `<out>` aspect directory)

* `predictions.npz` (pickle-free):
  * `ids`: `(N_test,)` Unicode string array of query protein IDs.
  * `terms`: `(N_terms,)` Unicode string array of GO term IDs.
  * `scores`: `(N_test, N_terms)` `float32` matrix of predicted confidence scores in `[0.0, 1.0]`.
  * `truth`: `(N_test, N_terms)` `uint8` binary `{0, 1}` matrix (present whenever ground-truth test labels were supplied).
* `knn_index.npz`: Pickle-free fitted KNN reference archive (reusable via `pretrained_knn` when `PROTFUNC_NO_TRAIN=1`).
* `computed_embeddings.npz`: Written when `feature_source` resolves to `domains`.

---

## Limitations

1. The [NetGO benchmark](../precomputed-methods.md#domain-pfp) checks all 36 Table 1 values from archived outputs and nine domain-only values from released weights. Raw third-party archives stay external. Training the domain encoder, PROBE and CAFA3 remain open.
2. **Unseen or missing domains collapse to zero vectors**: Proteins lacking InterPro hits or containing only domains outside the DomainGO-prob training vocabulary receive $\mathbf{0} \in \mathbb{R}^{256}$. Under default `unknown_query_policy: zero_embedding` (matching upstream), KNN still queries nearest neighbors of $\mathbf{0}$ unless `unknown_query_policy: zero_scores` is selected.
3. **Bag-of-domains mean pooling**: Eq. 4 weights every unique domain in a protein equally regardless of copy number, domain order, sequence coverage, or InterProScan E-value.
4. **Manuscript Eq. 5 typo**: Literal manuscript Eq. 5 (`knn_weighting: paper_eq5_literal`) is inverted relative to Euclidean similarity; `inverse_distance` must be used for meaningful KNN transfer.
5. **No post-hoc DAG consistency projection**: If training labels are not already ancestor-propagated along the GO hierarchy, KNN scores are not post-processed to enforce parent $\ge$ child monotonicity.
6. **Training guard (`PROTFUNC_NO_TRAIN`)**: Fitting `WeightedDomainKNN` from training annotations is blocked when `PROTFUNC_NO_TRAIN` is set; use `pretrained_knn` or `evaluate_only: true` in no-train environments.
