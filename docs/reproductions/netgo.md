# NetGO 1.0 (You et al., 2019)

[Benchmark results, limitations and commands](../archive-benchmarks.md#netgo-and-golabeler)

## Primary sources

* **Journal article**: Ronghui You, Shuwei Yao, Yi Xiong, Xiaodi Huang, Fengzhu Sun, Hiroshi Mamitsuka, and Shanfeng Zhu (2019). *NetGO: improving large-scale protein function prediction with massive network information.* **Nucleic Acids Research**, 47(W1), W379–W387. DOI: [10.1093/nar/gkz388](https://doi.org/10.1093/nar/gkz388)
* **Preprint**: bioRxiv [10.1101/439554](https://doi.org/10.1101/439554) (posted October 11, 2018)
* **Related successor notes**: NetGO 2.0 ([10.1093/nar/gkab398](https://doi.org/10.1093/nar/gkab398)) added literature (`LR-Text`) and `Seq-RNN` while dropping `LR-ProFET`; NetGO 3.0 ([10.1016/j.gpb.2023.04.001](https://doi.org/10.1016/j.gpb.2023.04.001)) added `LR-ESM`. This module implements **NetGO 1.0 (You 2019)** specifically.
* **Upstream code / weights availability**: Closed-source web server; no official training source code, trained checkpoints, or archived October 2015–October 2017 split files were published by the authors.

Full STRING and Swiss-Prot retraining remains unverified, and **no claim of matching the paper's published benchmark tables is made**.

## Method overview

NetGO 1.0 extends [GOLabeler](golabeler.md) from five sequence components to six components by adding **`net_knn`**, a massive multi-species protein–protein association component built over STRING, and combining all six component scores in the same candidate-union + learning-to-rank (LTR) framework:

1. **Five sequence components (You 2019, Sec. 3.3)**: `naive`, `blast_knn`, `lr_3mer`, `lr_interpro`, and `lr_profet`, fitted exclusively on the `train` ($D$) partition.
2. **Multi-channel STRING network integration (You 2019, Sec. 3.4 & Sec. 4.4.1)**:
   * Uses the six non-literature evidence channels of STRING: `neighborhood`, `fusion`, `cooccurence`, `coexpression`, `experimental`, and `database`.
   * **Excludes `textmining` (and STRING's pre-merged `combined_score`, which embeds `textmining`) by default** (`exclude_textmining: true`) to prevent curated literature leakage across temporal cutoffs (Section 4.4.1).
   * Scales integer STRING scores (`0..1000` $\to [0, 1]$) and merges channels $l = 1, \dots, m$ via noisy-OR:
     $$\omega(PV_i, PV_j) = 1 - \prod_{l=1}^{m} \left(1 - \omega^{(l)}(PV_i, PV_j)\right),$$
     symmetrizing undirected edges by maximum confidence and removing self-loops.
3. **`Net-KNN` with `STRI` / `HOMO` / `NOHO` resolution (You 2019, Sec. 3.4, Fig. 2 & Eq. 1)**:
   For any query protein $P_j$ (in `ltr` or `test`):
   * **`STRI`**: If $P_j \in PV$ (present in STRING), set target node $PV_j = P_j$.
   * **`HOMO`**: If $P_j \notin PV$, search BLAST/DIAMOND hits against STRING proteins with E-value $\le 0.001$ and select the highest-bitscore homolog $PV_j \in PV$ (ties broken deterministically by accession).
   * **`NOHO`**: If neither holds, $S_{\text{net\_knn}}(G_i, P_j) = 0$ for all terms.
   For `STRI` and `HOMO` queries, GO annotations are transferred from $PV_j$'s network neighbors $PV_k \in PV$:
   $$S_{\text{net\_knn}}(G_i, P_j) = \frac{\sum_{PV_k \in PV} I(G_i, PV_k)\,\omega(PV_j, PV_k)}{\sum_{PV_k \in PV} \omega(PV_j, PV_k)},$$
   where $I(G_i, PV_k) = 1$ iff $PV_k \in D$ carries true-path-propagated term $G_i$ in `train`.
4. **Candidate generation & pairwise MART LTR (You 2019, Sec. 3.5 & Sec. 4.3)**:
   * Selects top-$k$ ($k = 30$) positive-scoring GO terms from each of the six components and merges them per protein.
   * Builds 6-dimensional score vectors on the disjoint `ltr` (`ltr1` + optional `ltr2`) partition and fits a depth-4 pairwise MART ranker grouped by protein query.
   * Applies monotone score transformation into $[0, 1]$, true-path ancestor `max` propagation, and top-100 retention per protein.

## Required preprocessing and input layout

In addition to the [GOLabeler input files](golabeler.md#required-preprocessing-and-input-layout) (`dataset.npz`, `ontology.obo` or `ontology_edges.npz`, `sequences.npz`/`.fasta`, `blast_hits.npz`/`.tsv`, `interpro.npz`/`.tsv`, optional `profet.npz`), NetGO requires STRING network inputs under `INPUT_DIR` (all NPZ files read with `allow_pickle=False`):

| File | Required | Contents (`allow_pickle=False` NPZ or whitespace/TSV) |
|---|---|---|
| `string_network.npz` or `string_edges.tsv` / `protein.links.detailed.txt` | Yes (unless `net_knn` precomputed) | Either (a) multi-channel NPZ produced by `deepgolab.netgo.save_string_network_npz` (`source`, `target`, `channel_<name>`), (b) pre-weighted NPZ (`nodes` + `weights_{data,indices,indptr,shape}` or `source`, `target`, `weight`), or (c) STRING `protein.links.detailed` whitespace table with header `protein1 protein2 neighborhood fusion cooccurence coexpression experimental database textmining combined_score`. |
| `string_hits.npz` or `string_hits.tsv` | Recommended for `HOMO` fallback | BLASTP/DIAMOND hits (`query`, `target`, `bitscore`, `evalue`) from `ltr` and `test` sequences against STRING sequences (E-value $\le 0.001$). If omitted, `netgo` falls back to `blast_hits` when accessions share the same identifier namespace; otherwise non-STRING proteins become `NOHO`. |

> **Identifier & temporal hygiene**: Map STRING protein identifiers (e.g. `9606.ENSP...`) to the same UniProt/protein accession namespace used in `dataset.npz` before building `string_network.npz`, and use a STRING release dated **prior to $T_0$** (You et al. 2019 used STRING v10.0a generated before October 2016) so future experimental interactions do not leak into `ltr` or `test`.

### Outputs written to `OUTPUT_PARENT/<aspect>/`

Same layout as GOLabeler (`predictions.npz`, `candidates.npz` with 6 component columns, `ranker_model.json`, `components_state.npz` including the combined symmetric STRING graph, `model_meta.json`, and `summary.json` including `network` channel counts and `STRI` / `HOMO` / `NOHO` resolution counts on `ltr` and `test`).

## Runnable example

### CLI invocation

```sh
deepgolab method recipes/methods/netgo.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect bp
```

### Self-contained Python example

```python
from pathlib import Path
import tempfile
import numpy as np
import yaml
from deepgolab import golabeler, netgo
from deepgolab.types import ProteinTermMatrix

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "output" / "bp"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    terms = ["GO:0008150", "GO:0009987", "GO:0007275"]
    np.savez_compressed(
        root / "ontology_edges.npz",
        child_terms=np.array(["GO:0009987", "GO:0007275"], dtype=str),
        parent_terms=np.array(["GO:0008150", "GO:0008150"], dtype=str),
    )

    train_ids = ["TR_A0", "TR_A1", "TR_A2", "TR_B0", "TR_B1", "TR_B2"]
    ltr1_ids = ["LT_A0", "LT_A1", "LT_B0", "LT_B1"]
    test_ids = ["TE_STRI_A", "TE_HOMO_B"]

    def leaf_y(ids):
        y = np.zeros((len(ids), len(terms)), dtype=np.float32)
        for i, pid in enumerate(ids):
            y[i, 1 if "_A" in pid else 2] = 1.0
        return y

    golabeler.save_dataset_npz(
        root / "dataset.npz",
        train_ids=train_ids,
        train_labels=leaf_y(train_ids),
        ltr1_ids=ltr1_ids,
        ltr1_labels=leaf_y(ltr1_ids),
        test_ids=test_ids,
        test_labels=leaf_y(test_ids),
        terms=terms,
    )

    all_ids = train_ids + ltr1_ids + test_ids
    seqs = ["MKKWQHCWQHCWQHCVVVAAA" if "_A" in p else "MDDRCNFTDRCNFTEEERRR" for p in all_ids]
    np.savez_compressed(
        root / "sequences.npz",
        ids=np.asarray(all_ids, dtype=str),
        sequences=np.asarray(seqs, dtype=str),
    )
    ipr = np.array([[1.0, 0.0] if "_A" in p else [0.0, 1.0] for p in all_ids], dtype=np.float32)
    np.savez_compressed(root / "interpro.npz", ids=np.asarray(all_ids, dtype=str), features=ipr)

    np.savez_compressed(
        root / "blast_hits.npz",
        query=np.array(["LT_A0", "LT_B0"], dtype=str),
        target=np.array(["TR_A0", "TR_B0"], dtype=str),
        bitscore=np.array([125.0, 125.0], dtype=np.float32),
        evalue=np.array([1e-10, 1e-10], dtype=np.float32),
    )

    # Multi-channel STRING network: TE_STRI_A is in STRING directly; TE_HOMO_B maps to HUB_B via HOMO
    netgo.save_string_network_npz(
        root / "string_network.npz",
        sources=["LT_A0", "LT_A1", "TE_STRI_A", "LT_B0", "LT_B1", "HUB_B"],
        targets=["TR_A0", "TR_A1", "TR_A0", "TR_B0", "TR_B1", "TR_B0"],
        channels={
            "experimental": [700, 650, 800, 720, 680, 750],
            "coexpression": [400, 500, 450, 420, 480, 500],
            "textmining": [990, 990, 990, 990, 990, 990],
        },
    )
    np.savez_compressed(
        root / "string_hits.npz",
        query=np.array(["TE_HOMO_B"], dtype=str),
        target=np.array(["HUB_B"], dtype=str),
        bitscore=np.array([110.0], dtype=np.float32),
        evalue=np.array([1e-8], dtype=np.float32),
    )

    recipe = yaml.safe_load(Path("recipes/methods/netgo.yaml").read_text(encoding="utf-8"))
    summary = netgo.run(root, out, "bp", recipe["params"])
    pred = ProteinTermMatrix.load(out / "predictions")
    print(summary["network"]["test_resolution"], pred.shape)
```

## Shortcomings relative to the published paper

1. **Closed-source upstream & unarchived historical data**: You et al. (2019) did not release code, model weights, their UniProt-to-STRING v10.0a accession mapping across 359 training organisms, or their October 2015 / October 2016 / October 2017 annotation snapshots.
2. **Ranking model**. DeepGO Lab uses XGBoost with `rank:pairwise` and depth 4. The recipe uses 100 boosting rounds, a learning rate of 0.1 and a sigmoid score transform. Historical software versions and unspecified training settings may affect comparisons.
3. **`LR-ProFET` feature availability**: When external ProFET matrices (`profet.npz`) are not provided, `lr_profet` uses DeepGO Lab's 66-feature biophysical sequence extractor standardized on `train` (recorded in `summary["limitations"]`), or `lr_profet` can be removed from `params.components` (matching the 5-component subset retained in NetGO 2.0 before text/RNN addition).
4. **Denominator convention in `Net-KNN` Eq. (1)**: Equation (1) of You et al. (2019) normalizes by $\sum_{PV_k \in PV} \omega(PV_j, PV_k)$ over all neighbors in the STRING network $PV$, where unannotated neighbors contribute $0$ to the numerator (`net_knn_only_training_neighbours: false`, the recipe default). Depending on whether the authors pruned STRING to annotated proteins or all proteins of the 359 training species prior to degree normalization, edge scores scale differently for partially annotated hubs; `net_knn_only_training_neighbours: true` is exposed as an explicit configurable alternative.
