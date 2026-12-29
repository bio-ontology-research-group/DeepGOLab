# GOLabeler (You et al., 2018)

[Benchmark results, limitations and commands](../archive-benchmarks.md#netgo-and-golabeler)

## Primary sources

* **Journal article**: Ronghui You, Zihan Zhang, Yi Xiong, Fengzhu Sun, Hiroshi Mamitsuka, and Shanfeng Zhu (2018). *GOLabeler: improving sequence-based large-scale protein function prediction by learning to rank.* **Bioinformatics**, 34(14), 2465–2473. DOI: [10.1093/bioinformatics/bty130](https://doi.org/10.1093/bioinformatics/bty130)
* **Preprint**: bioRxiv [10.1101/145763](https://doi.org/10.1101/145763) (posted June 3, 2017)
* **Upstream code / weights availability**: Closed-source web server; the original authors did not release training scripts, trained weights, or the exact October 2016 Swiss-Prot/GOA temporal split files.

No large-scale Swiss-Prot/CAFA retraining has been executed in this repository checkout, and **no claim of matching the paper's published benchmark numbers is made**.

## Method overview

GOLabeler treats Gene Ontology (GO) automated function prediction per ontology aspect (`mf`, `bp`, `cc`) as a protein-grouped learning-to-rank (LTR) problem integrating five sequence-derived base classifiers:

1. **`naive` (GO term frequency, Sec. 3.3.1)**: $S_{\text{naive}}(G_i, P_j) = N_{G_i} / N_D$, computed on true-path-propagated annotations of the component-training set $D$.
2. **`blast_knn` (BLAST-KNN, Sec. 3.3.2)**: bit-score weighted neighbor vote over homologous proteins $p \in H_j \subseteq D$ with alignment E-value $\le 0.001$ (self-hits and non-training targets excluded; multiple HSPs per pair merged by maximum bit-score):
   $$S_{\text{blast\_knn}}(G_i, P_j) = \frac{\sum_{p \in H_j} I(G_i, p)\,B(P_j, p)}{\sum_{p \in H_j} B(P_j, p)}.$$
3. **`lr_3mer` (Trigram logistic regression, Sec. 3.3.3)**: one L2-regularized binary logistic regression per GO term over normalized $20^3 = 8{,}000$ contiguous amino-acid trigram frequencies.
4. **`lr_interpro` (Domain/motif logistic regression, Sec. 3.3.4)**: one L2-regularized binary logistic regression per GO term over sparse InterPro signature indicators fitted strictly on the training signature vocabulary.
5. **`lr_profet` (Biophysical feature logistic regression, Sec. 3.3.5)**: one L2-regularized binary logistic regression per GO term over protein biophysical descriptors (`profet.npz` when supplied, or DeepGO Lab's built-in 66-feature biophysical sequence descriptor fallback standardized on `train` only).

### Four-way temporal splitting (preventing ranker leakage)

Fitting both the base classifiers and the LTR ranker on the same training proteins leaks information between stages because `blast_knn` and high-dimensional `lr_*` classifiers achieve near-perfect scores on `train` while `naive` remains constant, causing the ranker to overweight overfitted components. Following Section 4.1 of You et al. (2018), `deepgolab.golabeler` enforces strictly disjoint partitions:

* **`train`** ($t \le t_{-1}$): fits the five base components only.
* **`ltr1`** and optional **`ltr2`** ($t_{-1} < t \le t_0$, no-knowledge and limited-knowledge proteins): scored out-of-sample by the base components to generate candidate GO terms (union of top-$k$ positive terms per component, default $k = 30$) and 5-dimensional component score vectors used to fit the depth-4 pairwise MART ranker.
* **`test`** ($t_0 < t \le t_1$): scored out-of-sample by the base components and ranked by the fitted LTR model.

`validate_temporal_split` rejects any overlapping protein accession across `train`, `ltr1`, `ltr2`, and `test`, and rejects inverted timestamps whenever `*_timestamps` arrays are supplied.

## Required preprocessing and input layout

All binary archives are read and written with `allow_pickle=False`. Place inputs under `INPUT_DIR` (shared across aspects or inside `INPUT_DIR/<aspect>/` or prefixed as `<aspect>_<filename>`):

| File | Required | Contents (`allow_pickle=False` NPZ or plain text) |
|---|---|---|
| `dataset.npz` | Yes | `train_ids`, `ltr1_ids` (or `ltr_ids`), `test_ids`, `terms` (`U*` string arrays); `train_labels_*`, `ltr1_labels_*` (CSR `{data,indices,indptr,shape}` or 2D dense binary arrays); optional `ltr2_ids` + `ltr2_labels_*`, optional `test_labels_*`, optional `*_timestamps`. Use `deepgolab.golabeler.save_dataset_npz` to build. |
| `ontology.obo` or `ontology_edges.npz` | Recommended | GO OBO release (`is_a` and `part_of` closure within the target aspect) or explicit `(child_terms, parent_terms)` DAG edges for true-path label and prediction propagation. |
| `sequences.npz` or `sequences.fasta` | Yes (unless `lr_3mer`/`lr_profet` precomputed) | `ids` and `sequences` string arrays (or standard FASTA) covering `train`, `ltr`, and `test`. |
| `blast_hits.npz` or `blast_hits.tsv` | Yes (unless `blast_knn` precomputed) | BLASTP or DIAMOND `blastp` hits against `train` (`query`, `target`, `bitscore`, optional `evalue`). Run BLASTP/DIAMOND with E-value threshold `0.001` against a database built **only** from `train` sequences. |
| `interpro.npz` or `interpro.tsv` | Yes (unless `lr_interpro` precomputed) | `ids` + CSR/dense `features` from InterProScan, or two-column `protein\tsignature` TSV. |
| `profet.npz` | Optional | `ids` + CSR/dense external ProFET features. When omitted and `biophysical_fallback: true`, the 66-feature built-in sequence extractor is used and recorded in `summary["limitations"]`. |
| `components.npz` or `component_<name>.npz` | Optional | Precomputed `[0, 1]` component score matrices (`ltr`, `test`, `ltr_ids`, `test_ids`, `terms`) overriding individual component construction. |

### Outputs written to `OUTPUT_PARENT/<aspect>/`

* `predictions.npz`: `ProteinTermMatrix` archive (`allow_pickle=False`) of test protein $\times$ GO term scores in $[0, 1]$.
* `candidates.npz`: per-pair candidate table (`query_indices`, `term_indices`, `group_sizes`, `component_names`, `component_scores`, `raw_ltr_scores`, `ltr_scores`).
* `ranker_model.json`, `components_state.npz`, `model_meta.json`: pickle-free serialized XGBoost ranker and fitted base component parameters for later inference under `PROTFUNC_NO_TRAIN=1` via `pretrained_dir`.
* `summary.json`: JSON report of partition sizes, candidate counts, ranker feature importances, optional test evaluation (`fmax`, `pair_aupr`, and `cafa_*` when `ontology.obo` and `test_labels` are present), timing, and active limitations.

## Runnable example

### CLI invocation

```sh
deepgolab method recipes/methods/golabeler.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

Set `PROTFUNC_NO_TRAIN=1` to block fitting. Use `pretrained_dir` for inference with a saved model.

### Self-contained Python example

```python
from pathlib import Path
import tempfile
import numpy as np
import yaml
from deepgolab import golabeler
from deepgolab.types import ProteinTermMatrix

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "output" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    terms = ["GO:0003674", "GO:0005488", "GO:0003677", "GO:0003824"]
    np.savez_compressed(
        root / "ontology_edges.npz",
        child_terms=np.array(["GO:0005488", "GO:0003677", "GO:0003824"], dtype=str),
        parent_terms=np.array(["GO:0003674", "GO:0005488", "GO:0003674"], dtype=str),
    )

    train_ids = ["TR_A0", "TR_A1", "TR_A2", "TR_B0", "TR_B1", "TR_B2"]
    ltr1_ids = ["LT_A0", "LT_A1", "LT_B0", "LT_B1"]
    test_ids = ["TE_A0", "TE_B0"]

    def leaf_y(ids):
        y = np.zeros((len(ids), len(terms)), dtype=np.float32)
        for i, pid in enumerate(ids):
            y[i, 2 if "_A" in pid else 3] = 1.0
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

    queries = ltr1_ids + test_ids
    targets = ["TR_A0" if "_A" in q else "TR_B0" for q in queries]
    np.savez_compressed(
        root / "blast_hits.npz",
        query=np.asarray(queries, dtype=str),
        target=np.asarray(targets, dtype=str),
        bitscore=np.full(len(queries), 130.0, dtype=np.float32),
        evalue=np.full(len(queries), 1e-12, dtype=np.float32),
    )

    recipe = yaml.safe_load(Path("recipes/methods/golabeler.yaml").read_text(encoding="utf-8"))
    summary = golabeler.run(root, out, "mf", recipe["params"])
    pred = ProteinTermMatrix.load(out / "predictions")
    print(summary["counts"], pred.shape)
```

## Shortcomings relative to the published paper

1. **Ranking model**. DeepGO Lab uses XGBoost with `rank:pairwise` and depth 4. The recipe uses 100 boosting rounds, a learning rate of 0.1 and a sigmoid score transform. Historical software versions and unspecified training settings may affect comparisons.
2. **External ProFET vs built-in biophysical descriptors**: The original `LR-ProFET` component extracted 1,170 sequence descriptors using the unmaintained Python-2 ProFET package (which the authors themselves retired in NetGO 2.0). Unless precomputed ProFET vectors are supplied in `profet.npz`, DeepGO Lab computes 66 deterministic biophysical sequence descriptors (20 AA frequencies, 7 CTD group frequencies, 21 CTD group transitions, 16 physicochemical scale statistics, log-length, and standard-residue fraction) standardized on `train`, and logs this substitution in `summary["limitations"]`.
3. **Undisclosed upstream preprocessing & regularization details**: The paper does not report exact scikit-learn `LogisticRegression` regularization strengths, rare-term cutoffs, or post-LTR score rescaling prior to top-100 evaluation. DeepGO Lab uses L2 regularization (`logistic_c: 1.0`), falls back to empirical prior frequency for GO terms with fewer than `logistic_min_positive: 2` training positives, propagates predicted scores along the GO DAG (`propagate_predictions: true`), and retains the top 100 terms per protein (`top_k_predictions: 100`).
4. **Historical dataset availability**: Reconstructing the exact October 2016 Swiss-Prot/GOA temporal benchmark (45,543 / 77,170 / 71,388 component-training proteins across MFO / BPO / CCO) requires archived 2014, 2015, and October 2016 UniProt/GOA/InterPro releases not bundled with this repository.
