# Wei2GO (Reijnders 2022)

[Benchmark results, limitations and commands](../archive-benchmarks.md#wei2go)

## Sources and citations

* **Paper**: Reijnders MJMF (2022). "Wei2GO: weighted sequence similarity-based protein function prediction." *PeerJ* 10:e12931. DOI: [`10.7717/peerj.12931`](https://doi.org/10.7717/peerj.12931) ([PMC8855713](https://pmc.ncbi.nlm.nih.gov/articles/PMC8855713/)).
* **Preprint**: Reijnders MJMF (2020). bioRxiv, DOI: [`10.1101/2020.04.24.059501`](https://doi.org/10.1101/2020.04.24.059501).
* **Reference code**: [`https://gitlab.com/mreijnders/Wei2GO`](https://gitlab.com/mreijnders/Wei2GO) (`wei2go.py` and `scripts/*.py`).

Recipe: `recipes/methods/wei2go.yaml`. Module: `python/deepgolab/wei2go.py`.

---

## Algorithm implemented (Reijnders 2022, Eqs. 1–7)

`deepgolab.wei2go` implements the published Wei2GO equations (default `implementation: paper`) over a single GO aspect (`mf`, `bp`, or `cc`) along `is_a` and `part_of` relations:

1. **Hit filtering and evidence-weighted direct GO weights (Eqs. 1–2)**:
   * Sequence similarity hits (DIAMOND / BLAST) and Pfam domain hits (`hmmscan --tblout`) with $E_j > 1.0$ are filtered out (`max_evalue: 1.0`); $E_j = 0$ is clamped to `min_evalue = 2.225074e-308`.
   * Let $P = N_{\mathrm{IEA}} / N_{\mathrm{nonIEA}}$ be the ratio of `IEA` to non-`IEA` annotations in the reference GOA database. Direct weights $w_0(v, t)$ are summed over all surviving hits:
     * UniProtKB `IEA` annotations (Eq. 1): $-\log_{10}(E_j)$
     * UniProtKB non-`IEA` annotations (Eq. 2): $-\log_{10}(E_j) \cdot \log_2(P)$
     * Pfam `pfam2go` annotations (Eq. 1): $-\log_{10}(E_j)$ (or multiplied by $\log_2(P)$ when `pfam_non_iea_multiplier: true`).

2. **GO DAG cumulative weight propagation and Internal Confidence (Eq. 3)**:
   * Every non-root term $i$ in the aspect accumulates the direct weights of itself and all its within-aspect descendants:
     $$W(v, i) = \sum_{c \in \mathrm{descendants}(i)} w_0(v, c), \qquad W(v, \mathrm{root}) = \sum_{c \in \mathrm{aspect}} w_0(v, c)$$
   * Internal Confidence:
     $$\mathrm{InC}(v, i) = \frac{W(v, i)}{W(v, \mathrm{root})}$$

3. **Information Content, Lin Semantic Similarity, and Group Score (Eqs. 4–6)**:
   * Propagated term probability $P(i) = \max(C(i), 1) / C(\mathrm{root})$ gives Information Content:
     $$\mathrm{IC}(i) = -\log_{10}(P(i))$$
   * Semantic similarity between terms $i$ and $j$ uses Lin's (1998) formula with their Most Informative Common Ancestor $k \in \mathrm{ancestors}(i) \cap \mathrm{ancestors}(j)$ maximizing $\mathrm{IC}(k)$:
     $$\mathrm{Sim}(i, j) = \frac{2 \cdot \mathrm{IC}(k)}{\mathrm{IC}(i) + \mathrm{IC}(j)}$$
   * Group Score sums $\mathrm{InC}(v, j)$ over all predicted non-root terms $j$ of protein $v$ with $\mathrm{Sim}(i, j) \ge 0.7$ (`sim_threshold: 0.7`):
     $$\mathrm{GS}(v, i) = \sum_{j \in A^+(v)} \mathrm{InC}(v, j) \cdot \mathbb{I}\bigl(\mathrm{Sim}(i, j) \ge 0.7\bigr)$$

4. **Total Score and 0–1 normalization (Eq. 7 & Evaluation section)**:
   * For every non-root candidate term $i \in A^+(v)$:
     $$\mathrm{TS}(v, i) = \mathrm{IC}(i) \cdot \frac{\mathrm{InC}(v, i)}{\mathrm{GS}(v, i)} \cdot W(v, i)$$
   * Both raw Total Scores (`wei2go.all_preds.tsv`, thresholded `wei2go.tsv` at `TS >= min_total_score` default `500.0`, and `raw_scores.npz`) and `[0, 1]`-rescaled `ProteinTermMatrix` predictions (`TS / max_TS` in `predictions.npz`, plus ancestor-max-propagated `propagated_predictions.npz`) are written.

---

## Comparison between paper equations and upstream `wei2go.py` reference script

Inspecting the author's reference code at [`https://gitlab.com/mreijnders/Wei2GO/-/blob/master/wei2go.py`](https://gitlab.com/mreijnders/Wei2GO/-/blob/master/wei2go.py) and `scripts/*.py` revealed five concrete divergences between the published paper equations and the repository script:

| Step | Published paper (Reijnders 2022, Eqs. 1–7) | Upstream `wei2go.py` script | `deepgolab.wei2go` default (`implementation: paper`) |
|---|---|---|---|
| HMMScan E-value clamping | Eq. (1): $-\log_{10}(E_j)$ for $E_j \le 1$ | Line 183 writes `if evalue < 1e250: evalue = 2.225074e-308` (missing minus sign in exponent), clamping *every* Pfam hit with $E \le 1$ to weight `307.65` | Clamps only $E_j \le 2.225074 \times 10^{-308}$, preserving actual HMMER E-values |
| Pfam `log2(P)` multiplier | Eq. (2) states the $\log_2(P)$ multiplier applies to non-IEA *UniProtKB* annotations | `merge_annotations` (lines 219, 240, 255) also multiplies all `hmmscan` weights by `log2(iea_count / nonIEA_count)` | Follows Eq. (1)–(2) (`pfam_non_iea_multiplier: false`); configurable to `true` |
| Child-to-parent weight propagation | *"all weights associated to child terms of a GO term are added to its weight"* | Line 397 passes `parents_dict` as `children_dict` to `get_go_weight_dict`; line 282 adds `prot_to_go_dict[prot][go_term][0]` (the child's own weight) back to `go_term` instead of its ancestor, never emits unhit ancestors, and line 378 uses unpropagated `w0` in `TS` | Sums $w_0(v, c)$ properly over all descendants $c$ to every ancestor $i$, and uses $W(v, i)$ in Eq. (7) |
| Ontology relations in children table | Paper Methods: *"using the `is_a` and `part_of` relationships"* | `scripts/getGoParents.py` parses `is_a` and `part_of`, whereas `scripts/getGoChildren.py` line 16 parses `is_a` and `has_part` | Uses `is_a` and `part_of` consistently in both directions via `Ontology` |
| Lin semantic similarity (Eq. 5) & `GS` | Eq. (4)–(5): sum over all $j \in \mathrm{annotations}(v)$ using MICA $k$: $2\,\mathrm{IC}(k)/(\mathrm{IC}(i)+\mathrm{IC}(j)) \in [0, 1]$ | `get_group_scores` compares only `(term, ancestor)` pairs and `get_semantic_similarity` uses `max(IC(term), IC(ancestor))` instead of `IC(ancestor)`, yielding values $\ge 1.0$ so every ancestor passes $\ge 0.7$ | Exact MICA Lin similarity in $[0, 1]$ across all active annotations $j \in A^+(v)$ |
| `hmmscan --tblout` Pfam ID column | Pfam accession mapped through `pfam2go` | Line 180 reads `ssline[0]` (target *name*, e.g. `7tm_1` in standard `Pfam-A.hmm`), missing `PF00001.21` in `ssline[1]` unless `Pfam-A.hmm` `NAME` records were rewritten | Resolves both `fields[1]` (stripping `.version`) and `fields[0]` against `pfam2go` |

For auditing and regression testing, setting `implementation: reference_script` in `config` reproduces upstream `wei2go.py`'s exact scoring quirks on the same inputs.

---

## Required preprocessing and input files

Prepare `INPUT_DIR` containing `go.obo`, reference GOA annotations, and at least one of DIAMOND/BLAST sequence hits or HMMScan Pfam domain hits:

| File in `INPUT_DIR` | Required | Supported formats |
|---|---|---|
| `go.obo` (or `go-basic.obo`, `data/go.obo`) | Yes | Standard OBO ontology release |
| `annotations.parquet` / `annotations.gaf(.gz)` / `annotations.tsv`, OR `goaUniprot_IEA.tab` + `goaUniprot_noIEA.tab` | Yes | DeepGO Lab `AnnotationSet`, GAF 2.0–2.2, TSV (`protein\tterm\tevidence`), or native Wei2GO split tab files |
| `diamond.tab` / `hits.tsv` / `hits.parquet` | At least one of DIAMOND or HMMScan | DIAMOND/BLAST `--outfmt 6`, headered TSV with `evalue`, or `HitTable` Parquet |
| `hmmscan.tbl` (or `pfam_hits.tsv`) + `pfam2go` | Optional (standard in Wei2GO) | `hmmscan --tblout` output against `Pfam-A.hmm` (or `query\tpfam\tevalue` TSV) plus `pfam2go` mapping file |
| `goCounts.tab` | Optional | Precomputed direct GO counts table (`term\tcount`) |
| `queries.txt` or `queries.fasta` | Optional | Explicit query protein list (retains hitless queries as zero rows) |
| `truth.npz` or `truth.tsv` | Optional | Optional ground-truth labels for evaluation |

Standard preprocessing commands matching Reijnders (2022):

```bash
diamond makedb --in uniprot_kb.fasta -d "$INPUT_DIR/uniprot_kb"
diamond blastp -d "$INPUT_DIR/uniprot_kb.dmnd" -q queries.fasta --outfmt 6 --out "$INPUT_DIR/diamond.tab"

hmmpress Pfam-A.hmm
hmmscan --tblout "$INPUT_DIR/hmmscan.tbl" -o /dev/null Pfam-A.hmm queries.fasta
```

Invoke via CLI (once wired centrally) or Python:

```bash
deepgolab method recipes/methods/wei2go.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

---

## Output files (written to `<OUTPUT_PARENT>/<aspect>/`)

All `.npz` outputs are pickle-free (`np.load(..., allow_pickle=False)`):

* `wei2go.tsv`: Filtered predictions (`Protein\tGO term\tScore`) with `TS >= min_total_score` (default `500.0`).
* `wei2go.all_preds.tsv`: All positive non-root predictions sorted by descending `TS`.
* `raw_scores.npz`: Pickle-free CSR arrays (`proteins`, `terms`, `indptr`, `indices`, `shape`, `w0_data`, `w_data`, `inc_data`, `gs_data`, `ts_data`, `ic`, `ontology`).
* `predictions.npz`: `ProteinTermMatrix` (`kind="scores"`) with Total Scores rescaled linearly to `[0, 1]` (`TS / max_TS`).
* `propagated_predictions.npz`: `ProteinTermMatrix` (`kind="scores"`) after `ontology.propagate(..., mode="max")`.
* `summary.json`: Evidence ratio $P$ and $\log_2(P)$, hit/domain counts, prediction counts, limitations, and optional evaluation metrics.

---

## Runnable deterministic example

```bash
.venv/bin/python - <<'PY'
import os
import tempfile
from pathlib import Path
import numpy as np
import yaml
from deepgolab import wei2go
from deepgolab.types import ProteinTermMatrix

base_tmp = os.environ.get("TMPDIR")
with tempfile.TemporaryDirectory(dir=base_tmp) as tmp:
    root = Path(tmp) / "input"
    out = Path(tmp) / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    (root / "go.obo").write_text(
        "format-version: 1.2\n"
        "data-version: releases/2026-01-01\n\n"
        "[Term]\nid: GO:0003674\nname: molecular_function\nnamespace: molecular_function\n\n"
        "[Term]\nid: GO:0000001\nname: catalytic_activity\nnamespace: molecular_function\nis_a: GO:0003674\n\n"
        "[Term]\nid: GO:0000002\nname: kinase_activity\nnamespace: molecular_function\nis_a: GO:0000001\n\n"
        "[Term]\nid: GO:0000003\nname: ligase_activity\nnamespace: molecular_function\nis_a: GO:0000001\n"
    )
    # 4 IEA rows and 1 IDA row -> P = 4.0 -> log2(P) = 2.0
    (root / "annotations.tsv").write_text(
        "protein\tterm\tevidence\n"
        "U1\tGO:0000002\tIDA\n"
        "U2\tGO:0000003\tIEA\n"
        "U3\tGO:0000001\tIEA\n"
        "U4\tGO:0000001\tIEA\n"
        "U4\tGO:0003674\tIEA\n"
    )
    (root / "pfam2go").write_text(
        "!pfam2go\n"
        "Pfam:PF00001 Ligase domain > GO:ligase_activity ; GO:0000003\n"
    )
    (root / "diamond.tab").write_text(
        "Q1\tsp|U1|KIN_X\t80.0\t120\t20\t0\t1\t120\t1\t120\t1e-10\t200.0\n"
    )
    (root / "hmmscan.tbl").write_text(
        "# target name accession query name accession E-value score bias\n"
        "Ligase_dom PF00001.21 Q1 - 1e-5 55.0 0.0\n"
    )

    recipe = yaml.safe_load(Path("recipes/methods/wei2go.yaml").read_text())
    summary = wei2go.run(root, out, "mf", recipe["params"])
    raw = np.load(out / "raw_scores.npz", allow_pickle=False)
    preds = ProteinTermMatrix.load(out / "predictions")
    print("Evidence weighting:", summary["evidence_weighting"])
    print("Terms & TS:", list(zip(raw["terms"][raw["indices"]].tolist(), raw["ts_data"].round(6).tolist())))
    print("Normalized [0, 1] scores:", list(preds.triples()))
PY
```

---

## Shortcomings relative to paper

1. **Historical databases not bundled**: Reijnders (2022) evaluated on a custom 4,067-protein time split (GOA 2018-01-01 to 2020-06-01, Table 3) and CAFA3 (Table 4) using UniProtKB 2016-11, Pfam-A release 30, GOA release 161, `go.obo` 2016-12-02, and `interpro2go` 2016-10-31. Those multi-gigabyte sequence/HMM databases are not bundled in this repository, and the CAFA3/DeepGOZero hit tables currently cached on disk in DeepGO Lab omit E-values (`cafa3_deepgoplus` and `deepgozero_swissprot` store bit-scores without E-values or Pfam `hmmscan` outputs). Consequently, **no benchmark match to Tables 2–4 of Reijnders (2022) is claimed here**.
2. **Paper vs script ambiguity**: Because the published performance tables in Reijnders (2022) were generated with upstream `wei2go.py`, those published numbers reflect the upstream script's implementation quirks documented above (notably the `1e250` HMMScan E-value clamp and ancestor weight bug), whereas `recipes/methods/wei2go.yaml` defaults to `implementation: paper` (faithful Eqs. 1–7). Both modes are implemented so users can evaluate either.
3. **Uncalibrated Total Score scale**: Wei2GO's raw Total Score $\mathrm{TS}(v, i)$ is unbounded ($[0, \infty)$) and depends on database size, hit count, and alignment depth; transforming to $[0, 1]$ by batch maximum (`TS / max_TS`, following the paper's evaluation section) preserves global ranking within an evaluation batch but is not a calibrated probability for single-sequence queries.
