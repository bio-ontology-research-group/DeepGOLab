# Blast2GO (Conesa et al. 2005; Götz et al. 2008)

[Benchmark results, limitations and commands](../archive-benchmarks.md#deepec-and-blast2go)

## Sources and citations

* **Original application note**: Conesa A, Götz S, García-Gómez JM, Terol J, Talón M, Robles M (2005). "Blast2GO: a universal tool for annotation, visualization and analysis in functional genomics research." *Bioinformatics* 21(18):3674–3676. DOI: [`10.1093/bioinformatics/bti610`](https://doi.org/10.1093/bioinformatics/bti610).
* **Analytical annotation rule, parameter styles and evidence weights**: Götz S, García-Gómez JM, Terol J, Williams TD, Nagaraj SH, Nueda MJ, Robles M, Talón M, Dopazo J, Conesa A (2008). "High-throughput functional annotation and data mining with the Blast2GO suite." *Nucleic Acids Research* 36(10):3420–3435. DOI: [`10.1093/nar/gkn176`](https://doi.org/10.1093/nar/gkn176) ([PMC2425479](https://pmc.ncbi.nlm.nih.gov/articles/PMC2425479/)).
* **Workflow, HSP filters and InterPro/Annex merging**: Conesa A, Götz S (2008). "Blast2GO: A comprehensive suite for functional analysis in plant genomics." *International Journal of Plant Genomics* 2008:619832. DOI: [`10.1155/2008/619832`](https://doi.org/10.1155/2008/619832) ([PMC2375974](https://pmc.ncbi.nlm.nih.gov/articles/PMC2375974/)).
* **Upstream software**: Originally distributed as a closed-source Java Web Start desktop application (`http://www.blast2go.de`, later commercialised within BioBam OmicsBox at [`https://www.biobam.com/omicsbox/`](https://www.biobam.com/omicsbox/)). Because no open-source reference repository was published by the authors, `python/deepgolab/blast2go.py` is an independent clean-room implementation from the published equations and parameter tables above.

Recipe: `recipes/methods/blast2go.yaml`. Module: `python/deepgolab/blast2go.py`.

---

## Algorithm implemented

For a requested Gene Ontology aspect (`mf`, `bp`, or `cc`), `deepgolab.blast2go` executes the four deterministic stages of the Blast2GO annotation pipeline over the within-aspect GO subgraph (`is_a` and `part_of` relations):

1. **BLAST / DIAMOND hit filtering**:
   * Drop self-hits when `exclude_self: true`.
   * Filter alignments to `evalue <= evalue_cutoff` (default `1.0e-6`, Table 2 `Default (GOw:5)` of Götz et al. 2008).
   * Filter alignments to `length >= min_hsp_length` (default `33` residues, Conesa & Götz 2008) when alignment length is present.
   * Filter alignments to `tcov >= hsp_hit_coverage` (`%hit` target-coverage filter, default `0.0`).
   * Collapse multiple HSPs per `(query, target)` pair to the highest similarity and lowest E-value, then retain up to `max_hits` (default `20`) homologues per query ordered by ascending E-value and descending bit-score.
   * Sequence similarity `sim(q, h)` in `[0, 100]` uses BLAST percentage positive matches (`ppos`) when available in the hit table, falling back to percentage sequence identity (`pident`).

2. **GO mapping and evidence-code weighting**:
   * Reference annotations with `NOT` qualifiers are excluded and term IDs (including `alt_id`) are resolved against the target `go.obo` release; obsolete terms are dropped.
   * Each annotation carries an evidence-code weight `ECw(ec)` from Table 3 of Götz et al. (2008): experimental codes (`EXP`, `IDA`, `IMP`, `IGI`, `IPI`, `IEP`, plus high-throughput `HTP`, `HDA`, `HMP`, `HGI`, `HEP`) = `1.0`; curated/author/similarity codes (`TAS`, `NAS`, `IC`, `ISS`, `RCA`, `ISO`, `ISA`, `ISM`, `IGC`, `IBA`, `IBD`, `IKR`, `IRD`) = `0.9`; electronic (`IEA`) = `0.7`; `ND` / `NR` = `0.5`. Annotations whose weight is set to `0` (such as `IEA`/`ND`/`NR` in the `strict` and `manual_*` styles of Table 2) do not enter the candidate pool `C(q)`.

3. **Blast2GO Annotation Rule (`AS = DT + AT`) and `mostSpecificGO` selection**:
   * Every candidate term `g in C(q)` and its within-aspect ancestors form the candidate sub-DAG `G(q)` (excluding the aspect root when `exclude_root: true`).
   * For each node `t in G(q)` unifying `D(t) = descendants(t, reflexive=True) ∩ C(q)`:
     $$\mathrm{DT}(q, t) = \max_{g \in D(t)} \max_{(h, g, ec)} \bigl(\mathrm{sim}(q, h) \cdot \mathrm{ECw}(ec)\bigr)$$
     $$\mathrm{AT}(q, t) = \max\bigl(|D(t)| - 1, 0\bigr) \cdot \mathrm{GOw}$$
     $$\mathrm{AS}(q, t) = \mathrm{DT}(q, t) + \mathrm{AT}(q, t)$$
     with default `go_weight = 5.0` and `annotation_cutoff = 55.0`.
   * Among nodes `P(q) = {t in G(q) : AS(q, t) >= annotation_cutoff}`, only the lowest / most specific nodes per branch are retained (`mostSpecificGO`): a node `t in P(q)` is dropped whenever any strict descendant of `t` also belongs to `P(q)`.

4. **Optional InterPro / domain merging, Annex augmentation, and True-Path Validation**:
   * Precomputed InterProScan / Pfam domain matches mapped via `interpro2go` or `pfam2go` (or direct `domain_go.tsv`) are merged with the BLAST-selected terms and pruned by true-path coherency (`prune_to_most_specific`), tracking confirmed BLAST terms and general terms replaced by more specific domain child terms (matching Fig. 9 of Conesa & Götz 2008).
   * If an `annex.tsv` second-layer table (`source_term\ttarget_term`, e.g. MF `involved_in` BP or `acting_in` CC) is present and `use_annex: true`, implied terms are added and true-path pruned again.

---

## Required preprocessing and input files

Blast2GO does not run raw sequence alignment or remote EBI web services inside `run()`. Prepare a directory `INPUT_DIR` containing:

| File in `INPUT_DIR` | Required | Supported formats / columns |
|---|---|---|
| `go.obo` (or `go-basic.obo`) | Yes | Standard OBO ontology release |
| `annotations.parquet` or `annotations.gaf(.gz)` or `annotations.tsv` | Yes | DeepGO Lab `AnnotationSet` Parquet, GAF 2.0–2.2, GPAD, or TSV (`protein\tterm\tevidence[\tqualifier]`) |
| `hits.parquet` or `hits.tsv` (or `<aspect>-hits.tsv` / `blast.tsv`) | Yes | `HitTable` Parquet, headered TSV (`query`, `target`, `pident` or `ppos`, `length`, `evalue`, `bitscore`, optional `tcov`), or 12-column BLAST/DIAMOND `--outfmt 6` (`qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore [ppos]`) |
| `queries.txt` or `queries.fasta` | Optional | Preserves query order and hitless queries as empty rows in output matrices |
| `domain_hits.tsv` / `interpro.tsv` / `hmmscan.tbl` + `interpro2go` / `pfam2go` (or `domain_go.tsv`) | Optional | Precomputed InterProScan TSV, HMMER `--tblout`, or `protein\tsignature` TSV plus mapping file |
| `annex.tsv` | Optional | Two-column `source_go\ttarget_go` Annex relations |
| `truth.npz` or `truth.tsv` | Optional | Ground-truth `ProteinTermMatrix` (`kind="labels"`) or `protein\tterm` TSV for optional evaluation |

Example preprocessing with BLAST+ (including `ppos` and target length so `% positives` and `%hit` coverage are exact):

```bash
makeblastdb -in reference.fasta -dbtype prot -out "$INPUT_DIR/refdb"
blastp -query queries.fasta -db "$INPUT_DIR/refdb" -evalue 1e-3 -max_target_seqs 50 \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore ppos slen" \
  | awk 'BEGIN{OFS="\t"; print "query","target","pident","length","sstart","send","evalue","bitscore","ppos","tlen"}
         {print $1,$2,$3,$4,$9,$10,$11,$12,$13,$14}' > "$INPUT_DIR/hits.tsv"
```

Invoke via CLI (once wired centrally) or directly via Python:

```bash
deepgolab method recipes/methods/blast2go.yaml run --root "$INPUT_DIR" --out "$OUTPUT_PARENT" --aspect mf
```

---

## Output files (written to `<OUTPUT_PARENT>/<aspect>/`)

All `.npz` outputs are written without Python pickles and load cleanly with `np.load(..., allow_pickle=False)`.

* `annotations.tsv`: Tab-separated assigned leaf terms (`protein`, `term`, `annotation_score`, `direct_term`, `abstraction_term`, `source` in `{blast, domain, blast+domain, annex}`).
* `raw_scores.npz`: Pickle-free CSR arrays (`proteins`, `terms`, `indptr`, `indices`, `shape`, `as_data`, `dt_data`, `at_data`, `selected`, `ontology`) over the aspect `TermSpace`.
* `leaf_annotations.npz`: `ProteinTermMatrix` (`kind="labels"`) containing the non-redundant `mostSpecificGO` binary calls.
* `propagated_annotations.npz`: `ProteinTermMatrix` (`kind="labels"`) closed upwards along `is_a` and `part_of`.
* `predictions.npz`: `ProteinTermMatrix` (`kind="scores"`, values in `[0, 1]`) propagated upwards for `cafa_eval` / `deepgo_eval`.
* `summary.json`: Input counts, filter cascade, domain/Annex merge counts, active limitations, and optional evaluation scores.

---

## Runnable deterministic example

```bash
.venv/bin/python - <<'PY'
import os
import tempfile
from pathlib import Path
import numpy as np
import yaml
from deepgolab import blast2go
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
        "[Term]\nid: GO:0000001\nname: parent_activity\nnamespace: molecular_function\nis_a: GO:0003674\n\n"
        "[Term]\nid: GO:0000002\nname: child_a\nnamespace: molecular_function\nis_a: GO:0000001\n\n"
        "[Term]\nid: GO:0000003\nname: child_b\nnamespace: molecular_function\nis_a: GO:0000001\n"
    )
    (root / "annotations.tsv").write_text(
        "protein\tterm\tevidence\n"
        "T1\tGO:0000002\tIEA\n"
        "T2\tGO:0000003\tIEA\n"
    )
    # Q1 hits T1 (75 * 0.7 = 52.5 < 55) and T2 (74 * 0.7 = 51.8 < 55); parent GO:0000001 abstracts to 52.5 + 5 = 57.5 >= 55.
    (root / "hits.tsv").write_text(
        "query\ttarget\tpident\tlength\tevalue\tbitscore\n"
        "Q1\tT1\t75.0\t100\t1e-20\t120.0\n"
        "Q1\tT2\t74.0\t90\t1e-18\t110.0\n"
    )

    recipe = yaml.safe_load(Path("recipes/methods/blast2go.yaml").read_text())
    summary = blast2go.run(root, out, "mf", recipe["params"])
    raw = np.load(out / "raw_scores.npz", allow_pickle=False)
    leaves = ProteinTermMatrix.load(out / "leaf_annotations")
    print("Selected leaf triples:", list(leaves.triples()))
    print("Raw candidate AS:", raw["as_data"].tolist())
    print("Summary output counts:", summary["output_counts"])
PY
```

---

## Comparison with paper and shortcomings

1. **Closed-source reference implementation**: Original Blast2GO (Conesa et al. 2005; Götz et al. 2008) was shipped as a proprietary Java Web Start desktop application without open-source code. One edge-case ambiguity exists in the prose describing the abstraction term $\mathrm{AT}(t) = (\#\mathrm{GO} - 1) \cdot \mathrm{GOw}$ when parent node $t$ is not itself directly annotated in the GAF:
   * By default (`abstraction_count: unified_minus_one`), we use $\max(|D(t)| - 1, 0) \cdot \mathrm{GOw}$ where $D(t) = \mathrm{descendants}(t, \text{reflexive}=\text{True}) \cap C(q)$, so a single candidate child term yields $\mathrm{AT} = 0$ (matching the paper's requirement that abstraction applies only *"when several child terms are present in the GO candidate collection"*), and two unified candidate terms yield $1 \cdot \mathrm{GOw}$.
   * Alternative interpretations (`strict_descendants`: $|D_{\text{strict}}(t)| \cdot \mathrm{GOw}$, and `subdag_nodes`: $|\mathrm{strict\_descendants}(t) \cap G(q)| \cdot \mathrm{GOw}$) are exposed as explicit configuration options.
2. **BLAST positive similarity (`ppos`) vs sequence identity (`pident`)**: Blast2GO originally parses BLAST XML `<Hsp_positive>` (BLOSUM positive substitutions `%`). Standard 12-column BLAST/DIAMOND `--outfmt 6` tables omit `ppos` unless explicitly requested; when `ppos` is absent, `deepgolab.blast2go` falls back to `pident` and records `"similarity_uses_pident_not_blast_positives"` in `summary["limitations"]`. Because `% identity <= % positives`, using `pident` with the default `annotation_cutoff: 55.0` is slightly more conservative than BLAST XML positives.
3. **Database mapping layer**: Blast2GO's original 2005–2008 MySQL database (`go_200801-assocdb`) bridged NCBI `nr` GI/RefSeq accessions through `gene2accession`, `gene_info`, and PIR `NREF2ids.dat`. Here, users supply pre-mapped target accessions matching the reference GAF/`AnnotationSet` (standard UniProt `sp|ACC|NAME` pipes are stripped automatically).
4. **Interactive / GUI components omitted**: Interactive manual curation, DAG node-coloring charts, GOSlim projection, and Fisher enrichment GUI modules are outside the automated prediction scope.
5. **No benchmark match claimed**: Conesa et al. (2005) reported no quantitative CAFA-style benchmark numbers in its abstract, and Götz et al. (2008) evaluated human-curation concordance and coverage on seven 2007 plant/EST datasets against NCBI `nr` (Aug 2007) and GO DB (Jan 2008), which are no longer distributed in their original form. No benchmark reproduction is claimed here without running on an actual benchmark dataset.
