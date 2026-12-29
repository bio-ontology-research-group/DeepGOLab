# InterPro2GO (Burge et al. 2012)

The [Swiss-Prot check](../precomputed-methods.md#interpro2go) covers all 16,125 held-out branch rows using the archived mapping.

## Sources and primary links

* **Primary methodology paper**: Burge S, Kelly E, Lonsdale D, Mutowo-Muellenet P, McAnulla C, Mitchell A, Sangrador-Vegas A, Yong S-Y, Mulder N, Hunter S (2012). "Manual GO annotation of predictive protein signatures: the InterPro approach to GO curation." *Database (Oxford)* 2012:bar068. DOI: [`10.1093/database/bar068`](https://doi.org/10.1093/database/bar068) ([PMC3308169](https://pmc.ncbi.nlm.nih.gov/articles/PMC3308169/), PMID: [22434833](https://pubmed.ncbi.nlm.nih.gov/22434833/)).
* **InterPro resource**: [`https://www.ebi.ac.uk/interpro/`](https://www.ebi.ac.uk/interpro/)
* **Official `interpro2go` mapping files**:
  * Current GO Consortium mirror: [`https://current.geneontology.org/ontology/external2go/interpro2go`](https://current.geneontology.org/ontology/external2go/interpro2go)
  * EBI GOA external2go archive: [`https://ftp.ebi.ac.uk/pub/databases/GO/goa/external2go/interpro2go`](https://ftp.ebi.ac.uk/pub/databases/GO/goa/external2go/interpro2go)
  * Dated InterPro release archives (containing release-specific `interpro2go`): [`https://ftp.ebi.ac.uk/pub/databases/interpro/releases/`](https://ftp.ebi.ac.uk/pub/databases/interpro/releases/)
* **InterProScan software**: Jones P et al. (2014) *Bioinformatics* 30(9):1236–1240, [`https://github.com/ebi-pf-team/interproscan`](https://github.com/ebi-pf-team/interproscan).

Recipe: `recipes/methods/interpro2go.yaml`. Module: `python/deepgolab/interpro2go.py`.

**No benchmark reproduction claim is made**: Burge et al. (2012) defines the InterPro manual GO curation protocol and reports release coverage statistics (Table 1, InterPro v34.0: 10,721 / 22,245 entries mapped to 3,568 unique GO terms) rather than CAFA/Fmax prediction benchmarks. No fabricated metrics or publication-match numbers are claimed here.

---

## Algorithm implemented

Following Burge et al. (2012), InterPro curators manually assign Gene Ontology (GO) terms **to InterPro entries (`IPR######`), not to individual sequences**, requiring experimental support applicable to at least 95% of reviewed UniProtKB/Swiss-Prot proteins matched by the entry and assigning domain-level GO terms strictly from experimental evidence for the individual domain rather than co-occurring whole-family functions. Any queried sequence matching one or more GO-annotated InterPro signatures via InterProScan inherits the union of those entries' GO annotations with electronic evidence (`IEA`).

For a requested GO aspect (`mf`, `bp`, or `cc`), `deepgolab.interpro2go.run(root, out, aspect, config)` executes four deterministic stages:

1. **Release-locked ontology graph construction (`go.obo`)**:
   * Parses `[Term]` stanzas, recording `data-version`, SHA-256 digest, `alt_id` synonyms, `is_obsolete` flags, and `replaced_by` pointers.
   * Extracts the within-namespace subgraph (`molecular_function`, `biological_process`, or `cellular_component`) along configured transitive relations (default `["is_a", "part_of"]`), verifies DAG acyclicity, and precomputes full within-aspect ancestor sets. Cross-namespace `part_of` links are never traversed, preserving Burge et al.'s separation between domain molecular functions and whole-protein biological processes.

2. **Dated `interpro2go` mapping resolution (`mapping_mode: official`)**:
   * Parses official external2go lines (`InterPro:IPR###### <name> > GO:<term_name> ; GO:#######`) plus `!version:` and `!date:` provenance headers.
   * Resolves every mapped GO ID against the supplied `go.obo`: `alt_id` synonyms map to their primary GO ID; obsolete terms follow `obsolete_policy` (`drop` by default, `replaced_by` to lift unambiguous replacements, or `error` for strict date-sync enforcement); terms belonging to the other two GO aspects are filtered out.

3. **InterProScan hit parsing and signature union (`{aspect}_hits.tsv`)**:
   * Maps each query protein in `{aspect}_inputs.npz["ids"]` to its deduplicated set of matched `IPR######` accessions from headerless `{aspect}_hits.tsv` (supporting both 2-column/multi-IPR `accession<TAB>IPR...` tables and raw headerless 11-to-15-column InterProScan 5 `.tsv` outputs).
   * Embedded GO columns in raw InterProScan TSV files (column 14) are **intentionally ignored** so that transferred annotations reflect only the user-supplied dated `interpro2go` and `go.obo` files without temporal leakage from the InterProScan installation date.
   * All query proteins in `ids`—including proteins completely absent from `{aspect}_hits.tsv` or matching only unintegrated/unmapped InterPro entries—are preserved in exact input order with all-zero score rows (`0.0`).

4. **Optional GO True-Path ancestor propagation and target vocabulary projection**:
   * Direct transferred terms are accumulated over the **entire** within-aspect `go.obo` DAG first, closed upwards along `relations` when `propagate_ancestors: true` (default), and only then projected onto `{aspect}_inputs.npz["terms"]`. Consequently, a specific leaf term in `interpro2go` (e.g. `IPR011908 -> GO:0008920` in Fig. 2 of Burge et al. 2012) that is absent from a frequency-filtered benchmark `terms` vocabulary still accurately propagates `1.0` to its in-vocabulary ancestor (`GO:0016757`).
   * An optional `mapping_mode: empirical` mode (`P(term | IPR)` estimated from `{aspect}_train_inputs.npz` + `{aspect}_train_hits.tsv` with `combine` in `{max, mean, noisy_or}`) is also available and strictly blocked whenever `PROTFUNC_NO_TRAIN` is set.

---

## Input and output feature schemas (`allow_pickle=False`)

All NPZ files are read and written strictly with `allow_pickle=False` (Unicode string `<U...` and numeric arrays only; Python `object` / pickled arrays are rejected).

### Input directory (`root`)

| File in `root` | Required | Exact schema / format |
|---|---|---|
| `{aspect}_inputs.npz` | Yes | Pickle-free NPZ containing:<br>• `ids`: `1D str` `(N,)` (`N >= 1`), unique non-empty protein accessions defining exact output row order.<br>• `terms`: `1D str` `(T,)` (`T >= 1`), unique `GO:\d{7}` identifiers belonging to `aspect` in `go.obo`.<br>• `labels` *(optional)*: `2D` binary `{0, 1}` array `(N, T)` (`uint8`/`int`/`bool`/`float`, or sparse CSR `labels_data`, `labels_indices`, `labels_indptr`). |
| `{aspect}_hits.tsv` (or `.tsv.gz`) | Yes | **Headerless** tab-separated UTF-8 text (empty file allowed when 0 proteins have hits). Supported row layouts:<br>• Standard: `accession<TAB>IPR######` (one hit per line, `;` / `|` / `,`-delimited `IPR######` tokens in col 2, optional `InterPro:` prefix, `accession<TAB>IPR######<TAB>IPR######...`, or `-` for no-IPR row).<br>• Scored compact: `accession<TAB>IPR######<TAB>evalue` (3 cols) or `accession<TAB>IPR######<TAB>start<TAB>end<TAB>evalue` (5 cols).<br>• Full headerless 11–15 col InterProScan 5 `.tsv` (status `T` in col 10, `IPR######` or `-` in col 12; col 14 embedded GO terms ignored). |
| `interpro2go` (or `interpro2go.txt`, `.gz`) | Yes (`official`) | Official EBI/GO external2go text: `!` header/comment lines (`!version:`, `!date:`) and mapping lines `InterPro:IPR###### <entry_name> > GO:<term_name> ; GO:#######`. |
| `go.obo` (or `go-basic.obo`, `.gz`) | Yes | Dated Gene Ontology OBO 1.2 release matching the evaluation snapshot. |

### Output directory (`out`, already-created `<OUTPUT_PARENT>/<aspect>/` subfolder)

| File in `out` | Schema |
|---|---|
| `predictions.npz` | Pickle-free compressed NPZ (`allow_pickle=False`):<br>• `ids`: `1D <U...` `(N,)` identical to `{aspect}_inputs.npz["ids"]` (all test proteins, including hitless).<br>• `terms`: `1D <U...` `(T,)` identical to `{aspect}_inputs.npz["terms"]`.<br>• `scores`: `2D float32` `(N, T)` in `[0.0, 1.0]` (`{0.0, 1.0}` for `mapping_mode: official`).<br>• `truth` *(present iff `labels` was provided in `{aspect}_inputs.npz`)*: `2D uint8` `(N, T)` in `{0, 1}`. |
| `summary.json` | JSON-safe run report (also returned by `run()`): parameters, SHA-256 digests, ontology release ID, `interpro2go` version/date headers, hit/mapping/propagation counts, optional `evaluation` metrics, hardware/timing metadata, and `limitations`. |

---

## Runnable deterministic example (`$TMPDIR` only)

```bash
.venv/bin/python - <<'PY'
import os
import tempfile
from pathlib import Path
import numpy as np
import yaml
from deepgolab import interpro2go

tmpdir = os.environ["TMPDIR"]
with tempfile.TemporaryDirectory(dir=tmpdir) as tmp:
    root = Path(tmp) / "root"
    out = Path(tmp) / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    (root / "go.obo").write_text(
        "format-version: 1.2\n"
        "data-version: releases/2012-01-18\n\n"
        "[Term]\nid: GO:0003674\nname: molecular_function\nnamespace: molecular_function\n\n"
        "[Term]\nid: GO:0005488\nname: binding\nnamespace: molecular_function\nis_a: GO:0003674\n\n"
        "[Term]\nid: GO:0003677\nname: DNA binding\nnamespace: molecular_function\nis_a: GO:0005488\n",
        encoding="utf-8",
    )
    (root / "interpro2go").write_text(
        "!interpro2go\n!date: 2012/01/18\n"
        "InterPro:IPR011615 p53 DNA-binding domain > GO:DNA binding ; GO:0003677\n",
        encoding="utf-8",
    )
    # P04637 has a domain hit; Q99999 has no hits at all.
    (root / "mf_hits.tsv").write_text("P04637\tIPR011615\n", encoding="utf-8")
    np.savez_compressed(
        root / "mf_inputs.npz",
        ids=np.array(["P04637", "Q99999"], dtype=str),
        terms=np.array(["GO:0003674", "GO:0005488", "GO:0003677"], dtype=str),
    )

    params = yaml.safe_load(Path("recipes/methods/interpro2go.yaml").read_text())["params"]
    summary = interpro2go.run(root, out, "mf", params)
    with np.load(out / "predictions.npz", allow_pickle=False) as pred:
        print("ids:", pred["ids"].tolist())
        print("scores:\n", pred["scores"])
        print("counts:", summary["counts"]["test_proteins_with_target_predictions"])
PY
```

---

## Limitations

1. **Binary entry-level scores without sequence-specific confidence calibration**: Because InterPro2GO curates GO terms at the InterPro entry level under a $\ge 95\%$ reviewed-sequence rule (`IEA` evidence; Burge et al. 2012), official transfer emits binary `{0.0, 1.0}` indicators rather than calibrated per-residue or E-value probabilities; threshold sweeps (`Fmax`) therefore evaluate a single non-trivial operating point.
2. **Incomplete signature and GO coverage**: Proteins lacking InterProScan hits, or matching only unintegrated member-database signatures or unmapped InterPro entries (e.g. conserved sites without standalone functional evidence—53.8% of entries in InterPro v34.0, Table 1 of Burge et al. 2012), receive all-zero predictions. Furthermore, wide/diverse protein families can only be curated to general ancestor GO terms that hold across $\ge 95\%$ of family members.
3. **Post-hoc UniProtKB-GOA `NOT` qualifiers and species-level taxonomic filtering**: In the EBI production pipeline, rare false-positive signature matches on individual sequences are flagged post-hoc via `NOT` qualifiers in UniProtKB-GOA, and GO Consortium `only_in` / `never_in` taxon constraints are audited at release time. Because `{aspect}_inputs.npz` carries protein IDs without NCBI Taxonomy IDs or GOA exception tables, post-hoc per-protein `NOT` overrides and taxon filters are not applied at inference time unless already reflected in the dated `interpro2go` mapping.
4. **Strict dependence on release alignment**: High-fidelity retrospective evaluation requires pairing an `interpro2go` file, InterProScan member-database release, and `go.obo` from the same historical cutoff date; mismatched dates can introduce obsolete or unmapped GO IDs (tracked explicitly in `summary["counts"]` and controllable via `obsolete_policy`).
