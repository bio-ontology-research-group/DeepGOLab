# Benchmark Release Sources (`deepgolab.bench.sources`)

`deepgolab.bench.sources` loads a single benchmark release (sequences, direct positive functional
annotations, NCBI taxonomy identifiers, and SHA-256 provenance) from local files resolved relative
to a base directory. It performs **no network I/O** and **no ontology handling** (no `.obo` parsing,
`alt_id` remapping, obsolescence pruning, or ancestor propagation); ontology operations belong to
downstream benchmark modules.

## Public API

```python
from pathlib import Path
from deepgolab.bench.sources import read_release

release_data = read_release(spec: dict, base: Path) -> dict
```

### Return Contract

`read_release(spec, base)` returns a `dict` with five keys:

| Key | Type | Description |
|---|---|---|
| `release` | `str` | Release identifier from `spec["release"]`. |
| `sequences` | `dict[str, str]` | Primary protein ID $\to$ non-empty uppercase amino acid sequence. |
| `annotations` | `dict[str, set[str]]` | Annotated protein ID $\to$ non-empty `set[str]` of **direct positive** term IDs. Unannotated proteins are omitted from `annotations` (still present in `sequences`). |
| `taxa` | `dict[str, int]` | Protein ID $\to$ positive integer NCBI TaxID (`>= 1`) for entries with known taxonomy. |
| `meta` | `dict[str, Any]` | Strictly JSON-serializable provenance dictionary including per-file `sha256` digests, byte sizes, active source roles, policy identifiers, and filtering audit counts. |

Also exported:

* `ReleaseSpec`: Pydantic v2 strict configuration schema (`extra="forbid"`).
* `ASPECT_TO_LETTER`: `{"mf": "F", "bp": "P", "cc": "C"}`.

---

## Configuration Schema (`spec`)

Unknown keys, wrong value types, network URIs (`http://`, `https://`, `ftp://`, `s3://`, `file://`),
absolute paths, and `..` path traversal escaping `base` are rejected with `ValueError`. Missing
files on disk raise `FileNotFoundError`.

| Key | Type | Required | Description |
|---|---|---|---|
| `release` | `str` | **Yes** | Non-empty release identifier without whitespace or control characters (e.g. `"2024_01"`). |
| `fasta` | `str \| Path` | Optional* | Relative path to FASTA (`.fa`, `.fasta`, optional `.gz`). Supports `>sp\|ACC\|NAME ...` and `>ACC ...` headers. |
| `swissprot` | `str \| Path` | Optional* | Relative path to UniProtKB/Swiss-Prot flat file (`.dat` or `.dat.gz`, gzip detected by magic bytes `1f 8b`). Uses `AnnotationSet.read_uniprot_dat` for accessions, secondary accessions, sequences, `OX` taxa, and `DR   GO;` tags, plus streaming extraction of `DE ... EC=...;` (and `DR   EC;`) tags when `task="ec"`. |
| `catalog` | `str \| Path` | Optional* | Relative path to a local release catalog (`.json`, `.yaml`, or `.yml`) mapping `release` to a relative Swiss-Prot `.dat`/`.dat.gz` path and expected `sha256`. Mutually exclusive with `swissprot`. |
| `annotations` | `str \| Path` | Optional | Relative path to an external annotation file (`tsv` or `gaf`, optional `.gz`). **Overrides** any embedded GO/EC labels in `swissprot`. |
| `taxa` | `str \| Path` | Optional | Relative path to a 2-column TSV (`protein<TAB>taxon`, optional `.gz`, accepts `9606` or `taxon:9606`). Overrides or supplements `swissprot` `OX` taxa. |
| `evidence` | `list[str]` | Optional | Non-empty allowlist of evidence codes (e.g. `["EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"]`). |
| `format` | `"tsv" \| "gaf"` | Optional | Format of `annotations` (forbidden when `annotations` is omitted). Defaults to `"gaf"` for `.gaf`/`.gaf.gz` filenames and `"tsv"` otherwise. `"gaf"` requires `task="go"`. |
| `task` | `"go" \| "ec" \| "kegg" \| "custom"` | Optional | Functional task vocabulary (default `"go"`). Validates `GO:NNNNNNN` for `"go"` and normalizes `EC:<levels>` (e.g. `2.7.11.1` / `EC:2.7.11.1` $\to$ `"EC:2.7.11.1"`) for `"ec"`. `"kegg"` and `"custom"` preserve clean non-whitespace term IDs verbatim and require `annotations` if paired with `swissprot`. |
| `aspect` | `"mf" \| "bp" \| "cc"` | Optional | Filter GO annotations by file-level aspect (`F`, `P`, `C`). Valid only when `task="go"` and annotations come from embedded Swiss-Prot `DR   GO;` or `format="gaf"` (rejected for `format="tsv"` because TSV lacks an aspect column and ontology lookup is external). |

*\*At least one sequence source (`fasta`, `swissprot`, or `catalog`) is required.*

### TSV Annotation Format (`format="tsv"`)

* Supports plain text and `.gz`, `#` comment lines, an optional recognised header line
  (`protein\tterm[\tevidence[\tqualifier]]`), and multiple rows per protein (merged into a `set`).
* Columns:
  1. `protein`: target accession / identifier.
  2. `term`: functional term ID (`GO:NNNNNNN`, `EC:...` / bare EC number, KEGG ID, or custom ID).
  3. `evidence` *(optional)*: evidence code (e.g. `EXP`, `IDA`, `ECO:0000269`, or custom tag).
  4. `qualifier` *(optional)*: `|`-delimited qualifier tokens (e.g. `NOT`, `NOT|enables`).

---

## Release-Only Swiss-Prot Resolution via `catalog`

When `catalog` is provided (without `swissprot`), `read_release` looks up `spec["release"]` in the
catalog file (JSON or YAML; quote numeric/underscore release keys such as `"2024_01"` in YAML),
resolves the Swiss-Prot `.dat`/`.dat.gz` path relative to `base`, and verifies its SHA-256 digest
(and optional byte `size`) before parsing:

```json
{
  "releases": {
    "2024_01": {
      "path": "swissprot/uniprot_sprot_2024_01.dat.gz",
      "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "size": 91234567,
      "date": "2024-01-24"
    }
  }
}
```

Top-level flat mappings (`{"2024_01": {"path": "...", "sha256": "..."}}`) and `"swissprot"` as an
alias for `"path"` are also accepted. Any SHA-256 mismatch, byte-size mismatch, unknown key, or
missing release raises `ValueError`.

---

## Explicit Data & Integrity Policies

All policies and their exact per-run row counts are recorded under `meta["policies"]` and
`meta["counts"]`.

1. **Custom Annotations Override Embedded Labels (`override_embedded`)**
   When `spec["annotations"]` is provided alongside `swissprot` (or `catalog`), `result["annotations"]`
   is populated **exclusively** from `spec["annotations"]`. Embedded `DR   GO;` and `DE EC=...;`
   tags in the Swiss-Prot `.dat` file are ignored completely so unannotated benchmark proteins never
   inherit leaked `.dat` labels (`meta["sources"]["overrode_embedded_annotations"] = True`).
2. **Missing Evidence (`keep_when_unfiltered` / `drop_when_evidence_filtered`)**
   * When `evidence` is omitted (`None`), rows or `DE EC=...;` tags lacking an evidence code are
     **retained** (`meta["counts"]["missing_evidence_kept"]`).
   * When `evidence` is specified, rows or tags lacking an evidence code are **excluded**—never
     promoted to match an experimental filter (`meta["counts"]["missing_evidence_dropped"]`).
   * On Swiss-Prot `DE EC=... {ECO:...};` tags (and TSV ECO codes), published GO/UniProt ECO codes
     (e.g. `ECO:0000269` $\to$ `EXP`, `ECO:0000314` $\to$ `IDA`, `ECO:0000501` $\to$ `IEA`) match
     both the 3-letter GAF code and the raw `ECO:NNNNNNN` identifier.
3. **Isoforms (`exact_or_collapse_canonical_base`)**
   Protein IDs in `annotations` and `taxa` are matched against `sequences` in two deterministic steps:
   * **Exact match first**: if `P12345-2` is explicitly present in `sequences`, annotations/taxa for
     `P12345-2` attach directly to `"P12345-2"`.
   * **Canonical base collapse**: otherwise, if the ID matches `<BASE>-<N>` (`N >= 1` positive integer,
     e.g. `P12345-1`, `P12345-2`) and `<BASE>` is present in `sequences`, positive terms are merged
     onto `<BASE>` (`meta["counts"]["isoforms_collapsed_annotations"]` /
     `isoforms_collapsed_taxa`). Conflicting TaxIDs across collapsed isoforms raise `ValueError`.
4. **`NOT` Negative Annotations (`exclude_direct_negatives`)**
   `annotations` stores **direct positives only**. Any GAF or TSV row carrying a `NOT` qualifier
   token (e.g. `NOT`, `NOT|involved_in`, `NOT|enables`, or `NOT|`/`NOT ` prefix in TSV) is excluded
   from `annotations` and counted in `meta["counts"]["not_excluded"]`. `NOT` rows are still checked
   for protein ID membership and term validity before exclusion.
5. **No Silent ID Mismatches (`error`)**
   * Every protein ID in `annotations` (TSV or GAF) and `taxa` must resolve to `sequences` (directly
     or via canonical isoform collapse); any unmatched ID raises `ValueError` (explicitly noting if
     the ID is a Swiss-Prot secondary accession of a primary entry).
   * When `swissprot` and `fasta` are combined, overlapping primary accessions must have identical
     sequences, and `fasta` accessions may not collide with Swiss-Prot secondary accessions; any
     discrepancy raises `ValueError`.

---

## Provenance Structure (`meta`)

`result["meta"]` is pure JSON data (`json.dumps(result["meta"], allow_nan=False)`):

* `release`, `task`, `aspect`, `evidence_filter`
* `files`: per-role (`catalog`, `swissprot`, `fasta`, `annotations`, `taxa`) mapping containing
  `path` (normalized POSIX path relative to `base`), `sha256` (64-char hex), and `size_bytes` (`int`).
* `sha256`: flat `role -> sha256` dictionary for direct lookup.
* `sources`: active source provenance (`sequences`, `annotations`, `annotations_format`,
  `overrode_embedded_annotations`, `taxa`, `resolved_from_catalog`).
* `policies`: active policy identifiers for `missing_evidence`, `isoforms`, `not_qualifier`,
  `id_mismatch`, and `custom_annotations`.
* `counts`: `sequences`, `annotated_proteins`, `annotation_pairs`, `unique_terms`, `taxa`,
  `not_excluded`, `evidence_filtered`, `missing_evidence_kept`, `missing_evidence_dropped`,
  `aspect_filtered`, `isoforms_collapsed_annotations`, and `isoforms_collapsed_taxa`.
