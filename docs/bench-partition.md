# Benchmark Partitioning (`deepgolab.bench.partition`)

`deepgolab.bench.partition` provides a single, strictly validated entry point for constructing deterministic train/validation/test splits of benchmark protein sets and emitting a machine-readable JSON audit and provenance report.

## Public API

```python
from pathlib import Path
import deepgolab.splits
from deepgolab.bench.partition import make_split

def make_split(
    ids: list[str],
    sequences: dict[str, str],
    taxa: dict[str, int],
    spec: dict,
    base: Path,
    work: Path,
) -> tuple[deepgolab.splits.Split, dict]: ...
```

### Arguments

* **`ids`** (`list[str]`): Non-empty ordered list of unique protein identifiers (no whitespace). The returned `Split.proteins` preserves the exact order of `ids`.
* **`sequences`** (`dict[str, str]`): Mapping `protein_id -> amino_acid_sequence` (`ACDEFGHIKLMNPQRSTVWYBXZJUO*`). Must cover every ID in `ids` when `spec["name"] == "identity"` and `hits` is omitted; validated whenever entries are provided. IDs must not contain `|` when writing FASTA for external sequence search tools.
* **`taxa`** (`dict[str, int]`): Mapping `protein_id -> ncbi_taxon_id` (`int`, `bool` rejected). Must cover every ID in `ids` when `spec["name"] == "taxon"`; validated whenever entries are provided.
* **`spec`** (`dict`): Declarative split configuration validated against a strict discriminated union (`extra="forbid"`). Unknown fields, out-of-range thresholds, or unsupported strategy names raise `pydantic.ValidationError`.
* **`base`** (`Path`): Existing read-only base directory. Every file or directory path in `spec` (`hits`, `structures`, `path`) **must** be relative to `base` and resolve inside `base` (`..` traversal and absolute paths are rejected with `ValueError`).
* **`work`** (`Path`): Writable scratch directory created if absent. Generated FASTAs, staged structure symlinks, alignment hit tables, and tool working subdirectories (`keep_workdir`) are placed under `work` (never `/tmp`).

### Return Value

1. **`split`** (`deepgolab.splits.Split`, re-exported from `deepgolab.types.Split`): Fold assignments (`"train"`, `"valid"`, `"test"`, and `"dropped"` when `method="prune"` removes bridging proteins) with provenance in `split.meta` and (for sequence identity) `split.leak_report`. Every split is verified to have at least one `"train"` and at least one `"test"` protein.
2. **`report`** (`dict`): JSON-serializable audit and provenance dictionary (schema detailed below).

---

## Configuration Schema (`spec`)

Common fields for `random`, `identity`, and `structure`:

* **`fractions`** (`dict[str, float]`, default `{"train": 0.8, "valid": 0.1, "test": 0.1}`): Non-negative fold weights normalized to sum to 1. Must include strictly positive `"train"` and `"test"`; `"valid"` is optional (omitted if `0.0`); `"dropped"` and other fold names are rejected.
* **`seed`** (`int`, default `0`): Deterministic RNG seed for fold permutation, group assignment tie-breaking, and pruning tie-breaking.

### 1. `name: "random"`

Uniform random partition with largest-remainder rounding of `fractions`.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `name` | `"random"` | *(required)* | Literal `"random"` |
| `fractions` | `dict[str, float]` | `{"train": 0.8, "valid": 0.1, "test": 0.1}` | `train > 0`, `test > 0`, keys $\subseteq$ `{train, valid, test}` |
| `seed` | `int` | `0` | Integer (`bool` rejected) |

### 2. `name: "identity"`

Sequence-similarity-aware partition via `deepgolab.splits.identity_split`. Two proteins are connected by a similarity edge if a hit in either direction satisfies `pident >= min_identity` (`>` if `strict=True`) and `min(qcov, tcov) >= min_coverage`.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `name` | `"identity"` | *(required)* | Literal `"identity"` |
| `fractions` | `dict[str, float]` | `{"train": 0.8, "valid": 0.1, "test": 0.1}` | `train > 0`, `test > 0` |
| `seed` | `int` | `0` | Integer |
| `min_identity` | `float` | `50.0` | Percentage in `[0.0, 100.0]` |
| `min_coverage` | `float` | `0.0` | Percentage in `[0.0, 100.0]` (requires `qcov` & `tcov` in hits when `> 0`) |
| `strict` | `bool` | `False` | `True` uses `pident > min_identity` |
| `method` | `"components" \| "prune"` | `"components"` | Connected components vs. GraphPart-style capped single-linkage + pruning |
| `move` | `bool` | `True` | Used when `method="prune"` |
| `max_group_size` | `int \| None` | `None` | `>= 1`; initial cluster cap for `method="prune"` |
| `hits` | `str \| Path \| None` | `None` | Relative path under `base` to `.tsv` (headered or 12-col M8) or `.parquet` |
| `tool` | `"mmseqs" \| "diamond" \| "blast"` | `"mmseqs"` | Used when `hits` is `None` |
| `evalue` | `float` | `1e-3` | `> 0` |
| `sensitivity` | `float \| str \| None` | `None` | Default `7.5` for `mmseqs`, `"very-sensitive"` for `diamond`, disallowed for `blast` |
| `max_target_seqs` | `int \| None` | `None` | Default `max(len(ids)+16, 1000)` (`mmseqs`), `0` = unlimited (`diamond`), `max(len(ids)+16, 500)` (`blast`); rejected if `< len(ids)` (except `0` for DIAMOND) |
| `threads` | `int \| None` | `None` | `>= 1` |

### 3. `name: "structure"`

Structure-similarity-aware partition using either an automated all-vs-all Foldseek run on a directory of structure files (`<protein_id>.{pdb,cif,ent}[.gz]`) or a precomputed structure hit table. Exactly one of `structures` or `hits` must be supplied.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `name` | `"structure"` | *(required)* | Literal `"structure"` |
| `fractions` | `dict[str, float]` | `{"train": 0.8, "valid": 0.1, "test": 0.1}` | `train > 0`, `test > 0` |
| `seed` | `int` | `0` | Integer |
| `structures` | `str \| Path \| None` | `None` | Relative directory under `base`; mutually exclusive with `hits` |
| `hits` | `str \| Path \| None` | `None` | Relative `.tsv` or `.parquet` under `base`; requires explicit `threshold` |
| `metric` | `"tmscore" \| "pident" \| "bitscore" \| "evalue"` | `"tmscore"` | Similarity column (`evalue` treats smaller values as more similar) |
| `threshold` | `float \| None` | `0.5` (`tmscore`), `30.0` (`pident`) | Explicit required whenever `hits` is supplied or `metric` is `bitscore`/`evalue`. Ranges: `tmscore` `[0, 1]`, `pident` `[0, 100]`, `bitscore >= 0`, `evalue > 0` |
| `min_coverage` | `float` | `0.0` | Percentage in `[0.0, 100.0]` |
| `strict` | `bool` | `False` | Strict inequality on `threshold` |
| `method` | `"components" \| "prune"` | `"components"` | Connected components or GraphPart-style pruning |
| `move` | `bool` | `True` | Used when `method="prune"` |
| `max_group_size` | `int \| None` | `None` | `>= 1` |
| `evalue` | `float` | `1e-3` | Foldseek search E-value (`> 0`) |
| `max_seqs` | `int \| None` | `None` | Default `max(len(ids)+16, 1000)`; rejected if `< len(ids)` |
| `alignment_type` | `int \| None` | `None` | Foldseek `--alignment-type` (e.g. `1` for TM-align) |
| `threads` | `int \| None` | `None` | `>= 1` |

When `structures` is given, only the files matching `ids` are symlink-staged into `work/structure_stage` before running `deepgolab.tools.foldseek.search` (with `alntmscore=True` when `metric="tmscore"`), preventing unlisted structures in `structures` from affecting the search or hit cap.

### 4. `name: "taxon"`

Taxonomic holdout partition via `deepgolab.splits.species_split`. All proteins belonging to `test_taxa` go to `"test"`, those in `valid_taxa` go to `"valid"`, and all remaining taxa go to `"train"`.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `name` | `"taxon"` | *(required)* | Literal `"taxon"` |
| `test_taxa` | `list[int]` | *(required)* | Non-empty unique integers, all present in `taxa` for `ids` |
| `valid_taxa` | `list[int]` | `[]` | Unique integers disjoint from `test_taxa`, all present in `taxa` for `ids` |
| `seed` | `int` | `0` | Integer |

### 5. `name: "predefined"`

Loads an external TSV split table via `deepgolab.splits.fixed_split`, verifies exact 1-to-1 coverage against `ids` with unique rows and valid fold names (`train`, `valid`, `test`, `dropped`), and reorders rows to match `ids`.

| Field | Type | Default | Constraints |
|---|---|---|---|
| `name` | `"predefined"` | *(required)* | Literal `"predefined"` |
| `path` | `str \| Path` | *(required)* | Relative TSV path under `base` |
| `protein_col` | `str` | `"protein"` | Non-empty, distinct from `fold_col` |
| `fold_col` | `str` | `"fold"` | Non-empty, distinct from `protein_col` |

---

## Report JSON Schema

`make_split` returns `(split, report)` where `report` conforms to:

```json
{
  "schema_version": 1,
  "strategy": "identity",
  "spec": { "...normalized Pydantic spec..." },
  "provenance": {
    "n_input_proteins": 1200,
    "ids_sha256": "<hex>",
    "n_sequences_supplied": 1200,
    "n_taxa_supplied": 1200,
    "base": "data/bench",
    "work": "scratch/run1"
  },
  "summary": {
    "counts": {"train": 960, "valid": 120, "test": 120},
    "fractions_actual": {"test": 0.1, "train": 0.8, "valid": 0.1},
    "n_assigned": 1200,
    "n_dropped": 0,
    "nonempty_train_test": true
  },
  "audit": {
    "ids_preserved_exact_order": true,
    "no_known_cross_fold_violations": true,
    "search": {
      "mode": "generated | precomputed",
      "tool": "mmseqs",
      "version": "15-6f452",
      "command": "...",
      "sensitivity": 7.5,
      "evalue": 0.001,
      "max_target_seqs": 1216
    },
    "hit_coverage": {
      "n_hits_total": 3400,
      "n_hits_in_set": 3400,
      "n_queries_with_hits": 1200,
      "max_targets_per_query": 18,
      "target_cap": 1216,
      "truncated": false
    },
    "edge_audit": {
      "metric": "pident",
      "threshold": 50.0,
      "strict": false,
      "min_coverage": 70.0,
      "higher_is_more_similar": true,
      "n_similar_pairs_in_hits": 840,
      "n_cross_fold_violations": 0
    },
    "leak_report": { "...deepgolab.splits.leak_report output (identity only)..." }
  }
}
```

Strategy-specific `audit` keys:
* `random`: base flags only (`ids_preserved_exact_order`, `no_known_cross_fold_violations`).
* `identity`: `search`, `hit_coverage`, `edge_audit`, `leak_report`.
* `structure`: `search`, `hit_coverage`, `edge_audit`.
* `taxon`: `taxon_audit` (`taxa_per_fold`, `n_taxa_per_fold`, `n_cross_fold_taxon_overlaps`).
* `predefined`: `source` (`path`, `sha256`, `n_rows`).

---

## Limitations

1. **No temporal partitioning**: CAFA-style temporal / annotation-growth splits (`t0`/`t1` NK/LK/PK targets) depend on longitudinal annotation snapshots and ontology propagation rather than static protein metadata, and are intentionally excluded from `make_split` (use `deepgolab.annotations.time_split_targets` + `deepgolab.splits.time_split`).
2. **Audit completeness is bounded by the hit table**: `no_known_cross_fold_violations` certifies zero cross-fold edges *among pairs present in the alignment hit table*. Although automated searches enforce `max_target_seqs >= len(ids)` (or `-k 0` in DIAMOND) and high sensitivity (`-s 7.5` in MMseqs2, `--very-sensitive` in DIAMOND), heuristic prefilters, compositional bias masking, or a loose `evalue` cutoff can still miss twilight-zone alignments (<25–30% sequence identity). Precomputed hit tables without a `.json` metadata sidecar cannot advertise their search cap, so truncation detection only triggers when `max_target_seqs`/`max_seqs` is known and reached.
3. **Local alignment identity vs. global identity**: `pident` from MMseqs2, DIAMOND, BLAST+, and Foldseek measures local alignment column identity, while `qcov`/`tcov` measure alignment span divided by full sequence length. Always pair low `min_identity` with an explicit `min_coverage` (e.g. `min_coverage >= 70`) if shared short domains should not merge otherwise unrelated multi-domain proteins—or set `min_coverage = 0` if *any* shared local domain constitutes leakage.
4. **Giant connected components**: With `method="components"`, whole connected components move together. At very low similarity thresholds (e.g. `min_identity <= 20` or `tmscore <= 0.3` without coverage constraints), a single component can span the entire dataset, leaving `test` or `train` empty; `make_split` rejects empty `train`/`test` folds with `ValueError` rather than returning a degenerate split. Switch to `method="prune"` to break sparse bridges at the cost of `"dropped"` proteins.
5. **External binaries**: Automated searches require `mmseqs`, `diamond`, `blastp`/`makeblastdb`, or `foldseek` on `PATH` or under `$PROTFUNC_DATA/tools/<pkg>/bin`; missing binaries raise `deepgolab.tools.ToolNotFound`.
