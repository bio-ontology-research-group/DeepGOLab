# Benchmark Views (`deepgolab.bench.views`)

`deepgolab.bench.views.build_views` constructs protein feature views directly compatible with
`Dataset.save` and `Dataset.load`, together with deterministic, JSON-serializable feature provenance
(content digests, input SHA-256 checksums, cache identities, and incremental reuse counts).

## API

```python
from pathlib import Path
from typing import Any
from deepgolab.bench.views import build_views

views, meta = build_views(
    specs: list[dict],
    sequences: dict[str, str],
    base: Path,
    cache: Path,
) -> tuple[dict[str, Any], dict]
```

### Arguments
- `specs`: list of strict view specification dictionaries (`extra="forbid"`, `strict=True`). Each entry
  must specify `name` (unique view identifier) and `kind` (`"plm"`, `"domains"`, `"matrix"`,
  `"network"`, `"structure"`, or `"custom"`).
- `sequences`: non-empty mapping `protein_id -> sequence` (standard ASCII residue letters `A-Z`,
  case-insensitive, surrounding whitespace stripped).
- `base`: existing base directory `Path`. All file and directory paths in `specs` must be relative to
  `base` without `..` traversal.
- `cache`: persistent cache directory `Path` storing sequence-keyed `EmbeddingStore` directories
  (`cache / "embeddings" / <encoder_id>`) and content-addressed compiled views
  (`cache / "views" / <kind> / ...`).

### Return Value
1. `views: dict[str, Any]`: maps each `spec["name"]` to a `Dataset.save` / `Dataset.load` view object:
   - `EmbeddingView` (`plm`, `custom`, dense `matrix`)
   - `SparseView` (`domains`, sparse `matrix`, sparse `network`)
   - `HitTable` (`network` when `name` starts with `"hits:"` or `output="hits"`)
   - `dict[str, str | None]` (`structure` mapping, when `name == "structure"`)
2. `meta: dict[str, Any]`: deterministic JSON metadata containing no timestamps and no machine-specific
   absolute paths.

---

## View Specification Schemas

View names must match `^[A-Za-z0-9][A-Za-z0-9._:/-]*$`, must not end in `:` or `/`, and must not
use `Dataset`-reserved names (`"sequence"`, `"taxon"`). `"structure"` is reserved exclusively for
`kind: "structure"`. Specs whose `Dataset.save` output filenames would collide (for example `"a:b"`
and `"a_b"`) are rejected upfront.

### 1. `kind: "plm"` -> `EmbeddingView`
Extracts pooled or per-residue protein language model features via `PLMEmbedding` into a revision-pinned
`EmbeddingStore`. Only missing unique sequences (`seq_key(sequence)`) are computed. When all sequences
are already cached (or `precomputed: true` with a pinned/local revision), `torch` and `transformers`
are not imported.

| Key | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | View identifier (e.g. `"embedding:esm2"`) |
| `kind` | `"plm"` | required | Discriminator |
| `model` | `str` | required | Relative checkpoint directory under `base` or HuggingFace model ID |
| `revision` | `str \| None` | `None` | Hub commit/tag; auto-derived as `local-<sha256[:16]>` for local dirs |
| `layer` | `int` | `-1` | Hidden layer index |
| `pooling` | `"mean" \| "cls" \| "max" \| "none"` | `"mean"` | Pooling mode (`"none"` stores per-residue shards) |
| `max_len` | `int` | `1022` | Window/truncation residue limit (`>= 1`) |
| `long` | `"truncate" \| "window"` | `"truncate"` | Long-sequence handling |
| `stride` | `int \| None` | `None` | Window stride when `long="window"` (defaults to `max_len // 2`) |
| `dtype` | `"float16" \| "float32"` | `"float16"` | Stored dtype |
| `device` | `str` | `"auto"` | Compute device when missing sequences must be extracted |
| `token_budget` | `int` | `8192` | Max padded tokens per batch (`>= 1`) |
| `max_batch` | `int` | `128` | Max sequences/windows per batch (`>= 1`) |
| `flush_every` | `int` | `1024` | Store flush chunk size (`>= 1`) |
| `local_files_only` | `bool` | `False` | Forbid HuggingFace network access |
| `precomputed` | `bool` | `False` | Fail with `ValueError` if store or any sequence is missing |

**Cache identity**: `<encoder_id(model, layer, pooling, max_len, dtype, long)>[.s<stride>].rev-<revision>`.

### 2. `kind: "domains"` -> `SparseView`
Parses InterPro-like tab-separated domain hits (`protein<TAB>domain[;domain2...]`). Strips optional
`InterPro:` prefixes and ignores `-` unintegrated placeholders and `#` comments.

| Key | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | View identifier (e.g. `"domains"`) |
| `kind` | `"domains"` | required | Discriminator |
| `path` | `str` | required | Relative TSV path under `base` |
| `values` | `"binary" \| "count" \| "score"` | `"binary"` | Cell aggregation (`1.0`, count, or max score) |
| `protein_col` | `int` | `0` | 0-based protein ID column |
| `domain_col` | `int` | `1` | 0-based domain ID column (e.g. `11` for 12th col of InterProScan TSV) |
| `score_col` | `int \| None` | `None` | Required iff `values="score"` (non-negative finite float) |
| `seq_key_col` | `int \| None` | `None` | Optional SHA-1 `seq_key` column to reject stale sequence hits |
| `header` | `bool` | `False` | Skip first non-comment header row |
| `vocabulary` | `list[str] \| None` | `None` | Fixed column order; defaults to sorted matched domains |
| `allow_unknown_proteins` | `bool` | `True` | Ignore rows for proteins absent from `sequences` |

### 3. `kind: "matrix"` -> `EmbeddingView` or `SparseView`
Loads custom numeric features from an `.npz` file (`allow_pickle=False`) relative to `base`.
- **Dense NPZ**: `ids` (1-D string array) + 2-D numeric array (`matrix`, `values`, `embeddings`, or
  `data`), optional `vocab` and `keys` (per-protein SHA-1 `seq_key`). Defaults to `EmbeddingView`
  keyed by `<protein_id>:<seq_key>` so distinct proteins sharing a sequence keep distinct vectors.
- **Sparse NPZ**: `ids` + CSR (`indptr`, `indices`, optional `data`) or COO (`row`, `col`, optional
  `data`) + `vocab`/`terms` or `shape`, optional `keys`. Defaults to `SparseView`.

| Key | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | View identifier (e.g. `"ppi"` or `"profet"`) |
| `kind` | `"matrix"` | required | Discriminator |
| `path` | `str` | required | Relative `.npz` path under `base` |
| `storage` | `"auto" \| "dense" \| "sparse"` | `"auto"` | Output representation (`EmbeddingView` vs `SparseView`) |
| `missing` | `"error" \| "zero"` | `"error"` | Reject missing dataset proteins or fill all-zero rows |
| `allow_unknown_proteins` | `bool` | `True` | Ignore extra proteins in `ids` outside `sequences` |

### 4. `kind: "network"` -> `SparseView` or `HitTable`
Loads pairwise protein interactions from a 2- or 3-column TSV (`u<TAB>v[<TAB>weight]`) or square sparse
`.npz` (`ids` + CSR/COO non-negative weights).

| Key | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | View identifier (`"network"`, `"network:string"`, `"hits:ppi"`) |
| `kind` | `"network"` | required | Discriminator |
| `path` | `str` | required | Relative `.tsv` or `.npz` path under `base` |
| `output` | `"auto" \| "hits" \| "sparse"` | `"auto"` | `"auto"` emits `HitTable` for `hits:*` names, else `SparseView` |
| `symmetric` | `bool` | `True` | Symmetrize undirected edges via `max(w(u,v), w(v,u))` |
| `self_loops` | `bool` | `False` | Retain `u == v` edges |
| `header` | `bool` | `False` | Skip first non-comment TSV line |
| `restrict_to_sequences` | `bool` | `True` | Keep only edges among proteins in `sequences` |
| `allow_unknown_proteins` | `bool` | `True` | Ignore unknown endpoints instead of raising `ValueError` |

### 5. `kind: "structure"` -> `dict[str, str | None]`
Maps dataset proteins to structure identifiers (e.g. `1ABC-A`) or relative structure file paths under
`base` (from a 2/3-column TSV `path` or by scanning a relative `directory`).

| Key | Type | Default | Description |
|---|---|---|---|
| `name` | `"structure"` | required | Must be `"structure"` for `Dataset.save` compatibility |
| `kind` | `"structure"` | required | Discriminator |
| `path` | `str \| None` | `None` | Relative TSV (`protein<TAB>id_or_relpath[<TAB>seq_key]`) |
| `directory` | `str \| None` | `None` | Relative directory of `<protein_id><ext>` files (`mode="path"`) |
| `mode` | `"id" \| "path"` | `"id"` | Validate values as identifiers or relative paths under `base` |
| `must_exist` | `bool` | `True` | Require and content-hash referenced files when `mode="path"` |
| `missing` | `"error" \| "none"` | `"none"` | Reject unmapped proteins or map them to `None` |
| `header` | `bool` | `False` | Skip first non-comment TSV line |
| `allow_unknown_proteins` | `bool` | `True` | Ignore extra proteins outside `sequences` |
| `extensions` | `list[str]` | `[".pdb", ".cif", ".mmcif"]` | Suffixes matched during `directory` scan |

### 6. `kind: "custom"` -> `EmbeddingView`
Computes deterministic sequence features incrementally across dataset releases into `EmbeddingStore`
without importing `torch`.

| Key | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | required | View identifier (e.g. `"composition"`) |
| `kind` | `"custom"` | required | Discriminator |
| `feature` | `"aa_composition"` | `"aa_composition"` | Built-in deterministic sequence feature |
| `alphabet` | `str` | `"ACDEFGHIKLMNPQRSTVWY"` | Unique uppercase residue alphabet (`D = len(alphabet) [+ 1]`) |
| `include_unknown` | `bool` | `False` | Append an extra bin counting residues outside `alphabet` |
| `normalize` | `bool` | `True` | Divide counts by sequence length |
| `dtype` | `"float32" \| "float16"` | `"float32"` | Stored `EmbeddingStore` dtype |
| `precomputed` | `bool` | `False` | Require all sequences to exist in cache already |

---

## Provenance Metadata Schema & Cross-Release Cache Safety

`meta` has schema `"deepgolab.bench.views.v1"`:
- Top-level keys: `schema`, `proteins`, `unique_sequences`, `sequences_sha256`, `specs_sha256`,
  `totals` (`views`, `cache_hits`, `reused_count`, `computed_count`), and `views` (per-view records).
- Per-view record keys: `name`, `kind`, `view_type`, `cache_key`, `spec_sha256`, `digest` (SHA-256 of
  the canonical view contents over sorted dataset protein IDs), `source_path`, `source_sha256`,
  `proteins`, `covered_proteins`, `cache_hit`, `reused_count`, `computed_count`, `deduplicated_count`,
  plus kind-specific shape/model attributes.

**Stale-reuse safeguards across dataset releases**:
1. Sequence-derived stores (`plm`, `custom`) index vectors by `(encoder_id, seq_key(sequence))`, where
   `encoder_id` embeds the model revision (`plm`) or parameter digest (`custom`). If a protein's
   sequence changes in a later release, its `seq_key` changes and stale vectors are never reused;
   unchanged sequences are reused incrementally.
2. Release-scoped file views (`domains`, `matrix`, `network`, `structure`) hash the canonical spec,
   all source file SHA-256 digests (including referenced coordinate files when `mode="path"` and
   `must_exist=True`), and `sequences_sha256`. Optional `keys` / `seq_key_col` fields explicitly reject
   files generated against older sequences of the same protein accession.

## Limitations
- `Dataset.save` only persists structure mappings under `name="structure"`, and requires `:` in view
  names serialized as `HitTable` (e.g. `"hits:ppi"`).
- `structure` views require at least one dataset protein to map to a non-null string so Parquet
  writes a typed string column rather than an all-null column.
- Remote HuggingFace models without a resolvable commit SHA (e.g. unpinned offline models) must
  specify `revision` explicitly in the `plm` spec.
