# Benchmark dataset adapters (`deepgolab.bench.adapters`)

`deepgolab.bench.adapters.export_method` converts a `deepgolab.datasets.base.Dataset` and a `deepgolab.types.Split` into the pickle-free on-disk directory layout consumed by `deepgolab.<method>.run(root, out, aspect, params)` across the `ReferenceRecipe` allowlist in `deepgolab.methods`.

Exports enforce three invariants:

1. **Zero test-label leakage**: Test-fold rows in `ds.labels` and `ds.labels_propagated` are never read or written. Target vocabularies come strictly from `ds.term_space[aspect]`, alignment hit tables are restricted to `test` (or `ltr + test`) queries against `train` targets, domain vocabularies for feature regressions are restricted to signatures observed in `train`, and NetGO network export excludes `textmining` channels.
2. **Propagated labels preferred**: When `ds.labels_propagated` is non-empty and contains `aspect`, propagated binary annotations are exported; otherwise `ds.labels[aspect]` is used. Ontology releases between the label matrix and `ds.term_space[aspect]` must match (`OntologyMismatch` is raised otherwise).
3. **Strict refusal over approximation**: Unavailable modalities (such as 3D C-alpha residue contact graphs for DPFunc, missing `evalue`/`pident` columns for Blast2GO/Wei2GO, or raw binary InterPro membership without DomainGO-prob embeddings for Domain-PFP) raise `ValueError` rather than fabricating stand-in inputs. Exporting inputs to run an adapter implementation on a new dataset does not reproduce or claim official published benchmark numbers.

## API

```python
from pathlib import Path
from deepgolab.bench.adapters import export_method
from deepgolab.datasets.base import Dataset
from deepgolab.types import Split

def export_method(
    ds: Dataset,
    split: Split,
    aspect: str,
    method: str,
    out: Path,
    views: dict[str, str] | None = None,
) -> dict[str, object]: ...
```

### Parameters

- `ds`: `Dataset` holding `proteins` (`ProteinSet`), `labels`, optional `labels_propagated`, `term_space`, and optional `ontology_path`. Time-split datasets with distinct namespaced train/test protein IDs (e.g. `t0:P12345` and `t1:P12345`) are handled natively as distinct protein rows.
- `split`: `Split` assigning dataset proteins to folds (`"train"`, `"test"`, and optional `"valid"` / `"ltr"` / `"ltr1"` / `"ltr2"`). Every protein in `split` must exist in `ds.proteins.ids`, and `"train"` and `"test"` must be non-empty and disjoint.
- `aspect`: `"mf"`, `"bp"`, or `"cc"` for the 12 supported Gene Ontology methods; `"ec"` for `"deepec"` and `"hifinn"`.
- `method`: One of the 15 `ReferenceRecipe` method names.
- `out`: Destination directory (`Path`) where method input files are written.
- `views`: Optional strict mapping (`ViewsConfig`, `extra="forbid"`, `strict=True`) from adapter role names (`"sequence"`, `"embedding"`, `"projected_embedding"`, `"domains"`, `"hits"`, `"network"`, `"profet"`, `"ppi"`) to view keys in `ds.proteins.views` (for `"network"`, comma-separated keys such as `"network:experimental,network:coexpression"` are also accepted). Roles unsupported by the chosen `method` are rejected. When `views` omits a required role, unambiguous single views in `ds.proteins.views` are auto-selected; if multiple candidate views exist (for example two `EmbeddingView`s), `export_method` raises `ValueError` requiring explicit disambiguation.

### Return dictionary

Returns a JSON-serializable `dict` (`allow_nan=False`) containing:

- `dataset`, `method`, `protocol` (`"reference"`), `aspect`, `adapter_family`, `out_dir`, `ontology_release`
- `labels_source`: `"propagated"` or `"direct"`
- `views_used`: `{role: resolved_view_key}`
- `files`: sorted list of exported filenames in `out`
- `counts`: `terms`, `train_proteins`, `valid_proteins`, `test_proteins`, `train_positive_annotations`, plus family-specific counts
- `test_labels_exported`: always `False`
- `requires_training`: whether `deepgolab.<method>.run` requires fitting or external pretrained weights
- `recommended_params`: method config overrides matching the exported layout (for example `{"mapping_mode": "empirical"}` when no official `interpro2go` file is attached)
- `notes`: explicit provenance caveats (such as `evidence='NR'` when exporting binary annotation matrices without GOA evidence codes)

## Exact coverage of the 15 `ReferenceRecipe` methods

14 of the 15 `ReferenceRecipe` methods are supported across 5 shared adapter families; 1 method (`dpfunc`) is explicitly refused.

| Method | Aspect | Status | Adapter family | Required `Dataset` inputs | Optional inputs | Exported files in `out` |
|---|---|---|---|---|---|---|
| `gopredsim` | `mf`, `bp`, `cc` | Supported | `embedding_knn` | `embedding` (`EmbeddingView` / 2D view) | — | `{aspect}_inputs.npz` |
| `domainpfp` | `mf`, `bp`, `cc` | Supported | `embedding_knn` | `embedding` (DomainGO-prob 256-d, 768-d, or custom-dim `EmbeddingView`) | `hits` (`HitTable`), `network` (`SparseView`) | `{aspect}_labels.npz`, `{aspect}_embeddings.npz` (+ `{aspect}_blast_hits.tsv`, `{aspect}_ppi_edges.tsv`) |
| `hifinn` | `ec` | Supported | `embedding_knn` | Either `projected_embedding` (512-d / pre-projected `EmbeddingView`, `train=False`) or `embedding` (pooled or per-residue `EmbeddingView`) | `valid` fold (`val.npz`) | `lookup.npz`, `queries.npz` (+ `val.npz`) |
| `interpro2go` | `mf`, `bp`, `cc` | Supported | `signature_transfer` | `domains` (`SparseView` with `IPR######` vocab) + `ds.ontology_path` | `ds.meta["interpro2go_path"]` (official dated `interpro2go` mapping) | `go.obo`, `{aspect}_inputs.npz`, `{aspect}_hits.tsv`, `{aspect}_train_inputs.npz`, `{aspect}_train_hits.tsv` (+ `interpro2go`) |
| `blast2go` | `mf`, `bp`, `cc` | Supported | `homology_transfer` | `hits` (`HitTable` with non-null `evalue` and `pident`/`ppos`) + `ds.ontology_path` | — | `go.obo`, `annotations.tsv`, `hits.parquet`, `hits.json`, `queries.txt` |
| `wei2go` | `mf`, `bp`, `cc` | Supported | `homology_transfer` | `hits` (`HitTable` with non-null `evalue`) + `ds.ontology_path` | — | `go.obo`, `annotations.tsv`, `hits.parquet`, `hits.json`, `queries.txt` |
| `genemania` | `mf`, `bp`, `cc` | Supported | `network_propagation` | `network` (1+ protein-by-protein `SparseView`s) | — | `networks.npz`, `{aspect}.npz` |
| `fastsinksource` | `mf`, `bp`, `cc` | Supported | `network_propagation` | `network` (1+ protein-by-protein `SparseView`s) | — | `networks.npz`, `{aspect}.npz` |
| `mashup` | `mf`, `bp`, `cc` | Supported | `network_fusion` | `network` (1+ protein-by-protein `SparseView`s, `<= 20,000` nodes) | `valid` fold | `networks.npz`, `{aspect}_labels.npz` |
| `deepnf` | `mf`, `bp`, `cc` | Supported | `network_fusion` | `network` (1+ protein-by-protein `SparseView`s, `<= 20,000` nodes) | `valid` fold | `networks.npz`, `{aspect}_labels.npz` |
| `golabeler` | `mf`, `bp`, `cc` | Supported | `learning_to_rank` | 3-way `Split` (`train` + `valid`/`ltr1` + `test`), `sequence`, `domains`, `hits` | `profet` view, `ds.ontology_path` (`ltr2` fold) | `dataset.npz`, `sequences.npz`, `interpro.npz`, `blast_hits.npz` (+ `profet.npz`, `ontology.obo`) |
| `netgo` | `mf`, `bp`, `cc` | Supported | `learning_to_rank` | Same as `golabeler` + `network` (non-`textmining` `SparseView`s) | `profet` view, `ds.ontology_path` (`ltr2` fold) | `golabeler` files + `string_network.npz` |
| `deepgo` | `mf`, `bp`, `cc` | Supported | `sequence_neural` | `sequence` (`>= 2` canonical AA20 train seqs `<= 1002` aa, `>= 1` test seq) + `ds.ontology_path` | `ppi` (256-d `EmbeddingView`) | `go.obo`, `{aspect}_terms.txt`, `{aspect}_train.npz`, `{aspect}_inputs.npz` |
| `deepec` | `ec` | Supported | `sequence_neural` | `sequence` (`10..1000` aa train, `>= 10` aa test, 21-AA alphabet) + 4-digit EC `term_space["ec"]` | `hits` (`HitTable` with `pident`, `qlen`, `length`) | `train.npz`, `inputs.npz` (+ `hits.npz`) |
| `dpfunc` | `mf`, `bp`, `cc` | **Refused** | — | Requires per-protein 3D C-alpha residue contact graphs (`edge_ptr`, `edge_src`, `edge_dst`) paired with residue-level PLM tensors; `Dataset` views do not represent 3D coordinates or residue contact graphs | — | Raises `ValueError` |

## Method-specific notes and refusal conditions

- **Domain-PFP (`domainpfp`)**: Requires precomputed DomainGO-prob protein vectors via an `EmbeddingView`. Datasets containing only a binary InterPro `SparseView` without DomainGO-prob embeddings are refused rather than substituting one-hot domain indicators.
- **InterPro2GO (`interpro2go`)**: Always exports empirical training + query domain hits (`{aspect}_train_inputs.npz`, `{aspect}_train_hits.tsv`, `{aspect}_inputs.npz`, `{aspect}_hits.tsv`, `go.obo`) supporting `mapping_mode="empirical"`. When `ds.meta["interpro2go_path"]` points to a valid dated `interpro2go` mapping file, it is also copied to `out / "interpro2go"` so default `mapping_mode="official"` runs without extra flags. Non-InterPro signature vocabularies (e.g. Pfam `PF#####`) are rejected.
- **Blast2GO & Wei2GO (`blast2go`, `wei2go`)**: `Dataset` label matrices are binary and do not store GOA evidence codes; training annotations are exported with `evidence="NR"` (weighted `0.5` by Blast2GO and `1.0` by Wei2GO, matching `docs/reference-methods.md`). `HitTable` views missing `evalue` (or `pident`/`ppos` for `blast2go`) are rejected.
- **Mashup & deepNF (`mashup`, `deepnf`)**: Both upstream methods load a graph-aligned `(n_nodes, n_terms)` annotation matrix alongside `train_ids`, `valid_ids`, and `test_ids`; `export_method` zeroes out all non-`train`/`valid` rows in `{aspect}_labels.npz` so test annotations are absent from disk.
- **GOLabeler & NetGO (`golabeler`, `netgo`)**: Require an explicit held-out ranker fold (`"valid"`, `"ltr"`, or `"ltr1"`) in `split`; 2-way `train`/`test` splits are refused rather than carving an ad-hoc sub-split without temporal or homology provenance.
