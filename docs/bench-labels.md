# Benchmark Ontology and Temporal Label Semantics (`deepgolab.bench.labels`)

`deepgolab.bench.labels` provides release-isolated ontology/vocabulary resolution, on-demand reflexive ancestor closure, and leak-free temporal annotation splitting over direct protein-to-term label dictionaries (`dict[str, set[str]]`).

```python
from pathlib import Path
from deepgolab.bench.labels import Vocabulary, temporal

old_vocab = Vocabulary(
    {"name": "obo", "path": "2020/go-basic.obo", "relations": ["is_a", "part_of"]},
    base=Path("/data/releases"),
)
new_vocab = Vocabulary(
    {
        "name": "obo",
        "path": "2021/go-basic.obo",
        "relations": ["is_a", "part_of"],
        "mapping": "2020_to_2021_overrides.tsv",
    },
    base=Path("/data/releases"),
)

split = temporal(before_ann, after_ann, old=old_vocab, new=new_vocab, mode="all")
train_closed = old_vocab.closure(split["train"])
test_closed = new_vocab.closure(split["test"])
```

---

## `Vocabulary(spec: dict, base: Path)`

### Strict Configuration Schema

`spec` is validated with Pydantic (`extra="forbid"`, `strict=True`). Unknown keys, wrong types (e.g., string `"true"` for `propagate`), empty/whitespace tokens, or invalid field combinations raise `ValidationError`, `TypeError`, or `ValueError`. `base` must be an existing directory `Path`; relative file paths in `spec` are resolved relative to `base`.

| Key | Type | Default | Allowed / Rules |
|---|---|---|---|
| `name` | `"flat" \| "ec" \| "edges" \| "obo"` | *required* | Vocabulary kind. |
| `path` | `str \| None` | `None` | Required for `"edges"` and `"obo"`; optional 1-column term list TSV for `"flat"`; forbidden for `"ec"`. |
| `release` | `str \| None` | `None` | Release identifier. Defaults to `Ontology.release_id` (`obo`), `<name>:<sha256[:8]>` (`edges`, `flat` with `path`), `"ec"`, or `"flat:unconstrained"`. |
| `relations` | `list[str]` | `[]` (`["is_a", "part_of"]` for `obo`) | Allowed only for `name="obo"`. Duplicate or whitespace-padded relation names are rejected. |
| `propagate` | `bool` | `False` for `flat`, `True` otherwise | `propagate=True` is rejected for `name="flat"`. When `False`, `closure()` returns `direct()`. |
| `aliases` | `str \| None` | `None` | Optional 2-column TSV (`alias_id<TAB>canonical_id`, `#` comments allowed). Chains resolve transitively; cycles and conflicting targets raise `ValueError`. |
| `mapping` | `str \| None` | `None` | Optional 2-column TSV (`old_id<TAB>new_id`) attached to the **later** `Vocabulary` for `temporal()` cross-release rebasing. Supports `A|B` (1-to-many split) or multiple rows, and `-` / `NONE` for explicit deletion. |
| `unknown` | `"drop" \| "error" \| "keep"` | `"drop"` (`obo`, `edges`, `flat`+`path`), `"error"` (`ec`), `"keep"` (`flat` without `path`) | Explicit handling of terms absent from the vocabulary. `"keep"` is forbidden for `name="ec"`. |
| `obsolete` | `"replace" \| "drop" \| "error"` | `"replace"` | Policy for obsolete OBO stanzas (including `alt_id`s attached to obsolete stanzas): `"replace"` follows single live `replaced_by`, dropping ambiguous/unreplaced stanzas; `"drop"` drops all obsolete terms; `"error"` raises `ValueError`. |

### Vocabulary Kinds & Graph Rules

1. **`flat`**: Arbitrary unstructured labels (e.g., KEGG Orthology `K00001`, Pfam, custom classes). No hierarchy (`propagate=False`). Optional 1-column `path` restricts allowed IDs.
2. **`ec`**: Enzyme Commission 4-level hierarchy (`major` in `1..7`, numeric levels 2–3, numeric or preliminary `[nBM]<digits>` serial at level 4, optional `EC:` prefix stripped). Short prefixes (`1.1`, `1.1.1`) canonicalize to 4-part wildcard notation (`1.1.-.-`, `1.1.1.-`). Embedded wildcards (`1.-.1.1`) are rejected. `closure()` expands `2.7.11.1` to `{"2.-.-.-", "2.7.-.-", "2.7.11.-", "2.7.11.1"}` without materializing an all-EC graph.
3. **`edges`**: Arbitrary DAG from a 2-column TSV (`child<TAB>parent`, `#` comments skipped; root nodes without parents may appear as `node<TAB>-`). Self-loops and directed cycles are rejected at load time via iterative DFS.
4. **`obo`**: Backed by `deepgolab.ontology.Ontology.load(path, relations=...)`. Active stanzas are checked for cycles/self-loops along the selected `relations` and rejected if cyclic. Ancestor queries run per observed term (`Ontology.ancestors`) and are memoized—never materializing an all-pairs dense matrix.

### Methods and Attributes

* **`direct(annotations: dict[str, set[str]]) -> dict[str, set[str]]`**: Validates all protein IDs and term tokens (non-empty, whitespace-free strings), applies `aliases`, resolves OBO `alt_id`s / `obsolete` policy or EC canonicalization, and enforces `unknown` policy. Proteins whose resolved label set is empty are omitted.
* **`closure(annotations: dict[str, set[str]]) -> dict[str, set[str]]`**: Resolves `direct(annotations)` and, when `propagate=True`, adds reflexive ancestors (including each term itself) along the vocabulary hierarchy.
* **`.meta` (`dict[str, Any]`)**: JSON-serializable provenance dictionary containing `name`, `release`, `ontology_release_id`, `path`, `source_sha256`, `aliases_path`, `aliases_sha256`, `mapping_path`, `mapping_sha256`, `relations`, `propagate`, `policies` (`unknown`, `obsolete`), `n_terms`, `n_aliases`, and `n_explicit_mappings`.

---

## `temporal(before, after, old, new, mode)`

```python
temporal(
    before: dict[str, set[str]],
    after: dict[str, set[str]],
    old: Vocabulary,
    new: Vocabulary,
    mode: str,  # "new" | "additional" | "all"
) -> dict[str, Any]
```

### Exact Semantics & Leak Prevention

1. **Release Isolation (`train`)**:
   `train = old.direct(before)`. Only `old` aliases, `old` term space, and `old` obsolete/unknown policies are consulted. Terms introduced in `new`, `new` `replaced_by` pointers, and `new.mapping` are **never** mixed into `train`.
2. **Prior Implied Knowledge Mapped to `new`**:
   For each protein with `train[p]`:
   * Compute its `old` implied set $C_{\text{old}}(p)$ (`old` reflexive ancestor closure if `old.propagate` else `train[p]`).
   * Map every term $t \in C_{\text{old}}(p)$ into `new` primary IDs via `new` in priority order:
     1. Explicit deletion in `new.mapping` (`-` or `NONE`) $\rightarrow \emptyset$,
     2. Explicit target(s) in `new.mapping` (resolved in `new`),
     3. `new` `aliases` table,
     4. `new` OBO resolution (`same`, `alt_id`, or single live `replaced_by` when `new.obsolete == "replace"`), or identity/existence in `ec` / `edges` / `flat`.
   * Close those mapped terms under `new` ($C_{\text{new}}(\text{map}(C_{\text{old}}(p)))$).
3. **Newly Observed Positive Direct Annotations (`test`)**:
   Let `after_direct = new.direct(after)`. For each protein, direct gained terms are:
   $$\text{gained}(p) = \text{after\_direct}[p] \setminus C_{\text{new}}(\text{map}(C_{\text{old}}(p)))$$
   Because $C_{\text{old}}(p)$ includes **old ancestors** before mapping and closes again in `new`, none of the following false positives count as gains:
   * Direct ID renames, `alt_id` merges, `replaced_by` replacements, or explicit 1-to-many splits;
   * Curator restatement of an ancestor that was already implied in `old` (even if an intermediate edge was later re-parented or removed in `new`);
   * Ontology-only parent additions above an existing term in `new`.
4. **Target Selection Modes (`mode`)**:
   Prior annotation status is determined by `bool(train.get(p))` (whether the protein had at least one valid positive annotation in `old`, even if that old term was later retired in `new`):
   * `"new"`: retain `gained(p)` only for proteins with **no** prior positive annotation in `train` (no-knowledge).
   * `"additional"`: retain `gained(p)` only for proteins **with** at least one prior positive annotation in `train` (partial/additional knowledge).
   * `"all"`: retain `gained(p)` for both groups.
5. **Lost Direct Annotations (`removed`)**:
   For each direct term $t_{\text{old}} \in \text{train}[p]$, let $M = \text{map}(t_{\text{old}})$ in `new`:
   * If $M = \emptyset$ (term was deleted/obsoleted in `new` without replacement), it is an **ontology retirement**, counted in `meta["counts"]["retired_unmapped_direct_annotations"]` and **not** reported as an experimental loss in `removed`.
   * Otherwise, any mapped target $t_{\text{new}} \in M$ not present in the `new` closure of `after_direct[p]` is recorded in `removed[p]` (in `new` canonical IDs).
6. **Return Dictionary**:
   * `"train"`: `dict[str, set[str]]` — direct labels in `old` IDs.
   * `"test"`: `dict[str, set[str]]` — direct newly observed positive labels in `new` IDs, filtered by `mode`.
   * `"removed"`: `dict[str, set[str]]` — direct lost labels mapped to `new` IDs.
   * `"meta"`: JSON-serializable diagnostics (`mode`, `old_release`, `new_release`, `vocabulary_name`, `counts`, `mapping_rules_distinct_old_terms`).

Caller responsibilities (intentionally orthogonal to this module): protein accession matching, sequence change filtering, fold assignment, and applying `old.closure(split["train"])` / `new.closure(split["test"])` when propagated matrices are needed.
