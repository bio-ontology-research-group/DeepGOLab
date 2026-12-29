# Ontology (`deepgolab.ontology`)

```python
from deepgolab.ontology import Ontology, rebase_map

go = Ontology.load("go-basic.obo")                 # is_a + part_of; .gz works
go.release_id                                      # 'go:2026-07-26:<8 hex of the file's sha256>'
go.ancestors("GO:0004672")
full = go.propagate(scores, full=True)             # ProteinTermMatrix -> ProteinTermMatrix
ia = go.information_accretion(labels)              # one value per column of `labels`

rb = rebase_map(old_go, new_go, lift=False)
new_scores, report = rb.apply(old_scores)          # not propagated: call new_go.propagate
new_annotations, report = rb.apply_annotations(a)
```

## Conventions

* **Terms** are the non-obsolete `[Term]` stanzas, sorted by id. Alternative ids are accepted by
  `resolve`, `ancestors`, `name` etc.; matrix columns must be primary ids.
* **Relations.** Edges run child -> parent along `relations`. The full `go.obo` (2026-07-26) has 786 `part_of`
  links from molecular function to biological process (go-basic has none); closure and `propagate` follow
  them, so with `go.obo` a function term adds process terms. Load go-basic or use
  `with_relations(("is_a",))` to avoid that. `information_accretion` never follows an edge between
  namespaces (as `ia.py`).
* **depth** is the longest path to a parentless term (root 0). Cycles (possible with `has_part`) are
  handled; terms in a cycle share ancestors and depth.
* **namespaces()** gives, per namespace, the term without `is_a` parent that has most descendants.
* A file without `ontology:` header (GO 2010) takes its name from the file name: pass `name="go"`.
* **propagate** takes the max (labels: OR); values are assumed non-negative. Ancestors that are not
  columns of the input are not created unless `full=True`.

## Information accretion

Clark & Radivojac 2013, `ia(t) = -log2 P(t | all parents of t)`, computed as the CAFA script `ia.py`
(github.com/claradepaolis/InformationAccretion): labels are propagated within a namespace, and
`ia(t) = -log2((n_t + 1) / (n_parents + 1))`. The `+1` is `ia.py`'s dummy protein with all terms. A term
that no protein has, under annotated parents, therefore gets `log2(n_parents + 1)`, not 0.
`pseudocount=0` gives the unsmoothed estimate, in which never annotated terms get 0.

## Rebasing between releases

Applied to each id, in order:

| rule | condition in the new release | result |
|---|---|---|
| `same` | primary, not obsolete | itself |
| `alt_id` | alternative id of a live term | that term |
| `replaced_by` | obsolete, exactly one `replaced_by` that resolves | the replacement |
| `dropped_ambiguous` | several `replaced_by`, or only `consider` | dropped |
| `dropped_obsolete` | obsolete, no usable replacement | dropped |
| `dropped_missing` | id not in the file | dropped |

An alternative id listed on an *obsolete* term (GO does this for terms merged and later obsoleted) is
judged by that term's rules. With `lift=True`, a dropped term goes to its nearest ancestors in the old
release that do map (rule `lifted`; possibly several, ancestors implied by another one are left out).
`apply` merges columns with max and reports terms and non-zero entries per rule. `apply_annotations`
also updates the GO `aspect` column and sets `meta["ontology"]`.

## Tests

`pytest tests/ontology`; `-m "not slow"` skips the real-GO tests, which download releases into
`$PROTFUNC_DATA/ontology` and use `ia.py` from `work/` or `$PROTFUNC_IA_REFERENCE` as oracle.
