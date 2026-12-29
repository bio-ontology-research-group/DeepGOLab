# Ontology work package (branch wp/ontology)

## Built
* `crates/pf-ontology`: streaming OBO parser (`obo.rs`), term graph with SCC-safe closure/order/depth
  (`graph.rs`), parallel max-merge CSR mapping and information accretion (`sparse.rs`), 4 unit tests.
  New dependencies: `rayon`, `flate2`.
* `crates/pf-py/src/ontology.rs`: `Obo`, `Graph`, `map_max`.
* `python/deepgolab/ontology.py`: `Ontology`, `RebaseMap`, `rebase_map`. Nothing registered.
* `tests/ontology/`, `tests/fixtures/ontology/{old,new}.obo`, `docs/ontology.md`.

## Deviations from DESIGN.md / choices
1. **IA of never-annotated terms is not always 0.** DESIGN asks both "never annotated get 0" and "equal
   `ia.py`". `ia.py` adds a dummy protein with all terms, so such a term gets `log2(n_parents+1)`. Default
   = `ia.py` (`pseudocount=1.0`); `pseudocount=0` gives 0 for them. The metrics owner should know this.
2. `information_accretion` returns values aligned with `labels.terms`, propagates the labels itself within
   each namespace along `self.relations`, and requires `kind="labels"`.
3. Rebase: an alt id listed on an obsolete term is judged by that term's obsolete rules, not
   `dropped_missing` (162 of 2016 go-basic ids are like this). `has()` is true for it, `resolve()` None.
4. `lift=True`: several rows per old term in `table`; ancestors implied by another chosen one are removed.
5. `RebaseMap.apply` report: `terms`, `entries` (per rule), `entries_in/out`, `not_in_target`.
6. `depth` = longest path; `propagate` implements only `mode="max"`, values assumed non-negative.
7. Additions: `full=` on propagate, `RebaseMap.lookup/counts`, `len(onto)`.
8. `relations` defaults include `part_of`: with full `go.obo` this propagates MF -> BP (786 edges);
   go-basic has no cross-namespace edges.

## Changes wanted in files I may not edit
* `python/deepgolab/_release.py`: a file without `ontology:` header gets its file name as name
  (`go_2010-01-01:2009-12-23:...`). Possibly strip a trailing date:
  `name = re.sub(r"[_-]\d{4}-\d{2}-\d{2}$", "", name)`. Until then pass `name="go"`.
* `ruff check python tests` with ruff 0.17.8 reports UP035/UP037 etc. in the shared files (`types.py`,
  `hits.py`, `registry.py`, `predictors_base.py`, `tests/test_types.py`); my files are clean. A
  `[tool.ruff.lint] select = ["E", "F", "I", "W"]` or a pinned ruff would settle it.

## Verified
* `pytest tests`: 25 passed (incl. slow); `cargo test -p pf-ontology`: 4 passed; clippy: no warnings.
* Releases loaded: go.obo 2010-01-01 (no go-basic exists for 2010), go-basic 2016-06-01 and 2026-08-05
  (data-version 2016-05-31, 2026-07-26), go.obo 2026-08-05; in `$PROTFUNC_DATA` =
  `/mnt/data2/leechuck/protfunc-data/ontology/` (about 115 MB).
* Closure, ancestors, descendants of 500 random terms equal a pure-Python BFS (2010, 2016, 2026).
* IA equals `ia.py` (commit bee7ebc; source read before running) to 1e-9 for all terms of go-basic 2026
  with 1500 synthetic proteins.
* sha256: aafba59201c3bee0... (2016), b08d45b268b8c24c... (2026 basic).

## Rebase 2016-06-01 -> 2026-08-05 go-basic (old terms: 42819)
| rule | terms |
|---|---|
| same | 33935 |
| alt_id | 1494 |
| replaced_by | 1412 |
| dropped_obsolete | 4732 |
| dropped_ambiguous | 1246 |
| dropped_missing | 0 |

With `lift=True` all 5978 dropped terms are lifted (11224 rows); 34 of them reach only namespace roots.

## Not done / not verified
* No HPO or EC-as-OBO file tested (parser is generic; only GO and fixtures).
* `apply_annotations` tested against a stand-in AnnotationSet, not the real class.
* Old `consider`-only terms are never guessed, as specified.

## Benchmark (56 cores, `work/bench.py`)
```
load go-basic_2026-08-05.obo: 0.258 s
closure (graph build + scipy): 0.057 s           (38092 terms, 486781 pairs)
propagate 500k x all terms: 0.821 s              (nnz 5.0e6 -> 5.3e7)
information_accretion 500k: 0.780 s
propagate 500k x all terms, 100 per protein: 3.064 s   (nnz 5.0e7 -> 3.6e8)
rebase_map 2016->2026 lift: 0.311 s
peak RSS GB 6.7
```
