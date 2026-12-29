# Report: splits and tools (branch wp/splits)

## Built
* `crates/pf-split/src/lib.rs`: union-find components (`u32` ids, deterministic labels), capped single linkage
  (GraphPart step ii), size-aware seeded group-to-fold assignment, CSR builder (symmetric, deduplicated),
  `prune` (GraphPart step iv, move + drop, counts moved/dropped), parallel per-node max identity between two
  folds (leak report). Rayon pool honours `PROTFUNC_THREADS`. 10 Rust tests.
* `crates/pf-py/src/split.rs`: bindings `deepgolab._core.split.{components, capped_single_linkage, assign_groups,
  prune, max_identity_between, DROPPED}` on numpy arrays, GIL released (`py.detach`).
* `python/deepgolab/splits.py`: `random_split, group_split, identity_groups, identity_split, time_split,
  species_split, fixed_split, term_holdout, leak_report` (+ `max_identity_to_fold`, `TermHoldout`), all
  `@register("split", name)`. `python/deepgolab/tools/{__init__,diamond,mmseqs}.py`.
* `docs/splits.md`, tests in `tests/splits`, `tests/tools`, fixture `tests/fixtures/splits/swissprot_215.fasta`
  (47 kB, 215 Swiss-Prot sequences, fetched 2026-12-25 from the UniProt REST stream endpoint; queries and
  sha256 in the README next to it), `tests/splits/bench_splits.py`.
* No earlier partial files existed in the worktree (only the scaffold).

## Deviations from DESIGN.md / decisions
* `time_split(targets, t0_proteins, *, knowledge, aspects, valid_fraction, seed)` takes the targets table and
  t0 proteins as the task prescribes, not `(t0, t1, ontology)`. A PK target is in the test fold (a protein has
  one fold); its t0 labels belong in the metric's `known`; ids in `meta["pk_proteins"]`.
* Threshold is `pident >= min_identity` (DESIGN); `strict=True` gives `>` (needed for "over 50 %" of DeepGOZero).
  Coverage filter: both qcov and tcov >= `min_coverage`.
* `identity_groups(hits, ...)`: for `method="cluster"` the table is `clusters=` or `hits` itself (polars rep/member).
* `identity_split(method="prune")`: initial groups = capped single linkage (cap = smallest fold size) unless
  `clusters=` given. The GraphPart removal factor is read as `clamp(log10(i/100)+1, 0, 1)`, min. one removal
  per iteration (the paper's formula as printed is negative for small i). Dropped proteins stay in the Split with
  fold `"dropped"`. Ties broken by a seeded hash.
* `mmseqs.cluster(..., return_meta=True)` returns `(frame, meta)`; default returns only the polars frame as in DESIGN.
  `min_seq_id` is a fraction (MMseqs2 convention), 50 is rejected.
* Both search wrappers turn UniProt headers (`sp|ACC|NAME`) into accessions (DIAMOND keeps the full id,
  MMseqs2 strips it; without this the two disagree). `pident` is percent in both tools (checked on real output).
* Fractions are of proteins, not of groups (largest group first, deficit rule); DeepGOZero says "81 % of the groups".
* `leak_report` uses `fraction_at_or_above` (>=), reports test-vs-train at top level and valid-train / test-valid under `pairs`.
* Cargo: `cargo add -p pf-split rayon` changed `crates/pf-split/Cargo.toml` and `Cargo.lock` (Cargo.lock is a root
  file; the change is just rayon and its dependencies).

## Not done / not verified
* CD-HIT not wrapped (DeepFRI's tool); GraphPart's class balancing, priority labels and Needleman-Wunsch identity not implemented.
* Parameters of published recipes not stated in the papers are marked as such in `docs/splits.md`
  (DeepGOZero coverage/sensitivity; DeepGO-SE fractions; CLEAN tool; CAFA3 dates are in a figure).
* `mmseqs cluster` mode and `easy-linclust` produce different numbers of clusters on the fixture (7 vs 10 at 50 %);
  tests only check the partition property, not agreement.
* Tool tests ran against diamond 2.1.11 and MMseqs2 15-6f452; other versions untested. Tool-agreement tolerance
  is stated from one 215-sequence, three-family fixture only.
* The cross-tool leak (split with one tool's hits, audited with the other's) was not tested.
* Large-scale tools run (UniProt-size) not tried; the Rust core was benchmarked on synthetic edges only.
* No changes needed in files I may not edit. (`pytest` marker `tools` already exists in pyproject.)

## Tests (real output)
```
$ cargo test -p pf-split --release     -> 10 passed
$ pytest tests/splits                  -> 29 passed (hand-made graphs, 12 random-graph property tests, leak report by hand)
$ pytest tests/tools -m tools          -> 14 passed (real diamond 2.1.11 and mmseqs 15-6f452)
$ pytest tests                         -> 47 passed
$ ruff check (my files) clean; cargo clippy -p pf-split -p pf-py: 0 warnings
```
Measured on the fixture (diamond more-sensitive vs mmseqs -s 5.7, self hits removed): pairs with pident >= 50:
24,704 (diamond) vs 24,702 (mmseqs), 24,702 in common, Jaccard 0.9999; mean |pident difference| over common
pairs 0.13 points (99th percentile 4.7, max 46.6 where the two local alignments cover different stretches).
Test tolerances: Jaccard >= 0.99, mean difference < 0.5.

## Benchmark
`python tests/splits/bench_splits.py` (56 cores; synthetic: 500,000 nodes in 10,059 families, 50,000,000 edges,
identity uniform 20-100 %, threshold 50 %, 0.01 % random cross-family edges, folds 80/10/10):
```
components: 0.78 s -> 6961 groups, largest 110523; assignment 0.000 s
capped single linkage: 1.75 s -> 7025 groups; prune (CSR build + loop): 12.70 s, {'iterations': 17, 'moved': 0, 'moved_events': 0, 'dropped': 16}
folds after prune: [399991, 49996, 49997] dropped 16
max_identity_between (leak report core): 0.16 s; max test->train identity 49.68
total components+assign+prune: 15.2 s     peak RSS 2.9 GB (including the numpy edge arrays)
```
With 10 % random cross-family edges instead, the graph is one component and prune moves 94,203 proteins and
drops 7,723 but ends with a single non-empty fold (GraphPart's documented failure mode for too connected data).
Python-side cost to build the edge arrays from a polars HitTable (join on ids) is not included in these numbers.
