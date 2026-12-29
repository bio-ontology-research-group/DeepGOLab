# Report: annotations work package (branch `wp/annot`)

Everything the task asks for is implemented, tested and documented. Nothing is left unfinished.

## Files

Rust (`crates/pf-annot/`, pure Rust, 21 unit tests):

| file | what |
|---|---|
| `src/strcol.rs` | `StrCol` = an Arrow string column (values buffer + i32 offsets) built directly in Rust; date parsing for `YYYYMMDD`, `YYYY-MM-DD` and `DD-MON-YYYY` |
| `src/reader.rs` | gzip-or-plain streaming line reader (magic-number detection, `flate2` with the `zlib-rs` backend), tab splitter, trim |
| `src/annot.rs` | `AnnotColumns` (the ten annotation columns + header meta + skipped-line count), taxon parsing |
| `src/gaf.rs` | GAF 1.0/2.0/2.1/2.2 parser, header keys, optional column-1 DB filter |
| `src/gpad.rs` | GPAD 1.1/2.0 parser, GPI 1.2/2.0 reader for the gene-product taxon, RO/BFO relation labels |
| `src/eco.rs` | ECO id → GAF evidence code from the vendored published mapping |
| `src/uniprot.rs` | UniProtKB flat file: `ID`, `AC`, three `DT` lines, `OX`, `SQ`, `DR GO;`; SHA-1 of the sequence |
| `src/compare.rs` | `match_proteins` between two releases |
| `data/gaf-eco-mapping-derived.txt` | 25 kB, downloaded 2026-12-25 from <http://purl.obolibrary.org/obo/eco/gaf-eco-mapping-derived.txt>, `include_str!`-ed |

Bindings and Python:

* `crates/pf-py/src/annot.rs` — `read_gaf`, `read_gpad`, `read_uniprot_dat`, `sequence_sha1`,
  `match_proteins`. Columns cross as numpy arrays; the `Vec`s are *moved* into numpy
  (`into_pyarray`) and wrapped with `pyarrow.Array.from_buffers`, so no Python object is created
  per value and no buffer is copied. The GIL is released during parsing (`py.detach`).
* `python/deepgolab/annotations.py` — `AnnotationSet`, `ProteinTable`, `match_proteins`,
  `time_split_targets`, `time_split_ground_truth`, `EXPERIMENTAL`, `CAFA_EXPERIMENTAL`.
* `docs/annotations.md` — user documentation, incl. the paper comparison for NK/LK/PK.
* `tests/annot/` (39 tests) and `tests/fixtures/annot/` (84 kB).

## Test and benchmark output (real)

```
$ cargo test -p pf-annot
test result: ok. 21 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

$ .venv/bin/python -m pytest -q tests
[benchmark] goa_human.gaf.gz: 831848 rows in 0.43 s = 1.92 M rows/s; peak RSS 402 MiB (+113 MiB)
43 passed in 4.80s          # 39 of them tests/annot, 4 the pre-existing tests/test_types.py

$ .venv/bin/ruff check python/deepgolab/annotations.py tests/annot
All checks passed!

$ cargo clippy -p pf-annot -p pf-py --all-targets
(no warnings)
```

**Benchmark number for the report: 831,848 GAF rows (goa_human.gaf.gz, GOA release
2026-12-02, 11 MB gzipped) parsed in 0.41–0.46 s = 1.8–2.0 M rows/s, 396–403 MiB peak RSS**
(`tests/annot/test_goa_slow.py`, machine: 56 cores, single-threaded parse). Extrapolated, a
3 GB uncompressed Swiss-Prot flat file or a multi-GB GAF stays in the minutes/low-GB range.

The slow test cross-checks row count, distinct proteins, distinct terms and the full evidence-code
histogram against an independent second pass over the same file (the `zcat | awk` role). The awk
reference values for the December 2026 file were, for the record:
`rows 831848, uniprotkb 831848, proteins 19682, terms 17839, IPI 267662, IEA 163636, TAS 110688,
IDA 107932, IBA 68829, ISS 34995, IMP 26406, NAS 19120, EXP 15304, HDA 9421, IGI 1946, IC 1537,
ISA 1440, HTP 1130, IEP 925, RCA 426, ND 266, HMP 92, HEP 42, IKR 30, ISO 18, ISM 3`.
They are not hard-coded in the test — GOA changes monthly — the test recomputes them.

## Deviations from docs/DESIGN.md

1. **`AnnotationSet.filter` has one extra keyword, `aspects=`.** Additive and optional; DESIGN
   allows extra optional keywords.
2. **`read_gaf` / `read_gpad` / `read_uniprot_dat` with `ontology=`** do `resolve_terms` *and*
   `fill_aspect` (DESIGN only says the argument exists). `fill_aspect(ontology)` is public, since
   GPAD has no aspect column at all.
3. **`to_labels(..., terms=TermSpace, propagate=True)`** propagates over the *full* term space and
   restricts afterwards. Propagating inside a restricted space would silently lose the labels of
   children that the restriction drops. Reported here because the DESIGN text does not say which.
4. **The helper for the ground-truth matrices is `time_split_ground_truth`.** DESIGN says
   "plus label matrices via helper" without naming it. It returns
   `{aspect_letter: {"targets", "truth", "known"}}`.
5. **`match_proteins` returns two extra columns**, `seq_changed` (bool, needed for the `merged`
   case, where the status word cannot also carry the sequence change) and `ambiguous_merge`.
6. **`time_split_targets` returns two extra columns**, `n_new_terms` and `n_known_terms`.

## Decisions taken (no questions asked, as instructed)

* **Data crosses as raw Arrow buffers**, not as Python lists and not as Arrow dictionary arrays.
  Consequence: a single string column may not exceed 2 GiB (Arrow i32 offsets). The readers raise
  `ValueError` with the column name instead of producing a corrupt table. Swiss-Prot sequences are
  ~200 MB, GOA columns far less, so the limit is not reachable in practice.
* **GPAD taxon.** GPAD column 8 is the *interacting* taxon, not the taxon of the gene product. It
  is ignored; `taxon` is null unless a GPI file is supplied.
* **GPAD evidence.** Returned as the three-letter GO code: `go_evidence=` from column 12 first,
  then the published ECO mapping, then the raw ECO id. The mapping file is vendored rather than
  downloaded at runtime (tests must not touch the network).
* **GPAD 2.0 identifiers** are stripped of their `DB:` prefix (`UniProtKB:P12345` → `P12345`) so
  that the `protein` column means the same thing in every format. A `GO:` prefix is never stripped.
* **Qualifiers are normalised to the GAF 2.2 shape** in GPAD 2.0: negation + relation label joined
  with `|` (`NOT|part_of`), relation ids translated via a built-in RO/BFO table, unknown ids kept
  verbatim.
* **Dates.** Unparsable dates become null rather than an error; any date filter additionally drops
  null-date rows (a row with an unknown date cannot be placed in time).
* **Knowledge classes use direct, unpropagated annotations** ("has an experimental annotation in
  this aspect at t0"); a `NOT`-qualified annotation is not knowledge.
* **`exclude_roots` defaults to `False`** in the ground-truth matrices: root removal is an
  evaluation choice and `metrics.cafa_eval` already has `exclude_roots=True`.
* **PK ground truth = propagated(t1) − propagated(t0)**, matching `cafa_evaluator_pk`. For NK/LK
  the known set is empty, so the same formula gives the classical CAFA ground truth; the code
  path is therefore uniform.
* **Which convention is implemented** (also in `docs/annotations.md`): CAFA2/CAFA3 NK and LK
  (Jiang 2016; Zhou 2019 repeats them) *plus* the PK class of the CAFA4+/CAFA5 evaluator
  (`cafa_evaluator_pk`, commit e386b08). CAFA2 and CAFA3 have **no** PK class — an LK target was
  benchmarked only in aspects without prior annotation. CAFA-evaluator (Piovesan 2024) has no
  knowledge classes at all, and LAFA (2026) drops them too (all Swiss-Prot proteins with unaltered
  sequences that gained experimental annotations). Filtering out the PK rows reproduces CAFA2/3.
* **`seq_sha1`** is the SHA-1 of the plain upper-case sequence (lowercase hex), computed in Rust.
* **Fixture budget.** The five real Swiss-Prot entries are stored gzipped
  (`swissprot5.dat.gz`, 34 kB) instead of plain (114 kB) to stay well inside the 200 kB limit; the
  uncompressed code path is covered by the small hand-written `release_old.dat`.

## Not done / not verified

* **No `Snapshot`, no `datasets/`** — explicitly not mine.
* **`Ontology` is a stand-in.** `tests/annot/stub_ontology.py` implements only the five members
  the task allows (`release_id`, `resolve`, `term_space`, `propagate`, `namespace`, `namespaces`)
  on a 13-term hand-drawn graph. The code has therefore **never been run against a real `go.obo`
  Ontology**; the first merge should repeat `tests/annot/test_time_split.py` with the real class.
  In particular, the stub's `propagate` is a dense loop; the real one must be the sparse closure.
* **`match_proteins` has not been run on two real UniProt releases** (that needs two multi-GB
  flat files; only the current release was downloaded). It is tested on hand-made files that
  cover all five statuses plus the ambiguous and primary-wins-over-secondary cases.
* **GPAD has not been tested on a real GOA GPAD file**, only on hand-made fixtures: the current
  `goa_human.gpa.gz` was not downloaded (the task names only the GAF file). The ECO mapping and
  the relation table are the published ones, but a real-file cross-check is still missing.
* **GAF 1.0** is read by the same code path (15 columns) and covered by one Rust unit test, but no
  real GAF 1.0 file was available.
* The benchmark is single-threaded; `PROTFUNC_THREADS`/rayon are not used in this area, because
  gzip decompression of one stream is inherently serial and the parse is already I/O-bound at
  2 M rows/s.

## Changes needed in files I may not edit

None required to build or test. Two optional suggestions for the supervisor:

1. `.gitignore` — add a line `*.log` (the agent runner drops `run-claude-opus-5.log` into the
   worktree root; I deleted it rather than committing it).
2. `pyproject.toml`, `[tool.pytest.ini_options]` — consider
   `addopts = "-m 'not slow'"` so the default run does not touch downloaded data. Right now
   `tests/annot/test_goa_slow.py` runs whenever `goa_human.gaf.gz` happens to be present and
   skips otherwise, which is safe but makes the default suite ~4 s slower on this machine.

## Data downloaded

* `/mnt/data2/leechuck/protfunc-data/goa/goa_human.gaf.gz`, 11 MB, from
  <https://ftp.ebi.ac.uk/pub/databases/GO/goa/HUMAN/goa_human.gaf.gz> (release 2026-12-02).
* Five Swiss-Prot entries from `https://rest.uniprot.org/uniprotkb/<ACC>.txt`
  (P62593, P0A7G6, Q9Y5J3, P0A786, P9WNK5), concatenated and gzipped into the fixture.
* `gaf-eco-mapping-derived.txt` from the ECO permanent URL, vendored in the crate.
