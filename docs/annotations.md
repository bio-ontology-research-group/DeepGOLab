# Annotations, protein tables and CAFA time splits

`deepgolab.annotations` reads GO annotation files, turns them into label matrices, and builds the
CAFA benchmark sets of a time split. The parsers are in Rust (`crates/pf-annot`); the Python layer
adds filtering, propagation and storage.

```python
from deepgolab.annotations import AnnotationSet, ProteinTable, time_split_targets

a = AnnotationSet.read_gaf("goa_human.gaf.gz")             # gz is detected by magic number
exp = a.filter(evidence=("EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "TAS", "IC"))
labels = exp.to_labels(go, proteins=my_ids, propagate=True)  # ProteinTermMatrix, kind="labels"
```

## The table

`AnnotationSet.table` is a `pyarrow.Table` with one row per annotation line:

| column | type | note |
|---|---|---|
| protein | string | GAF column 2, GPAD column 2 (1.1) or column 1 without its `DB:` prefix (2.0), UniProt primary accession |
| term | string | GO id, verbatim until `resolve_terms` |
| aspect | string | `F`/`P`/`C`, `""` if the file does not say |
| evidence | string | three-letter GO evidence code |
| qualifier | string | `\|`-separated tokens, e.g. `NOT\|involved_in` |
| date | date32, nullable | annotation date |
| assigned_by | string | |
| taxon | int32, nullable | first taxon only |
| reference | string | |
| with_from | string | |

`meta` carries `source`, `format`, `ontology` (release id once resolved), `date`, `header` (the
`!` lines that were kept) and `filters` (every filtering step, in order).

### What each format gives you

**GAF 1.0 / 2.0 / 2.1 / 2.2.** All four are read by the same code: columns 1–15 have the same
meaning in all of them and only the allowed *content* of the qualifier column changed (2.0 allows
`NOT`, `contributes_to`, `colocalizes_with`; 2.2 makes a relation token mandatory). Kept header
keys: `gaf-version`, `date-generated` (also written `Generated` in older GOA files), `go-version`,
`generated-by`, `url`. Column 13 can list several taxa (`taxon:9606|taxon:1`) — only the first is
kept. Column 14 is `YYYYMMDD`; an unparsable date becomes null rather than an error.
`read_gaf(..., db="UniProtKB")` filters on column 1; pass `db=None` to keep every database.

**GPAD 1.1 / 2.0 (+ GPI).** Two columns the format does not have:

* *aspect* — GPAD has no aspect column. Pass `ontology=` (or call `fill_aspect(ontology)`) and it
  is filled from the GO namespace of each term.
* *taxon* — GPAD column 8 is the **interacting** taxon, not the taxon of the gene product. It is
  therefore ignored; the taxon stays null unless a GPI file is given (`read_gpad(..., gpi=...)`),
  from which the gene-product taxon is taken. GPI 1.2 and 2.0 are both read.

GPAD stores evidence as an ECO identifier. We return the three-letter GO code, taken in this
order: the `go_evidence=` annotation property of column 12 (GOA always writes it), else the
published mapping `gaf-eco-mapping-derived.txt`
(<http://purl.obolibrary.org/obo/eco/gaf-eco-mapping-derived.txt>, vendored in
`crates/pf-annot/data/`, downloaded 2026-12-25), else the raw ECO id. GPAD 2.0 relations
(`RO:0002327` …) are translated to the GAF 2.2 qualifier labels (`enables` …) and the negation
column is prefixed as `NOT|`, so the qualifier column means the same thing in all formats.

**UniProtKB flat file (`.dat`).** `read_uniprot_dat` returns `(AnnotationSet, ProteinTable)`. It
reads `ID`, all `AC` lines (first id = primary, the rest secondary), the three `DT` lines
(integrated / sequence version / entry version), `OX`, the `SQ` sequence block and the
`DR   GO; GO:0000000; F:name; IDA:Source.` lines (term, aspect letter, evidence code, source
database, which goes into `assigned_by`).

> **A flat file has no per-annotation date.** The three `DT` dates describe the *entry*, not the
> individual GO annotation, so `date` is null in every row of a flat-file `AnnotationSet`. If you
> need a time split you need GAF (or GPAD), which has a per-annotation date. The entry dates are
> in the `ProteinTable` (`created`, `seq_modified`, `annot_modified`) and are the right thing for
> questions like "which entries changed between two releases".

## Filtering

```python
a.filter(evidence=None, exclude_qualifiers=("NOT",), exclude_terms=(), taxa=None,
         proteins=None, before=None, on_or_after=None, aspects=None)
```

Every given condition must hold. `exclude_qualifiers` matches as a **substring of any
`|`-separated token**, so `"NOT"` removes the bare GAF 2.1 `NOT` and the GAF 2.2
`NOT|involved_in` alike. `before` is strict, `on_or_after` inclusive, and as soon as either is
given, rows whose date is null are dropped (a row with an unknown date cannot be placed in time).
`aspects=` is an addition to the signature in `docs/DESIGN.md`.

`resolve_terms(ontology)` maps alt ids to primary ids and drops obsolete and unknown terms; it
returns the new set and a report (`n_rows_in/out`, `n_renamed`, `n_dropped`, the ten most frequent
dropped ids) and writes `meta["ontology"]`.

`to_labels(ontology, proteins=None, propagate=True, terms=None)` builds the 0/1
`ProteinTermMatrix`. Rows follow `proteins` (unknown ids become all-zero rows); columns follow
`terms` (default `ontology.term_space()`); terms outside the space are ignored. With a restricted
`terms` **and** `propagate=True` the matrix is propagated over the full term space first and only
then restricted, so a kept parent still receives the label of a child that `terms` leaves out.

## ProteinTable

`accession, secondary_accessions, entry_name, taxon, sequence, seq_sha1, created, seq_modified,
annot_modified`. `seq_sha1` is the SHA-1 of the plain upper-case sequence (lowercase hex) — the
same hash UniProt uses to track sequence identity. `sequences(ids)` returns sequences in the order
of `ids`; `to_fasta` / `from_fasta` round-trip accession, entry name and sequence (FASTA headers
`>ACC NAME` and `>sp|ACC|NAME` are both understood).

`match_proteins(old, new)` compares two releases and returns
`old_acc, new_acc, status, seq_changed, ambiguous_merge` with

* `same` — still a primary accession, same sequence hash;
* `sequence_changed` — still primary, different sequence hash;
* `merged` — the old accession is now a *secondary* accession of another entry (`new_acc` is that
  entry; `seq_changed` says whether the sequence also changed);
* `deleted` — the accession is gone;
* `new` — a primary accession in the new release nothing mapped to.

Primary wins over secondary: if an accession is still primary it is never reported as merged, even
when another entry also lists it as secondary. If an old accession is a secondary accession of
several new entries the alphabetically first is taken and `ambiguous_merge` is set.

## Time splits: NK, LK, PK

```python
targets = time_split_targets(t0, t1, ontology, evidence=EXPERIMENTAL)
per_aspect = time_split_ground_truth(t0, t1, ontology)   # {"F": {"targets", "truth", "known"}, ...}
```

Both annotation sets are first filtered to the experimental evidence codes with `NOT` rows
removed, then **resolved in the same ontology and propagated**; only then are they compared. That
is what makes the comparison honest: a term that was renamed (alt id) or re-parented between the
two releases is not reported as new, and a curator who merely states a parent explicitly does not
create a target.

Per aspect, a **target** is a protein with at least one newly implied term at t1. Its knowledge
class is

* **NK** (no knowledge) — no experimental annotation in *any* aspect at t0;
* **LK** (limited knowledge) — experimental annotation at t0 in another aspect, but none in this one;
* **PK** (partial knowledge) — experimental annotation in this aspect already at t0.

`time_split_targets` returns `protein, aspect, knowledge, n_new_terms, n_known_terms`.
`time_split_ground_truth` adds, per aspect, `truth` (the newly implied terms, i.e. propagated t1
minus propagated t0) and `known` (the terms already implied at t0). For NK and LK targets nothing
is known in that aspect, so `truth` is simply the whole propagated t1 annotation — the same matrix
the classical CAFA evaluation uses. For PK targets `truth` holds only the new part, which is
exactly the CAFA partial-knowledge ground truth; `known` is what you hand to
`deepgolab.metrics.cafa_eval(..., known=...)`.

Both matrices use a `TermSpace` restricted to the terms of that aspect, in the order of
`ontology.term_space()`. `exclude_roots=True` drops the three aspect roots from both; the default
is `False`, because removing roots is an evaluation choice and `cafa_eval` makes it itself.

### Which convention this is, and where the papers differ

* **Jiang et al. 2016 (CAFA2)** define only two classes: no-knowledge ("had not had any
  experimentally-verified annotations in any of the GO ontologies at time t0") and
  limited-knowledge ("experimentally annotated in one or two GO ontologies, but not in all three").
  CAFA2 LK targets "became benchmarks only for those ontologies for which there were no prior
  experimental annotations" — so CAFA2 has **no PK class at all**: a protein that already had
  annotations in an aspect was never benchmarked in that aspect.
* **Zhou et al. 2019 (CAFA3)** keep exactly the CAFA2 NK/LK definitions.
* **CAFA-evaluator (Piovesan et al. 2024)** has no notion of knowledge classes; it evaluates
  whatever ground truth it is given, after propagating predictions and ground truth to the roots.
* **`cafa_evaluator_pk` (CAFA4+/CAFA5 edition, commit e386b08, 2026-06-04)** adds the partial
  knowledge setting: a per-protein "known annotations" file whose terms are excluded from the
  evaluation, so that only newly curated terms are scored. Its README states that a known-
  annotations file "will not have an[y] effect in No-Knowledge or Limited-Knowledge evaluation",
  which matches the identity used here (for NK/LK the known set is empty).
* **LAFA (2026)** drops knowledge classes entirely: its test set is all Swiss-Prot proteins with
  unaltered sequences that accumulated experimental annotations between the two releases, and it
  propagates both sides to the aspect roots before evaluating.

**What this implementation does:** the three-class per-aspect scheme of `docs/DESIGN.md`, i.e.
CAFA2's NK and LK plus the CAFA4+/`cafa_evaluator_pk` PK class, with the PK ground truth defined
as propagated(t1) − propagated(t0). It therefore produces CAFA2/CAFA3-compatible NK and LK
benchmark sets *and* the PK sets those challenges did not have. If you want to reproduce CAFA2 or
CAFA3 exactly, drop the PK rows (`targets.filter(pl.col("knowledge") != "PK")`). If you want the
LAFA convention, ignore the `knowledge` column and use every target.

Two deliberate details worth knowing:

* Knowledge classes are decided on **direct** (unpropagated) annotations: "the protein has an
  experimental annotation in aspect X at t0". Propagation would make every annotated protein
  carry the root of its aspect and nothing would change, but using the direct rows keeps the rule
  readable.
* A `NOT`-qualified experimental annotation at t0 is **not** knowledge (it is filtered out before
  anything else), so such a protein can still be an NK target.

## Performance

The readers stream: one pass, no intermediate `String` per field, Arrow buffers built directly and
moved into numpy without a copy. The GIL is released during parsing. Reading the December 2026
`goa_human.gaf.gz` (831,848 rows, 11 MB gzipped) takes **0.41 s — 2.0 M rows/s — at 396 MiB peak
RSS** on the 56-core machine. String columns use Arrow 32-bit offsets, so a single column may not
exceed 2 GiB; the readers raise a `ValueError` instead of producing a corrupt table if it does.
