# DeepGO Lab design contract

DeepGO Lab rebuilds published protein function prediction methods from interchangeable parts and scores
any method under any split and metric. Background and literature: `docs/LIBRARY_OUTLINE.md`.
This file fixes the interfaces. If you implement a part, the Python-facing signatures here are binding;
internal Rust design is yours. If a signature turns out to be wrong, do not silently change it: implement
the nearest working thing and write the problem into your REPORT.md.

## Layout and ownership

```
crates/pf-<area>/            pure Rust (no pyo3 types), unit tests with `cargo test -p pf-<area>`
crates/pf-py/src/<area>.rs   pyo3 bindings of that area -> Python submodule deepgolab._core.<area>
crates/pf-py/src/lib.rs      registration only; DO NOT EDIT (all five areas are already registered)
python/deepgolab/types.py     shared types (TermSpace, ProteinTermMatrix, Split, ProteinSet); DO NOT EDIT
python/deepgolab/registry.py  @register(kind, name) / resolve / build; DO NOT EDIT
python/deepgolab/predictors_base.py   Predictor ABC; DO NOT EDIT
python/deepgolab/<module>     the Python API of a part
tests/<area>/                pytest; tests/fixtures/<area>/ small hand-made data (< 200 kB per area)
docs/<area>.md               short user documentation of the part (what, how, which paper conventions)
```

Rust is used where Python is slow or unsafe at scale: parsing, graph closure, sparse propagation, metric
sweeps, graph partitioning, score transfer. Data crosses the boundary as numpy arrays (CSR triplets
`indptr:int64, indices:int32|int64, data:f32`, id arrays as lists of str) — never Python objects per
element in hot loops. Release the GIL (`py.allow_threads`) and use rayon for parallel work; thread count
from env `PROTFUNC_THREADS` (default: all cores).

Storage: Arrow/Parquet for tables, `.npz` for ProteinTermMatrix, memory-mapped `.npy` for pooled
embeddings. Data root: env `PROTFUNC_DATA` (default `~/.cache/protfunc`). Nothing is ever written to `/tmp`.

## Ontology releases (binding rule for every part)

* `Ontology.release_id` = `"<name>:<data-version>:<first 8 hex of sha256 of the file>"`, e.g.
  `go:2016-06-01:3f2a9c1b`. `<data-version>` is the `data-version:` header value with any `releases/`
  prefix removed; if absent, the `date:` header as YYYY-MM-DD; if absent, `unknown`.
* `TermSpace.ontology` holds that id. Functions taking two term-carrying objects call
  `TermSpace.check_same_release` and raise `OntologyMismatch` if they differ. The only way across
  releases is `deepgolab.ontology.rebase` (explicit, reported).
* Annotation sets carry `meta["ontology"]` (release id they are valid for) and `meta["date"]`.

## Part: ontology  (crate pf-ontology, python/deepgolab/ontology.py)

```python
class Ontology:
    @classmethod
    def load(cls, path, name: str | None = None, relations=("is_a", "part_of")) -> "Ontology"
        # OBO 1.2/1.4 (GO go.obo and go-basic.obo, HPO, EC-as-OBO). gz transparently.
        # `relations` = edge types used for ancestors/propagation. "is_a" always available;
        # others from `relationship:` lines (part_of, regulates, positively_regulates, negatively_regulates,
        # has_part, occurs_in ...). Propagation direction is child -> parent along the listed relations.
    release_id: str
    relations: tuple[str, ...]
    terms: np.ndarray            # non-obsolete term ids, sorted; this order defines term_space()
    def term_space(self) -> TermSpace
    def with_relations(self, relations) -> "Ontology"         # same file, other closure
    def name(self, term) -> str ; def namespace(self, term) -> str      # e.g. "molecular_function"
    def namespaces(self) -> dict[str, str]                    # namespace -> root term id
    def is_obsolete(self, term) -> bool ; def has(self, term) -> bool   # has(): primary, alt or obsolete id known
    def resolve(self, term) -> str | None                     # alt_id -> primary; primary -> itself; obsolete/unknown -> None
    def parents(self, term) -> list[tuple[str, str]]          # (relation, parent) direct, all relations in file
    def ancestors(self, term, reflexive=True) -> set[str]     # along self.relations
    def descendants(self, term, reflexive=True) -> set[str]
    def closure(self) -> scipy.sparse.csr_matrix              # bool [n_terms x n_terms], row t -> its ancestors incl. itself
    def depth(self) -> np.ndarray ; def topological_order(self) -> np.ndarray   # parents after children
    def propagate(self, m: ProteinTermMatrix, mode="max") -> ProteinTermMatrix
        # m.terms may be any subset/order of this release; result has the SAME TermSpace as m unless
        # full=True (then term_space()). Each term gets max over itself and its descendants (labels: OR).
    def information_accretion(self, labels: ProteinTermMatrix) -> np.ndarray
        # Clark & Radivojac 2013: ia(t) = -log2( P(t | all parents of t annotated) ), computed on
        # propagated labels; terms never annotated get 0. Must equal the CAFA `ia.py` result.
    def obsolete(self) -> polars.DataFrame   # term, replaced_by(list[str]), consider(list[str])
    def alt_ids(self) -> dict[str, str]

def rebase_map(old: Ontology, new: Ontology, lift: bool = False) -> RebaseMap
class RebaseMap:
    table: polars.DataFrame   # old_term, new_term (null if dropped), rule in {same, alt_id, replaced_by, lifted, dropped_obsolete, dropped_ambiguous, dropped_missing}
    def apply(self, m: ProteinTermMatrix, target_terms: TermSpace | None = None) -> tuple[ProteinTermMatrix, dict]
        # moves columns; several old terms mapping to one new term are merged with max; result is NOT
        # propagated (caller propagates in `new`). report dict: counts of terms and of non-zero entries per rule.
    def apply_annotations(self, a: "AnnotationSet") -> tuple["AnnotationSet", dict]
```
Rebase rules, in order: id present and not obsolete in `new` → same; id is an `alt_id` in `new` → its
primary; obsolete in `new` with exactly one `replaced_by` that resolves → that term; otherwise dropped
(`dropped_ambiguous` if several replaced_by or only `consider`; `dropped_obsolete` if none;
`dropped_missing` if the id is unknown in `new`). With `lift=True`, dropped terms are instead mapped to
the set of their nearest ancestors in `old` (along old.relations) that map by the earlier rules; rule
`lifted`. A term split into several is never guessed.

## Part: annotations and snapshots  (crate pf-annot, python/deepgolab/annotations.py, snapshot.py, datasets/)

```python
EXPERIMENTAL = ("EXP","IDA","IPI","IMP","IGI","IEP","TAS","IC")   # the DeepGO/CAFA3 convention
CAFA_EXPERIMENTAL = ("EXP","IDA","IPI","IMP","IGI","IEP","TAS","IC","HTP","HDA","HMP","HGI","HEP")
class AnnotationSet:
    table: pyarrow.Table   # protein, term, aspect(F/P/C or ""), evidence, qualifier, date(date32|null),
                           # assigned_by, taxon(int32|null), reference, with_from
    meta: dict             # source, ontology (release id or None), date, filters applied
    @classmethod
    def read_gaf(cls, path, db: str | None = "UniProtKB", ontology: Ontology | None = None) -> "AnnotationSet"   # GAF 2.0-2.2, gz ok, multi-GB files streamed in Rust
    @classmethod
    def read_gpad(cls, path, gpi=None, ontology=None) -> "AnnotationSet"
    @classmethod
    def read_uniprot_dat(cls, path, ontology=None) -> tuple["AnnotationSet", "ProteinTable"]   # DR GO lines + evidence + date from DT? (see notes)
    @classmethod
    def from_table(cls, table, meta) -> "AnnotationSet"
    def filter(self, evidence=None, exclude_qualifiers=("NOT",), exclude_terms=(), taxa=None, proteins=None,
               before=None, on_or_after=None) -> "AnnotationSet"    # qualifier match is substring on '|'-separated tokens
    def resolve_terms(self, ontology) -> tuple["AnnotationSet", dict]  # alt_id -> primary, drop obsolete/unknown, count
    def to_labels(self, ontology, proteins=None, propagate=True, terms: TermSpace | None = None) -> ProteinTermMatrix
    def proteins(self) -> np.ndarray
    def save(path) / load(path)        # parquet + metadata

class ProteinTable:   # accession, secondary_accessions(list), entry_name, taxon, sequence, seq_sha1, created, seq_modified, annot_modified
    table: pyarrow.Table

def time_split_targets(t0: AnnotationSet, t1: AnnotationSet, ontology: Ontology, evidence=EXPERIMENTAL)
        -> polars.DataFrame   # protein, aspect, knowledge in {"NK","LK","PK"}, plus label matrices via helper
```
Knowledge classes (CAFA): per aspect, a target is a protein that gains experimental annotation in that
aspect between t0 and t1 (compared after resolving and propagating both in the SAME ontology, so renamed
or re-parented terms are not "new"). NK: no experimental annotation in any aspect at t0. LK: experimental
annotation at t0 in other aspects but none in this aspect. PK: experimental annotation in this aspect at
t0 and new terms at t1 (ground truth = terms not already implied at t0).

Snapshot = a lockfile of resources, each `{name, url, sha256, size, as_of: date, release, path}`:

```python
class Snapshot:
    @classmethod
    def load(cls, yaml_path) -> "Snapshot"
    def fetch(self, names=None) -> None       # download to $PROTFUNC_DATA/resources/<sha256[:2]>/<sha256>/<filename>, verify, resumable; first fetch of an unpinned resource records sha256 into the lockfile
    def path(self, name) -> Path
    def assert_not_after(self, cutoff: date, names=None) -> None   # raises LeakError if any used resource has as_of > cutoff
    def ontology(self, name="go", relations=("is_a","part_of")) -> Ontology
```
`python/deepgolab/datasets/` holds dataset builders registered as `@register("dataset", name)`; each returns
a `Dataset` (proteins: ProteinSet, annotations or labels per aspect, ontology, split(s), meta) built only
from a Snapshot. First builders: `cafa3` (DeepGOPlus's published CAFA3 files), `deepgozero_swissprot`
(DeepGOZero's published 50 %-identity split files), `netgo2`.

## Part: metrics  (crate pf-metrics, python/deepgolab/metrics.py)

All take `pred` (kind="scores") and `truth` (kind="labels") with the same ontology release; rows are
aligned by protein id inside the function (proteins in truth but not in pred count as "no prediction").

```python
def cafa_eval(pred, truth, ontology, *, ia: np.ndarray | None = None, propagate_pred="max", propagate_truth=True,
              exclude_roots=True, thresholds=np.arange(0.01, 1.00, 0.01), per_aspect=True,
              known: ProteinTermMatrix | None = None, n_bootstrap=0, seed=0) -> polars.DataFrame
    # one row per aspect (namespace): n_proteins, fmax, fmax_threshold, precision, recall, coverage,
    # wfmax, wfmax_threshold, smin, smin_threshold (+ *_lo/*_hi when bootstrapping).
    # Definitions = CAFA / cafaeval (Piovesan 2024): pr(t) averaged over proteins with >= 1 prediction
    # at score >= t; rc(t) averaged over ALL benchmark proteins of the aspect; F = 2 pr rc/(pr+rc); wfmax:
    # per-protein precision/recall weighted by IA; smin = min_t sqrt(ru(t)^2 + mi(t)^2), ru/mi = IA mass of
    # missed / wrongly predicted terms averaged over all benchmark proteins. `known` removes terms known at
    # t0 from both sides (PK evaluation). Must match `cafaeval` to 1e-6 on the fixtures.
def cafa_curves(...) -> polars.DataFrame          # aspect, threshold, precision, recall, coverage, wpr, wrc, ru, mi
def deepgo_eval(pred, truth, ontology, ia=None, thresholds=np.arange(0, 1.01, 0.01)) -> polars.DataFrame
    # the evaluation script of DeepGOPlus/DeepGOZero/DeepGO-SE (evaluate.py / evaluate_*.py): differs from
    # cafa_eval in threshold comparison (>=), root handling, which proteins count, Smin normalisation.
    # Reproduce it exactly from their code and state every difference to cafa_eval in docs/metrics.md.
def term_centric(pred, truth, *, min_pos=1) -> polars.DataFrame   # term, n_pos, auroc, aupr ; plus macro means helper
def flat_fmax(pred, truth, thresholds=np.arange(0, 1.01, 0.01)) -> float    # DeepFRI/GearNet/TorchDrug f1_max on a flat label list, no propagation
def pair_aupr(pred, truth) -> float                                 # micro AUPR over all protein-term pairs (TorchDrug area_under_prc)
def macro_aupr(pred, truth) -> float                                # DeepFRI function-centric AUPR
def bootstrap(fn, pred, truth, n=1000, seed=0, **kw)                # paired resampling of proteins
```
Every metric is also registered (`@register("metric", "cafa.fmax")` ...) under an unambiguous name:
`cafa.fmax`, `cafa.wfmax`, `cafa.smin`, `deepgo.fmax`, `deepgo.smin`, `deepgo.aupr`, `term.auroc_macro`,
`term.aupr_macro`, `flat.fmax`, `pair.aupr_micro`. A bare "Fmax" does not exist.

## Part: splits  (crate pf-split, python/deepgolab/splits.py, python/deepgolab/tools/)

```python
# tools: thin, version-recording wrappers around external binaries
tools.diamond.search(query_fasta, target_fasta | db, out, *, sensitivity="more-sensitive", evalue=1e-3, max_target_seqs=0, threads=None, extra=()) -> HitTable
tools.mmseqs.search(...) -> HitTable ; tools.mmseqs.cluster(fasta, min_seq_id, coverage=0.8, cov_mode=0, mode="easy-cluster"|"easy-linclust") -> polars.DataFrame(rep, member)
tools.version(name) -> str
class HitTable:  # Arrow: query, target, pident, length, evalue, bitscore, qlen, tlen, qcov, tcov ; meta: tool, version, command
    save/load (parquet)

def random_split(proteins, fractions={"train":.8,"valid":.1,"test":.1}, seed=0) -> Split
def group_split(proteins, groups, fractions, seed=0) -> Split           # whole groups to one fold
def identity_groups(hits: HitTable, proteins, min_identity=50.0, min_coverage=0.0, method="components") -> np.ndarray
    # "components": connected components of the graph with an edge where pident >= min_identity (DeepGOZero-style grouping)
    # "cluster": use a given representative->member table (CD-HIT/MMseqs/UniRef style)
def identity_split(proteins, hits, min_identity, fractions, seed=0, method="components"|"prune") -> Split
    # "prune" (GraphPart-style): assign clusters, then move or drop ("dropped") proteins until no train-test
    # (and train-valid, valid-test) pair is above the threshold
def time_split(t0, t1, ontology, ...) -> Split      # test = NK/LK/PK targets (meta holds the class per aspect); train = annotated at t0
def species_split(proteins, taxa, test_taxa | holdout_fraction, ...) -> Split
def fixed_split(table | files) -> Split             # published lists
def term_holdout(labels, terms | n, ...)            # zero-shot: remove terms from training labels
def leak_report(split, hits: HitTable, bins=(30, 40, 50, 70, 90, 95)) -> dict
    # per test protein the maximum identity to any train protein (0 if no hit); returns histogram over bins,
    # the max, the fraction of test proteins above each bin, and the hit-table tool/version; also stored in split.leak_report
```

## Part: transfer predictors and baselines  (crate pf-transfer, python/deepgolab/predictors/)

```python
@register("predictor","naive")        NaivePredictor()                 # term frequency in training labels (CAFA naive)
@register("predictor","diamond_score") AlignmentTransfer(view="hits:diamond", score="bitscore_weighted")   # DeepGOPlus DiamondScore: S(q,f)= sum_{s in hits, f in T_s} bitscore(q,s) / sum_{s in hits} bitscore(q,s)
@register("predictor","blast_knn")     AlignmentTransfer(score="max_identity")                              # CAFA BLAST baseline: max pident/100 over hits annotated with f
@register("predictor","embedding_knn") EmbeddingKNN(view="embedding:<id>", k, metric, weighting)            # goPredSim etc.
```
The hits view gives, for a list of query ids, the HitTable rows of those queries against the TRAINING
proteins; `fit` stores the propagated-or-not training labels as given; hits to non-training proteins are
ignored (and counted). Score transfer over millions of hits runs in Rust.

`deepgolab.postprocess`: `@register("postprocess","propagate")`, `"taxon_constraints"`, `"calibrate"`.
`deepgolab.combine`: `@register("combiner","weighted_sum")` (alpha per aspect tuned on validation, DeepGOPlus),
`"logistic_stack"`, `"gbdt_stack"`, `"ltr"`; a combiner is itself a `Predictor` built from predictors.

## Part: neural  (python/deepgolab/features/, python/deepgolab/nn/, extra `nn`)

```python
class Featurizer: id: str ; def compute(self, proteins: ProteinSet) -> view     # cached in EmbeddingStore by content hash
class EmbeddingStore:  # root/<encoder-id>/{index.parquet, pooled.npy (memmap float16/32), residue shards}
    def get(self, ids) -> np.ndarray ; def put(ids, array) ; def missing(ids) -> list
@register("featurizer","onehot") ; ("featurizer","plm")  PLMEmbedding(model="esm2_t33_650M_UR50D", layer=-1, pooling="mean", max_len=1022, device="auto", dtype="float16")
@register("encoder","mlp") ; ("encoder","deepgocnn") ; ...        # torch.nn.Module: batch -> [B, D]
@register("scorer","flat") ; ("scorer","el_embedding") ; ...      # torch.nn.Module: [B, D] -> [B, n_terms] logits or scores
@register("loss","bce") ; ("loss","focal") ; ("loss","asl") ; ...
class NeuralPredictor(Predictor):   # featurizer + encoder + scorer + loss + TrainerConfig -> fit/predict
class TrainerConfig(pydantic): epochs, batch_size, lr, weight_decay, optimizer, scheduler, early_stopping(metric, patience), seed, device("auto"|"cpu"|"cuda"), amp, num_workers
```
Device "auto" = cuda if available else cpu. Everything must run on CPU for tests.

## Part: recipes and CLI  (python/deepgolab/recipe.py, cli.py, recipes/*.yaml)

A recipe is YAML validated by pydantic: `snapshot`, `dataset`, `ontology{relations}`, `labels{evidence,
propagate, min_count}`, `split`, `predictors[]`, `combiner`, `postprocess[]`, `metrics[]`,
`targets[{metric, aspect, value, tolerance, source}]`. `deepgolab run recipe.yaml --out runs/<name>` writes
predictions, a metrics table, `manifest.json` (every release id, sha256, tool version, parameter, seed,
git commit) and `reproduction.md` (published vs obtained, pass/fail per target).

## Coding rules

* Python >= 3.11, type hints, no pandas in library code (polars/pyarrow), ruff-clean, line length 110.
* Tests are real: hand-computed expected values on small fixtures, plus oracle tests against reference
  implementations where one exists. No test that only checks "runs without error".
* No network access in tests unless marked `@pytest.mark.slow`.
* Never invent data, URLs, checksums or numbers. If something cannot be obtained, say so in REPORT.md.

## Shared helpers already written (use, do not re-implement)

* `deepgolab._release.obo_release_id(path, name=None)` and `file_sha256(path)`.
* `deepgolab.hits.HitTable` (polars table: query, target, pident, length, evalue, bitscore, qlen, tlen, qcov, tcov).
* `deepgolab.types`, `deepgolab.registry`, `deepgolab.predictors_base`.
