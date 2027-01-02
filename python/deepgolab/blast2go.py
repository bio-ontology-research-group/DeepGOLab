"""Blast2GO homology and domain annotation rule (Conesa et al. 2005; Götz et al. 2008).

Implements the published Blast2GO pipeline from precomputed sequence-alignment hits and optional
domain/InterPro tables through GO mapping, evidence-code weighting, DAG abstraction scoring,
most-specific-per-branch selection, InterPro merging, Annex augmentation, and true-path pruning.

Primary references:
- Conesa A et al. (2005) Bioinformatics 21(18):3674-3676, DOI: 10.1093/bioinformatics/bti610
- Götz S et al. (2008) Nucleic Acids Res 36(10):3420-3435, DOI: 10.1093/nar/gkn176
- Conesa A, Götz S (2008) Int J Plant Genomics 2008:619832, DOI: 10.1155/2008/619832
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from deepgolab.annotations import AnnotationSet, ProteinTable
from deepgolab.hits import HitTable
from deepgolab.metrics import cafa_eval, deepgo_eval
from deepgolab.ontology import Ontology
from deepgolab.predictors.mapping import read_mapping
from deepgolab.types import ProteinTermMatrix, TermSpace

__all__ = [
    "ANNOTATION_STYLES",
    "ASPECT_NAMESPACES",
    "DEFAULT_EVIDENCE_WEIGHTS",
    "DEFAULT_PARAMS",
    "Blast2GOResult",
    "annotate_blast2go",
    "prune_to_most_specific",
    "run",
    "validate_params",
]

ASPECT_NAMESPACES: dict[str, str] = {
    "mf": "molecular_function",
    "bp": "biological_process",
    "cc": "cellular_component",
}

#: Götz et al. (2008) Table 3 default evidence-code weights, extended with modern GO codes.
DEFAULT_EVIDENCE_WEIGHTS: dict[str, float] = {
    "EXP": 1.0,
    "IDA": 1.0,
    "IMP": 1.0,
    "IGI": 1.0,
    "IPI": 1.0,
    "IEP": 1.0,
    "HTP": 1.0,
    "HDA": 1.0,
    "HMP": 1.0,
    "HGI": 1.0,
    "HEP": 1.0,
    "TAS": 0.9,
    "NAS": 0.9,
    "IC": 0.9,
    "ISS": 0.9,
    "RCA": 0.9,
    "ISO": 0.9,
    "ISA": 0.9,
    "ISM": 0.9,
    "IGC": 0.9,
    "IBA": 0.9,
    "IBD": 0.9,
    "IKR": 0.9,
    "IRD": 0.9,
    "IEA": 0.7,
    "ND": 0.5,
    "NR": 0.5,
}

#: Named configurations from Götz et al. (2008) Table 2.
ANNOTATION_STYLES: dict[str, dict[str, Any]] = {
    "default": {"evalue_cutoff": 1.0e-6, "annotation_cutoff": 55.0, "go_weight": 5.0},
    "strict": {
        "evalue_cutoff": 1.0e-10,
        "annotation_cutoff": 75.0,
        "go_weight": 0.0,
        "zero_evidence": ("IEA", "ND", "NR"),
    },
    "manual_default": {
        "evalue_cutoff": 1.0e-6,
        "annotation_cutoff": 55.0,
        "go_weight": 5.0,
        "zero_evidence": ("IEA", "ND", "NR"),
    },
    "manual_all": {
        "evalue_cutoff": 1.0e-6,
        "annotation_cutoff": 1.0,
        "go_weight": 0.0,
        "zero_evidence": ("IEA", "ND", "NR"),
    },
    "automatic": {
        "evalue_cutoff": 1.0e-3,
        "annotation_cutoff": 75.0,
        "go_weight": 5.0,
        "all_evidence_to_one": True,
    },
    "generous": {
        "evalue_cutoff": 1.0e-3,
        "annotation_cutoff": 55.0,
        "go_weight": 10.0,
        "all_evidence_to_one": True,
    },
    "all_mapping": {
        "evalue_cutoff": 1.0,
        "annotation_cutoff": 0.0,
        "go_weight": 0.0,
        "all_evidence_to_one": True,
    },
}

DEFAULT_PARAMS: dict[str, Any] = {
    "style": None,
    "evalue_cutoff": 1.0e-6,
    "annotation_cutoff": 55.0,
    "go_weight": 5.0,
    "max_hits": 20,
    "min_hsp_length": 33,
    "hsp_hit_coverage": 0.0,
    "exclude_self": False,
    "exclude_root": True,
    "use_domains": True,
    "use_annex": True,
    "domain_score": 100.0,
    "score_scale_min": 100.0,
    "propagate_scores": True,
    "abstraction_count": "unified_minus_one",
    "score_output": "selected",
    "relations": ["is_a", "part_of"],
    "default_evidence_weight": 0.5,
    "evidence_weights": dict(DEFAULT_EVIDENCE_WEIGHTS),
}

_OPTIONAL_FILE_KEYS: frozenset[str] = frozenset(
    {
        "ontology_file",
        "annotations_file",
        "hits_file",
        "domain_hits_file",
        "domain_mapping_file",
        "domain_go_file",
        "annex_file",
        "queries_file",
        "truth_file",
        "gaf_db",
    }
)
_KNOWN_GO_RELATIONS: frozenset[str] = frozenset(
    {"is_a", "part_of", "regulates", "positively_regulates", "negatively_regulates", "occurs_in"}
)


@dataclass
class AspectDAG:
    """Single-namespace GO subgraph closed strictly along the configured relations."""

    namespace: str
    root: str | None
    terms: list[str]
    term_set: frozenset[str]
    parents: dict[str, tuple[str, ...]]
    ancestors: dict[str, frozenset[str]]  # reflexive
    strict_ancestors: dict[str, frozenset[str]]  # non-reflexive
    descendants: dict[str, frozenset[str]]  # reflexive
    strict_descendants: dict[str, frozenset[str]]  # non-reflexive


@dataclass
class CandidateNodeScore:
    """Blast2GO score decomposition AS(t) = DT(t) + AT(t) for one (query, term) pair."""

    term: str
    annotation_score: float
    direct_term: float
    abstraction_term: float
    selected_by_blast: bool


@dataclass
class Blast2GOResult:
    """Complete per-aspect Blast2GO annotation result."""

    queries: list[str]
    term_space: TermSpace
    candidate_scores: dict[str, dict[str, CandidateNodeScore]]
    final_leaves: dict[str, dict[str, tuple[float, float, float, str]]]
    leaf_matrix: ProteinTermMatrix
    propagated_matrix: ProteinTermMatrix
    score_matrix: ProteinTermMatrix
    counts: dict[str, int]
    limitations: list[str]


def build_aspect_dag(ontology: Ontology, aspect: str, relations: Sequence[str]) -> AspectDAG:
    """Extract a single-aspect GO DAG using only within-namespace edges from ``relations``."""
    asp = aspect.lower()
    if asp not in ASPECT_NAMESPACES:
        raise ValueError(f"Unsupported GO aspect {aspect!r}; expected one of {sorted(ASPECT_NAMESPACES)}")
    namespace = ASPECT_NAMESPACES[asp]
    rel_set = frozenset(relations)
    terms = sorted(t for t in ontology.terms.tolist() if ontology.namespace(t) == namespace)
    term_set = frozenset(terms)
    root = ontology.namespaces().get(namespace)

    parents: dict[str, tuple[str, ...]] = {}
    children: dict[str, list[str]] = defaultdict(list)
    for t in terms:
        ps: list[str] = []
        for rel, p_raw in ontology.parents(t):
            if rel not in rel_set:
                continue
            p = ontology.resolve(p_raw)
            if p is not None and p != t and p in term_set and p not in ps:
                ps.append(p)
                children[p].append(t)
        parents[t] = tuple(ps)

    ancestors: dict[str, frozenset[str]] = {}
    strict_ancestors: dict[str, frozenset[str]] = {}
    for t in terms:
        seen: set[str] = set()
        q = deque(parents[t])
        while q:
            cur = q.popleft()
            if cur in seen or cur == t:
                continue
            seen.add(cur)
            q.extend(parents[cur])
        strict_ancestors[t] = frozenset(seen)
        ancestors[t] = frozenset(seen | {t})

    strict_desc_lists: dict[str, set[str]] = {t: set() for t in terms}
    for t in terms:
        for anc in strict_ancestors[t]:
            strict_desc_lists[anc].add(t)

    strict_descendants = {t: frozenset(strict_desc_lists[t]) for t in terms}
    descendants = {t: frozenset(strict_desc_lists[t] | {t}) for t in terms}
    return AspectDAG(
        namespace=namespace,
        root=root,
        terms=terms,
        term_set=term_set,
        parents=parents,
        ancestors=ancestors,
        strict_ancestors=strict_ancestors,
        descendants=descendants,
        strict_descendants=strict_descendants,
    )


def prune_to_most_specific(
    terms: Iterable[str],
    strict_ancestors: Mapping[str, frozenset[str]],
) -> set[str]:
    """Blast2GO true-path coherency / ``mostSpecificGO`` pruning.

    Removes any term that has at least one strict descendant also present in ``terms``.
    """
    term_set = set(terms)
    redundant: set[str] = set()
    for t in term_set:
        redundant.update(strict_ancestors.get(t, frozenset()))
    return term_set - redundant


def _strip_uniprot_pipe(acc: str, known: set[str] | None = None) -> str:
    acc = acc.strip()
    if known is not None and acc in known:
        return acc
    if acc.count("|") >= 2:
        parts = acc.split("|")
        if parts[0] in ("sp", "tr") and parts[1]:
            return parts[1]
        if known is not None and parts[1] in known:
            return parts[1]
    return acc


def _validate_relative_file_arg(key: str, val: Any) -> None:
    if val is None:
        return
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{key} must be a non-empty relative path string")
    if key == "gaf_db":
        return
    p = Path(val)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"{key} must be a relative path within root without '..': {val!r}")


def _resolve_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw_cfg = dict(config or {})
    allowed = set(DEFAULT_PARAMS) | _OPTIONAL_FILE_KEYS
    unknown = sorted(set(raw_cfg) - allowed)
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {unknown}")

    cfg = dict(DEFAULT_PARAMS)
    cfg["evidence_weights"] = dict(DEFAULT_EVIDENCE_WEIGHTS)
    cfg["relations"] = list(DEFAULT_PARAMS["relations"])
    user = dict(raw_cfg)

    style_name = user.pop("style", None)
    cfg["style"] = style_name
    user_ev = user.pop("evidence_weights", None)
    cfg.update(user)
    if user_ev is not None:
        if not isinstance(user_ev, Mapping):
            raise ValueError("evidence_weights must be a mapping of evidence_code -> weight")
        merged_ev = dict(cfg["evidence_weights"])
        for k, v in user_ev.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)) or float(v) < 0.0:
                raise ValueError(f"evidence_weights[{k!r}] must be a finite non-negative float, got {v!r}")
            merged_ev[str(k).upper()] = float(v)
        cfg["evidence_weights"] = merged_ev

    for bool_key in ("exclude_self", "exclude_root", "use_domains", "use_annex", "propagate_scores"):
        if not isinstance(cfg[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean, got {cfg[bool_key]!r}")

    if cfg["evalue_cutoff"] is not None:
        evc = cfg["evalue_cutoff"]
        if isinstance(evc, bool) or not isinstance(evc, (int, float)) or not np.isfinite(float(evc)) or float(evc) <= 0.0:
            raise ValueError("evalue_cutoff must be a positive finite float or None")
        cfg["evalue_cutoff"] = float(evc)

    for nonneg_f in ("annotation_cutoff", "go_weight", "hsp_hit_coverage", "default_evidence_weight"):
        v = cfg[nonneg_f]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)) or float(v) < 0.0:
            raise ValueError(f"{nonneg_f} must be a finite non-negative float, got {v!r}")
        cfg[nonneg_f] = float(v)

    for pos_f in ("domain_score", "score_scale_min"):
        v = cfg[pos_f]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(float(v)) or float(v) <= 0.0:
            raise ValueError(f"{pos_f} must be a finite positive float, got {v!r}")
        cfg[pos_f] = float(v)

    if isinstance(cfg["min_hsp_length"], bool) or not isinstance(cfg["min_hsp_length"], int) or cfg["min_hsp_length"] < 0:
        raise ValueError("min_hsp_length must be a non-negative integer")

    if style_name is not None:
        if style_name not in ANNOTATION_STYLES:
            raise ValueError(f"Unknown Blast2GO style {style_name!r}; expected {sorted(ANNOTATION_STYLES)}")
        spec = dict(ANNOTATION_STYLES[style_name])
        zero_ev = spec.pop("zero_evidence", ())
        all_one = spec.pop("all_evidence_to_one", False)
        for k, v in spec.items():
            if k not in raw_cfg or raw_cfg[k] == DEFAULT_PARAMS.get(k):
                cfg[k] = v
        raw_ev = raw_cfg.get("evidence_weights") or {}
        if all_one:
            for k in list(cfg["evidence_weights"]):
                if k not in raw_ev or raw_ev[k] == DEFAULT_EVIDENCE_WEIGHTS.get(k):
                    cfg["evidence_weights"][k] = 1.0
            if (
                "default_evidence_weight" not in raw_cfg
                or raw_cfg["default_evidence_weight"] == DEFAULT_PARAMS["default_evidence_weight"]
            ):
                cfg["default_evidence_weight"] = 1.0
        for code in zero_ev:
            if code not in raw_ev or raw_ev[code] == DEFAULT_EVIDENCE_WEIGHTS.get(code):
                cfg["evidence_weights"][code] = 0.0

    if cfg["abstraction_count"] not in ("unified_minus_one", "strict_descendants", "subdag_nodes"):
        raise ValueError(
            "abstraction_count must be 'unified_minus_one', 'strict_descendants', or 'subdag_nodes'"
        )
    if cfg["score_output"] not in ("selected", "all_candidates"):
        raise ValueError("score_output must be 'selected' or 'all_candidates'")
    if cfg["max_hits"] is not None:
        if isinstance(cfg["max_hits"], bool) or not isinstance(cfg["max_hits"], int) or cfg["max_hits"] < 1:
            raise ValueError("max_hits must be an integer >= 1 or None")
    if float(cfg["hsp_hit_coverage"]) > 100.0:
        raise ValueError("hsp_hit_coverage must be in [0, 100]")

    rels = cfg["relations"]
    if isinstance(rels, (str, bytes)) or not isinstance(rels, Sequence) or not rels:
        raise ValueError("relations must be a non-empty list of GO relation names")
    clean_rels: list[str] = []
    for r in rels:
        if not isinstance(r, str) or r not in _KNOWN_GO_RELATIONS:
            raise ValueError(f"Invalid GO relation {r!r}; expected one of {sorted(_KNOWN_GO_RELATIONS)}")
        if r not in clean_rels:
            clean_rels.append(r)
    cfg["relations"] = clean_rels

    for fkey in _OPTIONAL_FILE_KEYS:
        if fkey in cfg:
            _validate_relative_file_arg(fkey, cfg.get(fkey))

    if (
        not cfg["use_domains"]
        and "domain_score" in raw_cfg
        and cfg["domain_score"] != DEFAULT_PARAMS["domain_score"]
    ):
        raise ValueError("domain_score has no effect when use_domains=False")
    return cfg


validate_params = _resolve_params


def _find_file(root: Path, configured: str | None, candidates: Sequence[str]) -> Path | None:
    if configured is not None:
        _validate_relative_file_arg("configured_file", configured)
        root_res = root.resolve()
        p = (root / configured).resolve()
        if not p.is_relative_to(root_res):
            raise ValueError(f"Configured file {configured!r} escapes input root {root}")
        if not p.is_file():
            raise FileNotFoundError(f"Configured file {p} does not exist")
        return root / configured
    for name in candidates:
        p = root / name
        if p.is_file():
            return p
    return None


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_ontology(root: Path, config: Mapping[str, Any]) -> Ontology:
    relations = tuple(config.get("relations", ("is_a", "part_of")))
    path = _find_file(root, config.get("ontology_file"), ("go.obo", "go-basic.obo", "data/go.obo"))
    if path is None:
        raise FileNotFoundError(f"No ontology file (go.obo or go-basic.obo) found under {root}")
    return Ontology.load(path, relations=relations)


def load_reference_annotations(
    root: Path,
    ontology: Ontology,
    config: Mapping[str, Any],
) -> tuple[list[tuple[str, str, str]], dict[str, int]]:
    """Load reference annotations as resolved ``(protein, primary_term, evidence)`` triples."""
    path = _find_file(
        root,
        config.get("annotations_file"),
        (
            "annotations.parquet",
            "annotations.gaf.gz",
            "annotations.gaf",
            "goa_uniprot_all.gaf.gz",
            "goa_uniprot_all.gaf",
            "annotations.gpad",
            "annotations.tsv",
            "goa.tsv",
        ),
    )
    if path is None:
        raise FileNotFoundError(
            f"No reference annotations file (annotations.parquet/.gaf/.tsv) found under {root}"
        )

    rows_in = 0
    neg_dropped = 0
    unres_dropped = 0
    records: list[tuple[str, str, str]] = []

    name_lower = path.name.lower()
    if name_lower.endswith(".parquet"):
        ann = AnnotationSet.load(path)
        rows_in = len(ann)
        filtered = ann.filter(exclude_qualifiers=("NOT",))
        neg_dropped = rows_in - len(filtered)
        resolved, rep = filtered.resolve_terms(ontology)
        unres_dropped = int(rep["n_dropped"])
        prots = resolved.table.column("protein").to_pylist()
        terms = resolved.table.column("term").to_pylist()
        evs = resolved.table.column("evidence").to_pylist()
        records = [
            (str(p), str(t), (str(e).strip().upper() if e else "NR"))
            for p, t, e in zip(prots, terms, evs)
        ]
    elif ".gaf" in name_lower:
        ann = AnnotationSet.read_gaf(path, db=config.get("gaf_db"))
        rows_in = len(ann)
        filtered = ann.filter(exclude_qualifiers=("NOT",))
        neg_dropped = rows_in - len(filtered)
        resolved, rep = filtered.resolve_terms(ontology)
        unres_dropped = int(rep["n_dropped"])
        prots = resolved.table.column("protein").to_pylist()
        terms = resolved.table.column("term").to_pylist()
        evs = resolved.table.column("evidence").to_pylist()
        records = [
            (str(p), str(t), (str(e).strip().upper() if e else "NR"))
            for p, t, e in zip(prots, terms, evs)
        ]
    elif name_lower.endswith(".gpad"):
        ann = AnnotationSet.read_gpad(path)
        rows_in = len(ann)
        filtered = ann.filter(exclude_qualifiers=("NOT",))
        neg_dropped = rows_in - len(filtered)
        resolved, rep = filtered.resolve_terms(ontology)
        unres_dropped = int(rep["n_dropped"])
        prots = resolved.table.column("protein").to_pylist()
        terms = resolved.table.column("term").to_pylist()
        evs = resolved.table.column("evidence").to_pylist()
        records = [
            (str(p), str(t), (str(e).strip().upper() if e else "NR"))
            for p, t, e in zip(prots, terms, evs)
        ]
    else:
        with _open_text(path) as f:
            reader = csv.reader(f, delimiter="\t")
            header: list[str] | None = None
            for raw in reader:
                if not raw or raw[0].startswith("#") or raw[0].startswith("!"):
                    continue
                if header is None and raw[0].strip().lower() in ("protein", "accession", "gene", "target"):
                    header = [c.strip().lower() for c in raw]
                    continue
                rows_in += 1
                if header is not None:
                    row_map = {header[i]: raw[i].strip() for i in range(min(len(header), len(raw)))}
                    prot = (
                        row_map.get("protein")
                        or row_map.get("accession")
                        or row_map.get("target")
                        or row_map.get("gene")
                        or ""
                    )
                    term_raw = row_map.get("term") or row_map.get("go") or row_map.get("go_term") or ""
                    ev = (row_map.get("evidence") or row_map.get("ec") or "IEA").upper()
                    qual = row_map.get("qualifier") or ""
                else:
                    prot = raw[0].strip()
                    term_raw = raw[1].strip() if len(raw) > 1 else ""
                    ev = raw[2].strip().upper() if len(raw) > 2 and raw[2].strip() else "IEA"
                    qual = raw[3].strip() if len(raw) > 3 else ""
                if any("NOT" in tok.upper() for tok in qual.split("|") if tok):
                    neg_dropped += 1
                    continue
                term = ontology.resolve(term_raw)
                if term is None:
                    unres_dropped += 1
                    continue
                records.append((prot, term, ev or "NR"))

    stats = {
        "reference_rows_in": rows_in,
        "reference_rows_negative_dropped": neg_dropped,
        "reference_rows_unresolved_dropped": unres_dropped,
        "reference_rows_resolved": len(records),
        "reference_proteins": len({p for p, _, _ in records}),
    }
    return records, stats


def load_alignment_hits(
    root: Path,
    aspect: str,
    known_targets: set[str],
    config: Mapping[str, Any],
) -> pl.DataFrame:
    """Load precomputed BLAST / DIAMOND hit table from Parquet or TSV / ``--outfmt 6``."""
    asp = aspect.lower()
    path = _find_file(
        root,
        config.get("hits_file"),
        (
            f"{asp}-hits.parquet",
            "hits.parquet",
            f"{asp}-hits.tsv",
            "hits.tsv",
            "blast.tsv",
            "blast.tab",
            "diamond.tsv",
            "diamond.tab",
        ),
    )
    if path is None:
        raise FileNotFoundError(f"No sequence alignment hit table found under {root}")

    if path.suffix.lower() == ".parquet":
        df = HitTable.load(path).table
    else:
        rows: list[dict[str, Any]] = []
        with _open_text(path) as f:
            reader = csv.reader(f, delimiter="\t")
            header: list[str] | None = None
            for raw in reader:
                if not raw or raw[0].startswith("#"):
                    continue
                first_low = raw[0].strip().lower()
                if header is None and first_low in ("query", "qseqid", "qacc"):
                    alias = {
                        "qseqid": "query",
                        "qacc": "query",
                        "sseqid": "target",
                        "sacc": "target",
                        "slen": "tlen",
                    }
                    header = [alias.get(c.strip().lower(), c.strip().lower()) for c in raw]
                    continue
                if header is not None:
                    d: dict[str, Any] = {}
                    for idx, col in enumerate(header):
                        if idx >= len(raw) or raw[idx].strip() == "":
                            continue
                        val = raw[idx].strip()
                        if col in ("query", "target"):
                            d[col] = val
                        elif col in ("length", "qlen", "tlen", "qstart", "qend", "sstart", "send"):
                            d[col] = int(float(val))
                        elif col in ("pident", "ppos", "evalue", "bitscore", "qcov", "tcov"):
                            d[col] = float(val)
                    rows.append(d)
                else:
                    if len(raw) < 12:
                        raise ValueError(
                            f"Headerless hit table {path} needs >= 12 BLAST outfmt 6 columns, got {len(raw)}"
                        )
                    d = {
                        "query": raw[0].strip(),
                        "target": raw[1].strip(),
                        "pident": float(raw[2]),
                        "length": int(float(raw[3])),
                        "qstart": int(float(raw[6])),
                        "qend": int(float(raw[7])),
                        "sstart": int(float(raw[8])),
                        "send": int(float(raw[9])),
                        "evalue": float(raw[10]),
                        "bitscore": float(raw[11]),
                    }
                    if len(raw) >= 13 and raw[12].strip():
                        d["ppos"] = float(raw[12])
                    rows.append(d)

        if not rows:
            df = pl.DataFrame(
                schema={
                    "query": pl.Utf8,
                    "target": pl.Utf8,
                    "pident": pl.Float64,
                    "length": pl.Int32,
                    "evalue": pl.Float64,
                    "bitscore": pl.Float64,
                }
            )
        else:
            df = pl.DataFrame(rows)

    if "tcov" not in df.columns and {"sstart", "send", "tlen"}.issubset(df.columns):
        df = df.with_columns(
            (
                ((pl.col("send") - pl.col("sstart")).abs() + 1).cast(pl.Float64)
                / pl.col("tlen").cast(pl.Float64)
                * 100.0
            )
            .clip(0.0, 100.0)
            .alias("tcov")
        )

    if df.height > 0:
        targets = [_strip_uniprot_pipe(str(t), known_targets) for t in df["target"].to_list()]
        queries = [_strip_uniprot_pipe(str(q)) for q in df["query"].to_list()]
        df = df.with_columns(
            pl.Series("query", queries, dtype=pl.Utf8),
            pl.Series("target", targets, dtype=pl.Utf8),
        )
    return df


def _load_signature_mapping(path: Path) -> dict[str, list[str]]:
    """Load InterPro2GO / Pfam2GO or 2-column ``signature<TAB>GO:xxxxxxx`` mapping."""
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("!") or s.startswith("#"):
            continue
        if ">" in s and "; GO:" in s:
            return read_mapping(path)
        break
    mapping: dict[str, list[str]] = defaultdict(list)
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("!") or s.startswith("#"):
            continue
        parts = s.split("\t") if "\t" in s else s.split()
        if len(parts) >= 2 and parts[0].lower() not in ("signature", "domain", "interpro", "pfam"):
            sig = parts[0].split(":")[-1].split(".")[0]
            for go in parts[1].replace(",", "|").split("|"):
                go = go.strip()
                if go.startswith("GO:"):
                    mapping[sig].append(go)
    return dict(mapping)


def load_domain_annotations(
    root: Path,
    ontology: Ontology,
    dag: AspectDAG,
    config: Mapping[str, Any],
) -> tuple[dict[str, set[str]], int, bool]:
    """Load optional InterPro / Pfam domain annotations resolved to ``dag.term_set``."""
    if not config.get("use_domains", True):
        return {}, 0, False

    direct_go_path = _find_file(root, config.get("domain_go_file"), ("domain_go.tsv",))
    if direct_go_path is not None:
        out: dict[str, set[str]] = defaultdict(set)
        n_rows = 0
        with _open_text(direct_go_path) as f:
            for raw in csv.reader(f, delimiter="\t"):
                if not raw or raw[0].startswith("#") or raw[0].strip().lower() in ("protein", "query"):
                    continue
                if len(raw) < 2:
                    continue
                n_rows += 1
                q = _strip_uniprot_pipe(raw[0])
                for tok in raw[1].replace(",", "|").split("|"):
                    t = ontology.resolve(tok.strip())
                    if t is not None and t in dag.term_set:
                        out[q].add(t)
        return dict(out), n_rows, True

    hits_path = _find_file(
        root,
        config.get("domain_hits_file"),
        ("domain_hits.tsv", "interpro.tsv", "interproscan.tsv", "hmmscan.tbl", "hmmscan.tab"),
    )
    if hits_path is None:
        return {}, 0, False

    map_path = _find_file(
        root,
        config.get("domain_mapping_file"),
        ("interpro2go", "pfam2go", "domain2go.tsv", "data/interpro2go", "data/pfam2go"),
    )
    sig_to_go = _load_signature_mapping(map_path) if map_path is not None else {}

    out = defaultdict(set)
    n_rows = 0
    is_tblout = hits_path.suffix.lower() in (".tbl", ".tblout")
    with _open_text(hits_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("!"):
                continue
            if is_tblout or ("\t" not in s and len(s.split()) >= 5):
                fields = s.split()
                if len(fields) < 5:
                    continue
                n_rows += 1
                q = _strip_uniprot_pipe(fields[2])
                candidates = [fields[1].split(".")[0], fields[0].split(".")[0]]
                for sig in candidates:
                    if sig in sig_to_go:
                        for go_raw in sig_to_go[sig]:
                            t = ontology.resolve(go_raw)
                            if t is not None and t in dag.term_set:
                                out[q].add(t)
                        break
            else:
                parts = [c.strip() for c in line.rstrip("\n\r").split("\t")]
                if parts[0].lower() in ("protein", "query", "accession"):
                    continue
                n_rows += 1
                q = _strip_uniprot_pipe(parts[0])
                # InterProScan TSV carries member accession in col 5, IPR in col 12, piped GO in col 14.
                if len(parts) >= 14 and "GO:" in parts[13]:
                    for tok in parts[13].split("|"):
                        go_id = tok.split("(")[0].strip()
                        t = ontology.resolve(go_id)
                        if t is not None and t in dag.term_set:
                            out[q].add(t)
                sigs = []
                if len(parts) >= 12 and parts[11].startswith("IPR"):
                    sigs.append(parts[11])
                if len(parts) >= 5 and parts[4]:
                    sigs.append(parts[4].split(".")[0])
                if len(parts) >= 2 and parts[1]:
                    sigs.append(parts[1].split(":")[-1].split(".")[0])
                for sig in sigs:
                    for go_raw in sig_to_go.get(sig, ()):
                        t = ontology.resolve(go_raw)
                        if t is not None and t in dag.term_set:
                            out[q].add(t)
                    if parts[1].startswith("GO:"):
                        t = ontology.resolve(parts[1])
                        if t is not None and t in dag.term_set:
                            out[q].add(t)
    return dict(out), n_rows, True


def load_annex_links(
    root: Path,
    ontology: Ontology,
    target_dag: AspectDAG,
    config: Mapping[str, Any],
) -> dict[str, set[str]]:
    """Load optional Annex cross-aspect / second-layer GO links ``source_term -> {target_term}``."""
    if not config.get("use_annex", True):
        return {}
    path = _find_file(root, config.get("annex_file"), ("annex.tsv", "annex.txt"))
    if path is None:
        return {}
    links: dict[str, set[str]] = defaultdict(set)
    with _open_text(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("!"):
                continue
            parts = s.split("\t") if "\t" in s else s.split()
            if len(parts) < 2 or parts[0].lower() in ("source", "source_term", "from"):
                continue
            src = ontology.resolve(parts[0].strip())
            dst = ontology.resolve(parts[1].strip())
            if src is not None and dst is not None and dst in target_dag.term_set:
                links[src].add(dst)
    return dict(links)


def load_queries(
    root: Path,
    aspect: str,
    inferred_ids: Iterable[str],
    config: Mapping[str, Any],
) -> list[str]:
    """Load explicit query ordering from ``queries.txt`` / FASTA, or return sorted inferred queries."""
    asp = aspect.lower()
    path = _find_file(
        root,
        config.get("queries_file"),
        (f"{asp}-queries.txt", "queries.txt", f"{asp}-test.fa", "queries.fasta", "queries.fa"),
    )
    if path is None:
        return sorted(set(inferred_ids))
    if path.suffix.lower() in (".fa", ".fasta", ".faa"):
        pt = ProteinTable.from_fasta(path)
        seen: set[str] = set()
        out: list[str] = []
        for acc in pt.accessions().tolist():
            q = _strip_uniprot_pipe(str(acc))
            if q not in seen:
                seen.add(q)
                out.append(q)
        return out
    seen = set()
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        q = _strip_uniprot_pipe(s.split()[0])
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out


def filter_blast2go_hits(
    hits: pl.DataFrame,
    config: Mapping[str, Any],
) -> tuple[pl.DataFrame, dict[str, int], str, list[str]]:
    """Apply Blast2GO E-value, HSP length, %hit coverage, self-hit, and top-N filters."""
    limitations: list[str] = []
    raw_count = hits.height

    if "ppos" in hits.columns and (hits.height == 0 or not hits["ppos"].is_null().all()):
        sim_col = "ppos"
    elif "pident" in hits.columns and (hits.height == 0 or not hits["pident"].is_null().all()):
        sim_col = "pident"
        limitations.append("similarity_uses_pident_not_blast_positives")
    else:
        raise ValueError("Blast2GO requires 'ppos' or non-null 'pident' in the alignment hit table")

    df = hits
    if config.get("exclude_self", False) and df.height > 0:
        df = df.filter(pl.col("query") != pl.col("target"))
    after_self = df.height

    evalue_cutoff = config.get("evalue_cutoff")
    if evalue_cutoff is not None:
        if "evalue" not in df.columns or (df.height > 0 and df["evalue"].is_null().any()):
            raise ValueError("Blast2GO evalue_cutoff requires a non-null 'evalue' column in hits")
        df = df.filter(pl.col("evalue") <= float(evalue_cutoff))
    after_evalue = df.height

    min_hsp = int(config.get("min_hsp_length") or 0)
    if min_hsp > 0:
        if "length" in df.columns and (df.height == 0 or not df["length"].is_null().all()):
            df = df.filter(pl.col("length").fill_null(0) >= min_hsp)
        else:
            limitations.append("length_column_missing_min_hsp_filter_skipped")
    after_hsp = df.height

    cov_cutoff = float(config.get("hsp_hit_coverage") or 0.0)
    if cov_cutoff > 0.0:
        if "tcov" not in df.columns or (df.height > 0 and df["tcov"].is_null().any()):
            raise ValueError("Blast2GO hsp_hit_coverage > 0 requires a non-null 'tcov' column in hits")
        df = df.filter(pl.col("tcov") >= cov_cutoff)
    after_cov = df.height

    # Collapse multiple HSPs per (query, target) keeping best similarity and best e-value/bitscore.
    if df.height > 0:
        has_bits = "bitscore" in df.columns and not df["bitscore"].is_null().all()
        agg_exprs = [
            pl.col(sim_col).cast(pl.Float64).max().alias("similarity"),
            (
                pl.col("evalue").cast(pl.Float64).min()
                if "evalue" in df.columns
                else pl.lit(0.0, dtype=pl.Float64)
            ).alias("evalue"),
            (
                pl.col("bitscore").cast(pl.Float64).max()
                if has_bits
                else pl.lit(0.0, dtype=pl.Float64)
            ).alias("bitscore"),
        ]
        df = df.group_by(["query", "target"], maintain_order=True).agg(agg_exprs)
        df = df.sort(
            ["query", "evalue", "bitscore", "similarity", "target"],
            descending=[False, False, True, True, False],
        )
        max_hits = config.get("max_hits")
        if max_hits is not None:
            df = df.group_by("query", maintain_order=True).head(int(max_hits))
    else:
        df = pl.DataFrame(
            schema={
                "query": pl.Utf8,
                "target": pl.Utf8,
                "similarity": pl.Float64,
                "evalue": pl.Float64,
                "bitscore": pl.Float64,
            }
        )
    after_max_hits = df.height

    counts = {
        "raw_hits": raw_count,
        "hits_after_self_filter": after_self,
        "hits_after_evalue": after_evalue,
        "hits_after_hsp_length": after_hsp,
        "hits_after_coverage": after_cov,
        "hits_after_max_hits": after_max_hits,
    }
    return df, counts, sim_col, limitations


def _score_single_aspect_blast(
    queries: Sequence[str],
    filtered_hits: pl.DataFrame,
    ref_by_target: Mapping[str, list[tuple[str, float]]],
    dag: AspectDAG,
    config: Mapping[str, Any],
) -> tuple[dict[str, dict[str, CandidateNodeScore]], dict[str, set[str]], int]:
    """Compute DT, AT, AS and ``mostSpecificGO`` selection for every query on ``dag``."""
    cutoff = float(config["annotation_cutoff"])
    go_weight = float(config["go_weight"])
    exclude_root = bool(config.get("exclude_root", True))
    abs_mode = str(config["abstraction_count"])

    hits_by_query: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for q, t, sim in zip(
        filtered_hits["query"].to_list(),
        filtered_hits["target"].to_list(),
        filtered_hits["similarity"].to_list(),
    ):
        hits_by_query[str(q)].append((str(t), float(sim)))

    all_scores: dict[str, dict[str, CandidateNodeScore]] = {}
    selected_sets: dict[str, set[str]] = {}
    mapped_queries = 0

    for q in queries:
        direct_best: dict[str, float] = {}
        for target, sim in hits_by_query.get(q, ()):
            for term, ec_w in ref_by_target.get(target, ()):
                if ec_w <= 0.0:
                    continue
                val = sim * ec_w
                if val > direct_best.get(term, -1.0):
                    direct_best[term] = val

        if exclude_root and dag.root is not None:
            direct_best.pop(dag.root, None)

        if not direct_best:
            all_scores[q] = {}
            selected_sets[q] = set()
            continue

        mapped_queries += 1
        cand_pool = frozenset(direct_best.keys())
        cand_dag: set[str] = set()
        for g in cand_pool:
            cand_dag.update(dag.ancestors[g])
        if exclude_root and dag.root is not None:
            cand_dag.discard(dag.root)

        cand_dag_frozen = frozenset(cand_dag)
        node_scores: dict[str, tuple[float, float, float]] = {}
        passing: list[str] = []
        for t in sorted(cand_dag):
            unified = dag.descendants[t] & cand_pool
            dt = max(direct_best[g] for g in unified)
            if abs_mode == "unified_minus_one":
                n_abs = max(len(unified) - 1, 0)
            elif abs_mode == "strict_descendants":
                n_abs = len(dag.strict_descendants[t] & cand_pool)
            else:
                n_abs = len(dag.strict_descendants[t] & cand_dag_frozen)
            at = float(n_abs) * go_weight
            as_val = dt + at
            node_scores[t] = (as_val, dt, at)
            if as_val >= cutoff:
                passing.append(t)

        chosen = prune_to_most_specific(passing, dag.strict_ancestors)
        selected_sets[q] = chosen
        all_scores[q] = {
            t: CandidateNodeScore(
                term=t,
                annotation_score=vals[0],
                direct_term=vals[1],
                abstraction_term=vals[2],
                selected_by_blast=(t in chosen),
            )
            for t, vals in node_scores.items()
        }

    return all_scores, selected_sets, mapped_queries


def annotate_blast2go(
    *,
    ontology: Ontology,
    aspect: str,
    queries: Sequence[str],
    hits: pl.DataFrame,
    reference_annotations: Sequence[tuple[str, str, str]],
    domain_annotations: Mapping[str, set[str]] | None = None,
    annex_links: Mapping[str, set[str]] | None = None,
    config: Mapping[str, Any] | None = None,
    has_domain_input: bool = False,
) -> Blast2GOResult:
    """Run the full Blast2GO annotation rule in memory and return structured matrices & summaries."""
    cfg = _resolve_params(config)
    relations = tuple(cfg["relations"])
    dag = build_aspect_dag(ontology, aspect, relations)

    filtered_hits, hit_counts, _sim_col, limitations = filter_blast2go_hits(hits, cfg)
    limitations.append("closed_source_java_reference_reimplemented_from_published_equations")
    if not has_domain_input:
        limitations.append("no_domain_table_supplied")

    ev_weights: Mapping[str, float] = cfg["evidence_weights"]
    default_ev = float(cfg["default_evidence_weight"])

    def build_ref_index(target_dag: AspectDAG) -> tuple[dict[str, list[tuple[str, float]]], int]:
        best_ec: dict[tuple[str, str], float] = {}
        n_aspect_rows = 0
        for prot, term, ev in reference_annotations:
            if term not in target_dag.term_set:
                continue
            n_aspect_rows += 1
            w = float(ev_weights.get(ev.upper(), default_ev))
            key = (prot, term)
            if w > best_ec.get(key, -1.0):
                best_ec[key] = w
        by_prot: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for (prot, term), w in best_ec.items():
            if w > 0.0:
                by_prot[prot].append((term, w))
        return dict(by_prot), n_aspect_rows

    ref_by_target, n_aspect_rows = build_ref_index(dag)
    query_list = list(queries)
    cand_scores, blast_selected, mapped_queries = _score_single_aspect_blast(
        query_list, filtered_hits, ref_by_target, dag, cfg
    )

    # Optional Annex cross-aspect source set (MF -> BP/CC) when annex links are provided.
    mf_implied_by_query: dict[str, set[str]] = defaultdict(set)
    annex_map = dict(annex_links or {})
    if annex_map and aspect.lower() in ("bp", "cc"):
        mf_dag = build_aspect_dag(ontology, "mf", relations)
        mf_ref, _ = build_ref_index(mf_dag)
        _, mf_selected, _ = _score_single_aspect_blast(query_list, filtered_hits, mf_ref, mf_dag, cfg)
        for q in query_list:
            for t in mf_selected.get(q, ()):
                mf_implied_by_query[q].update(mf_dag.ancestors[t])

    dom_by_query = {q: set(ts) for q, ts in (domain_annotations or {}).items()}
    exclude_root = bool(cfg.get("exclude_root", True))

    blast_leaf_total = 0
    domain_confirmed = 0
    domain_added = 0
    general_pruned = 0
    annex_added = 0
    final_leaves: dict[str, dict[str, tuple[float, float, float, str]]] = {}

    for q in query_list:
        b_set = set(blast_selected.get(q, ()))
        blast_leaf_total += len(b_set)

        d_set = {t for t in dom_by_query.get(q, set()) if t in dag.term_set}
        if exclude_root and dag.root is not None:
            d_set.discard(dag.root)
        d_set = prune_to_most_specific(d_set, dag.strict_ancestors)

        # Count Blast2GO Figure 9 InterPro merge statistics before and after true-path pruning.
        d_anc_closure: set[str] = set()
        for dt_term in d_set:
            d_anc_closure.update(dag.ancestors[dt_term])
        for bt in b_set:
            if bt in d_anc_closure:
                domain_confirmed += 1

        merged = b_set | d_set
        pruned_after_dom = prune_to_most_specific(merged, dag.strict_ancestors)
        general_pruned += len(b_set - pruned_after_dom)
        domain_added += len(pruned_after_dom - b_set)

        # Optional Annex augmentation followed by true-path coherency pruning.
        annex_candidates: set[str] = set()
        if annex_map:
            implied_current: set[str] = set()
            for t in pruned_after_dom:
                implied_current.update(dag.ancestors[t])
            for src in implied_current | mf_implied_by_query.get(q, set()):
                for dst in annex_map.get(src, ()):
                    if not (exclude_root and dst == dag.root):
                        annex_candidates.add(dst)
        if annex_candidates:
            after_annex = prune_to_most_specific(pruned_after_dom | annex_candidates, dag.strict_ancestors)
            annex_added += len(after_annex - pruned_after_dom)
            general_pruned += len(pruned_after_dom - after_annex)
            final_set = after_annex
        else:
            final_set = pruned_after_dom

        q_cands = cand_scores.get(q, {})
        q_final: dict[str, tuple[float, float, float, str]] = {}
        for t in sorted(final_set):
            in_b = t in b_set
            in_d = t in d_set
            if in_b and in_d:
                source = "blast+domain"
            elif in_b:
                source = "blast"
            elif in_d:
                source = "domain"
            else:
                source = "annex"
            if t in q_cands:
                cs = q_cands[t]
                q_final[t] = (cs.annotation_score, cs.direct_term, cs.abstraction_term, source)
            else:
                dom_sc = float(cfg["domain_score"])
                q_final[t] = (dom_sc, dom_sc, 0.0, source)
        final_leaves[q] = q_final

    term_space = TermSpace(ontology.release_id, np.asarray(dag.terms, dtype=object))
    leaf_triples = [
        (q, t, 1.0)
        for q in query_list
        for t in final_leaves[q]
    ]
    leaf_matrix = ProteinTermMatrix.from_triples(
        query_list,
        term_space,
        leaf_triples,
        kind="labels",
        meta={"method": "blast2go", "aspect": aspect.lower(), "propagated": False},
    )
    propagated_matrix = ontology.propagate(leaf_matrix, mode="max").select_terms(term_space)
    propagated_matrix.meta["propagated"] = True

    # Build [0, 1] score matrix for threshold-sweep evaluation.
    score_mode = cfg["score_output"]
    raw_score_triples: list[tuple[str, str, float]] = []
    if score_mode == "selected":
        for q in query_list:
            for t, (as_val, _dt, _at, _src) in final_leaves[q].items():
                raw_score_triples.append((q, t, as_val))
    else:
        for q in query_list:
            for t, cs in cand_scores[q].items():
                raw_score_triples.append((q, t, cs.annotation_score))
            for t, (as_val, _dt, _at, _src) in final_leaves[q].items():
                if t not in cand_scores[q]:
                    raw_score_triples.append((q, t, as_val))

    denom = max([float(cfg["score_scale_min"]), *(v for _, _, v in raw_score_triples)])
    norm_triples = [(q, t, min(max(v / denom, 0.0), 1.0)) for q, t, v in raw_score_triples if v > 0.0]
    unprop_scores = ProteinTermMatrix.from_triples(
        query_list,
        term_space,
        norm_triples,
        kind="scores",
        duplicate="max",
        meta={"method": "blast2go", "aspect": aspect.lower(), "score_scale_denominator": denom},
    )
    score_matrix = (
        ontology.propagate(unprop_scores, mode="max").select_terms(term_space)
        if bool(cfg["propagate_scores"])
        else unprop_scores
    )

    queries_with_hits = len(set(filtered_hits["query"].to_list())) if filtered_hits.height > 0 else 0
    annotated_queries = sum(1 for q in query_list if final_leaves[q])
    counts = {
        **hit_counts,
        "queries": len(query_list),
        "reference_annotations_aspect": n_aspect_rows,
        "queries_with_hits": queries_with_hits,
        "queries_mapped": mapped_queries,
        "queries_with_domains": sum(1 for q in query_list if dom_by_query.get(q)),
        "annotated_queries": annotated_queries,
        "unannotated_queries": len(query_list) - annotated_queries,
        "blast_leaf_annotations": blast_leaf_total,
        "domain_confirmed": domain_confirmed,
        "domain_added": domain_added,
        "general_terms_pruned": general_pruned,
        "annex_added": annex_added,
        "leaf_annotations": int(leaf_matrix.matrix.nnz),
        "propagated_annotations": int(propagated_matrix.matrix.nnz),
    }
    return Blast2GOResult(
        queries=query_list,
        term_space=term_space,
        candidate_scores=cand_scores,
        final_leaves=final_leaves,
        leaf_matrix=leaf_matrix,
        propagated_matrix=propagated_matrix,
        score_matrix=score_matrix,
        counts=counts,
        limitations=limitations,
    )


def _save_raw_scores_npz(path: Path, result: Blast2GOResult) -> None:
    """Save candidate Blast2GO AS, DT, AT decomposition in CSR format (``allow_pickle=False``)."""
    ti = result.term_space.index()
    indptr = [0]
    indices: list[int] = []
    as_data: list[float] = []
    dt_data: list[float] = []
    at_data: list[float] = []
    sel_data: list[bool] = []

    for q in result.queries:
        cands = result.candidate_scores.get(q, {})
        leaves = result.final_leaves.get(q, {})
        all_terms = set(cands.keys()) | set(leaves.keys())
        ordered = sorted((ti[t], t) for t in all_terms if t in ti)
        for col_idx, t in ordered:
            indices.append(col_idx)
            if t in cands:
                cs = cands[t]
                as_data.append(cs.annotation_score)
                dt_data.append(cs.direct_term)
                at_data.append(cs.abstraction_term)
            else:
                vals = leaves[t]
                as_data.append(vals[0])
                dt_data.append(vals[1])
                at_data.append(vals[2])
            sel_data.append(t in leaves)
        indptr.append(len(indices))

    shape = (len(result.queries), len(result.term_space))
    np.savez_compressed(
        path,
        proteins=np.asarray(result.queries, dtype=str),
        terms=np.asarray(result.term_space.terms.tolist(), dtype=str),
        indptr=np.asarray(indptr, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int32),
        shape=np.asarray(shape, dtype=np.int64),
        as_data=np.asarray(as_data, dtype=np.float32),
        dt_data=np.asarray(dt_data, dtype=np.float32),
        at_data=np.asarray(at_data, dtype=np.float32),
        selected=np.asarray(sel_data, dtype=bool),
        ontology=np.asarray(result.term_space.ontology, dtype=str),
    )


def _maybe_evaluate(
    root: Path,
    aspect: str,
    ontology: Ontology,
    pred: ProteinTermMatrix,
    term_space: TermSpace,
    config: Mapping[str, Any],
) -> dict[str, Any] | None:
    asp = aspect.lower()
    npz_path = _find_file(root, config.get("truth_file"), (f"{asp}-truth.npz", "truth.npz"))
    tsv_path = (
        None
        if npz_path is not None
        else _find_file(root, None, (f"{asp}-truth.tsv", "truth.tsv"))
    )
    if npz_path is None and tsv_path is None:
        return None

    if npz_path is not None:
        truth = ProteinTermMatrix.load(npz_path)
    else:
        assert tsv_path is not None
        triples: list[tuple[str, str, float]] = []
        prots_seen: set[str] = set()
        ti = term_space.index()
        with _open_text(tsv_path) as f:
            for raw in csv.reader(f, delimiter="\t"):
                if not raw or raw[0].startswith("#") or raw[0].strip().lower() in ("protein", "query"):
                    continue
                if len(raw) < 2:
                    continue
                p = _strip_uniprot_pipe(raw[0])
                t = ontology.resolve(raw[1].strip())
                if t is not None and t in ti:
                    prots_seen.add(p)
                    triples.append((p, t, 1.0))
        if not prots_seen:
            return None
        truth = ProteinTermMatrix.from_triples(sorted(prots_seen), term_space, triples, kind="labels")

    namespace = ASPECT_NAMESPACES[asp]
    cafa_df = cafa_eval(pred, truth, ontology)
    deepgo_df = deepgo_eval(pred, truth, ontology)
    out: dict[str, Any] = {}
    for row in cafa_df.to_dicts():
        if row["aspect"] == namespace:
            out["cafa_fmax"] = None if row["fmax"] is None else float(row["fmax"])
            out["cafa_smin"] = None if row["smin"] is None else float(row["smin"])
            out["cafa_coverage"] = None if row["coverage"] is None else float(row["coverage"])
            out["n_benchmark_proteins"] = int(row["n_proteins"])
    for row in deepgo_df.to_dicts():
        if row["aspect"] == namespace:
            out["deepgo_fmax"] = None if row["fmax"] is None else float(row["fmax"])
            out["deepgo_smin"] = None if row["smin"] is None else float(row["smin"])
            out["deepgo_aupr"] = None if row["aupr"] is None else float(row["aupr"])
    return out or None


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Execute Blast2GO annotation for ``aspect`` from files in ``root`` and write outputs to ``out``."""
    root = Path(root)
    out = Path(out)
    asp = aspect.lower()
    if asp not in ASPECT_NAMESPACES:
        raise ValueError(f"Blast2GO supports GO aspects 'mf', 'bp', 'cc'; got {aspect!r}")
    out.mkdir(parents=True, exist_ok=True)

    cfg = _resolve_params(config)
    ontology = load_ontology(root, cfg)
    dag = build_aspect_dag(ontology, asp, cfg["relations"])
    ref_records, ref_stats = load_reference_annotations(root, ontology, cfg)
    known_targets = {p for p, _, _ in ref_records}
    hits_df = load_alignment_hits(root, asp, known_targets, cfg)
    domain_ann, domain_rows, has_domains = load_domain_annotations(root, ontology, dag, cfg)
    annex_links = load_annex_links(root, ontology, dag, cfg)

    inferred_queries = set(hits_df["query"].to_list()) | set(domain_ann.keys())
    queries = load_queries(root, asp, inferred_queries, cfg)

    result = annotate_blast2go(
        ontology=ontology,
        aspect=asp,
        queries=queries,
        hits=hits_df,
        reference_annotations=ref_records,
        domain_annotations=domain_ann,
        annex_links=annex_links,
        config=cfg,
        has_domain_input=has_domains,
    )

    # Write tabular Blast2GO leaf annotations.
    ann_tsv = out / "annotations.tsv"
    with ann_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["protein", "term", "annotation_score", "direct_term", "abstraction_term", "source"]
        )
        for q in result.queries:
            for t, (as_val, dt_val, at_val, src) in result.final_leaves[q].items():
                writer.writerow([q, t, f"{as_val:.6f}", f"{dt_val:.6f}", f"{at_val:.6f}", src])

    # Write pickle-free NPZ matrices.
    _save_raw_scores_npz(out / "raw_scores.npz", result)
    result.leaf_matrix.save(out / "leaf_annotations")
    result.propagated_matrix.save(out / "propagated_annotations")
    result.score_matrix.save(out / "predictions")

    evaluation = _maybe_evaluate(root, asp, ontology, result.score_matrix, result.term_space, cfg)

    summary: dict[str, Any] = {
        "method": "blast2go",
        "protocol": "reference",
        "aspect": asp,
        "namespace": dag.namespace,
        "ontology_release": ontology.release_id,
        "params": {
            "style": cfg["style"],
            "evalue_cutoff": float(cfg["evalue_cutoff"]) if cfg["evalue_cutoff"] is not None else None,
            "annotation_cutoff": float(cfg["annotation_cutoff"]),
            "go_weight": float(cfg["go_weight"]),
            "max_hits": int(cfg["max_hits"]) if cfg["max_hits"] is not None else None,
            "min_hsp_length": int(cfg["min_hsp_length"]),
            "hsp_hit_coverage": float(cfg["hsp_hit_coverage"]),
            "exclude_self": bool(cfg["exclude_self"]),
            "exclude_root": bool(cfg["exclude_root"]),
            "use_domains": bool(cfg["use_domains"]),
            "use_annex": bool(cfg["use_annex"]),
            "domain_score": float(cfg["domain_score"]),
            "score_scale_min": float(cfg["score_scale_min"]),
            "propagate_scores": bool(cfg["propagate_scores"]),
            "abstraction_count": str(cfg["abstraction_count"]),
            "score_output": str(cfg["score_output"]),
            "relations": list(cfg["relations"]),
        },
        "input_counts": {
            "queries": result.counts["queries"],
            "aspect_terms": len(dag.terms),
            "reference_proteins": ref_stats["reference_proteins"],
            "reference_annotations_total": ref_stats["reference_rows_resolved"],
            "reference_annotations_aspect": result.counts["reference_annotations_aspect"],
            "raw_hits": result.counts["raw_hits"],
            "hits_after_evalue": result.counts["hits_after_evalue"],
            "hits_after_hsp_length": result.counts["hits_after_hsp_length"],
            "hits_after_coverage": result.counts["hits_after_coverage"],
            "hits_after_max_hits": result.counts["hits_after_max_hits"],
            "queries_with_hits": result.counts["queries_with_hits"],
            "queries_mapped": result.counts["queries_mapped"],
            "domain_rows": int(domain_rows),
            "queries_with_domains": result.counts["queries_with_domains"],
            "annex_source_terms": len(annex_links),
        },
        "output_counts": {
            "annotated_queries": result.counts["annotated_queries"],
            "unannotated_queries": result.counts["unannotated_queries"],
            "blast_leaf_annotations": result.counts["blast_leaf_annotations"],
            "domain_confirmed": result.counts["domain_confirmed"],
            "domain_added": result.counts["domain_added"],
            "general_terms_pruned": result.counts["general_terms_pruned"],
            "annex_added": result.counts["annex_added"],
            "leaf_annotations": result.counts["leaf_annotations"],
            "propagated_annotations": result.counts["propagated_annotations"],
        },
        "outputs": {
            "annotations_tsv": "annotations.tsv",
            "raw_scores_npz": "raw_scores.npz",
            "leaf_annotations_npz": "leaf_annotations.npz",
            "propagated_annotations_npz": "propagated_annotations.npz",
            "predictions_npz": "predictions.npz",
            "summary_json": "summary.json",
        },
        "evaluation": evaluation,
        "limitations": result.limitations,
    }
    assert not any(
        isinstance(v, (np.ndarray, sp.spmatrix)) for v in summary.values()
    ), "summary must be JSON-serializable without matrices"
    # Verify strict JSON serializability with no NaN/Inf.
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(serialized + "\n", encoding="utf-8")
    return summary
