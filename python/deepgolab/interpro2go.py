"""InterPro2GO release-specific domain/family signature annotation transfer (Burge et al. 2012).

Implements deterministic InterPro2GO Gene Ontology annotation transfer from precomputed
InterProScan protein-signature matches (``{aspect}_hits.tsv``), a dated official ``interpro2go``
mapping file, and a dated ``go.obo`` ontology release, with optional within-aspect GO True-Path
ancestor propagation and full retention of hitless query proteins.

Primary references:
- Burge S, Kelly E, Lonsdale D, Mutowo-Muellenet P, McAnulla C, Mitchell A, Sangrador-Vegas A,
  Yong S-Y, Mulder N, Hunter S (2012). "Manual GO annotation of predictive protein signatures:
  the InterPro approach to GO curation." Database (Oxford) 2012:bar068.
  DOI: https://doi.org/10.1093/database/bar068 (PMC3308169)
- Official InterPro2GO mapping archive:
  https://current.geneontology.org/ontology/external2go/interpro2go
  https://ftp.ebi.ac.uk/pub/databases/GO/goa/external2go/interpro2go
"""

from __future__ import annotations

import gzip
import json
import math
import os
import platform
import re
import sys
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import scipy.sparse as sp

from deepgolab._release import file_sha256, obo_release_id

__all__ = [
    "ASPECT_NAMESPACES",
    "COMBINE_MODES",
    "DEFAULT_PARAMS",
    "KNOWN_RELATIONS",
    "MAPPING_MODES",
    "OBSOLETE_POLICIES",
    "AspectDAG",
    "AspectInputs",
    "HitsParseResult",
    "InterPro2GOMapping",
    "OboOntology",
    "build_aspect_dag",
    "evaluate_predictions",
    "load_aspect_inputs",
    "load_obo_ontology",
    "parse_interpro2go",
    "parse_interpro_hits",
    "run",
    "transfer_interpro2go",
    "validate_config",
]

ASPECT_NAMESPACES: dict[str, str] = {
    "mf": "molecular_function",
    "bp": "biological_process",
    "cc": "cellular_component",
}

KNOWN_RELATIONS: frozenset[str] = frozenset(
    {
        "is_a",
        "part_of",
        "regulates",
        "positively_regulates",
        "negatively_regulates",
    }
)

MAPPING_MODES: tuple[str, ...] = ("official", "empirical")
OBSOLETE_POLICIES: tuple[str, ...] = ("drop", "replaced_by", "error")
COMBINE_MODES: tuple[str, ...] = ("max", "mean", "noisy_or")

DEFAULT_PARAMS: dict[str, Any] = {
    "mapping_mode": "official",
    "propagate_ancestors": True,
    "relations": ["is_a", "part_of"],
    "exclude_root": False,
    "obsolete_policy": "drop",
    "strict_terms": True,
    "normalize_uniprot_ids": True,
    "allow_extra_hit_proteins": True,
    "max_evalue": -1.0,
    "combine": "max",
    "min_train_proteins": 1,
    "min_empirical_prob": 0.0,
    "evaluate_only": False,
}

_OPTIONAL_FILE_KEYS: frozenset[str] = frozenset(
    {
        "inputs_file",
        "hits_file",
        "mapping_file",
        "ontology_file",
        "train_inputs_file",
        "train_hits_file",
    }
)

_GO_RE = re.compile(r"^GO:\d{7}$")
_IPR_RE = re.compile(r"^IPR\d{6}$")
_INTERPRO2GO_RE = re.compile(r"^InterPro:(?P<ipr>IPR\d{6})(?:\s+.*?)?\s*>\s*GO:.+?;\s*(?P<go>GO:\d{7})\s*$")
_OBO_MODIFIER_RE = re.compile(r"\s*\{[^}]*\}\s*$")


@dataclass(frozen=True)
class OboTerm:
    """Parsed OBO ``[Term]`` stanza."""

    term_id: str
    name: str
    namespace: str
    is_obsolete: bool
    alt_ids: tuple[str, ...]
    parents: tuple[tuple[str, str], ...]
    replaced_by: tuple[str, ...]


@dataclass(frozen=True)
class OboOntology:
    """Release-tracked Gene Ontology parsed from ``go.obo``."""

    release_id: str
    sha256: str
    data_version: str | None
    terms: dict[str, OboTerm]
    alt_to_primary: dict[str, str]

    def resolve(self, term_id: str) -> str | None:
        """Resolve primary or ``alt_id`` to an active primary GO ID; return ``None`` if obsolete/unknown."""
        t = self.terms.get(term_id)
        if t is not None:
            return None if t.is_obsolete else t.term_id
        return self.alt_to_primary.get(term_id)

    def is_obsolete(self, term_id: str) -> bool:
        t = self.terms.get(term_id)
        return bool(t is not None and t.is_obsolete)

    def replaced_by_targets(self, term_id: str) -> tuple[str, ...]:
        """Resolve active ``replaced_by`` targets for an obsolete GO ID."""
        t = self.terms.get(term_id)
        if t is None or not t.is_obsolete:
            return ()
        resolved: list[str] = []
        for cand in t.replaced_by:
            target = self.resolve(cand)
            if target is not None and target not in resolved:
                resolved.append(target)
        return tuple(resolved)


@dataclass(frozen=True)
class AspectDAG:
    """Acyclic within-namespace GO subgraph and transitive ancestor closure."""

    aspect: str
    namespace: str
    relations: tuple[str, ...]
    root: str | None
    terms: tuple[str, ...]
    term_to_idx: dict[str, int]
    parents: dict[str, tuple[str, ...]]
    ancestors: dict[str, frozenset[str]]
    topological_order: tuple[str, ...]
    edge_count: int


@dataclass(frozen=True)
class AspectInputs:
    """Validated query proteins, target GO vocabulary, and optional binary ground truth."""

    ids: tuple[str, ...]
    terms: tuple[str, ...]
    labels: np.ndarray | None


@dataclass(frozen=True)
class InterPro2GOMapping:
    """Parsed and provenance-tracked official ``interpro2go`` mapping."""

    sha256: str
    version: str | None
    date: str | None
    total_lines: int
    unique_pairs: int
    ipr_to_go: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class HitsParseResult:
    """Validated protein-to-InterPro signature assignments for an ordered protein list."""

    protein_to_iprs: dict[str, tuple[str, ...]]
    rows_parsed: int
    rows_evalue_filtered: int
    rows_status_filtered: int
    rows_unintegrated: int
    extra_hit_rows_ignored: int
    extra_hit_proteins_ignored: int
    raw_query_ipr_pairs: int
    unique_query_ipr_pairs: int
    distinct_matched_iprs: int


def _check_no_train() -> None:
    if os.environ.get("PROTFUNC_NO_TRAIN") not in (None, "", "0"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")


def _open_text(path: Path) -> TextIO:
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _resolve_input_path(
    root: Path,
    explicit: str | None,
    candidates: Sequence[str],
    description: str,
) -> Path:
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip():
            raise ValueError(f"Configured path override for {description} must be a non-empty string")
        cand = Path(explicit)
        path = cand if cand.is_absolute() else (root / cand)
        if not path.is_file():
            raise FileNotFoundError(f"Configured {description} file does not exist: {path}")
        return path
    for rel in candidates:
        path = root / rel
        if path.is_file():
            return path
    tried = ", ".join(candidates)
    raise FileNotFoundError(f"Missing {description} in {root}; looked for: {tried}")


def validate_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize ``interpro2go`` configuration parameters."""
    if config is None:
        raw: dict[str, Any] = {}
    elif isinstance(config, Mapping):
        raw = dict(config)
    else:
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")

    allowed = set(DEFAULT_PARAMS) | _OPTIONAL_FILE_KEYS
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown interpro2go parameter(s): {', '.join(unknown)}")

    params = dict(DEFAULT_PARAMS)
    params.update(raw)

    if params["mapping_mode"] not in MAPPING_MODES:
        raise ValueError(f"mapping_mode must be one of {MAPPING_MODES}, got {params['mapping_mode']!r}")

    for bool_key in (
        "propagate_ancestors",
        "exclude_root",
        "strict_terms",
        "normalize_uniprot_ids",
        "allow_extra_hit_proteins",
        "evaluate_only",
    ):
        if not isinstance(params[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean, got {type(params[bool_key]).__name__}")

    rels = params["relations"]
    if isinstance(rels, (str, bytes)) or not isinstance(rels, Sequence) or len(rels) == 0:
        raise ValueError("relations must be a non-empty list of GO relation names")
    rel_list: list[str] = []
    for rel in rels:
        if not isinstance(rel, str) or rel not in KNOWN_RELATIONS:
            raise ValueError(f"Invalid GO relation {rel!r}; allowed: {sorted(KNOWN_RELATIONS)}")
        if rel not in rel_list:
            rel_list.append(rel)
    if params["propagate_ancestors"] and "is_a" not in rel_list:
        raise ValueError("relations must include 'is_a' when propagate_ancestors is True")
    params["relations"] = rel_list

    if params["obsolete_policy"] not in OBSOLETE_POLICIES:
        raise ValueError(
            f"obsolete_policy must be one of {OBSOLETE_POLICIES}, got {params['obsolete_policy']!r}"
        )

    if params["combine"] not in COMBINE_MODES:
        raise ValueError(f"combine must be one of {COMBINE_MODES}, got {params['combine']!r}")

    raw_max_ev = params["max_evalue"]
    if isinstance(raw_max_ev, bool) or not isinstance(raw_max_ev, (int, float)):
        raise ValueError("max_evalue must be a finite number (use < 0 to disable filtering)")
    max_ev = float(raw_max_ev)
    if not math.isfinite(max_ev):
        raise ValueError("max_evalue must be finite")
    params["max_evalue"] = max_ev

    min_tp = params["min_train_proteins"]
    if isinstance(min_tp, bool) or not isinstance(min_tp, int) or min_tp < 1:
        raise ValueError("min_train_proteins must be an integer >= 1")

    raw_mep = params["min_empirical_prob"]
    if isinstance(raw_mep, bool) or not isinstance(raw_mep, (int, float)) or not math.isfinite(float(raw_mep)) or not (0.0 <= float(raw_mep) <= 1.0):
        raise ValueError("min_empirical_prob must be a finite float in [0, 1]")
    params["min_empirical_prob"] = float(raw_mep)

    for file_key in _OPTIONAL_FILE_KEYS:
        if file_key in params and params[file_key] is not None:
            if not isinstance(params[file_key], str) or not params[file_key].strip():
                raise ValueError(f"{file_key} must be a non-empty string path")
            p_cand = Path(params[file_key])
            if p_cand.is_absolute() or ".." in p_cand.parts:
                raise ValueError(f"{file_key} must be a relative path within root without '..'")

    if params["mapping_mode"] == "official":
        for emp_key in ("min_train_proteins", "min_empirical_prob"):
            if emp_key in raw and params[emp_key] != DEFAULT_PARAMS[emp_key]:
                raise ValueError(f"{emp_key} only applies when mapping_mode='empirical'")
    elif params["mapping_mode"] == "empirical":
        if "obsolete_policy" in raw and params["obsolete_policy"] != DEFAULT_PARAMS["obsolete_policy"]:
            raise ValueError("obsolete_policy only applies when mapping_mode='official'")

    if params["evaluate_only"]:
        ignored = sorted(
            k for k in raw if k != "evaluate_only" and k not in _OPTIONAL_FILE_KEYS and params[k] != DEFAULT_PARAMS[k]
        )
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )

    return params


validate_params = validate_config


def _strip_obo_value(raw_val: str) -> str:
    """Strip OBO trailing ``! comment`` and ``{modifier=value}`` blocks from structural tags."""
    val = raw_val.split("!", 1)[0].strip()
    return _OBO_MODIFIER_RE.sub("", val).strip()


def load_obo_ontology(path: Path) -> OboOntology:
    """Parse and validate a Gene Ontology OBO 1.2 file without requiring compiled extensions."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Ontology file does not exist: {path}")

    data_version: str | None = None
    default_namespace = "gene_ontology"
    terms: dict[str, OboTerm] = {}
    alt_to_primary: dict[str, str] = {}

    in_header = True
    in_term = False
    cur_id: str | None = None
    cur_name = ""
    cur_ns: str | None = None
    cur_obs = False
    cur_alts: list[str] = []
    cur_parents: list[tuple[str, str]] = []
    cur_replaced: list[str] = []

    def flush_term() -> None:
        nonlocal cur_id, cur_name, cur_ns, cur_obs, cur_alts, cur_parents, cur_replaced
        if not in_term or cur_id is None:
            return
        if not _GO_RE.match(cur_id):
            raise ValueError(f"{path}: invalid GO term id {cur_id!r} in [Term] stanza")
        if cur_id in terms:
            raise ValueError(f"{path}: duplicate [Term] stanza for {cur_id}")
        term = OboTerm(
            term_id=cur_id,
            name=cur_name,
            namespace=cur_ns or default_namespace,
            is_obsolete=cur_obs,
            alt_ids=tuple(cur_alts),
            parents=tuple(cur_parents),
            replaced_by=tuple(cur_replaced),
        )
        terms[cur_id] = term
        if not cur_obs:
            for alt in cur_alts:
                if not _GO_RE.match(alt):
                    raise ValueError(f"{path}: invalid alt_id {alt!r} on {cur_id}")
                alt_to_primary[alt] = cur_id

    with _open_text(path) as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("!"):
                continue
            if line.startswith("[") and line.endswith("]"):
                if in_term and cur_id is None:
                    raise ValueError(f"{path}:{lineno}: [Term] stanza missing id: field")
                flush_term()
                in_header = False
                in_term = line == "[Term]"
                cur_id = None
                cur_name = ""
                cur_ns = None
                cur_obs = False
                cur_alts = []
                cur_parents = []
                cur_replaced = []
                continue

            if in_header:
                if line.startswith("data-version:"):
                    data_version = line.split(":", 1)[1].strip()
                elif line.startswith("default-namespace:"):
                    default_namespace = line.split(":", 1)[1].strip()
                continue

            if not in_term:
                continue

            if ":" not in line:
                continue
            tag, raw_val = line.split(":", 1)
            tag = tag.strip()
            if tag == "id":
                cur_id = _strip_obo_value(raw_val)
            elif tag == "name":
                cur_name = raw_val.strip()
            elif tag == "namespace":
                cur_ns = _strip_obo_value(raw_val)
            elif tag == "alt_id":
                alt_id = _strip_obo_value(raw_val)
                if alt_id and alt_id not in cur_alts:
                    cur_alts.append(alt_id)
            elif tag == "is_obsolete":
                val = _strip_obo_value(raw_val).lower()
                if val not in ("true", "false"):
                    raise ValueError(f"{path}:{lineno}: invalid is_obsolete value {val!r}")
                cur_obs = val == "true"
            elif tag == "replaced_by":
                rep = _strip_obo_value(raw_val)
                if not _GO_RE.match(rep):
                    raise ValueError(f"{path}:{lineno}: invalid replaced_by GO ID {rep!r}")
                if rep not in cur_replaced:
                    cur_replaced.append(rep)
            elif tag == "is_a":
                parent = _strip_obo_value(raw_val)
                if not _GO_RE.match(parent):
                    raise ValueError(f"{path}:{lineno}: invalid is_a target {parent!r}")
                cur_parents.append(("is_a", parent))
            elif tag == "relationship":
                cleaned = _strip_obo_value(raw_val)
                parts = cleaned.split()
                if len(parts) != 2 or not _GO_RE.match(parts[1]):
                    raise ValueError(f"{path}:{lineno}: invalid relationship {raw_val.strip()!r}")
                cur_parents.append((parts[0], parts[1]))

    if in_term and cur_id is None:
        raise ValueError(f"{path}: trailing [Term] stanza missing id: field")
    flush_term()

    if not terms:
        raise ValueError(f"{path}: ontology contains no [Term] stanzas")

    # Ensure no alt_id shadows an active primary ID
    for primary_id, term in terms.items():
        if not term.is_obsolete and primary_id in alt_to_primary and alt_to_primary[primary_id] != primary_id:
            raise ValueError(f"{path}: active primary term {primary_id} also declared as alt_id")

    return OboOntology(
        release_id=obo_release_id(path, name="go"),
        sha256=file_sha256(path),
        data_version=data_version,
        terms=terms,
        alt_to_primary=alt_to_primary,
    )


def build_aspect_dag(
    ontology: OboOntology,
    aspect: str,
    relations: Sequence[str] = ("is_a", "part_of"),
) -> AspectDAG:
    """Construct and topologically validate the within-aspect GO subgraph."""
    if not isinstance(aspect, str) or aspect not in ASPECT_NAMESPACES:
        raise ValueError(f"aspect must be one of {tuple(ASPECT_NAMESPACES)}, got {aspect!r}")
    namespace = ASPECT_NAMESPACES[aspect]
    rel_tuple = tuple(relations)
    rel_set = frozenset(rel_tuple)

    active_terms = sorted(
        tid for tid, term in ontology.terms.items() if not term.is_obsolete and term.namespace == namespace
    )
    if not active_terms:
        raise ValueError(
            f"Ontology {ontology.release_id} contains no active terms for namespace {namespace!r}"
        )
    term_set = frozenset(active_terms)
    term_to_idx = {tid: i for i, tid in enumerate(active_terms)}

    parents: dict[str, tuple[str, ...]] = {}
    is_a_parents: dict[str, list[str]] = {tid: [] for tid in active_terms}
    is_a_children: dict[str, list[str]] = {tid: [] for tid in active_terms}
    children_by_parent: dict[str, list[str]] = {tid: [] for tid in active_terms}
    out_degree: dict[str, int] = {}
    edge_count = 0

    for tid in active_terms:
        ps: list[str] = []
        for rel, raw_parent in ontology.terms[tid].parents:
            resolved_parent = ontology.resolve(raw_parent)
            if resolved_parent is None or resolved_parent not in term_set:
                continue
            if resolved_parent == tid:
                if rel in rel_set:
                    raise ValueError(f"Self-loop detected on {tid} via relation {rel!r}")
                continue
            if rel == "is_a" and resolved_parent not in is_a_parents[tid]:
                is_a_parents[tid].append(resolved_parent)
                is_a_children[resolved_parent].append(tid)
            if rel in rel_set and resolved_parent not in ps:
                ps.append(resolved_parent)
                children_by_parent[resolved_parent].append(tid)
                edge_count += 1
        parents[tid] = tuple(ps)
        out_degree[tid] = len(ps)

    # Topological order from parentless (root) nodes down to leaves so ancestors of parents are ready.
    remaining_parents = dict(out_degree)
    queue: deque[str] = deque(tid for tid in active_terms if remaining_parents[tid] == 0)
    root_to_leaf: list[str] = []
    while queue:
        cur = queue.popleft()
        root_to_leaf.append(cur)
        for child in children_by_parent[cur]:
            remaining_parents[child] -= 1
            if remaining_parents[child] == 0:
                queue.append(child)

    if len(root_to_leaf) != len(active_terms):
        cycle_nodes = sorted(tid for tid, deg in remaining_parents.items() if deg > 0)[:5]
        raise ValueError(
            f"Cycle detected in {namespace} ontology subgraph along {rel_tuple}; "
            f"example involved terms: {cycle_nodes}"
        )

    ancestors: dict[str, frozenset[str]] = {}
    for tid in root_to_leaf:
        anc = {tid}
        for p in parents[tid]:
            anc |= ancestors[p]
        ancestors[tid] = frozenset(anc)

    # Identify canonical aspect root: is_a-parentless term with largest is_a descendant set.
    best_root: tuple[int, str] | None = None
    for tid in active_terms:
        if not is_a_parents[tid]:
            seen = {tid}
            q = deque([tid])
            while q:
                u = q.popleft()
                for c in is_a_children[u]:
                    if c not in seen:
                        seen.add(c)
                        q.append(c)
            cand = (len(seen), tid)
            if best_root is None or cand[0] > best_root[0]:
                best_root = cand

    leaf_to_root = tuple(reversed(root_to_leaf))
    return AspectDAG(
        aspect=aspect,
        namespace=namespace,
        relations=rel_tuple,
        root=best_root[1] if best_root is not None else None,
        terms=tuple(active_terms),
        term_to_idx=term_to_idx,
        parents=parents,
        ancestors=ancestors,
        topological_order=leaf_to_root,
        edge_count=edge_count,
    )


def _decode_1d_strings(arr: np.ndarray, field_name: str, path: Path) -> tuple[str, ...]:
    if arr.dtype.kind == "O":
        raise ValueError(f"{path}: object/pickled array in {field_name!r} is forbidden")
    if arr.ndim != 1:
        raise ValueError(f"{path}: {field_name!r} must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{path}: {field_name!r} must be non-empty")
    if arr.dtype.kind == "S":
        values = [bytes(x).decode("utf-8") for x in arr.tolist()]
    elif arr.dtype.kind == "U":
        values = [str(x) for x in arr.tolist()]
    else:
        raise ValueError(f"{path}: {field_name!r} must be a string array, got dtype {arr.dtype}")

    seen: set[str] = set()
    for idx, val in enumerate(values):
        if not val or val != val.strip():
            raise ValueError(
                f"{path}: {field_name}[{idx}]={val!r} is empty or contains leading/trailing whitespace"
            )
        if val in seen:
            raise ValueError(f"{path}: duplicate entry {val!r} in {field_name!r}")
        seen.add(val)
    return tuple(values)


def load_aspect_inputs(path: Path) -> AspectInputs:
    """Strictly load and validate ``{aspect}_inputs.npz`` with ``allow_pickle=False``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Inputs NPZ does not exist: {path}")

    try:
        archive = np.load(path, allow_pickle=False)
    except ValueError as exc:
        raise ValueError(f"Pickled or object arrays are forbidden in {path}: {exc}") from exc

    with archive:
        files = set(archive.files)
        for req in ("ids", "terms"):
            if req not in files:
                raise ValueError(f"{path}: missing required array {req!r} (found {sorted(files)})")
        for key in archive.files:
            # Accessing each key under allow_pickle=False ensures no pickled member lurks unused.
            try:
                arr_check = archive[key]
            except ValueError as exc:
                raise ValueError(f"{path}: pickled or object array in {key!r} is forbidden: {exc}") from exc
            if arr_check.dtype.kind == "O":
                raise ValueError(f"{path}: pickled or object array in {key!r} is forbidden")

        ids = _decode_1d_strings(archive["ids"], "ids", path)
        terms = _decode_1d_strings(archive["terms"], "terms", path)
        for t in terms:
            if not _GO_RE.match(t):
                raise ValueError(f"{path}: invalid GO term identifier {t!r} in 'terms'")

        labels: np.ndarray | None = None
        expected_shape = (len(ids), len(terms))
        if "labels" in files:
            raw_labels = archive["labels"]
            if raw_labels.dtype.kind not in ("b", "i", "u", "f"):
                raise ValueError(f"{path}: 'labels' must be numeric or boolean, got dtype {raw_labels.dtype}")
            if raw_labels.ndim != 2 or raw_labels.shape != expected_shape:
                raise ValueError(
                    f"{path}: 'labels' shape {raw_labels.shape} does not match expected {expected_shape}"
                )
            if raw_labels.dtype.kind == "f" and not np.all(np.isfinite(raw_labels)):
                raise ValueError(f"{path}: 'labels' contains NaN or Inf values")
            if not np.all((raw_labels == 0) | (raw_labels == 1)):
                raise ValueError(f"{path}: 'labels' must contain strictly binary values in {{0, 1}}")
            labels = (raw_labels > 0).astype(np.uint8)
        elif {"labels_data", "labels_indices", "labels_indptr"}.issubset(files):
            data = archive["labels_data"]
            indices = archive["labels_indices"]
            indptr = archive["labels_indptr"]
            if data.dtype.kind == "f" and not np.all(np.isfinite(data)):
                raise ValueError(f"{path}: 'labels_data' contains NaN or Inf values")
            if not np.all((data == 0) | (data == 1)):
                raise ValueError(f"{path}: 'labels_data' must contain strictly binary values in {{0, 1}}")
            csr = sp.csr_matrix((data, indices, indptr), shape=expected_shape)
            labels = (csr.toarray() > 0).astype(np.uint8)

    return AspectInputs(ids=ids, terms=terms, labels=labels)


def parse_interpro2go(path: Path) -> InterPro2GOMapping:
    """Parse and strictly validate an official dated ``interpro2go`` external2go text file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"interpro2go mapping file does not exist: {path}")

    version: str | None = None
    date: str | None = None
    total_lines = 0
    ipr_map: dict[str, list[str]] = defaultdict(list)
    ipr_seen: dict[str, set[str]] = defaultdict(set)

    with _open_text(path) as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("!"):
                low = line.lower()
                if low.startswith("!version:"):
                    version = line.split(":", 1)[1].strip()
                elif low.startswith("!date:"):
                    date = line.split(":", 1)[1].strip()
                elif date is None and "generated on" in low:
                    date = line.lstrip("!").strip()
                continue

            m = _INTERPRO2GO_RE.match(line)
            if m is None:
                raise ValueError(
                    f"{path}:{lineno}: malformed interpro2go mapping line (expected "
                    f"'InterPro:IPR###### ... > GO:... ; GO:#######'): {line!r}"
                )
            total_lines += 1
            ipr = m.group("ipr")
            go_id = m.group("go")
            if go_id not in ipr_seen[ipr]:
                ipr_seen[ipr].add(go_id)
                ipr_map[ipr].append(go_id)

    if total_lines == 0:
        raise ValueError(f"{path}: interpro2go file contains no valid mapping entries")

    unique_pairs = sum(len(v) for v in ipr_map.values())
    return InterPro2GOMapping(
        sha256=file_sha256(path),
        version=version,
        date=date,
        total_lines=total_lines,
        unique_pairs=unique_pairs,
        ipr_to_go={k: tuple(v) for k, v in sorted(ipr_map.items())},
    )


def _normalize_ipr_token(raw_token: str, path: Path, lineno: int) -> str:
    tok = raw_token.strip()
    if tok.startswith("InterPro:"):
        tok = tok[len("InterPro:") :]
    if not _IPR_RE.match(tok):
        raise ValueError(f"{path}:{lineno}: invalid InterPro accession {raw_token!r}")
    return tok


def _looks_like_interproscan_full_row(parts: Sequence[str]) -> bool:
    """Detect official headerless 11-to-15-column InterProScan 5 TSV rows."""
    if len(parts) < 11 or len(parts) > 15:
        return False
    return parts[2].isdigit() and parts[6].isdigit() and parts[7].isdigit()


def _resolve_protein_accession(
    raw_acc: str,
    known_ids: frozenset[str],
    uniprot_lookup: Mapping[str, str],
    *,
    normalize_uniprot_ids: bool,
) -> str:
    if raw_acc in known_ids:
        return raw_acc
    if normalize_uniprot_ids and "|" in raw_acc:
        tokens = raw_acc.split("|")
        if len(tokens) >= 3 and tokens[0] in ("sp", "tr") and tokens[1]:
            cand = tokens[1]
            if cand in known_ids:
                return cand
            if cand in uniprot_lookup:
                return uniprot_lookup[cand]
            return cand
    return raw_acc


def parse_interpro_hits(
    path: Path,
    query_ids: Sequence[str],
    *,
    normalize_uniprot_ids: bool = True,
    allow_extra_hit_proteins: bool = True,
    max_evalue: float = -1.0,
) -> HitsParseResult:
    """Parse headerless ``{aspect}_hits.tsv`` (``accession<TAB>IPR...`` or InterProScan 5 TSV).

    Supported headerless tab-separated layouts:
    1. Two-column ``accession<TAB>IPR######`` (multiple ``;`` / ``|`` / ``,``-separated ``IPR######``
       tokens in column 2, optional ``InterPro:`` prefix, or ``-`` for an unintegrated/no-hit row).
    2. Multi-column ``accession<TAB>IPR######<TAB>IPR######...``.
    3. Compact scored domain hits: ``accession<TAB>IPR######<TAB>evalue`` (3 columns) or
       ``accession<TAB>IPR######<TAB>start<TAB>end<TAB>evalue`` (5 columns).
    4. Full headerless 11-to-15-column InterProScan 5 ``.tsv`` output (extracting column 12
       ``IPR######``, treating ``-`` / omitted column 12 as an unintegrated member signature, and
       ignoring embedded column 14 GO terms so transfer strictly uses the dated ``interpro2go``).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Hits TSV file does not exist: {path}")

    known_ids = frozenset(query_ids)
    uniprot_lookup: dict[str, str] = {}
    if normalize_uniprot_ids:
        for qid in query_ids:
            if "|" in qid:
                toks = qid.split("|")
                if len(toks) >= 3 and toks[0] in ("sp", "tr") and toks[1]:
                    uniprot_lookup.setdefault(toks[1], qid)

    per_protein_list: dict[str, list[str]] = defaultdict(list)
    per_protein_seen: dict[str, set[str]] = defaultdict(set)
    extra_proteins: set[str] = set()

    rows_parsed = 0
    rows_evalue_filtered = 0
    rows_status_filtered = 0
    rows_unintegrated = 0
    extra_hit_rows_ignored = 0
    raw_query_ipr_pairs = 0

    with _open_text(path) as handle:
        for lineno, raw_line in enumerate(handle, start=1):
            stripped = raw_line.rstrip("\r\n")
            if not stripped.strip() or stripped.lstrip().startswith("#"):
                continue
            if "\t" not in stripped:
                raise ValueError(
                    f"{path}:{lineno}: expected tab-separated 'accession<TAB>IPR...' row, got {stripped!r}"
                )

            parts = [c.strip() for c in stripped.split("\t")]
            if len(parts) < 2:
                raise ValueError(f"{path}:{lineno}: expected at least 2 tab-separated columns")

            raw_acc = parts[0]
            if not raw_acc:
                raise ValueError(f"{path}:{lineno}: empty protein accession in column 1")

            rows_parsed += 1
            row_iprs: list[str] = []

            if _looks_like_interproscan_full_row(parts):
                seq_len = int(parts[2])
                start = int(parts[6])
                stop = int(parts[7])
                if seq_len < 1 or start < 1 or stop < start:
                    raise ValueError(
                        f"{path}:{lineno}: invalid InterProScan coordinates len={seq_len}, "
                        f"start={start}, stop={stop}"
                    )
                status = parts[9]
                if status != "T":
                    rows_status_filtered += 1
                    continue
                score_str = parts[8]
                if max_evalue >= 0.0 and score_str not in ("", "-"):
                    try:
                        ev = float(score_str)
                    except ValueError as exc:
                        raise ValueError(
                            f"{path}:{lineno}: non-numeric InterProScan score/evalue {score_str!r}"
                        ) from exc
                    if not math.isfinite(ev) or ev < 0.0:
                        raise ValueError(f"{path}:{lineno}: invalid E-value {score_str!r}")
                    if ev > max_evalue:
                        rows_evalue_filtered += 1
                        continue
                ipr_col = parts[11] if len(parts) >= 12 else "-"
                if ipr_col in ("", "-"):
                    rows_unintegrated += 1
                else:
                    for sub in re.split(r"[;|,]", ipr_col):
                        if sub.strip():
                            row_iprs.append(_normalize_ipr_token(sub, path, lineno))
            else:
                col1 = parts[1]
                if len(parts) == 2:
                    if col1 in ("", "-"):
                        rows_unintegrated += 1
                    else:
                        tokens = [t for t in re.split(r"[;|,]", col1) if t.strip()]
                        if not tokens:
                            raise ValueError(f"{path}:{lineno}: empty InterPro column {col1!r}")
                        for tok in tokens:
                            row_iprs.append(_normalize_ipr_token(tok, path, lineno))
                elif len(parts) in (3, 5):
                    # Either all trailing columns are IPR tokens, or (3-col: acc, IPR, evalue) /
                    # (5-col: acc, IPR, start, end, evalue).
                    trailing_all_ipr = all(
                        bool(t.strip())
                        and all(
                            _IPR_RE.match(s.strip().removeprefix("InterPro:"))
                            for s in re.split(r"[;|,]", t)
                            if s.strip()
                        )
                        for t in parts[1:]
                    )
                    if trailing_all_ipr:
                        for col in parts[1:]:
                            for sub in re.split(r"[;|,]", col):
                                if sub.strip():
                                    row_iprs.append(_normalize_ipr_token(sub, path, lineno))
                    else:
                        for sub in re.split(r"[;|,]", col1):
                            if sub.strip():
                                row_iprs.append(_normalize_ipr_token(sub, path, lineno))
                        if not row_iprs:
                            raise ValueError(f"{path}:{lineno}: invalid InterPro column {col1!r}")
                        if len(parts) == 5:
                            try:
                                start = int(parts[2])
                                stop = int(parts[3])
                            except ValueError as exc:
                                raise ValueError(
                                    f"{path}:{lineno}: expected integer start/end coordinates"
                                ) from exc
                            if start < 1 or stop < start:
                                raise ValueError(
                                    f"{path}:{lineno}: invalid domain coordinates start={start}, end={stop}"
                                )
                        ev_str = parts[-1]
                        try:
                            ev = float(ev_str)
                        except ValueError as exc:
                            raise ValueError(
                                f"{path}:{lineno}: expected InterPro ID or numeric E-value, got {ev_str!r}"
                            ) from exc
                        if not math.isfinite(ev) or ev < 0.0:
                            raise ValueError(f"{path}:{lineno}: E-value must be finite and >= 0")
                        if max_evalue >= 0.0 and ev > max_evalue:
                            rows_evalue_filtered += 1
                            continue
                else:
                    for col in parts[1:]:
                        if not col:
                            raise ValueError(f"{path}:{lineno}: empty tab column in multi-IPR row")
                        for sub in re.split(r"[;|,]", col):
                            if sub.strip():
                                row_iprs.append(_normalize_ipr_token(sub, path, lineno))

            acc = _resolve_protein_accession(
                raw_acc,
                known_ids,
                uniprot_lookup,
                normalize_uniprot_ids=normalize_uniprot_ids,
            )
            if acc not in known_ids:
                if not allow_extra_hit_proteins:
                    raise ValueError(
                        f"{path}:{lineno}: protein {raw_acc!r} is not present in query ids "
                        f"and allow_extra_hit_proteins=False"
                    )
                extra_hit_rows_ignored += 1
                extra_proteins.add(acc)
                continue

            for ipr in row_iprs:
                raw_query_ipr_pairs += 1
                if ipr not in per_protein_seen[acc]:
                    per_protein_seen[acc].add(ipr)
                    per_protein_list[acc].append(ipr)

    protein_to_iprs = {qid: tuple(per_protein_list.get(qid, ())) for qid in query_ids}
    unique_pairs = sum(len(v) for v in protein_to_iprs.values())
    distinct_iprs = len({ipr for iprs in protein_to_iprs.values() for ipr in iprs})

    return HitsParseResult(
        protein_to_iprs=protein_to_iprs,
        rows_parsed=rows_parsed,
        rows_evalue_filtered=rows_evalue_filtered,
        rows_status_filtered=rows_status_filtered,
        rows_unintegrated=rows_unintegrated,
        extra_hit_rows_ignored=extra_hit_rows_ignored,
        extra_hit_proteins_ignored=len(extra_proteins),
        raw_query_ipr_pairs=raw_query_ipr_pairs,
        unique_query_ipr_pairs=unique_pairs,
        distinct_matched_iprs=distinct_iprs,
    )


def _validate_target_terms(
    target_terms: Sequence[str],
    ontology: OboOntology,
    dag: AspectDAG,
    *,
    strict_terms: bool,
) -> tuple[list[int | None], dict[str, int]]:
    """Map target ``terms`` columns onto ``dag.term_to_idx`` with strict ontology validation."""
    target_dag_indices: list[int | None] = []
    stats = {
        "target_terms_total": len(target_terms),
        "target_terms_resolved_in_aspect": 0,
        "target_terms_alt_id_resolved": 0,
        "target_terms_outside_aspect_or_unmapped": 0,
    }
    for term in target_terms:
        resolved = ontology.resolve(term)
        if resolved is None:
            reason = "obsolete" if ontology.is_obsolete(term) else "unknown"
            if strict_terms:
                raise ValueError(
                    f"Target term {term!r} is {reason} in ontology {ontology.release_id} "
                    f"(set strict_terms=False to allow zero-filled unmapped target columns)"
                )
            target_dag_indices.append(None)
            stats["target_terms_outside_aspect_or_unmapped"] += 1
            continue
        if resolved not in dag.term_to_idx:
            actual_ns = ontology.terms[resolved].namespace
            if strict_terms:
                raise ValueError(
                    f"Target term {term!r} (resolved {resolved!r}) belongs to namespace "
                    f"{actual_ns!r}, expected {dag.namespace!r} for aspect {dag.aspect!r}"
                )
            target_dag_indices.append(None)
            stats["target_terms_outside_aspect_or_unmapped"] += 1
            continue
        if resolved != term:
            stats["target_terms_alt_id_resolved"] += 1
        stats["target_terms_resolved_in_aspect"] += 1
        target_dag_indices.append(dag.term_to_idx[resolved])
    return target_dag_indices, stats


def _build_official_ipr_table(
    mapping: InterPro2GOMapping,
    ontology: OboOntology,
    dag: AspectDAG,
    *,
    obsolete_policy: str,
) -> tuple[dict[str, int], sp.csr_matrix, dict[str, int]]:
    """Resolve ``interpro2go`` entries into an ``(n_ipr x n_dag_terms)`` binary CSR matrix."""
    alt_resolved = 0
    obsolete_dropped = 0
    obsolete_replaced = 0
    unknown_dropped = 0
    other_aspect_filtered = 0

    ipr_names = sorted(mapping.ipr_to_go)
    sig_index = {ipr: idx for idx, ipr in enumerate(ipr_names)}
    rows: list[int] = []
    cols: list[int] = []
    iprs_with_aspect_terms = 0

    for row_idx, ipr in enumerate(ipr_names):
        col_set: set[int] = set()
        for raw_go in mapping.ipr_to_go[ipr]:
            resolved = ontology.resolve(raw_go)
            if resolved is not None:
                if resolved != raw_go:
                    alt_resolved += 1
                targets = (resolved,)
            elif ontology.is_obsolete(raw_go):
                if obsolete_policy == "error":
                    raise ValueError(
                        f"interpro2go maps {ipr} to obsolete term {raw_go} in {ontology.release_id}"
                    )
                if obsolete_policy == "replaced_by":
                    repl = ontology.replaced_by_targets(raw_go)
                    if repl:
                        obsolete_replaced += 1
                        targets = repl
                    else:
                        obsolete_dropped += 1
                        targets = ()
                else:
                    obsolete_dropped += 1
                    targets = ()
            else:
                if obsolete_policy == "error":
                    raise ValueError(
                        f"interpro2go maps {ipr} to term {raw_go} absent from {ontology.release_id}"
                    )
                unknown_dropped += 1
                targets = ()

            for primary_go in targets:
                dag_col = dag.term_to_idx.get(primary_go)
                if dag_col is None:
                    other_aspect_filtered += 1
                else:
                    col_set.add(dag_col)

        if col_set:
            iprs_with_aspect_terms += 1
            for c in sorted(col_set):
                rows.append(row_idx)
                cols.append(c)

    table = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(ipr_names), len(dag.terms)),
        dtype=np.float32,
    )
    stats = {
        "mapping_lines_total": mapping.total_lines,
        "mapping_ipr_entries_total": len(ipr_names),
        "mapping_pairs_unique": mapping.unique_pairs,
        "mapping_alt_ids_resolved": alt_resolved,
        "mapping_obsolete_dropped": obsolete_dropped,
        "mapping_obsolete_replaced": obsolete_replaced,
        "mapping_unknown_go_dropped": unknown_dropped,
        "mapping_other_aspect_filtered": other_aspect_filtered,
        "mapping_ipr_entries_in_aspect": iprs_with_aspect_terms,
        "mapping_aspect_pairs_retained": int(table.nnz),
    }
    return sig_index, table, stats


def _fit_empirical_ipr_table(
    train_inputs: AspectInputs,
    train_hits: HitsParseResult,
    ontology: OboOntology,
    dag: AspectDAG,
    *,
    strict_terms: bool,
    min_train_proteins: int,
) -> tuple[dict[str, int], sp.csr_matrix, dict[str, int]]:
    """Estimate ``P(term | IPR)`` from training labels and training InterProScan hits."""
    _check_no_train()
    if train_inputs.labels is None:
        raise ValueError("Empirical InterPro2GO fitting requires 'labels' in training inputs NPZ")

    train_dag_cols, _ = _validate_target_terms(train_inputs.terms, ontology, dag, strict_terms=strict_terms)
    # Lift training labels onto full within-aspect DAG space and propagate true-path ancestors.
    y_train_dag = np.zeros((len(train_inputs.ids), len(dag.terms)), dtype=np.float32)
    for col_j, dag_col in enumerate(train_dag_cols):
        if dag_col is not None:
            y_train_dag[:, dag_col] = np.maximum(
                y_train_dag[:, dag_col], train_inputs.labels[:, col_j].astype(np.float32)
            )
    # Propagate training positives upwards along DAG topological order (leaf -> root).
    for child_term in dag.topological_order:
        c_idx = dag.term_to_idx[child_term]
        col_vals = y_train_dag[:, c_idx]
        if not np.any(col_vals > 0):
            continue
        for parent_term in dag.parents[child_term]:
            p_idx = dag.term_to_idx[parent_term]
            y_train_dag[:, p_idx] = np.maximum(y_train_dag[:, p_idx], col_vals)
    y_sparse = sp.csr_matrix(y_train_dag)

    all_iprs = sorted({ipr for iprs in train_hits.protein_to_iprs.values() for ipr in iprs})
    sig_index = {ipr: i for i, ipr in enumerate(all_iprs)}
    m_rows: list[int] = []
    m_cols: list[int] = []
    for p_idx, pid in enumerate(train_inputs.ids):
        for ipr in train_hits.protein_to_iprs.get(pid, ()):
            m_rows.append(p_idx)
            m_cols.append(sig_index[ipr])
    membership = sp.csr_matrix(
        (np.ones(len(m_rows), dtype=np.float32), (m_rows, m_cols)),
        shape=(len(train_inputs.ids), len(all_iprs)),
        dtype=np.float32,
    )
    counts = np.asarray(membership.sum(axis=0)).ravel()
    keep_mask = counts >= float(min_train_proteins)
    inv_counts = np.divide(
        1.0,
        counts,
        out=np.zeros_like(counts, dtype=np.float32),
        where=keep_mask,
    )
    co_occurrence = (membership.T @ y_sparse).tocsr()
    table = (sp.diags(inv_counts.astype(np.float32)) @ co_occurrence).tocsr()
    table.data = np.clip(table.data, 0.0, 1.0)
    table.eliminate_zeros()

    stats = {
        "train_proteins": len(train_inputs.ids),
        "train_distinct_iprs": len(all_iprs),
        "train_iprs_meeting_min_support": int(keep_mask.sum()),
        "empirical_ipr_term_pairs": int(table.nnz),
    }
    return sig_index, table, stats


def _combine_protein_signatures(
    membership: sp.csr_matrix,
    sig_table: sp.csr_matrix,
    *,
    combine: str,
) -> sp.csr_matrix:
    """Combine matched signature rows per protein over ``(n_proteins x n_dag_terms)``."""
    n_proteins = membership.shape[0]
    n_dag_terms = sig_table.shape[1]
    if membership.nnz == 0 or sig_table.nnz == 0:
        return sp.csr_matrix((n_proteins, n_dag_terms), dtype=np.float32)

    if combine == "mean":
        deg = np.asarray(membership.sum(axis=1)).ravel()
        inv = np.divide(1.0, deg, out=np.zeros_like(deg, dtype=np.float32), where=deg > 0)
        out = (sp.diags(inv.astype(np.float32)) @ (membership @ sig_table)).tocsr()
        out.data = np.clip(out.data, 0.0, 1.0)
        out.eliminate_zeros()
        return out

    if combine == "max":
        # Fast exact path when signature table is binary {0, 1} (official InterPro2GO transfer).
        if np.all((sig_table.data == 0.0) | (sig_table.data == 1.0)):
            prod = (membership @ sig_table).tocsr()
            prod.data = np.ones_like(prod.data, dtype=np.float32)
            prod.eliminate_zeros()
            return prod
        rows: list[sp.csr_matrix] = []
        for i in range(n_proteins):
            lo, hi = int(membership.indptr[i]), int(membership.indptr[i + 1])
            if lo == hi:
                rows.append(sp.csr_matrix((1, n_dag_terms), dtype=np.float32))
            else:
                sel = sig_table[membership.indices[lo:hi]]
                rows.append(sp.csr_matrix(sel.max(axis=0), dtype=np.float32))
        out = sp.vstack(rows, format="csr", dtype=np.float32)
        out.eliminate_zeros()
        return out

    # combine == "noisy_or": 1 - prod_{d in hits(p)} (1 - P(t | d))
    rows_no: list[sp.csr_matrix] = []
    for i in range(n_proteins):
        lo, hi = int(membership.indptr[i]), int(membership.indptr[i + 1])
        if lo == hi:
            rows_no.append(sp.csr_matrix((1, n_dag_terms), dtype=np.float32))
            continue
        sub = sig_table[membership.indices[lo:hi]].tocoo()
        if sub.nnz == 0:
            rows_no.append(sp.csr_matrix((1, n_dag_terms), dtype=np.float32))
            continue
        # Group non-zero probabilities by column index for this protein.
        order = np.argsort(sub.col, kind="mergesort")
        cols_sorted = sub.col[order]
        vals_sorted = np.clip(sub.data[order].astype(np.float64), 0.0, 1.0)
        uniq_cols, starts = np.unique(cols_sorted, return_index=True)
        out_vals = np.empty(len(uniq_cols), dtype=np.float32)
        for g_idx, start_pos in enumerate(starts.tolist()):
            end_pos = int(starts[g_idx + 1]) if g_idx + 1 < len(starts) else len(vals_sorted)
            chunk = vals_sorted[start_pos:end_pos]
            if np.any(chunk >= 1.0):
                out_vals[g_idx] = 1.0
            else:
                out_vals[g_idx] = float(1.0 - np.prod(1.0 - chunk))
        row_csr = sp.csr_matrix(
            (out_vals, (np.zeros(len(uniq_cols), dtype=np.int32), uniq_cols)),
            shape=(1, n_dag_terms),
            dtype=np.float32,
        )
        row_csr.eliminate_zeros()
        rows_no.append(row_csr)
    return sp.vstack(rows_no, format="csr", dtype=np.float32)


def _propagate_and_project(
    direct_dag_scores: sp.csr_matrix,
    dag: AspectDAG,
    target_dag_indices: Sequence[int | None],
    *,
    propagate_ancestors: bool,
    exclude_root: bool,
) -> tuple[np.ndarray, int]:
    """Optionally close scores upwards over ``dag`` and project onto ``(N, T)`` float32 ``scores``."""
    n_proteins = direct_dag_scores.shape[0]
    n_targets = len(target_dag_indices)
    root_idx = dag.term_to_idx[dag.root] if (exclude_root and dag.root in dag.term_to_idx) else None

    if not propagate_ancestors:
        dag_scores = direct_dag_scores.copy()
        if root_idx is not None and dag_scores.nnz > 0:
            dag_csc = dag_scores.tocsc()
            dag_csc.data[dag_csc.indptr[root_idx] : dag_csc.indptr[root_idx + 1]] = 0.0
            dag_csc.eliminate_zeros()
            dag_scores = dag_csc.tocsr()
    elif direct_dag_scores.nnz == 0:
        dag_scores = direct_dag_scores
    elif np.all((direct_dag_scores.data == 0.0) | (direct_dag_scores.data == 1.0)):
        # Exact sparse boolean closure over the entire aspect DAG via precomputed ancestor adjacency.
        c_rows: list[int] = []
        c_cols: list[int] = []
        for term, u_idx in dag.term_to_idx.items():
            for anc_term in dag.ancestors[term]:
                a_idx = dag.term_to_idx[anc_term]
                if root_idx is not None and a_idx == root_idx:
                    continue
                c_rows.append(u_idx)
                c_cols.append(a_idx)
        closure = sp.csr_matrix(
            (np.ones(len(c_rows), dtype=np.float32), (c_rows, c_cols)),
            shape=(len(dag.terms), len(dag.terms)),
            dtype=np.float32,
        )
        dag_scores = (direct_dag_scores @ closure).tocsr()
        dag_scores.data = np.ones_like(dag_scores.data, dtype=np.float32)
        dag_scores.eliminate_zeros()
    else:
        dense_dag = direct_dag_scores.toarray()
        for child_term in dag.topological_order:
            c_idx = dag.term_to_idx[child_term]
            c_vals = dense_dag[:, c_idx]
            if not np.any(c_vals > 0.0):
                continue
            for parent_term in dag.parents[child_term]:
                p_idx = dag.term_to_idx[parent_term]
                dense_dag[:, p_idx] = np.maximum(dense_dag[:, p_idx], c_vals)
        if root_idx is not None:
            dense_dag[:, root_idx] = 0.0
        dag_scores = sp.csr_matrix(dense_dag, dtype=np.float32)
        dag_scores.eliminate_zeros()

    dag_nnz = int(dag_scores.nnz)
    out_scores = np.zeros((n_proteins, n_targets), dtype=np.float32)
    if dag_nnz > 0:
        dag_csc = dag_scores.tocsc()
        for target_col, dag_col in enumerate(target_dag_indices):
            if dag_col is None:
                continue
            if root_idx is not None and dag_col == root_idx:
                continue
            lo, hi = int(dag_csc.indptr[dag_col]), int(dag_csc.indptr[dag_col + 1])
            if lo < hi:
                out_scores[dag_csc.indices[lo:hi], target_col] = dag_csc.data[lo:hi]
    return out_scores, dag_nnz


def transfer_interpro2go(
    inputs: AspectInputs,
    hits: HitsParseResult,
    sig_index: Mapping[str, int],
    sig_table: sp.csr_matrix,
    ontology: OboOntology,
    dag: AspectDAG,
    *,
    propagate_ancestors: bool = True,
    exclude_root: bool = False,
    strict_terms: bool = True,
    combine: str = "max",
) -> tuple[np.ndarray, dict[str, int]]:
    """Transfer GO term scores to every protein in ``inputs.ids`` and project onto ``inputs.terms``."""
    target_dag_indices, target_stats = _validate_target_terms(
        inputs.terms, ontology, dag, strict_terms=strict_terms
    )

    m_rows: list[int] = []
    m_cols: list[int] = []
    proteins_with_any_ipr_hit = 0
    proteins_with_mapped_ipr = 0
    matched_iprs_unmapped_set: set[str] = set()
    matched_iprs_mapped_set: set[str] = set()

    for p_idx, pid in enumerate(inputs.ids):
        p_iprs = hits.protein_to_iprs.get(pid, ())
        if p_iprs:
            proteins_with_any_ipr_hit += 1
        has_mapped = False
        for ipr in p_iprs:
            s_idx = sig_index.get(ipr)
            if s_idx is not None and sig_table.indptr[s_idx] < sig_table.indptr[s_idx + 1]:
                m_rows.append(p_idx)
                m_cols.append(s_idx)
                matched_iprs_mapped_set.add(ipr)
                has_mapped = True
            else:
                matched_iprs_unmapped_set.add(ipr)
        if has_mapped:
            proteins_with_mapped_ipr += 1

    membership = sp.csr_matrix(
        (np.ones(len(m_rows), dtype=np.float32), (m_rows, m_cols)),
        shape=(len(inputs.ids), sig_table.shape[0]),
        dtype=np.float32,
    )
    direct_dag_scores = _combine_protein_signatures(membership, sig_table, combine=combine)
    scores, dag_after_prop_nnz = _propagate_and_project(
        direct_dag_scores,
        dag,
        target_dag_indices,
        propagate_ancestors=propagate_ancestors,
        exclude_root=exclude_root,
    )

    if not np.all(np.isfinite(scores)) or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("Computed score matrix contains invalid values outside [0, 1]")

    row_has_pred = np.any(scores > 0.0, axis=1)
    proteins_predicted = int(row_has_pred.sum())

    transfer_counts = {
        **target_stats,
        "test_proteins_total": len(inputs.ids),
        "test_proteins_with_any_ipr_hit": proteins_with_any_ipr_hit,
        "test_proteins_without_ipr_hits": len(inputs.ids) - proteins_with_any_ipr_hit,
        "test_proteins_with_aspect_mapped_ipr": proteins_with_mapped_ipr,
        "test_proteins_with_target_predictions": proteins_predicted,
        "test_proteins_all_zero_scores": len(inputs.ids) - proteins_predicted,
        "matched_distinct_iprs_mapped_in_aspect": len(matched_iprs_mapped_set),
        "matched_distinct_iprs_unmapped_in_aspect": len(matched_iprs_unmapped_set),
        "direct_aspect_annotations_nnz": int(direct_dag_scores.nnz),
        "aspect_annotations_after_propagation_nnz": dag_after_prop_nnz,
        "target_matrix_nonzero_entries": int(np.count_nonzero(scores > 0.0)),
    }
    return scores, transfer_counts


def evaluate_predictions(scores: np.ndarray, truth: np.ndarray) -> dict[str, float | int | None]:
    """Compute deterministic protein-centric Fmax and micro precision/recall/F1 against ``truth``."""
    truth_bin = truth > 0
    n_proteins = int(truth_bin.shape[0])
    true_per_protein = truth_bin.sum(axis=1)
    eval_mask = true_per_protein > 0
    n_eval = int(eval_mask.sum())

    pos_scores = np.unique(scores[scores > 0.0])
    thresholds = pos_scores if pos_scores.size > 0 else np.asarray([1.0], dtype=np.float32)
    if thresholds.size > 101:
        thresholds = np.unique(np.linspace(float(thresholds.min()), float(thresholds.max()), 101))

    best_f1 = 0.0
    best_pr = 0.0
    best_rc = 0.0
    best_tau = float(thresholds[0])

    if n_eval > 0:
        true_eval = truth_bin[eval_mask]
        true_counts_eval = true_per_protein[eval_mask].astype(np.float64)
        for tau in thresholds.tolist():
            pred_bin = scores >= float(tau)
            pred_eval = pred_bin[eval_mask]
            tp_eval = (pred_eval & true_eval).sum(axis=1).astype(np.float64)
            rc = float(np.sum(tp_eval / true_counts_eval) / float(n_eval))

            pred_counts_eval = pred_eval.sum(axis=1)
            has_pred_eval = pred_counts_eval > 0
            m_eval = int(has_pred_eval.sum())
            if m_eval > 0:
                pr = float(
                    np.sum(tp_eval[has_pred_eval] / pred_counts_eval[has_pred_eval].astype(np.float64))
                    / float(m_eval)
                )
            else:
                pr = 0.0

            f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0
            if f1 > best_f1 or (f1 == best_f1 and float(tau) > best_tau):
                best_f1 = f1
                best_pr = pr
                best_rc = rc
                best_tau = float(tau)

    pred_at_best = scores >= best_tau
    tp_micro = int((pred_at_best & truth_bin).sum())
    fp_micro = int((pred_at_best & ~truth_bin).sum())
    fn_micro = int((~pred_at_best & truth_bin).sum())
    micro_pr = float(tp_micro / (tp_micro + fp_micro)) if (tp_micro + fp_micro) > 0 else 0.0
    micro_rc = float(tp_micro / (tp_micro + fn_micro)) if (tp_micro + fn_micro) > 0 else 0.0
    micro_f1 = (
        float(2.0 * micro_pr * micro_rc / (micro_pr + micro_rc)) if (micro_pr + micro_rc) > 0.0 else 0.0
    )

    return {
        "evaluated_proteins_with_truth": n_eval,
        "fmax": round(best_f1, 6) if n_eval > 0 else None,
        "best_threshold": round(best_tau, 6),
        "protein_centric_precision": round(best_pr, 6) if n_eval > 0 else None,
        "protein_centric_recall": round(best_rc, 6) if n_eval > 0 else None,
        "prediction_coverage": round(float((pred_at_best.sum(axis=1) > 0).sum()) / float(n_proteins), 6),
        "micro_precision": round(micro_pr, 6),
        "micro_recall": round(micro_rc, 6),
        "micro_f1": round(micro_f1, 6),
    }


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Execute InterPro2GO annotation transfer for ``aspect`` and write ``predictions.npz`` to ``out``."""
    t0 = time.perf_counter()
    root_path = Path(root)
    out_path = Path(out)

    if not isinstance(aspect, str) or aspect not in ASPECT_NAMESPACES:
        raise ValueError(f"interpro2go aspect must be one of {tuple(ASPECT_NAMESPACES)}, got {aspect!r}")
    if not root_path.is_dir():
        raise FileNotFoundError(f"Input root directory does not exist: {root_path}")
    if not out_path.is_dir():
        raise FileNotFoundError(f"Output aspect directory does not exist: {out_path}")

    params = validate_config(config)
    if params["evaluate_only"]:
        pred_path = out_path / "predictions.npz"
        if not pred_path.is_file():
            alt = root_path / f"{aspect}_predictions.npz"
            if alt.is_file():
                pred_path = alt
            else:
                raise FileNotFoundError(
                    f"evaluate_only=True requires {pred_path} or {alt}"
                )
        with np.load(pred_path, allow_pickle=False) as pz:
            ids_saved = [str(x) for x in pz["ids"].tolist()]
            terms_saved = [str(x) for x in pz["terms"].tolist()]
            scores_saved = np.asarray(pz["scores"], dtype=np.float32)
            truth_saved = np.asarray(pz["truth"], dtype=np.uint8) if "truth" in pz else None
        eval_rep = evaluate_predictions(scores_saved, truth_saved) if truth_saved is not None else None
        summary_rep: dict[str, Any] = {
            "method": "interpro2go",
            "protocol": "reference",
            "aspect": aspect,
            "mode": "evaluate_only",
            "params": {k: params[k] for k in DEFAULT_PARAMS},
            "counts": {"test_proteins": len(ids_saved), "terms": len(terms_saved)},
            "evaluation": eval_rep,
            "timing": {"elapsed_seconds": round(time.perf_counter() - t0, 6)},
            "outputs": ["summary.json"],
            "limitations": [
                "Replay mode (evaluate_only=True): rescored pre-existing predictions.npz without signature transfer."
            ],
        }
        (out_path / "summary.json").write_text(
            json.dumps(summary_rep, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return summary_rep

    if params["mapping_mode"] == "empirical":
        _check_no_train()

    obo_path = _resolve_input_path(
        root_path,
        params.get("ontology_file"),
        ("go.obo", "go-basic.obo", "go.obo.gz", "go-basic.obo.gz"),
        "GO ontology (go.obo)",
    )
    inputs_path = _resolve_input_path(
        root_path,
        params.get("inputs_file"),
        (f"{aspect}_inputs.npz",),
        f"{aspect} inputs NPZ ({aspect}_inputs.npz)",
    )
    hits_path = _resolve_input_path(
        root_path,
        params.get("hits_file"),
        (f"{aspect}_hits.tsv", f"{aspect}_hits.tsv.gz"),
        f"{aspect} InterPro hits TSV ({aspect}_hits.tsv)",
    )

    ontology = load_obo_ontology(obo_path)
    dag = build_aspect_dag(ontology, aspect, params["relations"])
    inputs = load_aspect_inputs(inputs_path)
    hits = parse_interpro_hits(
        hits_path,
        inputs.ids,
        normalize_uniprot_ids=params["normalize_uniprot_ids"],
        allow_extra_hit_proteins=params["allow_extra_hit_proteins"],
        max_evalue=params["max_evalue"],
    )

    mapping_meta: dict[str, Any]
    if params["mapping_mode"] == "official":
        mapping_path = _resolve_input_path(
            root_path,
            params.get("mapping_file"),
            ("interpro2go", "interpro2go.txt", "interpro2go.gz", "interpro2go.txt.gz"),
            "dated official interpro2go mapping",
        )
        mapping = parse_interpro2go(mapping_path)
        sig_index, sig_table, mapping_counts = _build_official_ipr_table(
            mapping,
            ontology,
            dag,
            obsolete_policy=params["obsolete_policy"],
        )
        mapping_meta = {
            "mode": "official",
            "file": mapping_path.name,
            "sha256": mapping.sha256,
            "version": mapping.version,
            "date": mapping.date,
        }
    else:
        train_inputs_path = _resolve_input_path(
            root_path,
            params.get("train_inputs_file"),
            (f"{aspect}_train_inputs.npz", f"{aspect}_train.npz"),
            f"{aspect} training inputs NPZ",
        )
        train_hits_path = _resolve_input_path(
            root_path,
            params.get("train_hits_file"),
            (f"{aspect}_train_hits.tsv", f"{aspect}_train_hits.tsv.gz"),
            f"{aspect} training hits TSV",
        )
        train_inputs = load_aspect_inputs(train_inputs_path)
        train_hits = parse_interpro_hits(
            train_hits_path,
            train_inputs.ids,
            normalize_uniprot_ids=params["normalize_uniprot_ids"],
            allow_extra_hit_proteins=params["allow_extra_hit_proteins"],
            max_evalue=params["max_evalue"],
        )
        sig_index, sig_table, mapping_counts = _fit_empirical_ipr_table(
            train_inputs,
            train_hits,
            ontology,
            dag,
            strict_terms=params["strict_terms"],
            min_train_proteins=params["min_train_proteins"],
        )
        if params["min_empirical_prob"] > 0.0 and sig_table.nnz > 0:
            sig_table = sig_table.copy()
            sig_table.data[sig_table.data < float(params["min_empirical_prob"])] = 0.0
            sig_table.eliminate_zeros()
            mapping_counts["empirical_ipr_term_pairs"] = int(sig_table.nnz)
        mapping_meta = {
            "mode": "empirical",
            "train_inputs_file": train_inputs_path.name,
            "train_hits_file": train_hits_path.name,
            "train_inputs_sha256": file_sha256(train_inputs_path),
            "train_hits_sha256": file_sha256(train_hits_path),
        }

    scores, transfer_counts = transfer_interpro2go(
        inputs=inputs,
        hits=hits,
        sig_index=sig_index,
        sig_table=sig_table,
        ontology=ontology,
        dag=dag,
        propagate_ancestors=params["propagate_ancestors"],
        exclude_root=params["exclude_root"],
        strict_terms=params["strict_terms"],
        combine=params["combine"],
    )

    npz_payload: dict[str, np.ndarray] = {
        "ids": np.asarray(inputs.ids, dtype=str),
        "terms": np.asarray(inputs.terms, dtype=str),
        "scores": scores.astype(np.float32, copy=False),
    }
    if inputs.labels is not None:
        npz_payload["truth"] = inputs.labels.astype(np.uint8, copy=False)

    np.savez_compressed(out_path / "predictions.npz", **npz_payload)

    evaluation = evaluate_predictions(scores, inputs.labels) if inputs.labels is not None else None

    limitations: list[str] = [
        "Official InterPro2GO curation assigns GO terms to InterPro entries rather than individual "
        "sequences (IEA evidence, >=95% reviewed-protein rule of Burge et al. 2012), producing binary "
        "{0.0, 1.0} predictions without continuous confidence calibration.",
        "Proteins without InterProScan signature matches or matching only unmapped InterPro entries "
        "(such as conserved sites lacking functional evidence; ~54% of entries in InterPro v34.0) "
        "receive all-zero score rows.",
        "Per-protein UniProtKB-GOA 'NOT' exceptions and post-hoc species taxonomic constraint checks "
        "(only_in / never_in) are not applied unless already reflected in the dated interpro2go file.",
        "Embedded GO columns in raw InterProScan TSV files are intentionally ignored so annotation "
        "transfer strictly reflects the user-supplied dated interpro2go and go.obo release pair.",
    ]
    if not params["propagate_ancestors"]:
        limitations.append(
            "GO ancestor propagation is disabled (propagate_ancestors=False); only direct mapped "
            "InterPro2GO terms present in target 'terms' are marked positive."
        )

    elapsed = round(time.perf_counter() - t0, 6)
    public_params = {k: params[k] for k in DEFAULT_PARAMS}

    summary: dict[str, Any] = {
        "method": "interpro2go",
        "protocol": "reference",
        "aspect": aspect,
        "mode": "empirical_fit_transfer" if params["mapping_mode"] == "empirical" else "official_transfer",
        "namespace": dag.namespace,
        "params": public_params,
        "files": {
            "inputs": inputs_path.name,
            "inputs_sha256": file_sha256(inputs_path),
            "hits": hits_path.name,
            "hits_sha256": file_sha256(hits_path),
            "ontology": obo_path.name,
            "ontology_release": ontology.release_id,
            "ontology_data_version": ontology.data_version,
            "ontology_sha256": ontology.sha256,
        },
        "mapping_metadata": mapping_meta,
        "counts": {
            "ontology_aspect_terms": len(dag.terms),
            "ontology_aspect_edges": dag.edge_count,
            "hit_rows_parsed": hits.rows_parsed,
            "hit_rows_evalue_filtered": hits.rows_evalue_filtered,
            "hit_rows_status_filtered": hits.rows_status_filtered,
            "hit_rows_unintegrated": hits.rows_unintegrated,
            "extra_hit_rows_ignored": hits.extra_hit_rows_ignored,
            "extra_hit_proteins_ignored": hits.extra_hit_proteins_ignored,
            "matched_query_ipr_pairs_raw": hits.raw_query_ipr_pairs,
            "matched_query_ipr_pairs_unique": hits.unique_query_ipr_pairs,
            "matched_distinct_iprs_total": hits.distinct_matched_iprs,
            **mapping_counts,
            **transfer_counts,
        },
        "evaluation": evaluation,
        "hardware": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "cpu_count": os.cpu_count() or 1,
        },
        "timing": {
            "elapsed_seconds": elapsed,
        },
        "outputs": ["predictions.npz", "summary.json"],
        "limitations": limitations,
    }

    report = json.dumps(summary, indent=2, allow_nan=False)
    (out_path / "summary.json").write_text(report + "\n", encoding="utf-8")
    return summary
