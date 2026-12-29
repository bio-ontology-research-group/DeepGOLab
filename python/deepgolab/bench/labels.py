"""Ontology and temporal annotation semantics for DeepGO Lab benchmarks."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from deepgolab.ontology import Ontology

__all__ = ["Vocabulary", "temporal"]

_EC_MAJOR, _EC_NUM_RE, _EC_SUB4_RE = (
    frozenset("1234567"),
    re.compile(r"^[1-9][0-9]*$"),
    re.compile(r"^(?:[1-9][0-9]*|[nBM][1-9][0-9]*)$"),
)
VocabName = Literal["flat", "ec", "edges", "obo"]
UnknownPolicy = Literal["drop", "error", "keep"]
ObsoletePolicy = Literal["replace", "drop", "error"]
TemporalMode = Literal["new", "additional", "all"]


class _VocabConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: VocabName
    path: str | None = None
    release: str | None = None
    relations: list[str] = Field(default_factory=list)
    propagate: bool | None = None
    aliases: str | None = None
    mapping: str | None = None
    unknown: UnknownPolicy | None = None
    obsolete: ObsoletePolicy = "replace"

    @field_validator("path", "release", "aliases", "mapping")
    @classmethod
    def _nonempty_str(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("string field must not be empty or whitespace")
        return v

    @field_validator("relations")
    @classmethod
    def _validate_relations(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        for r in v:
            if not r.strip() or r != r.strip():
                raise ValueError(f"invalid relation {r!r}: must be non-empty without outer whitespace")
            if r in seen:
                raise ValueError(f"duplicate relation {r!r}")
            seen.add(r)
        return v

    @model_validator(mode="after")
    def _check_cross_fields(self) -> _VocabConfig:
        if self.name in ("edges", "obo") and self.path is None:
            raise ValueError(f"spec.path is required when name={self.name!r}")
        if self.name == "ec" and self.path is not None:
            raise ValueError("spec.path is not supported for name='ec'; use aliases/mapping if needed")
        if self.name == "obo":
            if not self.relations:
                self.relations = ["is_a", "part_of"]
        elif self.relations:
            raise ValueError(f"spec.relations is only valid for name='obo', got {self.relations!r}")
        if self.propagate is None:
            self.propagate = self.name != "flat"
        if self.name == "flat" and self.propagate:
            raise ValueError("spec.propagate=True is invalid for name='flat'")
        if self.unknown is None:
            if self.name == "ec":
                self.unknown = "error"
            elif self.name == "flat" and self.path is None:
                self.unknown = "keep"
            else:
                self.unknown = "drop"
        if self.name == "ec" and self.unknown == "keep":
            raise ValueError("unknown='keep' is not allowed for name='ec'")
        return self


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve_file(base: Path, rel_or_abs: str, label: str) -> Path:
    full = Path(rel_or_abs) if Path(rel_or_abs).is_absolute() else (base / rel_or_abs)
    if not full.is_file():
        raise FileNotFoundError(f"{label} file does not exist: {full}")
    return full


def _validate_token(val: Any, ctx: str) -> str:
    if not isinstance(val, str):
        raise TypeError(f"{ctx} must be a str, got {type(val).__name__}")
    if not val or any(ch.isspace() for ch in val):
        raise ValueError(f"{ctx} must be a non-empty whitespace-free string, got {val!r}")
    return val


def _validate_annotations(annotations: Any, arg_name: str = "annotations") -> dict[str, set[str]]:
    if not isinstance(annotations, dict):
        raise TypeError(f"{arg_name} must be a dict[str, set[str]], got {type(annotations).__name__}")
    out: dict[str, set[str]] = {}
    for pid, terms in annotations.items():
        _validate_token(pid, f"{arg_name} protein id")
        if not isinstance(terms, set):
            raise TypeError(f"{arg_name}[{pid!r}] must be a set[str], got {type(terms).__name__}")
        out[pid] = {_validate_token(t, f"{arg_name}[{pid!r}] term") for t in terms}
    return out


def _parse_tsv(path: Path, cols: int, label: str) -> list[list[str]]:
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.rstrip("\r\n")
            if not line or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != cols:
                raise ValueError(f"{label} {path}:{lineno}: expected {cols} TSV columns, got {len(parts)}")
            rows.append(parts)
    return rows


def _load_alias_table(path: Path) -> dict[str, str]:
    raw_map: dict[str, str] = {}
    for old_id, new_id in _parse_tsv(path, 2, "aliases"):
        src = _validate_token(old_id, f"alias source in {path}")
        dst = _validate_token(new_id, f"alias target in {path}")
        if src == dst:
            continue
        if src in raw_map and raw_map[src] != dst:
            raise ValueError(f"conflicting alias targets for {src!r} in {path}: {raw_map[src]!r} vs {dst!r}")
        raw_map[src] = dst
    resolved: dict[str, str] = {}
    for src in sorted(raw_map):
        seen, cur = {src}, raw_map[src]
        while cur in raw_map:
            if cur in seen:
                raise ValueError(f"cycle in alias table {path} involving {src!r}")
            seen.add(cur)
            cur = raw_map[cur]
        resolved[src] = cur
    return resolved


def _load_mapping_table(path: Path) -> tuple[dict[str, tuple[str, ...]], set[str]]:
    accum: dict[str, set[str]] = {}
    deleted: set[str] = set()
    for old_raw, new_raw in _parse_tsv(path, 2, "mapping"):
        src = _validate_token(old_raw, f"mapping source in {path}")
        target_field = new_raw.strip()
        if not target_field:
            raise ValueError(f"empty target in mapping file {path} for {src!r}")
        if target_field in ("-", "NONE"):
            if src in accum:
                raise ValueError(f"mapping file {path} both maps and deletes {src!r}")
            deleted.add(src)
            continue
        if src in deleted:
            raise ValueError(f"mapping file {path} both deletes and maps {src!r}")
        bucket = accum.setdefault(src, set())
        for t in target_field.split("|"):
            bucket.add(_validate_token(t, f"mapping target for {src!r} in {path}"))
    return {k: tuple(sorted(v)) for k, v in sorted(accum.items())}, deleted


def _parse_ec_canonical(raw: str) -> tuple[str, tuple[str, ...]] | None:
    s = raw[3:] if raw.startswith("EC:") else raw
    if not s or ("." not in s and s not in _EC_MAJOR):
        return None
    parts = s.split(".")
    if len(parts) > 4:
        return None
    padded = parts + ["-"] * (4 - len(parts))
    if padded[0] not in _EC_MAJOR:
        return None
    seen_wild, active = False, [padded[0]]
    for idx in (1, 2, 3):
        tok = padded[idx]
        if tok == "-":
            seen_wild = True
            continue
        if seen_wild or not (_EC_NUM_RE.match(tok) if idx < 3 else _EC_SUB4_RE.match(tok)):
            return None
        active.append(tok)
    return ".".join(active + ["-"] * (4 - len(active))), tuple(active)


def _check_dag_no_cycles(parents: Mapping[str, set[str]], context: str) -> None:
    state: dict[str, int] = {}
    for start in sorted(set(parents.keys()) | {p for ps in parents.values() for p in ps}):
        if state.get(start, 0) != 0:
            continue
        stack: list[tuple[str, list[str], int]] = [(start, sorted(parents.get(start, ())), 0)]
        state[start], path = 1, [start]
        while stack:
            u, nbrs, idx = stack[-1]
            if idx < len(nbrs):
                stack[-1] = (u, nbrs, idx + 1)
                v = nbrs[idx]
                if v == u:
                    raise ValueError(f"self-loop detected in {context}: {u!r} -> {u!r}")
                st = state.get(v, 0)
                if st == 1:
                    raise ValueError(
                        f"cycle detected in {context}: {' -> '.join([*path[path.index(v) :], v])}"
                    )
                if st == 0:
                    state[v] = 1
                    path.append(v)
                    stack.append((v, sorted(parents.get(v, ())), 0))
            else:
                state[u] = 2
                stack.pop()
                path.pop()


class Vocabulary:
    """Ontology or label vocabulary with alias/obsolete resolution and on-demand ancestor closure."""

    def __init__(self, spec: dict[str, Any], base: Path) -> None:
        if not isinstance(spec, dict):
            raise TypeError(f"spec must be a dict, got {type(spec).__name__}")
        if not isinstance(base, Path):
            raise TypeError(f"base must be a pathlib.Path, got {type(base).__name__}")
        if not base.is_dir():
            raise ValueError(f"base must be an existing directory: {base}")

        cfg = _VocabConfig.model_validate(spec)
        self.name: VocabName = cfg.name
        self.propagate: bool = bool(cfg.propagate)
        self.relations: tuple[str, ...] = tuple(cfg.relations)
        self.unknown_policy: UnknownPolicy = cfg.unknown  # type: ignore[assignment]
        self.obsolete_policy: ObsoletePolicy = cfg.obsolete

        self._ontology: Ontology | None = None
        self._obo_obsolete_replace: dict[str, str | None] = {}
        self._parents, self._anc_cache = {}, {}
        self._known_terms: frozenset[str] | None = None
        source_sha256 = alias_sha256 = mapping_sha256 = None
        self._aliases: dict[str, str] = {}
        if cfg.aliases is not None:
            af = _resolve_file(base, cfg.aliases, "aliases")
            alias_sha256, self._aliases = _sha256_file(af), _load_alias_table(af)
        self._explicit_map, self._explicit_deleted = {}, frozenset()
        if cfg.mapping is not None:
            mf = _resolve_file(base, cfg.mapping, "mapping")
            mapping_sha256 = _sha256_file(mf)
            mp, deleted = _load_mapping_table(mf)
            self._explicit_map, self._explicit_deleted = mp, frozenset(deleted)

        if cfg.name == "flat":
            if cfg.path is not None:
                src = _resolve_file(base, cfg.path, "flat vocabulary")
                source_sha256 = _sha256_file(src)
                self._known_terms = frozenset(
                    _validate_token(tok, f"flat term in {src}")
                    for (tok,) in _parse_tsv(src, 1, "flat vocabulary")
                )
            release = cfg.release or (f"flat:{source_sha256[:8]}" if source_sha256 else "flat:unconstrained")
        elif cfg.name == "ec":
            release = cfg.release or "ec"
        elif cfg.name == "edges":
            assert cfg.path is not None
            src = _resolve_file(base, cfg.path, "edges TSV")
            source_sha256 = _sha256_file(src)
            parent_sets: dict[str, set[str]] = {}
            for child_raw, parent_raw in _parse_tsv(src, 2, "edges TSV"):
                child = _validate_token(child_raw, f"child term in {src}")
                parent_sets.setdefault(child, set())
                if parent_raw.strip() not in ("", "-"):
                    parent = _validate_token(parent_raw, f"parent term in {src}")
                    parent_sets[child].add(parent)
                    parent_sets.setdefault(parent, set())
            _check_dag_no_cycles(parent_sets, f"edges graph {src}")
            self._parents = {k: tuple(sorted(v)) for k, v in parent_sets.items()}
            self._known_terms = frozenset(parent_sets.keys())
            release = cfg.release or f"edges:{source_sha256[:8]}"
        else:
            assert cfg.path is not None
            src = _resolve_file(base, cfg.path, "OBO ontology")
            source_sha256 = _sha256_file(src)
            ont = Ontology.load(src, relations=self.relations)
            self._ontology = ont
            active, rel_set = set(ont.terms.tolist()), set(ont.relations)
            parent_sets = {
                t: {
                    tgt
                    for rel, raw_tgt in ont.parents(t)
                    if rel in rel_set and (tgt := ont.resolve(raw_tgt)) is not None and tgt in active
                }
                for t in ont.terms.tolist()
            }
            _check_dag_no_cycles(parent_sets, f"OBO ontology {src}")
            for row in ont.obsolete().iter_rows(named=True):
                repl = row["replaced_by"]
                self._obo_obsolete_replace[row["term"]] = ont.resolve(repl[0]) if len(repl) == 1 else None
            self._known_terms = frozenset(active)
            release = cfg.release or ont.release_id

        self.release: str = release
        self.meta: dict[str, Any] = {
            "name": self.name,
            "release": self.release,
            "ontology_release_id": self._ontology.release_id if self._ontology is not None else None,
            "path": cfg.path,
            "source_sha256": source_sha256,
            "aliases_path": cfg.aliases,
            "aliases_sha256": alias_sha256,
            "mapping_path": cfg.mapping,
            "mapping_sha256": mapping_sha256,
            "relations": list(self.relations),
            "propagate": self.propagate,
            "policies": {"unknown": self.unknown_policy, "obsolete": self.obsolete_policy},
            "n_terms": len(self._known_terms) if self._known_terms is not None else None,
            "n_aliases": len(self._aliases),
            "n_explicit_mappings": len(self._explicit_map) + len(self._explicit_deleted),
        }

    def _resolve_one(self, term: str) -> str | None:
        t = self._aliases.get(term, term)
        if self.name == "obo":
            assert self._ontology is not None
            ont = self._ontology
            if (primary := ont.resolve(t)) is not None:
                return primary
            if ont.has(t):
                stanza = ont._obo.primary(t)
                if self.obsolete_policy == "error":
                    raise ValueError(f"obsolete term {term!r} (stanza {stanza!r}) in {self.release}")
                if self.obsolete_policy == "drop":
                    return None
                return self._obo_obsolete_replace.get(stanza) if stanza is not None else None
            if self.unknown_policy == "error":
                raise ValueError(f"unknown term {term!r} not in {self.release}")
            return t if self.unknown_policy == "keep" else None

        if self.name == "ec":
            parsed = _parse_ec_canonical(t)
            if parsed is None:
                if self.unknown_policy == "error":
                    raise ValueError(f"invalid EC number {term!r}")
                return None
            return parsed[0]

        if self._known_terms is None or t in self._known_terms:
            return t
        if self.unknown_policy == "error":
            raise ValueError(f"unknown term {term!r} not in {self.release}")
        return t if self.unknown_policy == "keep" else None

    def _ancestors_of(self, canonical_term: str) -> frozenset[str]:
        if (cached := self._anc_cache.get(canonical_term)) is not None:
            return cached
        if not self.propagate or self.name == "flat":
            res = frozenset((canonical_term,))
        elif self.name == "ec":
            parsed = _parse_ec_canonical(canonical_term)
            if parsed is None:
                raise ValueError(f"invalid EC term: {canonical_term!r}")
            _, active = parsed
            res = frozenset(".".join(list(active[:k]) + ["-"] * (4 - k)) for k in range(1, len(active) + 1))
        elif self.name == "edges":
            if self._known_terms is not None and canonical_term not in self._known_terms:
                res = frozenset((canonical_term,))
            else:
                acc, stack = {canonical_term}, list(self._parents.get(canonical_term, ()))
                while stack:
                    if (p := stack.pop()) not in acc:
                        acc.add(p)
                        stack.extend(self._parents.get(p, ()))
                res = frozenset(acc)
        else:
            assert self._ontology is not None
            if self._known_terms is not None and canonical_term not in self._known_terms:
                res = frozenset((canonical_term,))
            else:
                res = frozenset(self._ontology.ancestors(canonical_term, reflexive=True))
        self._anc_cache[canonical_term] = res
        return res

    def _implied(self, terms: set[str]) -> set[str]:
        if not self.propagate:
            return set(terms)
        return {anc for t in terms for anc in self._ancestors_of(t)}

    def direct(self, annotations: dict[str, set[str]]) -> dict[str, set[str]]:
        """Resolve aliases and apply unknown/obsolete policy without ancestor propagation."""
        clean = _validate_annotations(annotations, "annotations")
        return {
            pid: resolved
            for pid, terms in clean.items()
            if (resolved := {r for raw_t in terms if (r := self._resolve_one(raw_t)) is not None})
        }

    def closure(self, annotations: dict[str, set[str]]) -> dict[str, set[str]]:
        """Resolve direct terms and expand each to its reflexive ancestor closure."""
        direct_map = self.direct(annotations)
        return (
            {pid: self._implied(terms) for pid, terms in direct_map.items()} if self.propagate else direct_map
        )

    def _map_old_term_to_self(self, old_term: str) -> tuple[tuple[str, ...], str]:
        if old_term in self._explicit_deleted:
            return (), "explicit_deleted"
        if old_term in self._explicit_map:
            mapped: set[str] = set()
            for candidate in self._explicit_map[old_term]:
                if (r := self._resolve_one(candidate)) is None:
                    raise ValueError(
                        f"explicit mapping target {candidate!r} for {old_term!r} is invalid in {self.release}"
                    )
                mapped.add(r)
            return tuple(sorted(mapped)), "explicit_mapped"

        if (alias_target := self._aliases.get(old_term)) is not None:
            r = self._resolve_one(alias_target)
            return ((r,), "alias") if r is not None else ((), "dropped_missing")

        if self.name == "obo":
            assert self._ontology is not None
            ont = self._ontology
            if (primary := ont.resolve(old_term)) is not None:
                return (primary,), "same" if primary == old_term else "alt_id"
            if ont.has(old_term):
                stanza = ont._obo.primary(old_term)
                if self.obsolete_policy == "error":
                    raise ValueError(
                        f"obsolete old term {old_term!r} encountered when mapping to {self.release}"
                    )
                if self.obsolete_policy == "replace" and stanza is not None:
                    if (repl := self._obo_obsolete_replace.get(stanza)) is not None:
                        return (repl,), "replaced_by"
                return (), "dropped_obsolete"
            return (), "dropped_missing"

        if self.name == "ec":
            parsed = _parse_ec_canonical(old_term)
            return (
                ((parsed[0],), "same" if parsed[0] == old_term else "alias")
                if parsed
                else ((), "dropped_missing")
            )

        return (
            ((old_term,), "same")
            if (self._known_terms is None or old_term in self._known_terms)
            else ((), "dropped_missing")
        )


def temporal(
    before: dict[str, set[str]],
    after: dict[str, set[str]],
    old: Vocabulary,
    new: Vocabulary,
    mode: str,
) -> dict[str, Any]:
    """Compute leak-free direct temporal ``train``, newly gained ``test``, and ``removed`` annotations."""
    if not isinstance(old, Vocabulary) or not isinstance(new, Vocabulary):
        raise TypeError("old and new must be Vocabulary instances")
    if not isinstance(mode, str) or mode not in ("new", "additional", "all"):
        raise ValueError(f"mode must be one of 'new', 'additional', 'all'; got {mode!r}")
    if old.name != new.name:
        raise ValueError(f"cannot compare incompatible vocabulary kinds: {old.name!r} vs {new.name!r}")

    clean_before = _validate_annotations(before, "before")
    clean_after = _validate_annotations(after, "after")
    train_direct = old.direct(clean_before)
    after_direct = new.direct(clean_after)

    term_map_cache: dict[str, tuple[tuple[str, ...], str]] = {}
    rule_counts: dict[str, int] = {}

    def map_term(t_old: str) -> tuple[tuple[str, ...], str]:
        if (hit := term_map_cache.get(t_old)) is None:
            hit = new._map_old_term_to_self(t_old)
            term_map_cache[t_old] = hit
            rule_counts[hit[1]] = rule_counts.get(hit[1], 0) + 1
        return hit

    test_out: dict[str, set[str]] = {}
    removed_out: dict[str, set[str]] = {}
    n_retired = n_suppressed = n_cand_new = n_cand_add = 0

    for pid in sorted(set(train_direct.keys()) | set(after_direct.keys())):
        old_dir, new_dir = train_direct.get(pid), after_direct.get(pid)
        had_prior = bool(old_dir)

        prior_implied_in_new = (
            new._implied({tgt for t_old in old._implied(old_dir) for tgt in map_term(t_old)[0]})
            if old_dir
            else set()
        )

        if new_dir:
            gained = {t_new for t_new in new_dir if t_new not in prior_implied_in_new}
            n_suppressed += len(new_dir) - len(gained)
            if gained:
                n_cand_add += int(had_prior)
                n_cand_new += int(not had_prior)
                if (had_prior and mode in ("additional", "all")) or (
                    not had_prior and mode in ("new", "all")
                ):
                    test_out[pid] = gained

        if old_dir:
            after_implied_in_new = new._implied(new_dir) if new_dir else set()
            lost: set[str] = set()
            for t_old in old_dir:
                if not (targets := map_term(t_old)[0]):
                    n_retired += 1
                    continue
                lost.update(tgt for tgt in targets if tgt not in after_implied_in_new)
            if lost:
                removed_out[pid] = lost

    return {
        "train": train_direct,
        "test": test_out,
        "removed": removed_out,
        "meta": {
            "mode": mode,
            "old_release": old.release,
            "new_release": new.release,
            "vocabulary_name": old.name,
            "counts": {
                "before_proteins_in": len(clean_before),
                "after_proteins_in": len(clean_after),
                "train_proteins": len(train_direct),
                "train_annotations": sum(len(v) for v in train_direct.values()),
                "after_resolved_proteins": len(after_direct),
                "after_resolved_annotations": sum(len(v) for v in after_direct.values()),
                "test_proteins": len(test_out),
                "test_annotations": sum(len(v) for v in test_out.values()),
                "removed_proteins": len(removed_out),
                "removed_annotations": sum(len(v) for v in removed_out.values()),
                "gained_proteins_no_prior": n_cand_new,
                "gained_proteins_with_prior": n_cand_add,
                "suppressed_prior_or_renamed_annotations": n_suppressed,
                "retired_unmapped_direct_annotations": n_retired,
            },
            "mapping_rules_distinct_old_terms": dict(sorted(rule_counts.items())),
        },
    }
