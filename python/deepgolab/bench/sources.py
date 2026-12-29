"""Benchmark release source reader: sequences, direct positive annotations, taxa, and provenance."""

from __future__ import annotations

import gzip
import json
import re
import zlib
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import pyarrow as pa
import yaml
from pydantic import BaseModel, ConfigDict, StrictStr, field_validator, model_validator

from deepgolab._release import file_sha256
from deepgolab.annotations import AnnotationSet

__all__ = ["ASPECT_TO_LETTER", "ReleaseSpec", "read_release"]

ASPECT_TO_LETTER: dict[str, str] = {"mf": "F", "bp": "P", "cc": "C"}

_URI_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_GO_RE = re.compile(r"^GO:\d{7}$")
_EC_TOP_RE = re.compile(r"^[1-9]\d*$")
_EC_SUB_RE = re.compile(r"^(?:[A-Za-z])?[1-9]\d*$")
_ISOFORM_RE = re.compile(r"^([^\s-]+)-([1-9]\d*)$")
_FASTA_SEQ_RE = re.compile(r"^[A-Za-z]+$")
_ECO_RE = re.compile(r"ECO:\d{7}")
_DE_PREFIX_RE = re.compile(r"^(?:(?:Includes|Contains|RecName|AltName|SubName):\s*)+")
_ECO_TO_GAF: dict[str, str] = dict(
    item.split("=")
    for item in (
        "ECO:0000244=EXP ECO:0000245=RCA ECO:0000247=ISA ECO:0000250=ISS ECO:0000255=ISM "
        "ECO:0000256=IEA ECO:0000259=IEA ECO:0000266=ISO ECO:0000269=EXP ECO:0000270=IEP "
        "ECO:0000303=NAS ECO:0000304=TAS ECO:0000305=IC ECO:0000307=ND ECO:0000314=IDA "
        "ECO:0000315=IMP ECO:0000316=IGI ECO:0000317=IGC ECO:0000318=IBA ECO:0000319=IBD "
        "ECO:0000320=IKR ECO:0000321=IRD ECO:0000353=IPI ECO:0000501=IEA ECO:0006056=HTP "
        "ECO:0007001=HMP ECO:0007003=HGI ECO:0007005=HDA ECO:0007007=HEP ECO:0007744=EXP"
    ).split()
)
_HDR_COL0 = frozenset({"protein", "protein_id", "accession"})
_HDR_COL1 = frozenset({"term", "term_id", "go", "go_id", "ec", "kegg", "label", "annotation"})
_HDR_COL2 = frozenset({"evidence", "evidence_code", "eco"})
_HDR_COL3 = frozenset({"qualifier", "qualifiers"})
_TAXA_COL1 = frozenset({"taxon", "taxon_id", "taxid", "ncbi_taxid", "organism_id"})
_CATALOG_KEYS = frozenset({"path", "swissprot", "sha256", "size", "date"})


def _clean_rel_path(value: Any, field: str) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, Path)):
        raise ValueError(f"{field} must be a relative path string or Path")
    raw = str(value).strip()
    if not raw or raw in (".", "..") or any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"{field} must be a valid non-empty relative path")
    if _URI_RE.match(raw):
        raise ValueError(f"Network/URI paths are forbidden for {field}: {raw!r}")
    p, pp = Path(raw), PurePosixPath(raw.replace("\\", "/"))
    if p.is_absolute() or pp.is_absolute() or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError(f"{field} must be relative to base, got {raw!r}")
    if ".." in p.parts or ".." in pp.parts:
        raise ValueError(f"{field} must not escape base via '..': {raw!r}")
    return PurePosixPath(*[part for part in pp.parts if part not in ("", ".")]).as_posix()


class ReleaseSpec(BaseModel):
    """Strict schema for ``read_release(spec, base)`` configuration."""

    model_config = ConfigDict(extra="forbid")
    release: StrictStr
    fasta: str | None = None
    swissprot: str | None = None
    catalog: str | None = None
    annotations: str | None = None
    taxa: str | None = None
    evidence: list[StrictStr] | None = None
    format: Literal["tsv", "gaf"] | None = None
    task: Literal["go", "ec", "kegg", "custom"] = "go"
    aspect: Literal["mf", "bp", "cc"] | None = None

    @field_validator("fasta", "swissprot", "catalog", "annotations", "taxa", mode="before")
    @classmethod
    def _v_paths(cls, v: Any, info: Any) -> str | None:
        return None if v is None else _clean_rel_path(v, info.field_name)

    @field_validator("evidence", mode="before")
    @classmethod
    def _v_ev_box(cls, v: Any) -> Any:
        if v is None or isinstance(v, (list, tuple)):
            return None if v is None else list(v)
        raise ValueError("evidence must be a list of strings")

    @model_validator(mode="after")
    def _v_spec(self) -> ReleaseSpec:
        if not self.release or any(ch.isspace() or ord(ch) < 32 for ch in self.release):
            raise ValueError("release must be a non-empty identifier without whitespace")
        if self.evidence is not None:
            if not self.evidence or any(
                not c or any(ch.isspace() or ord(ch) < 32 for ch in c) for c in self.evidence
            ):
                raise ValueError("evidence must be a non-empty list of valid evidence codes")
            self.evidence = list(dict.fromkeys(self.evidence))
        has_sp, eff = (self.swissprot is not None or self.catalog is not None), self.effective_format()
        if self.fasta is None and not has_sp:
            raise ValueError("Require at least one of 'fasta', 'swissprot', or 'catalog'")
        if self.swissprot is not None and self.catalog is not None:
            raise ValueError("Specify either 'swissprot' or 'catalog', not both")
        if (self.format is not None and self.annotations is None) or (
            self.aspect is not None and self.task != "go"
        ):
            raise ValueError("Invalid 'format' without 'annotations' or 'aspect' with task != 'go'")
        if (eff == "gaf" and self.task != "go") or (eff == "tsv" and self.aspect is not None):
            raise ValueError("format='gaf' requires task='go'; aspect filter requires GAF or SwissProt")
        if self.annotations is None and has_sp and self.task in ("kegg", "custom"):
            raise ValueError(f"task={self.task!r} requires 'annotations'; SwissProt embeds only GO/EC")
        if self.annotations is None and not has_sp and (self.evidence is not None or self.aspect is not None):
            raise ValueError("Cannot filter 'evidence' or 'aspect' on unlabelled FASTA release")
        return self

    def effective_format(self) -> Literal["tsv", "gaf"] | None:
        if self.annotations is None:
            return None
        return self.format or ("gaf" if self.annotations.lower().endswith((".gaf", ".gaf.gz")) else "tsv")


def _resolve_file(base_dir: Path, rel_posix: str, role: str) -> tuple[Path, dict[str, Any]]:
    full = base_dir / Path(PurePosixPath(rel_posix))
    if not full.exists():
        raise FileNotFoundError(f"{role} file does not exist: {full}")
    if not full.is_file():
        raise ValueError(f"{role} path is not a regular file: {full}")
    return full, {"path": rel_posix, "sha256": file_sha256(full), "size_bytes": int(full.stat().st_size)}


@contextmanager
def _open_text(path: Path) -> Iterator[Any]:
    with path.open("rb") as raw_fh:
        is_gz = raw_fh.read(2) == b"\x1f\x8b"
    try:
        with gzip.open(path, "rt", encoding="utf-8") if is_gz else path.open("r", encoding="utf-8") as fh:
            yield fh
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError(f"Corrupt gzip archive {path}: {exc}") from exc


def _accept_evidence(ev_codes: Iterable[str], allowed_ev: set[str] | None, counts: dict[str, int]) -> bool:
    expanded = {c for raw in ev_codes if (c := raw.strip())}
    expanded |= {_ECO_TO_GAF[c] for c in list(expanded) if c in _ECO_TO_GAF}
    if not expanded:
        counts["missing_evidence_kept" if allowed_ev is None else "missing_evidence_dropped"] += 1
        return allowed_ev is None
    if allowed_ev is None or (expanded & allowed_ev):
        return True
    counts["evidence_filtered"] += 1
    return False


def _normalize_ec(raw: str) -> str:
    s = raw.strip()
    s = s[3:].strip() if s.upper().startswith("EC:") else s
    parts = s.split(".") if s else []
    if not (1 <= len(parts) <= 4) or not _EC_TOP_RE.match(parts[0]):
        raise ValueError(f"Invalid EC term {raw!r}")
    seen_dash = False
    for tok in parts[1:]:
        if tok == "-":
            seen_dash = True
        elif seen_dash or not _EC_SUB_RE.match(tok):
            raise ValueError(f"Invalid EC term {raw!r}")
    return "EC:" + ".".join(parts)


def _check_term(raw_term: str, task: str) -> str:
    t = raw_term.strip()
    if not t or any(ch.isspace() or ord(ch) < 32 for ch in t) or (task == "go" and not _GO_RE.match(t)):
        raise ValueError(f"Invalid {task} term {raw_term!r}")
    return _normalize_ec(t) if task == "ec" else t


class _IdResolver:
    def __init__(self, sequences: Mapping[str, str], sec_map: Mapping[str, str], count_key: str):
        self.sequences, self.sec_map, self.count_key, self.unknown = sequences, sec_map, count_key, []

    def resolve(self, raw_id: str, counts: dict[str, int]) -> str | None:
        if raw_id in self.sequences:
            return raw_id
        if (m := _ISOFORM_RE.match(raw_id)) and m.group(1) in self.sequences:
            counts[self.count_key] += 1
            return m.group(1)
        self.unknown.append(raw_id)
        return None

    def check(self, label: str) -> None:
        if self.unknown:
            uniq = sorted(set(self.unknown))
            sample = [
                f"{p!r} (secondary of {self.sec_map[p]!r})" if p in self.sec_map else repr(p)
                for p in uniq[:5]
            ]
            raise ValueError(f"ID mismatch in {label}: {len(uniq)} unknown ID(s) ({', '.join(sample)})")


def _resolve_from_catalog(cat_path: Path, release: str, base_dir: Path) -> tuple[Path, dict[str, Any]]:
    ext, text = cat_path.suffix.lower(), cat_path.read_text(encoding="utf-8")
    try:
        loader = json.loads if ext == ".json" else (yaml.safe_load if ext in (".yaml", ".yml") else None)
        raw = loader(text) if loader is not None else None
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"Invalid catalog {cat_path}: {exc}") from exc
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"Catalog {cat_path} must be a non-empty .json/.yaml/.yml mapping")
    body = raw["releases"] if set(raw) == {"releases"} and isinstance(raw["releases"], Mapping) else raw
    if not body:
        raise ValueError(f"Catalog {cat_path} has no releases")
    for k, v in body.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(v, Mapping):
            raise ValueError(f"Invalid catalog entry for {k!r}")
        if set(v) - _CATALOG_KEYS or ((v.get("path") is None) == (v.get("swissprot") is None)):
            raise ValueError(f"Catalog entry {k!r} requires 'sha256' and one of 'path' or 'swissprot'")
    if release not in body:
        raise ValueError(f"Release {release!r} not found in catalog {cat_path.name}")
    ent = body[release]
    rel_p = _clean_rel_path(ent["path"] if ent.get("path") is not None else ent["swissprot"], "catalog.path")
    sha, sz, dt = ent.get("sha256"), ent.get("size"), ent.get("date")
    if not isinstance(sha, str) or not _HEX64_RE.match(sha := sha.strip().lower()):
        raise ValueError(f"Catalog sha256 for {release!r} must be 64 hex characters")
    if (sz is not None and (isinstance(sz, bool) or not isinstance(sz, int) or sz < 0)) or (
        dt is not None and not isinstance(dt, str)
    ):
        raise ValueError(f"Invalid size or date metadata in catalog for {release!r}")
    sp_path, sp_info = _resolve_file(base_dir, rel_p, "swissprot")
    if sp_info["sha256"] != sha or (sz is not None and sp_info["size_bytes"] != sz):
        raise ValueError(f"SHA-256 mismatch or unexpected size for {release!r} ({rel_p})")
    return sp_path, sp_info


def _collect_go_table(
    table: pa.Table,
    cfg: ReleaseSpec,
    seqs: Mapping[str, str],
    sec_map: Mapping[str, str],
    counts: dict[str, int],
    label: str,
    req_asp: bool,
) -> dict[str, set[str]]:
    allowed = set(cfg.evidence) if cfg.evidence is not None else None
    want_asp = ASPECT_TO_LETTER[cfg.aspect] if cfg.aspect is not None else None
    resolver = _IdResolver(seqs, sec_map, "isoforms_collapsed_annotations")
    ann: dict[str, set[str]] = defaultdict(set)
    cols = [table.column(c).to_pylist() for c in ("protein", "term", "aspect", "evidence", "qualifier")]
    for raw_pid, raw_term, asp, raw_ev, qual in zip(*cols, strict=True):
        pid, term = (raw_pid or "").strip(), _check_term(raw_term or "", "go")
        if not pid or any(ch.isspace() for ch in pid):
            raise ValueError(f"Invalid protein ID {raw_pid!r} in {label}")
        if (req_asp or want_asp is not None) and asp not in ("F", "P", "C"):
            raise ValueError(f"Invalid GO aspect {asp!r} for {pid} {term} in {label}")
        if (resolved := resolver.resolve(pid, counts)) is not None:
            if qual and any(tok.strip().upper() == "NOT" for tok in qual.split("|")):
                counts["not_excluded"] += 1
            elif want_asp is not None and asp != want_asp:
                counts["aspect_filtered"] += 1
            elif _accept_evidence([raw_ev or ""], allowed, counts):
                ann[resolved].add(term)
    resolver.check(label)
    return {p: s for p, s in ann.items() if s}


def _parse_de_ec(raw_c: str, sp_path: Path) -> tuple[str, list[str]] | None:
    clause = _DE_PREFIX_RE.sub("", raw_c.strip())
    if not clause.startswith("EC="):
        return None
    body = clause[3:].strip()
    if "{" not in body and "}" not in body:
        return _normalize_ec(body), []
    if body.count("{") != 1 or not body.endswith("}"):
        raise ValueError(f"Malformed DE EC block in {sp_path}: {raw_c!r}")
    ec_part, eco_part = body.split("{", 1)
    if not (ecos := _ECO_RE.findall(eco_part[:-1])):
        raise ValueError(f"Missing ECO ID in DE EC block: {raw_c!r}")
    return _normalize_ec(ec_part), ecos


def _read_swissprot_ec(
    sp_path: Path, allowed: set[str] | None, counts: dict[str, int]
) -> dict[str, set[str]]:
    ann: dict[str, set[str]] = defaultdict(set)
    accs, de_lines, dr_ecs, started, in_seq = [], [], [], False, False
    with _open_text(sp_path) as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if line == "//":
                if started and accs:
                    joined = " ".join(p.strip() for p in de_lines if p.strip())
                    items = [c for rc in joined.split(";") if (c := _parse_de_ec(rc, sp_path))] + dr_ecs
                    for term, evs in items:
                        if _accept_evidence(evs, allowed, counts):
                            ann[accs[0]].add(term)
                accs, de_lines, dr_ecs, started, in_seq = [], [], [], False, False
            elif len(line) >= 2 and not in_seq:
                tag, rest = line[:2], (line[5:].strip() if len(line) > 5 else "")
                if tag in ("ID", "AC"):
                    started = True
                    if tag == "AC":
                        accs.extend(tok.strip() for tok in rest.split(";") if tok.strip())
                elif tag == "DE":
                    de_lines.append(rest)
                elif tag == "DR" and rest.startswith("EC;"):
                    parts = [p.strip() for p in rest.split(";")]
                    if len(parts) < 2 or not parts[1].rstrip("."):
                        raise ValueError(f"Malformed DR EC line in {sp_path}: {line!r}")
                    ec_tok = parts[1].rstrip(".") if len(parts) == 2 else parts[1]
                    ev = parts[2].rstrip(".").split(":", 1)[0].strip() if len(parts) >= 3 else ""
                    dr_ecs.append((_normalize_ec(ec_tok), [] if ev in ("", "-") else [ev]))
                elif tag == "SQ":
                    in_seq = True
    if started and accs:
        joined = " ".join(p.strip() for p in de_lines if p.strip())
        for term, evs in [c for rc in joined.split(";") if (c := _parse_de_ec(rc, sp_path))] + dr_ecs:
            if _accept_evidence(evs, allowed, counts):
                ann[accs[0]].add(term)
    return {p: s for p, s in ann.items() if s}


def _read_swissprot(
    sp_path: Path, cfg: ReleaseSpec, counts: dict[str, int]
) -> tuple[dict[str, str], dict[str, int], dict[str, str], dict[str, set[str]]]:
    try:
        go_set, prot_table = AnnotationSet.read_uniprot_dat(sp_path)
    except OSError as exc:
        raise ValueError(f"Failed to read UniProt file {sp_path}: {exc}") from exc
    if len(prot_table) == 0:
        raise ValueError(f"No UniProt entries found in {sp_path}")
    sequences, taxa, sec_map = {}, {}, {}
    pt = prot_table.table
    cols = [pt.column(c).to_pylist() for c in ("accession", "sequence", "taxon", "secondary_accessions")]
    for acc, seq, tax, secs in zip(*cols, strict=True):
        if not acc or any(ch.isspace() for ch in acc) or acc in sequences or not seq:
            raise ValueError(f"Invalid or duplicate UniProt entry {acc!r} in {sp_path}")
        sequences[acc] = seq
        if tax is not None:
            if int(tax) <= 0:
                raise ValueError(f"Invalid TaxID {tax!r} for {acc!r} in {sp_path}")
            taxa[acc] = int(tax)
        for sec in secs or ():
            sec_map.setdefault(sec, acc)
    for primary in sequences:
        sec_map.pop(primary, None)
    if cfg.annotations is not None:
        return sequences, taxa, sec_map, {}
    if cfg.task == "ec":
        allowed = set(cfg.evidence) if cfg.evidence is not None else None
        return sequences, taxa, sec_map, _read_swissprot_ec(sp_path, allowed, counts)
    ann = _collect_go_table(go_set.table, cfg, sequences, sec_map, counts, sp_path.name, False)
    return sequences, taxa, sec_map, ann


def _read_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    cur_id: str | None = None
    chunks: list[str] = []
    with _open_text(path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            if not (line := raw_line.strip()):
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    if not chunks:
                        raise ValueError(f"Empty sequence for FASTA record {cur_id!r} in {path}")
                    sequences[cur_id] = "".join(chunks)
                chunks = []
                if not (header := line[1:].strip()):
                    raise ValueError(f"Empty FASTA header at {path}:{lineno}")
                first = header.split()[0]
                acc = first.split("|")[1].strip() if first.count("|") >= 2 else first.strip()
                if not acc or any(ch.isspace() for ch in acc) or acc in sequences:
                    raise ValueError(f"Invalid or duplicate FASTA ID {first!r} at {path}:{lineno}")
                cur_id = acc
            elif cur_id is None or not _FASTA_SEQ_RE.match(line):
                raise ValueError(f"Malformed FASTA sequence at {path}:{lineno}")
            else:
                chunks.append(line.upper())
    if cur_id is not None:
        if not chunks:
            raise ValueError(f"Empty sequence for FASTA record {cur_id!r} in {path}")
        sequences[cur_id] = "".join(chunks)
    if not sequences:
        raise ValueError(f"FASTA file {path} contains no records")
    return sequences


def _iter_tsv(path: Path, min_cols: int, max_cols: int) -> Iterator[tuple[int, list[str]]]:
    with _open_text(path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if not (min_cols <= len(cols) <= max_cols):
                raise ValueError(f"Expected {min_cols}..{max_cols} columns at {path}:{lineno}")
            yield lineno, cols


_COUNT_KEYS = (
    "not_excluded",
    "evidence_filtered",
    "missing_evidence_kept",
    "missing_evidence_dropped",
    "aspect_filtered",
    "isoforms_collapsed_annotations",
    "isoforms_collapsed_taxa",
)
_POLICIES = {
    "isoforms": "exact_or_collapse_canonical_base",
    "not_qualifier": "exclude_direct_negatives",
    "id_mismatch": "error",
    "custom_annotations": "override_embedded",
}


def _is_annot_hdr(cols: list[str]) -> bool:
    c = [x.strip().lower() for x in cols]
    return (
        c[0] in _HDR_COL0
        and c[1] in _HDR_COL1
        and (len(c) < 3 or c[2] in _HDR_COL2)
        and (len(c) < 4 or c[3] in _HDR_COL3)
    )


def _read_tsv_annotations(
    path: Path, cfg: ReleaseSpec, seqs: Mapping[str, str], sec_map: Mapping[str, str], counts: dict[str, int]
) -> dict[str, set[str]]:
    allowed_ev = set(cfg.evidence) if cfg.evidence is not None else None
    resolver = _IdResolver(seqs, sec_map, "isoforms_collapsed_annotations")
    ann: dict[str, set[str]] = defaultdict(set)
    for idx, (lineno, cols) in enumerate(_iter_tsv(path, 2, 4)):
        if idx == 0 and _is_annot_hdr(cols):
            continue
        raw_pid, raw_term = cols[0].strip(), cols[1].strip()
        raw_ev, raw_q = (
            (cols[2].strip() if len(cols) >= 3 else ""),
            (cols[3].strip() if len(cols) == 4 else ""),
        )
        if not raw_pid or any(ch.isspace() for ch in raw_pid) or any(ch.isspace() for ch in raw_ev):
            raise ValueError(f"Invalid protein ID or evidence at {path}:{lineno}")
        is_not = bool(raw_q) and any(tok.strip().upper() == "NOT" for tok in raw_q.split("|"))
        if raw_term.upper().startswith(("NOT|", "NOT ")):
            is_not, raw_term = True, raw_term[4:].strip()
        term = _check_term(raw_term, cfg.task)
        if (resolved := resolver.resolve(raw_pid, counts)) is not None:
            if is_not:
                counts["not_excluded"] += 1
            elif _accept_evidence([raw_ev], allowed_ev, counts):
                ann[resolved].add(term)
    resolver.check(f"annotations ({path.name})")
    return {p: s for p, s in ann.items() if s}


def _read_taxa_tsv(
    path: Path, seqs: Mapping[str, str], sec_map: Mapping[str, str], counts: dict[str, int]
) -> dict[str, int]:
    resolver = _IdResolver(seqs, sec_map, "isoforms_collapsed_taxa")
    out, seen_raw = {}, set()
    for idx, (lineno, cols) in enumerate(_iter_tsv(path, 2, 2)):
        if idx == 0 and cols[0].strip().lower() in _HDR_COL0 and cols[1].strip().lower() in _TAXA_COL1:
            continue
        raw_pid, raw_tax = cols[0].strip(), cols[1].strip()
        if not raw_pid or any(ch.isspace() for ch in raw_pid) or raw_pid in seen_raw:
            raise ValueError(f"Invalid or duplicate protein ID {raw_pid!r} at {path}:{lineno}")
        seen_raw.add(raw_pid)
        raw_tax = raw_tax[6:].strip() if raw_tax.lower().startswith("taxon:") else raw_tax
        if not raw_tax.isdigit() or (tax_id := int(raw_tax)) <= 0:
            raise ValueError(f"Invalid TaxID {cols[1]!r} at {path}:{lineno}")
        if (resolved := resolver.resolve(raw_pid, counts)) is not None:
            if resolved in out and out[resolved] != tax_id:
                raise ValueError(f"Conflicting TaxIDs for {resolved!r} at {path}:{lineno}")
            out[resolved] = tax_id
    resolver.check(f"taxa ({path.name})")
    return out


def read_release(spec: dict[str, Any], base: Path) -> dict[str, Any]:
    """Read one benchmark release from local files resolved relative to ``base``."""
    if not isinstance(spec, Mapping) or isinstance(base, bool) or not isinstance(base, (str, Path)):
        raise ValueError("Expected read_release(spec: dict, base: Path | str)")
    base_raw = str(base).strip()
    if not base_raw or _URI_RE.match(base_raw):
        raise ValueError(f"Invalid or non-local base directory {base_raw!r}")
    base_dir = Path(base_raw)
    if not base_dir.exists():
        raise FileNotFoundError(f"Base directory does not exist: {base_dir}")
    if not base_dir.is_dir():
        raise ValueError(f"Base path is not a directory: {base_dir}")

    cfg = ReleaseSpec.model_validate(dict(spec))
    files_meta: dict[str, dict[str, Any]] = {}
    counts = dict.fromkeys(_COUNT_KEYS, 0)
    sequences, taxa, sec_map, annotations = {}, {}, {}, {}
    sp_path: Path | None = None
    if cfg.catalog is not None:
        cat_path, files_meta["catalog"] = _resolve_file(base_dir, cfg.catalog, "catalog")
        sp_path, files_meta["swissprot"] = _resolve_from_catalog(cat_path, cfg.release, base_dir)
    elif cfg.swissprot is not None:
        sp_path, files_meta["swissprot"] = _resolve_file(base_dir, cfg.swissprot, "swissprot")
    if sp_path is not None:
        sequences, taxa, sec_map, annotations = _read_swissprot(sp_path, cfg, counts)

    if cfg.fasta is not None:
        fa_path, files_meta["fasta"] = _resolve_file(base_dir, cfg.fasta, "fasta")
        for acc, seq in _read_fasta(fa_path).items():
            if acc in sec_map:
                raise ValueError(f"FASTA ID {acc!r} conflicts with SwissProt secondary of {sec_map[acc]!r}")
            if acc in sequences and sequences[acc] != seq:
                raise ValueError(f"Sequence mismatch for {acc!r} between SwissProt and FASTA")
            sequences[acc] = seq

    eff_fmt = cfg.effective_format()
    if cfg.annotations is not None:
        ann_path, files_meta["annotations"] = _resolve_file(base_dir, cfg.annotations, "annotations")
        if eff_fmt == "gaf":
            try:
                gaf_set = AnnotationSet.read_gaf(ann_path, db=None)
            except OSError as exc:
                raise ValueError(f"Failed to read GAF {ann_path}: {exc}") from exc
            if int(gaf_set.meta.get("n_skipped_lines", 0)) > 0:
                raise ValueError(f"Malformed GAF {ann_path}: {gaf_set.meta['n_skipped_lines']} bad row(s)")
            annotations = _collect_go_table(
                gaf_set.table, cfg, sequences, sec_map, counts, ann_path.name, True
            )
        else:
            annotations = _read_tsv_annotations(ann_path, cfg, sequences, sec_map, counts)

    if cfg.taxa is not None:
        taxa_path, files_meta["taxa"] = _resolve_file(base_dir, cfg.taxa, "taxa")
        taxa.update(_read_taxa_tsv(taxa_path, sequences, sec_map, counts))

    has_sp, has_fa, has_ann, has_tx = (
        sp_path is not None,
        cfg.fasta is not None,
        cfg.annotations is not None,
        cfg.taxa is not None,
    )
    tx_src = (
        "swissprot+taxa_file"
        if (has_sp and has_tx)
        else ("taxa_file" if has_tx else ("swissprot" if has_sp else "none"))
    )
    ev_pol = "keep_when_unfiltered" if cfg.evidence is None else "drop_when_evidence_filtered"
    meta = {
        "release": cfg.release,
        "task": cfg.task,
        "aspect": cfg.aspect,
        "evidence_filter": list(cfg.evidence) if cfg.evidence is not None else None,
        "files": files_meta,
        "sha256": {role: info["sha256"] for role, info in files_meta.items()},
        "sources": {
            "sequences": "swissprot+fasta" if (has_sp and has_fa) else ("swissprot" if has_sp else "fasta"),
            "annotations": "annotations_file" if has_ann else ("swissprot_embedded" if has_sp else "none"),
            "annotations_format": eff_fmt if has_ann else ("uniprot_dat" if has_sp else None),
            "overrode_embedded_annotations": bool(has_sp and has_ann),
            "taxa": tx_src,
            "resolved_from_catalog": cfg.catalog is not None,
        },
        "policies": {"missing_evidence": ev_pol, **_POLICIES},
        "counts": {
            "sequences": len(sequences),
            "annotated_proteins": len(annotations),
            "annotation_pairs": sum(len(terms) for terms in annotations.values()),
            "unique_terms": len({term for terms in annotations.values() for term in terms}),
            "taxa": len(taxa),
            **counts,
        },
    }
    return {
        "release": cfg.release,
        "sequences": sequences,
        "annotations": annotations,
        "taxa": taxa,
        "meta": meta,
    }
