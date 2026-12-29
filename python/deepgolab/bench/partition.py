"""Deterministic benchmark partitioning with strict configuration schema, leakage audit and provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from deepgolab import splits
from deepgolab.hits import HitTable
from deepgolab.tools import blast, diamond, foldseek, mmseqs, read_m8
from deepgolab.types import Split

__all__ = ["make_split"]

DEFAULT_FRACTIONS: dict[str, float] = {"train": 0.8, "valid": 0.1, "test": 0.1}
_STRUCTURE_SUFFIXES = (".pdb.gz", ".cif.gz", ".ent.gz", ".pdb", ".cif", ".ent")
_VALID_AA = frozenset("ACDEFGHIKLMNPQRSTVWYBXZJUO*")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=False)


class _SeededFoldSpec(_StrictModel):
    fractions: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_FRACTIONS))
    seed: int = Field(default=0, strict=True)

    @model_validator(mode="after")
    def _check_base_fold(self) -> _SeededFoldSpec:
        if not self.fractions or any(not np.isfinite(v) or v < 0 for v in self.fractions.values()):
            raise ValueError("fractions must be finite non-negative numbers")
        if self.fractions.get("train", 0.0) <= 0.0 or self.fractions.get("test", 0.0) <= 0.0:
            raise ValueError("fractions must include strictly positive 'train' and 'test'")
        if set(self.fractions) - {"train", "valid", "test"}:
            raise ValueError(
                f"unsupported fold names: {sorted(set(self.fractions) - {'train', 'valid', 'test'})}"
            )
        if self.fractions.get("valid") == 0.0:
            self.fractions = {k: v for k, v in self.fractions.items() if k != "valid"}
        return self


class _GraphSplitSpec(_SeededFoldSpec):
    min_coverage: float = Field(default=0.0, ge=0.0, le=100.0)
    strict: bool = False
    method: Literal["components", "prune"] = "components"
    move: bool = True
    max_group_size: int | None = Field(default=None, ge=1, strict=True)
    evalue: float = Field(default=1e-3, gt=0.0)
    threads: int | None = Field(default=None, ge=1, strict=True)


class RandomSpec(_SeededFoldSpec):
    name: Literal["random"]


class IdentitySpec(_GraphSplitSpec):
    name: Literal["identity"]
    min_identity: float = Field(default=50.0, ge=0.0, le=100.0)
    hits: str | Path | None = None
    tool: Literal["mmseqs", "diamond", "blast"] = "mmseqs"
    sensitivity: float | str | None = None
    max_target_seqs: int | None = Field(default=None, ge=0, strict=True)


class StructureSpec(_GraphSplitSpec):
    name: Literal["structure"]
    metric: Literal["pident", "tmscore", "bitscore", "evalue"] = "tmscore"
    threshold: float | None = None
    structures: str | Path | None = None
    hits: str | Path | None = None
    max_seqs: int | None = Field(default=None, ge=1, strict=True)
    alignment_type: int | None = Field(default=None, strict=True)

    @model_validator(mode="after")
    def _validate_structure(self) -> StructureSpec:
        if (self.structures is None) == (self.hits is None):
            raise ValueError("structure split requires exactly one of 'structures' or 'hits'")
        if self.hits is not None and self.threshold is None:
            raise ValueError("structure split with supplied 'hits' requires an explicit 'threshold'")
        if self.threshold is None:
            self.threshold = 0.5 if self.metric == "tmscore" else 30.0 if self.metric == "pident" else None
        if self.threshold is None or isinstance(self.threshold, bool) or not np.isfinite(self.threshold):
            raise ValueError(f"explicit finite 'threshold' is required for metric {self.metric!r}")
        bounds = {"pident": (0.0, 100.0), "tmscore": (0.0, 1.0), "bitscore": (0.0, np.inf)}
        if self.metric in bounds and not (bounds[self.metric][0] <= self.threshold <= bounds[self.metric][1]):
            raise ValueError(f"threshold {self.threshold} out of range for metric={self.metric!r}")
        if self.metric == "evalue" and self.threshold <= 0.0:
            raise ValueError("threshold for metric='evalue' must be > 0")
        return self


class TaxonSpec(_StrictModel):
    name: Literal["taxon"]
    test_taxa: list[int]
    valid_taxa: list[int] = Field(default_factory=list)
    seed: int = 0

    @model_validator(mode="after")
    def _check_taxa(self) -> TaxonSpec:
        if isinstance(self.seed, bool):
            raise ValueError("seed must be an integer, not bool")
        for grp in (self.test_taxa, self.valid_taxa):
            if any(isinstance(x, bool) or not isinstance(x, int) for x in grp) or len(set(grp)) != len(grp):
                raise ValueError("taxon lists must contain unique integers")
        if not self.test_taxa or (set(self.test_taxa) & set(self.valid_taxa)):
            raise ValueError("test_taxa must be non-empty and disjoint from valid_taxa overlap")
        return self


class PredefinedSpec(_StrictModel):
    name: Literal["predefined"]
    path: str | Path
    protein_col: str = "protein"
    fold_col: str = "fold"

    @model_validator(mode="after")
    def _cols(self) -> PredefinedSpec:
        if not self.protein_col.strip() or not self.fold_col.strip() or self.protein_col == self.fold_col:
            raise ValueError("protein_col and fold_col must be distinct non-empty names")
        return self


PartitionSpec = Annotated[
    RandomSpec | IdentitySpec | StructureSpec | TaxonSpec | PredefinedSpec, Field(discriminator="name")
]
_SPEC_ADAPTER: TypeAdapter[PartitionSpec] = TypeAdapter(PartitionSpec)


def _resolve_under_base(base: Path, rel: str | Path) -> Path:
    p = Path(rel)
    if p.is_absolute():
        raise ValueError(f"path {str(rel)!r} must be relative to base {str(base)!r}")
    base_res, full = base.resolve(), (base.resolve() / p).resolve()
    if not full.is_relative_to(base_res):
        raise ValueError(f"path {str(rel)!r} escapes base directory {str(base)!r}")
    return full


def _validate_inputs(
    ids: list[str], sequences: dict[str, str], taxa: dict[str, int], base: Path, work: Path
) -> None:
    if not isinstance(base, Path) or not isinstance(work, Path):
        raise TypeError("base and work must be pathlib.Path instances")
    if not base.exists() or not base.is_dir():
        raise ValueError(f"base directory does not exist: {base}")
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError("ids must be a non-empty list[str] without duplicate entries")
    if any(not isinstance(x, str) or not x or any(c.isspace() for c in x) for x in ids):
        raise ValueError("all protein ids must be non-empty strings without whitespace")
    if not isinstance(sequences, dict) or not isinstance(taxa, dict):
        raise TypeError("sequences and taxa must be dicts")
    for k, seq in sequences.items():
        if (
            not isinstance(k, str)
            or not isinstance(seq, str)
            or not seq.strip()
            or (set(seq.strip().upper()) - _VALID_AA)
        ):
            raise ValueError(f"invalid or empty sequence (or invalid characters) for protein {k!r}")
    for k, tx in taxa.items():
        if not isinstance(k, str) or isinstance(tx, bool) or not isinstance(tx, int):
            raise ValueError(f"invalid taxon id for protein {k!r}: expected int")


def _write_fasta(ids: list[str], sequences: dict[str, str], dest: Path) -> Path:
    if set(ids) - set(sequences):
        raise ValueError(f"sequences missing for proteins, e.g. {[p for p in ids if p not in sequences][:5]}")
    if any("|" in p for p in ids):
        raise ValueError("protein ids containing '|' are ambiguous across sequence search tools")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(f">{p}\n{sequences[p].strip().upper()}\n" for p in ids), encoding="utf-8")
    return dest


def _load_hits_file(
    path: Path, rel: str | Path, need_cov: bool, metric_col: str
) -> tuple[HitTable, dict[str, Any]]:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"hits file not found: {path}")
    meta: dict[str, Any] = {"path": str(rel), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    suf = path.suffix.lower()
    if suf == ".parquet":
        df, sidecar = pl.read_parquet(path), path.with_suffix(".json")
        if sidecar.exists():
            meta.update(json.loads(sidecar.read_text(encoding="utf-8")))
    elif suf in (".tsv", ".tab", ".txt", ".m8"):
        with path.open("r", encoding="utf-8") as fh:
            cols = fh.readline().rstrip("\r\n").split("\t")
        if cols == [""]:
            raise ValueError(f"hits file is empty: {path}")
        if {"query", "target"} <= set(cols):
            df = pl.read_csv(path, separator="\t")
        elif len(cols) == 12:
            df = read_m8(path, uniprot_ids=False)
        else:
            raise ValueError(f"TSV hits {rel} must have query/target header or 12-column M8 format")
    else:
        raise ValueError(f"unsupported hits file suffix {path.suffix!r}; expected .tsv or .parquet")

    if metric_col == "pident" and "pident" not in df.columns and "fident" in df.columns:
        df = df.with_columns((pl.col("fident").cast(pl.Float32) * 100.0).alias("pident"))
    if metric_col == "tmscore" and "tmscore" not in df.columns and "alntmscore" in df.columns:
        df = df.with_columns(pl.col("alntmscore").cast(pl.Float32).alias("tmscore"))
    if "pident" not in df.columns and metric_col != "pident":
        df = df.with_columns(pl.lit(0.0, dtype=pl.Float32).alias("pident"))
    if "bitscore" not in df.columns and ("bits" in df.columns or metric_col != "bitscore"):
        bs = pl.col("bits").cast(pl.Float32) if "bits" in df.columns else pl.lit(0.0, dtype=pl.Float32)
        df = df.with_columns(bs.alias("bitscore"))

    spans = {"qstart", "qend", "qlen", "tstart", "tend", "tlen"}
    if not {"qcov", "tcov"} <= set(df.columns) and spans <= set(df.columns):
        qcov = (((pl.col("qend") - pl.col("qstart")).abs() + 1) / pl.col("qlen") * 100.0).clip(0.0, 100.0)
        tcov = (((pl.col("tend") - pl.col("tstart")).abs() + 1) / pl.col("tlen") * 100.0).clip(0.0, 100.0)
        df = df.with_columns(qcov.cast(pl.Float32).alias("qcov"), tcov.cast(pl.Float32).alias("tcov"))
    if {"qcov", "tcov"} <= set(df.columns):
        if need_cov and (df["qcov"].is_null().any() or df["tcov"].is_null().any()):
            raise ValueError("hits table contains null values in qcov/tcov while min_coverage > 0")
        for c in ("qcov", "tcov"):
            if not bool(df.select(pl.col(c).drop_nulls().is_between(0.0, 100.0).all()).item()):
                raise ValueError("hits table qcov/tcov values must be percentages in [0, 100]")
    elif need_cov:
        raise ValueError("min_coverage > 0 requires 'qcov' and 'tcov' columns in hits table")

    if metric_col not in df.columns or df[metric_col].is_null().any():
        raise ValueError(f"hits table lacks non-null metric column {metric_col!r}")
    if "pident" in df.columns and df["pident"].is_not_null().any():
        if not bool(df.select(pl.col("pident").is_between(0.0, 100.0).all()).item()):
            raise ValueError("hits table pident values must be percentages in [0, 100]")
    return HitTable(df, meta), meta


def _check_no_truncation(hits: HitTable, ids: list[str], cap: int | None, context: str) -> dict[str, Any]:
    restricted = hits.restrict(queries=ids, targets=ids).table
    per_q = restricted.group_by("query").agg(pl.col("target").n_unique().alias("n_targets"))
    max_deg = int(per_q["n_targets"].max()) if per_q.height else 0
    if cap is not None and 0 < cap < len(ids) and max_deg >= cap:
        raise ValueError(f"potential hit truncation in {context}: query hit limit {cap} (< {len(ids)})")
    keys = (
        "n_hits_total",
        "n_hits_in_set",
        "n_queries_with_hits",
        "max_targets_per_query",
        "target_cap",
        "truncated",
    )
    vals = (int(len(hits)), int(restricted.height), int(per_q.height), max_deg, cap, False)
    return dict(zip(keys, vals))


def _verify_nonempty_train_test(split: Split) -> None:
    counts = split.counts()
    if counts.get("train", 0) < 1 or counts.get("test", 0) < 1:
        raise ValueError(f"split must have non-empty 'train' and 'test' folds; got counts={counts}")


def _audit_edges(
    sp: Split, ht: HitTable, metric: str, thr: float, min_cov: float, strict: bool, higher_sim: bool = True
) -> dict[str, Any]:
    fmap = dict(zip(sp.proteins.tolist(), sp.fold.tolist()))
    t = ht.restrict(queries=sp.proteins.tolist(), targets=sp.proteins.tolist()).without_self().table
    if min_cov > 0.0:
        t = t.filter((pl.col("qcov") >= min_cov) & (pl.col("tcov") >= min_cov))
    col = pl.col(metric).cast(pl.Float64)
    violating = t.filter(
        (col > thr if strict else col >= thr) if higher_sim else (col < thr if strict else col <= thr)
    )
    for q, tg, val in violating.select("query", "target", metric).iter_rows():
        fq, ft = fmap.get(q), fmap.get(tg)
        if fq is not None and ft is not None and splits.DROPPED not in (fq, ft) and fq != ft:
            raise RuntimeError(f"cross-fold violation: {q} ({fq}) vs {tg} ({ft}), {metric}={val}")
    akeys = (
        "metric",
        "threshold",
        "strict",
        "min_coverage",
        "higher_is_more_similar",
        "n_similar_pairs_in_hits",
        "n_cross_fold_violations",
    )
    return dict(zip(akeys, (metric, thr, strict, min_cov, higher_sim, int(violating.height), 0)))


def _run_identity_search(
    ids: list[str], sequences: dict[str, str], cfg: IdentitySpec, work_dir: Path
) -> tuple[HitTable, dict[str, Any], int | None]:
    fasta = _write_fasta(ids, sequences, work_dir / "sequences.fasta")
    out, wd, n = work_dir / f"hits_{cfg.tool}", work_dir / f"{cfg.tool}_tmp", len(ids)
    kw: dict[str, Any] = {"evalue": cfg.evalue, "threads": cfg.threads, "keep_workdir": wd}
    if cfg.tool in ("mmseqs", "blast"):
        if cfg.tool == "blast" and cfg.sensitivity is not None:
            raise ValueError("blast does not accept 'sensitivity'")
        def_cap = max(n + 16, 1000 if cfg.tool == "mmseqs" else 500)
        cap = def_cap if cfg.max_target_seqs is None else cfg.max_target_seqs
        if cap < n:
            raise ValueError(f"max_target_seqs ({cap}) < number of proteins ({n}) risks silent truncation")
        if cfg.tool == "mmseqs":
            sens = 7.5 if cfg.sensitivity is None else float(cfg.sensitivity)
            ht = mmseqs.search(fasta, fasta, out, sensitivity=sens, max_target_seqs=cap, **kw)
            info = {"tool": "mmseqs", "sensitivity": sens, "evalue": cfg.evalue, "max_target_seqs": cap}
            return ht, info, cap
        info = {"tool": "blastp", "evalue": cfg.evalue, "max_target_seqs": cap}
        return blast.search(fasta, fasta, out, max_target_seqs=cap, **kw), info, cap
    sens_d = "very-sensitive" if cfg.sensitivity is None else str(cfg.sensitivity)
    cap = 0 if cfg.max_target_seqs is None else cfg.max_target_seqs
    if 0 < cap < n:
        raise ValueError(f"max_target_seqs ({cap}) < number of proteins ({n}) risks silent truncation")
    ht = diamond.search(fasta, fasta, out, sensitivity=sens_d, max_target_seqs=cap, **kw)
    info = {"tool": "diamond", "sensitivity": sens_d, "evalue": cfg.evalue, "max_target_seqs": cap}
    return ht, info, (cap or None)


def _stage_structures(ids: list[str], struct_dir: Path, stage_dir: Path) -> int:
    if not struct_dir.exists() or not struct_dir.is_dir():
        raise ValueError(f"structures path is not an existing directory: {struct_dir}")
    found: dict[str, Path] = {}
    for entry in sorted(struct_dir.iterdir()):
        suf = next((s for s in _STRUCTURE_SUFFIXES if entry.is_file() and entry.name.endswith(s)), None)
        if suf is not None:
            pid = entry.name[: -len(suf)]
            if pid in found:
                raise ValueError(f"multiple structure files for protein {pid!r} in {struct_dir}")
            found[pid] = entry
    if set(ids) - set(found):
        raise ValueError(f"structures missing in {struct_dir}: {[p for p in ids if p not in found][:5]}")
    stage_dir.mkdir(parents=True, exist_ok=True)
    for p in ids:
        dst = stage_dir / found[p].name
        dst.unlink(missing_ok=True)
        dst.symlink_to(found[p].resolve())
    return len(ids)


def _structure_similarity_hits(hits: HitTable, metric: str, threshold: float) -> tuple[HitTable, float, bool]:
    t = hits.table
    if metric == "pident":
        return hits, float(threshold), True
    if metric == "tmscore":
        col = (pl.col("tmscore").cast(pl.Float32).clip(0.0, 1.0) * 100.0).alias("pident")
        return HitTable(t.with_columns(col), dict(hits.meta)), float(threshold) * 100.0, True
    if metric == "bitscore":
        denom, b = float(threshold) + 1.0, pl.col("bitscore").cast(pl.Float64)
        mapped = pl.when(b <= 0.0).then(0.0).otherwise(100.0 * b / (b + denom)).cast(pl.Float32)
        thr_val = float(np.float32(100.0 * float(threshold) / (float(threshold) + denom)))
        return HitTable(t.with_columns(mapped.alias("pident")), dict(hits.meta)), thr_val, True
    e = pl.col("evalue").cast(pl.Float64)
    mapped_e = pl.when(e <= 0.0).then(100.0).otherwise(100.0 / (1.0 + e / float(threshold))).cast(pl.Float32)
    return HitTable(t.with_columns(mapped_e.alias("pident")), dict(hits.meta)), 50.0, False


def _run_graph_split(ids: list[str], ht: HitTable, thr: float, cfg: _GraphSplitSpec) -> Split:
    opts = {"strict": cfg.strict, "move": cfg.move, "max_group_size": cfg.max_group_size}
    sp = splits.identity_split(
        ids, ht, thr, cfg.fractions, cfg.seed, cfg.method, min_coverage=cfg.min_coverage, **opts
    )
    _verify_nonempty_train_test(sp)
    return sp


def _partition_identity(
    ids: list[str], sequences: dict[str, str], cfg: IdentitySpec, base: Path, work: Path
) -> tuple[Split, dict[str, Any]]:
    if cfg.hits is not None:
        p = _resolve_under_base(base, cfg.hits)
        ht, fmeta = _load_hits_file(p, cfg.hits, cfg.min_coverage > 0.0, "pident")
        cap = int(ht.meta["max_target_seqs"]) if ht.meta.get("max_target_seqs") else None
        s_info: dict[str, Any] = {"mode": "precomputed", **fmeta}
    else:
        ht, settings, cap = _run_identity_search(ids, sequences, cfg, work / "identity_search")
        ver, cmd = ht.meta.get("version"), ht.meta.get("command")
        s_info = {"mode": "generated", **settings, "version": ver, "command": cmd}
    trunc = _check_no_truncation(ht, ids, cap, "identity hits")
    sp = _run_graph_split(ids, ht, cfg.min_identity, cfg)
    edge_audit = _audit_edges(sp, ht, "pident", cfg.min_identity, cfg.min_coverage, cfg.strict)
    leak = splits.leak_report(sp, ht.without_self(), min_coverage=cfg.min_coverage)
    return sp, {"search": s_info, "hit_coverage": trunc, "edge_audit": edge_audit, "leak_report": leak}


def _partition_structure(
    ids: list[str], cfg: StructureSpec, base: Path, work: Path
) -> tuple[Split, dict[str, Any]]:
    assert cfg.threshold is not None
    if cfg.hits is not None:
        p = _resolve_under_base(base, cfg.hits)
        ht, fmeta = _load_hits_file(p, cfg.hits, cfg.min_coverage > 0.0, cfg.metric)
        cap = int(ht.meta["max_seqs"]) if ht.meta.get("max_seqs") else None
        s_info: dict[str, Any] = {"mode": "precomputed", **fmeta}
    else:
        assert cfg.structures is not None
        stage_dir, sdir = work / "structure_stage", work / "structure_search"
        want_tm = cfg.metric == "tmscore"
        n_staged = _stage_structures(ids, _resolve_under_base(base, cfg.structures), stage_dir)
        cap = cfg.max_seqs if cfg.max_seqs is not None else max(len(ids) + 16, 1000)
        if cap < len(ids):
            raise ValueError(f"max_seqs ({cap}) < number of proteins ({len(ids)}) risks silent truncation")
        f_opts = {
            "evalue": cfg.evalue,
            "max_seqs": cap,
            "alignment_type": cfg.alignment_type,
            "alntmscore": want_tm,
        }
        ht = foldseek.search(
            stage_dir, stage_dir, sdir / "hits", threads=cfg.threads, keep_workdir=sdir / "tmp", **f_opts
        )
        ver, cmd = ht.meta.get("version"), ht.meta.get("command")
        s_info = {
            "mode": "generated",
            "tool": "foldseek",
            "version": ver,
            "command": cmd,
            "structures_dir": str(cfg.structures),
            "n_structures_staged": n_staged,
            **f_opts,
        }
    trunc = _check_no_truncation(ht, ids, cap, "structure hits")
    mapped_ht, mapped_thr, higher_sim = _structure_similarity_hits(ht, cfg.metric, cfg.threshold)
    sp = _run_graph_split(ids, mapped_ht, mapped_thr, cfg)
    sp.meta.update(
        method=f"structure_{cfg.method}", structure_metric=cfg.metric, structure_threshold=cfg.threshold
    )
    edge_audit = _audit_edges(sp, ht, cfg.metric, cfg.threshold, cfg.min_coverage, cfg.strict, higher_sim)
    return sp, {"search": s_info, "hit_coverage": trunc, "edge_audit": edge_audit}


def _partition_taxon(ids: list[str], taxa: dict[str, int], cfg: TaxonSpec) -> tuple[Split, dict[str, Any]]:
    if set(ids) - set(taxa):
        raise ValueError(f"taxa mapping missing proteins, e.g. {[p for p in ids if p not in taxa][:5]}")
    present = {taxa[p] for p in ids}
    for label, group in (("test_taxa", cfg.test_taxa), ("valid_taxa", cfg.valid_taxa)):
        if set(group) - present:
            raise ValueError(f"{label} not present among input proteins: {sorted(set(group) - present)[:5]}")
    sp = splits.species_split(ids, taxa, test_taxa=cfg.test_taxa, seed=cfg.seed)
    if cfg.valid_taxa:
        vset = set(cfg.valid_taxa)
        fold = np.asarray(
            ["valid" if taxa[p] in vset else f for p, f in zip(sp.proteins, sp.fold)], dtype=object
        )
        sp = splits._finish(
            sp.proteins, fold, {**sp.meta, "valid_groups": sorted(map(str, vset))}, ["train", "valid", "test"]
        )
    _verify_nonempty_train_test(sp)
    by_fold: dict[str, set[int]] = {}
    for p, f in zip(sp.proteins.tolist(), sp.fold.tolist()):
        by_fold.setdefault(str(f), set()).add(taxa[p])
    t_sorted = {k: sorted(v) for k, v in sorted(by_fold.items())}
    t_counts = {k: len(v) for k, v in t_sorted.items()}
    t_audit = dict(
        zip(("taxa_per_fold", "n_taxa_per_fold", "n_cross_fold_taxon_overlaps"), (t_sorted, t_counts, 0))
    )
    return sp, {"taxon_audit": t_audit}


def _partition_predefined(ids: list[str], cfg: PredefinedSpec, base: Path) -> tuple[Split, dict[str, Any]]:
    tsv_path = _resolve_under_base(base, cfg.path)
    if not tsv_path.exists() or not tsv_path.is_file():
        raise FileNotFoundError(f"predefined split TSV not found: {tsv_path}")
    df = pl.read_csv(
        tsv_path, separator="\t", schema_overrides={cfg.protein_col: pl.Utf8, cfg.fold_col: pl.Utf8}
    )
    need = {cfg.protein_col, cfg.fold_col}
    if not need <= set(df.columns) or df[cfg.protein_col].is_null().any() or df[cfg.fold_col].is_null().any():
        raise ValueError(f"predefined TSV {cfg.path} lacks valid non-null {sorted(need)} columns")
    pairs = list(zip(df[cfg.protein_col].to_list(), df[cfg.fold_col].to_list()))
    if len(pairs) != len({p for p, _ in pairs}):
        raise ValueError(f"duplicate protein entries in predefined TSV {cfg.path}")
    bad = sorted({f for _, f in pairs} - {"train", "valid", "test", splits.DROPPED})
    if bad:
        raise ValueError(f"invalid fold labels in predefined TSV: {bad}")
    fixed = splits.fixed_split(df, protein_col=cfg.protein_col, fold_col=cfg.fold_col, source=str(cfg.path))
    fmap = dict(zip(fixed.proteins.tolist(), fixed.fold.tolist()))
    if len(fmap) != len(ids) or set(fmap) != set(ids):
        raise ValueError(f"predefined TSV {cfg.path} mismatch with input ids")
    ordered_fold = np.asarray([fmap[p] for p in ids], dtype=object)
    names = [nm for nm in ("train", "valid", "test") if nm in set(ordered_fold)]
    sp = splits._finish(np.asarray(ids, dtype=object), ordered_fold, dict(fixed.meta), names)
    _verify_nonempty_train_test(sp)
    sha = hashlib.sha256(tsv_path.read_bytes()).hexdigest()
    return sp, {"source": {"path": str(cfg.path), "sha256": sha, "n_rows": int(df.height)}}


def make_split(
    ids: list[str], sequences: dict[str, str], taxa: dict[str, int], spec: dict, base: Path, work: Path
) -> tuple[Split, dict]:
    """Build and audit a benchmark :class:`~deepgolab.types.Split` from a strict specification."""
    _validate_inputs(ids, sequences, taxa, base, work)
    if not isinstance(spec, dict):
        raise TypeError("spec must be a dict")
    parsed = _SPEC_ADAPTER.validate_python(spec)
    work.mkdir(parents=True, exist_ok=True)

    if isinstance(parsed, RandomSpec):
        sp, details = splits.random_split(ids, fractions=parsed.fractions, seed=parsed.seed), {}
        _verify_nonempty_train_test(sp)
    elif isinstance(parsed, IdentitySpec):
        sp, details = _partition_identity(ids, sequences, parsed, base, work)
    elif isinstance(parsed, StructureSpec):
        sp, details = _partition_structure(ids, parsed, base, work)
    elif isinstance(parsed, TaxonSpec):
        sp, details = _partition_taxon(ids, taxa, parsed)
    elif isinstance(parsed, PredefinedSpec):
        sp, details = _partition_predefined(ids, parsed, base)
    else:  # pragma: no cover
        raise AssertionError(f"unhandled spec {type(parsed)}")

    counts = {k: int(v) for k, v in sp.counts().items()}
    n_total, n_dropped = len(ids), counts.get(splits.DROPPED, 0)
    no_viol = (
        details.get("edge_audit", {}).get("n_cross_fold_violations", 0) == 0
        and details.get("taxon_audit", {}).get("n_cross_fold_taxon_overlaps", 0) == 0
    )
    ids_sha = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    pkeys = ("n_input_proteins", "ids_sha256", "base", "work", "n_sequences_supplied", "n_taxa_supplied")
    prov = dict(zip(pkeys, (n_total, ids_sha, str(base), str(work), len(sequences), len(taxa))))
    skeys = ("counts", "fractions_actual", "n_assigned", "n_dropped", "nonempty_train_test")
    fracs = {k: counts[k] / n_total for k in sorted(counts)}
    summ = dict(
        zip(
            skeys,
            (
                counts,
                fracs,
                n_total - n_dropped,
                n_dropped,
                counts.get("train", 0) > 0 and counts.get("test", 0) > 0,
            ),
        )
    )
    aud = {
        "ids_preserved_exact_order": sp.proteins.tolist() == ids,
        "no_known_cross_fold_violations": no_viol,
        **details,
    }
    rkeys = ("schema_version", "strategy", "spec", "provenance", "summary", "audit")
    report = dict(zip(rkeys, (1, parsed.name, json.loads(parsed.model_dump_json()), prov, summ, aud)))
    json.dumps(report)
    return sp, report
