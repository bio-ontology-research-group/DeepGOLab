"""Alignment hit table shared by tools, splits and transfer predictors."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import polars as pl

COLUMNS = {
    "query": pl.Utf8, "target": pl.Utf8, "pident": pl.Float32, "length": pl.Int32, "evalue": pl.Float64,
    "bitscore": pl.Float32, "qlen": pl.Int32, "tlen": pl.Int32, "qcov": pl.Float32, "tcov": pl.Float32,
}


@dataclass
class HitTable:
    """One row per alignment. pident, qcov, tcov are percentages (0-100). Self hits are kept unless removed."""

    table: pl.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)  # tool, version, command, query/target file sha256

    def __post_init__(self):
        missing = [c for c in ("query", "target", "pident", "bitscore") if c not in self.table.columns]
        if missing:
            raise ValueError(f"hit table lacks columns {missing}")
        self.table = self.table.with_columns(
            [pl.col(c).cast(t) for c, t in COLUMNS.items() if c in self.table.columns]
        )

    def __len__(self) -> int:
        return self.table.height

    def without_self(self) -> "HitTable":
        return HitTable(self.table.filter(pl.col("query") != pl.col("target")), dict(self.meta))

    def restrict(self, queries: Sequence[str] | None = None, targets: Sequence[str] | None = None) -> "HitTable":
        t = self.table
        if queries is not None:
            t = t.filter(pl.col("query").is_in(list(queries)))
        if targets is not None:
            t = t.filter(pl.col("target").is_in(list(targets)))
        return HitTable(t, dict(self.meta))

    def get(self, ids) -> "HitTable":
        """View protocol: hits whose query is in ids."""
        return self.restrict(queries=list(ids))

    def save(self, path: str | Path) -> None:
        path = Path(path).with_suffix(".parquet")
        self.table.write_parquet(path)
        path.with_suffix(".json").write_text(json.dumps(self.meta, default=str, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "HitTable":
        path = Path(path).with_suffix(".parquet")
        j = path.with_suffix(".json")
        return cls(pl.read_parquet(path), json.loads(j.read_text()) if j.exists() else {})
