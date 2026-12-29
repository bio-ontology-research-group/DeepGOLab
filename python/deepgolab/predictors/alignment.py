"""Annotation transfer from alignment hits (DeepGOPlus DiamondScore, CAFA BLAST, BLAST-KNN)."""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

from ..hits import HitTable
from ..predictors_base import Predictor
from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix
from ._common import LabelStore, load_state, run_aggregate, save_state, scores_matrix

# score name -> how hits become weights and how the weights are normalised (docs/predictors.md has sources)
SCORES: dict[str, dict[str, Any]] = {
    # DeepGOPlus DiamondScore, eq. 3: sum_{s in E} bitscore I(f in T_s) / sum_{s in E} bitscore
    "bitscore_weighted": {"weight": "bitscore", "norm": "sum_over_weight_sum", "dup": "last", "evalue": 1e-3},
    # CAFA BLAST baseline: highest local identity among the hits annotated with the term
    "max_identity": {"weight": "identity", "norm": "max", "dup": "max", "evalue": None},
    # DeepGOPlus DiamondBLAST, eq. 2: max_s bitscore I(f in T_s) / max_s bitscore
    "max_bitscore_norm": {"weight": "bitscore", "norm": "max_over_max", "dup": "max", "evalue": 1e-3},
    # BLAST-KNN of GOLabeler / NetGO: sum_{p in H} I(f, p) B(q, p) / sum_{p in H} B(q, p), H = e-value <= 1e-3
    "knn_vote": {"weight": "bitscore", "norm": "sum_over_weight_sum", "dup": "max", "evalue": 1e-3},
}
WEIGHTS = ("bitscore", "identity", "uniform")


@register("predictor", "alignment_transfer")
class AlignmentTransfer(Predictor):
    """Transfer the labels of training proteins to a query along alignment hits.

    Parameters
    ----------
    view : name of the ProteinSet view holding the `HitTable` (queries against the TRAINING proteins).
    score : one of "bitscore_weighted", "max_identity", "max_bitscore_norm", "knn_vote" (see docs/predictors.md).
    max_evalue : hits with e-value above this are dropped. "paper" (default) = the value of the source paper of
        the chosen score (1e-3, or no filter for "max_identity"); None = no filter.
    duplicates : several rows for one (query, target) pair: "last" | "max" | "sum" | "keep"; "default" takes the
        convention of the score ("last" for bitscore_weighted reproduces the DeepGOPlus scripts).
    exclude_self : ignore hits with query id == target id (default False, as in DeepGOPlus; a time or identity
        split has no self hits).
    k : (knn_vote, others too) keep only the k hits with the highest weight per query; None = all.
    weighting : knn_vote only: "bitscore" (GOLabeler), "identity" (pident/100), "uniform" (plain vote).
    Hits to proteins that are not training proteins are ignored and counted in `meta`.
    """

    def __init__(
        self,
        view: str = "hits:diamond",
        score: str = "bitscore_weighted",
        *,
        max_evalue: float | str | None = "paper",
        duplicates: str = "default",
        exclude_self: bool = False,
        k: int | None = None,
        weighting: str | None = None,
    ):
        if score not in SCORES:
            raise ValueError(f"score must be one of {sorted(SCORES)}")
        spec = SCORES[score]
        if weighting is not None and score != "knn_vote":
            raise ValueError("`weighting` is only used by score='knn_vote'")
        if weighting is not None and weighting not in WEIGHTS:
            raise ValueError(f"weighting must be one of {WEIGHTS}")
        self.view, self.score, self.exclude_self = view, score, bool(exclude_self)
        self.weight = weighting or spec["weight"]
        self.norm = spec["norm"]
        self.duplicates = spec["dup"] if duplicates == "default" else duplicates
        self.max_evalue = spec["evalue"] if max_evalue == "paper" else max_evalue
        if k is not None and k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.term_space = None

    # ---- fit ---------------------------------------------------------------------------------------
    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None, valid_labels=None) -> AlignmentTransfer:
        """Stores the training labels as given (propagate them first for DeepGOPlus / CAFA behaviour)."""
        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        return self

    # ---- predict -----------------------------------------------------------------------------------
    def _weights(self, t: pl.DataFrame) -> np.ndarray:
        col = {"bitscore": "bitscore", "identity": "pident"}.get(self.weight)
        if col is not None and (col not in t.columns or (t.height and t[col].is_null().any())):
            # without this the NaN reaches the Rust kernel, which only says "weights must be finite"
            raise ValueError(
                f"score={self.score!r} needs the {col!r} column of the hit table; it is missing or "
                "null (the published DeepGOPlus CAFA3 hit files carry only query, target, bitscore)"
            )
        if self.weight == "bitscore":
            return t["bitscore"].to_numpy()
        if self.weight == "identity":
            return (t["pident"].to_numpy() / 100.0).astype(np.float32)
        return np.ones(t.height, dtype=np.float32)

    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.store is None:
            raise RuntimeError("fit first")
        hits = proteins.view(self.view)
        t = hits.table if isinstance(hits, HitTable) else hits
        meta_in = dict(hits.meta) if isinstance(hits, HitTable) else {}
        n_rows = t.height
        ev_dropped = 0
        if self.max_evalue is not None and "evalue" in t.columns:
            keep = t["evalue"].fill_null(0.0) <= self.max_evalue
            ev_dropped = int((~keep).sum())
            t = t.filter(keep)
        self_dropped = 0
        if self.exclude_self:
            keep = t["query"] != t["target"]
            self_dropped = int((~keep).sum())
            t = t.filter(keep)
        qmap = pl.DataFrame({"query": proteins.ids.tolist(), "qi": np.arange(len(proteins), dtype=np.int32)})
        tmap = pl.DataFrame({"target": self.store.ids.tolist(), "ti": np.arange(len(self.store), dtype=np.int32)})
        t = t.select("query", "target", *[c for c in ("pident", "bitscore") if c in t.columns])
        t = t.join(qmap, on="query", how="left", maintain_order="left")
        t = t.join(tmap, on="target", how="left", maintain_order="left")
        q = t["qi"].fill_null(-1).to_numpy()
        tt = t["ti"].fill_null(-1).to_numpy()
        m, st = run_aggregate(len(proteins), q, tt, self._weights(t), self.store, self.norm, self.duplicates, self.k or 0)
        meta = {
            "predictor": f"alignment_transfer:{self.score}",
            "hits_in_view": n_rows,
            "hits_dropped_evalue": ev_dropped,
            "hits_dropped_self": self_dropped,
            "hits_ignored_non_training_target": st["ignored_target"],
            "hits_ignored_query_not_requested": st["ignored_query"],
            "hits_merged_duplicates": st["merged_duplicates"],
            "hits_dropped_top_k": st["dropped_top_k"],
            "queries_with_hits": st["queries_with_hits"],
            "queries_without_hits": len(proteins) - st["queries_with_hits"],
            "hit_table": meta_in,
        }
        return scores_matrix(proteins, self.store, m, meta)

    # ---- misc --------------------------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        return {
            "name": getattr(self, "registry_name", type(self).__name__),
            "view": self.view, "score": self.score, "weight": self.weight, "norm": self.norm,
            "max_evalue": self.max_evalue, "duplicates": self.duplicates, "exclude_self": self.exclude_self,
            "k": self.k,
        }

    def _params(self) -> dict[str, Any]:
        return {"view": self.view, "score": self.score, "max_evalue": self.max_evalue, "duplicates": self.duplicates,
                    "exclude_self": self.exclude_self, "k": self.k, "weighting": self.weight if self.score == "knn_vote" else None}

    def save(self, path) -> None:
        save_state(path, self._params(), self.store)

    @classmethod
    def load(cls, path) -> AlignmentTransfer:
        params, store, _ = load_state(path)
        o = cls(**params)
        o.store, o.term_space = store, store.terms
        return o


def _preset(name: str, doc: str, **defaults):
    class _P(AlignmentTransfer):
        def __init__(self, view: str = "hits:diamond", **kw):
            super().__init__(view, **{**defaults, **kw})

    _P.__name__ = _P.__qualname__ = name
    _P.__doc__ = doc
    return _P


DiamondScore = register("predictor", "diamond_score")(
    _preset("DiamondScore", "DeepGOPlus DiamondScore (score='bitscore_weighted').", score="bitscore_weighted")
)
BlastBaseline = register("predictor", "blast_knn")(
    _preset("BlastBaseline", "CAFA BLAST baseline (score='max_identity'); registered as 'blast_knn' and 'cafa_blast'.",
            score="max_identity")
)
DiamondBlast = register("predictor", "diamond_blast")(
    _preset("DiamondBlast", "DeepGOPlus DiamondBLAST (score='max_bitscore_norm').", score="max_bitscore_norm")
)
GOLabelerKNN = register("predictor", "golabeler_knn")(
    _preset("GOLabelerKNN", "BLAST-KNN of GOLabeler / NetGO (score='knn_vote').", score="knn_vote")
)

CafaBlast = register("predictor", "cafa_blast")(
    type("CafaBlast", (BlastBaseline,), {"__doc__": "Alias of BlastBaseline under the name used in CAFA papers."})
)
