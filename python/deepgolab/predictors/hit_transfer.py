"""General alignment-transfer baseline: pluggable hit weight, filters, aggregation and fallback.

``deepgolab.predictors.alignment.AlignmentTransfer`` covers the four score definitions that the DeepGO
and CAFA reproductions need.  The literature uses many more (``docs/baselines.md``): top-hit transfer,
identity and coverage cut-offs, e-value weights, k-nearest-neighbour votes, unnormalised maxima, and
different answers for queries without a hit.  ``HitTransfer`` is one predictor that expresses all of
them as parameters, so a paper's baseline row is a line in a recipe and not a new class.

    score(q, f) = AGG_{s in H(q), f in T_s} w(q, s)   /   NORM(q)

* ``H(q)`` -- the hits of ``q`` to training proteins that survive the filters (``max_evalue``,
  ``min_identity``, ``min_qcov``, ``min_tcov``, ``min_bitscore``, ``top_k``, ``exclude_self``).
* ``w`` -- ``weight``: ``bitscore``, ``identity`` (pident/100), ``uniform`` (1),
  ``neglog_evalue`` (``max(-log10 E, 0)``, the GOtcha R-score and the Argot2/Wei2GO weight).
* ``AGG`` -- ``aggregate``: ``sum`` or ``max``.
* ``NORM`` -- ``normalise``: ``weight_sum`` (sum over *all* hits of q, also unannotated ones),
  ``count`` (number of hits), ``query_max`` (the largest weight of q), ``none``.
* ``rescale`` divides every weight by the largest weight of the whole ``predict`` call
  (``global_max``) so that an unnormalised score (e.g. "max bit-score of a hit carrying f") lands in
  [0, 1] without changing the ranking of any (protein, term) pair; see docs/baselines.md.
* ``fallback="prior"`` gives a query without a surviving hit the training term frequency, which is what
  the papers that report coverage 1.00 for an alignment baseline do; ``"none"`` leaves it empty.

The four combinations the Rust kernel implements are ``(sum, weight_sum)``, ``(sum, count)``,
``(max, none)`` and ``(max, query_max)``; other combinations raise ``ValueError``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from ..hits import HitTable
from ..predictors_base import Predictor
from ..registry import register
from ..types import ProteinSet, ProteinTermMatrix
from ._common import LabelStore, load_state, run_aggregate, save_state, scores_matrix

WEIGHTS = ("bitscore", "identity", "uniform", "neglog_evalue")
AGGREGATES = ("sum", "max")
NORMALISATIONS = ("weight_sum", "count", "query_max", "none")
RESCALES = ("none", "global_max")
FALLBACKS = ("none", "prior")

#: (aggregate, normalise) -> the kernel normalisation of crates/pf-transfer
_KERNEL_NORM = {
    ("sum", "weight_sum"): "sum_over_weight_sum",
    ("sum", "count"): "sum_over_count",
    ("max", "none"): "max",
    ("max", "query_max"): "max_over_max",
}
#: weights that are already bounded by 1 without rescaling
_BOUNDED = ("identity", "uniform")


@register("predictor", "hit_transfer")
class HitTransfer(Predictor):
    """Annotation transfer from alignment hits with pluggable weight, filters and aggregation.

    Parameters
    ----------
    view : ProteinSet view holding a :class:`deepgolab.hits.HitTable` of the queries against the
        training proteins (``"hits:diamond"``, ``"hits:blastp"``, ``"hits:foldseek"``, ...).
    weight, aggregate, normalise, rescale, fallback : see the module docstring.
    max_evalue, min_identity, min_qcov, min_tcov, min_bitscore : hit filters; ``None`` = off.
        ``min_identity`` is a percentage (0-100), as ``HitTable.pident`` is.
    top_k : keep only the ``top_k`` best hits of each query (``1`` = top hit only); the ranking is by
        ``top_k_by`` (``"bitscore"`` by default, also ``"evalue"``, ``"pident"``, ``"tmscore"``),
        which is independent of ``weight`` -- DeepGO 2018 picks the hit with the highest alignment
        score and then gives all of its terms the same score.
    duplicates : several rows for one (query, target) pair -- ``"keep"``, ``"last"``, ``"max"``, ``"sum"``.
    exclude_self : drop a hit whose target id equals the query id.
    """

    def __init__(
        self,
        view: str = "hits:diamond",
        *,
        weight: str = "bitscore",
        aggregate: str = "sum",
        normalise: str = "weight_sum",
        rescale: str = "none",
        fallback: str = "none",
        max_evalue: float | None = None,
        min_identity: float | None = None,
        min_qcov: float | None = None,
        min_tcov: float | None = None,
        min_bitscore: float | None = None,
        top_k: int | None = None,
        top_k_by: str = "bitscore",
        duplicates: str = "max",
        exclude_self: bool = False,
    ):
        if weight not in WEIGHTS:
            raise ValueError(f"weight must be one of {WEIGHTS}")
        if aggregate not in AGGREGATES:
            raise ValueError(f"aggregate must be one of {AGGREGATES}")
        if normalise not in NORMALISATIONS:
            raise ValueError(f"normalise must be one of {NORMALISATIONS}")
        if rescale not in RESCALES:
            raise ValueError(f"rescale must be one of {RESCALES}")
        if fallback not in FALLBACKS:
            raise ValueError(f"fallback must be one of {FALLBACKS}")
        if (aggregate, normalise) not in _KERNEL_NORM:
            raise ValueError(
                f"aggregate={aggregate!r} with normalise={normalise!r} is not a defined score; "
                f"available: {sorted(_KERNEL_NORM)}"
            )
        if normalise == "none" and rescale == "none" and weight not in _BOUNDED:
            raise ValueError(
                f"weight={weight!r} with normalise='none' can exceed 1; use rescale='global_max' "
                "(or a bounded weight) so that the scores stay in [0, 1]"
            )
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1")
        if top_k_by not in ("bitscore", "evalue", "pident", "tmscore"):
            raise ValueError("top_k_by must be 'bitscore', 'evalue', 'pident' or 'tmscore'")
        self.view, self.weight, self.aggregate, self.normalise = view, weight, aggregate, normalise
        self.rescale, self.fallback = rescale, fallback
        self.max_evalue, self.min_identity = max_evalue, min_identity
        self.min_qcov, self.min_tcov, self.min_bitscore = min_qcov, min_tcov, min_bitscore
        self.top_k, self.top_k_by = top_k, top_k_by
        self.duplicates, self.exclude_self = duplicates, bool(exclude_self)
        self.required_views = (view,)
        self.store: LabelStore | None = None
        self.prior: np.ndarray | None = None
        self.term_space = None

    # ---- fit -------------------------------------------------------------------------------------
    def fit(self, train: ProteinSet, labels: ProteinTermMatrix, valid=None, valid_labels=None) -> HitTransfer:
        """Store the training labels as given (propagate them first for CAFA/DeepGO behaviour)."""
        self.store = LabelStore.from_fit(train, labels)
        self.term_space = self.store.terms
        n = max(len(self.store), 1)
        counts = np.bincount(self.store.indices, minlength=len(self.store.terms)).astype(np.float64)
        self.prior = (counts / n).astype(np.float32)
        return self

    # ---- helpers ---------------------------------------------------------------------------------
    def _filter(self, t: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int]]:
        dropped: dict[str, int] = {}

        def keep(mask: pl.Series, name: str, frame: pl.DataFrame) -> pl.DataFrame:
            dropped[name] = int((~mask).sum())
            return frame.filter(mask)

        if self.max_evalue is not None and "evalue" in t.columns:
            t = keep(t["evalue"].fill_null(0.0) <= self.max_evalue, "evalue", t)
        if self.min_identity is not None and "pident" in t.columns:
            t = keep(t["pident"].fill_null(0.0) >= self.min_identity, "identity", t)
        if self.min_qcov is not None and "qcov" in t.columns:
            t = keep(t["qcov"].fill_null(0.0) >= self.min_qcov, "qcov", t)
        if self.min_tcov is not None and "tcov" in t.columns:
            t = keep(t["tcov"].fill_null(0.0) >= self.min_tcov, "tcov", t)
        if self.min_bitscore is not None:
            t = keep(t["bitscore"].fill_null(0.0) >= self.min_bitscore, "bitscore", t)
        if self.exclude_self:
            t = keep(t["query"] != t["target"], "self", t)
        return t, dropped

    def _weights(self, t: pl.DataFrame) -> np.ndarray:
        need = {"bitscore": "bitscore", "identity": "pident", "neglog_evalue": "evalue"}.get(self.weight)
        if need is not None:
            if need not in t.columns:
                raise ValueError(f"weight={self.weight!r} needs the {need!r} column, which this hit "
                                 f"table does not have (columns: {t.columns})")
            if t.height and t[need].is_null().any():
                raise ValueError(
                    f"weight={self.weight!r} needs the {need!r} column, which is null in "
                    f"{int(t[need].is_null().sum())} of {t.height} rows of this hit table; the "
                    "published DeepGOPlus CAFA3 hits, for example, carry only bit-scores"
                )
        if self.weight == "bitscore":
            w = t["bitscore"].to_numpy().astype(np.float64)
        elif self.weight == "identity":
            w = t["pident"].to_numpy().astype(np.float64) / 100.0
        elif self.weight == "uniform":
            w = np.ones(t.height, dtype=np.float64)
        else:  # neglog_evalue: the GOtcha R-score max(-log10 E, 0); E = 0 is clipped to the float minimum
            e = t["evalue"].to_numpy().astype(np.float64) if "evalue" in t.columns else np.ones(t.height)
            w = np.maximum(-np.log10(np.maximum(e, np.finfo(np.float64).tiny)), 0.0)
        return np.maximum(w, 0.0)

    def _select_top_k(self, t: pl.DataFrame) -> pl.DataFrame:
        """Keep the ``top_k`` best hits of every query, ranked by ``top_k_by``.

        Several alignments of the same (query, target) pair are first collapsed to the best one, so
        that "the top hit" is a protein and not an HSP; ties are broken by the target id so that the
        result does not depend on the order of the hit table.
        """
        key, asc = self.top_k_by, self.top_k_by == "evalue"
        if key not in t.columns:
            raise ValueError(f"top_k_by={key!r} is not a column of the hit table ({t.columns})")
        t = t.sort([key, "target"], descending=[not asc, False])
        t = t.unique(subset=["query", "target"], keep="first", maintain_order=True)
        return t.group_by("query", maintain_order=True).head(self.top_k)

    # ---- predict ---------------------------------------------------------------------------------
    def predict(self, proteins: ProteinSet) -> ProteinTermMatrix:
        if self.store is None:
            raise RuntimeError("fit first")
        hits = proteins.view(self.view)
        t = hits.table if isinstance(hits, HitTable) else hits
        meta_in = dict(hits.meta) if isinstance(hits, HitTable) else {}
        n_rows = t.height
        t, dropped = self._filter(t)
        qmap = pl.DataFrame({"query": proteins.ids.tolist(), "qi": np.arange(len(proteins), dtype=np.int32)})
        tmap = pl.DataFrame({"target": self.store.ids.tolist(),
                             "ti": np.arange(len(self.store), dtype=np.int32)})
        cols = [c for c in ("pident", "bitscore", "evalue", "qcov", "tcov", "tmscore")
                if c in t.columns]
        t = t.select("query", "target", *cols)
        t = t.join(qmap, on="query", how="left", maintain_order="left")
        t = t.join(tmap, on="target", how="left", maintain_order="left")
        n_outside = int(t["qi"].is_null().sum() + t["ti"].is_null().sum())
        t = t.filter(pl.col("qi").is_not_null() & pl.col("ti").is_not_null())
        n_merged = n_top_k = 0
        if self.top_k:
            before = t.height
            t = self._select_top_k(t)
            n_top_k = before - t.height
        q = t["qi"].to_numpy()
        tt = t["ti"].to_numpy()
        w = self._weights(t)
        scale = 1.0
        if self.rescale == "global_max":
            scale = float(w.max()) if len(w) and w.max() > 0 else 1.0
            w = w / scale
        m, st = run_aggregate(
            len(proteins), q, tt, w, self.store, _KERNEL_NORM[(self.aggregate, self.normalise)],
            "keep" if self.top_k else self.duplicates, 0,
        )
        n_merged = st["merged_duplicates"]
        n_fallback = 0
        if self.fallback == "prior":
            m, n_fallback = self._apply_prior(m, st)
        meta = {
            "predictor": f"hit_transfer:{self.weight}:{self.aggregate}/{self.normalise}",
            "hits_in_view": n_rows, "hits_dropped": dropped, "rescale_divisor": scale,
            "hits_ignored_outside_query_or_training_set": n_outside,
            "hits_merged_duplicates": n_merged, "hits_dropped_top_k": n_top_k,
            "queries_with_hits": st["queries_with_hits"],
            "queries_without_hits": len(proteins) - st["queries_with_hits"],
            "queries_given_the_prior": n_fallback, "hit_table": meta_in,
        }
        return scores_matrix(proteins, self.store, m, meta)

    def _apply_prior(self, m: sp.csr_matrix, st: dict[str, int]) -> tuple[sp.csr_matrix, int]:
        """Replace the empty rows (queries without a surviving hit) by the training term frequency."""
        empty = np.flatnonzero(np.diff(m.indptr) == 0)
        if not len(empty):
            return m, 0
        cols = np.flatnonzero(self.prior > 0).astype(np.int32)
        if not len(cols):
            return m, 0
        rows = np.repeat(empty, len(cols))
        add = sp.csr_matrix(
            (np.tile(self.prior[cols], len(empty)), (rows, np.tile(cols, len(empty)))), shape=m.shape
        )
        return (m + add).tocsr(), len(empty)

    # ---- misc ------------------------------------------------------------------------------------
    def _params(self) -> dict[str, Any]:
        return {
            "view": self.view, "weight": self.weight, "aggregate": self.aggregate,
            "normalise": self.normalise, "rescale": self.rescale, "fallback": self.fallback,
            "max_evalue": self.max_evalue, "min_identity": self.min_identity, "min_qcov": self.min_qcov,
            "min_tcov": self.min_tcov, "min_bitscore": self.min_bitscore, "top_k": self.top_k,
            "top_k_by": self.top_k_by, "duplicates": self.duplicates, "exclude_self": self.exclude_self,
        }

    def describe(self) -> dict[str, Any]:
        return {"name": getattr(self, "registry_name", "hit_transfer"), **self._params()}

    def save(self, path) -> None:
        save_state(path, self._params(), self.store, {"prior": self.prior})

    @classmethod
    def load(cls, path) -> HitTransfer:
        params, store, z = load_state(path)
        o = cls(params.pop("view"), **params)
        o.store, o.term_space, o.prior = store, store.terms, z["prior"]
        return o


def preset(registry_name: str, class_name: str, doc: str, **defaults):
    """Register a named parameterisation of :class:`HitTransfer` (one row of docs/baselines.md)."""

    class _P(HitTransfer):
        def __init__(self, view: str = "hits:diamond", **kw):
            super().__init__(view, **{**defaults, **kw})

    _P.__name__ = _P.__qualname__ = class_name
    _P.__doc__ = doc
    return register("predictor", registry_name)(_P)


TopHitTransfer = preset(
    "top_hit", "TopHitTransfer",
    "DeepGO (2018) BLAST baseline: all annotations of the single highest-scoring training hit, score 1.",
    weight="uniform", aggregate="max", normalise="none", top_k=1,
)
TopHitBitscore = preset(
    "top_hit_bitscore", "TopHitBitscore",
    "ProteInfer BLASTp baseline: labels of the closest training sequence, confidence = its bit-score.",
    weight="bitscore", aggregate="max", normalise="none", rescale="global_max", top_k=1,
)
MaxBitscore = preset(
    "max_bitscore", "MaxBitscore",
    "GOLabeler 'BLAST' competing method, S = max_{p in H} I(G, p) B(q, p) over hits with e-value <= 1e-3.",
    weight="bitscore", aggregate="max", normalise="none", rescale="global_max", max_evalue=1e-3,
)
GOtchaIScore = preset(
    "gotcha_iscore", "GOtchaIScore",
    "GOtcha I-score: R = max(-log10 E, 0) summed over hits carrying the term, divided by the root's R sum.",
    weight="neglog_evalue", aggregate="sum", normalise="weight_sum",
)
TopBlast = preset(
    "topblast", "TopBlast",
    "GOtcha's TOPBLAST control: the node set of the top annotated hit, scored with that hit's e-value.",
    weight="neglog_evalue", aggregate="max", normalise="none", rescale="global_max", top_k=1,
)
ArgotWeight = preset(
    "argot_weight", "ArgotWeight",
    "Argot2/Wei2GO weight W(v, i) = sum of -log10(E) over hits carrying the term (e-value <= 1), "
    "normalised by the root's weight, i.e. their Internal Confidence InC(v, i).",
    weight="neglog_evalue", aggregate="sum", normalise="weight_sum", max_evalue=1.0,
)
IdentityThresholdTransfer = preset(
    "identity_transfer", "IdentityThresholdTransfer",
    "CAFA-style identity transfer restricted to hits above an identity cut-off (min_identity).",
    weight="identity", aggregate="max", normalise="none",
)
UniformKnnVote = preset(
    "knn_vote_uniform", "UniformKnnVote",
    "Plain k-nearest-neighbour vote over alignment hits: the fraction of the k hits that carry the term.",
    weight="uniform", aggregate="sum", normalise="count", top_k=10, max_evalue=1e-3,
)
IdentityWeightedKnn = preset(
    "knn_vote_identity", "IdentityWeightedKnn",
    "BLAST-KNN with the sequence identity as weight instead of the bit-score (CAFA2 discussion).",
    weight="identity", aggregate="sum", normalise="weight_sum", max_evalue=1e-3,
)
