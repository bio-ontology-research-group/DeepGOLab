"""Evaluation metrics for protein function prediction.

Three families, deliberately kept apart because they are *not* the same number:

* ``cafa_eval`` / ``cafa_curves`` -- the CAFA protocol as implemented by CAFA-evaluator
  (Piovesan et al. 2024) and its partial-knowledge extension (de Paolis Kaluza et al. 2026):
  Fmax, weighted Fmax, Smin, precision/recall/coverage curves, per GO aspect.
* ``deepgo_eval`` -- the evaluation script shipped with DeepGOPlus / DeepGOZero / DeepGO-SE:
  Fmax, Smin, WFmax and their AUPR.  Same names, different conventions (see ``docs/metrics.md``).
* flat, term-centric and pair-centric metrics as used by DeepFRI, GearNet and TorchDrug:
  ``flat_fmax``, ``term_centric``, ``macro_aupr``, ``pair_aupr``.

All of them take a ``pred`` (``kind="scores"``) and a ``truth`` (``kind="labels"``)
:class:`~deepgolab.types.ProteinTermMatrix` of the same ontology release.  Rows are aligned by
protein id inside the function: the benchmark set is given by ``truth``; a protein of ``truth``
that is missing from ``pred`` counts as "no prediction", a protein of ``pred`` that is not in
``truth`` is ignored.  Columns are aligned to the union of the two term spaces.

The threshold sweep itself runs in Rust (``deepgolab._core.metrics``), parallel over proteins and
O(nnz) per aspect.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

from deepgolab._core import metrics as _rs
from deepgolab.registry import register
from deepgolab.types import ProteinTermMatrix, TermSpace

__all__ = [
    "CAFA_THRESHOLDS",
    "DEEPGO_THRESHOLDS",
    "bootstrap",
    "cafa_curves",
    "cafa_eval",
    "deepgo_eval",
    "flat_fmax",
    "macro_aupr",
    "pair_aupr",
    "term_centric",
    "term_centric_macro",
]

#: CAFA-evaluator's grid: ``np.arange(0.01, 1.00, 0.01)`` -- 99 thresholds, 0 and 1 excluded.
CAFA_THRESHOLDS = np.arange(0.01, 1.00, 0.01)
#: DeepGO's grid: ``t/100 for t in range(0, 101)`` -- 101 thresholds including 0.0 and 1.0.
DEEPGO_THRESHOLDS = np.arange(0, 1.01, 0.01)

_GATE_ANY, _GATE_TOI, _GATE_ALL, _GATE_PK = 0, 1, 2, 3
_STAT_COLS = ("n", "tp", "fp", "fn", "pr", "rc")


# ---------------------------------------------------------------------------------------------
# preparation: alignment, propagation, aspects, weights
# ---------------------------------------------------------------------------------------------
class _Aligned:
    """``pred``/``truth``/``known`` on one protein order and one column space, plus aspects."""

    def __init__(
        self,
        pred: ProteinTermMatrix,
        truth: ProteinTermMatrix,
        ontology: Any,
        *,
        known: ProteinTermMatrix | None = None,
        propagate_pred: str | bool = "max",
        propagate_truth: bool = True,
        per_aspect: bool = True,
        ia: np.ndarray | None = None,
        ia_terms: TermSpace | Sequence[str] | None = None,
    ):
        truth.terms.check_same_release(pred.terms)
        if known is not None:
            truth.terms.check_same_release(known.terms)
        if ontology is not None:
            if propagate_truth:
                truth = ontology.propagate(truth, mode="max")
                if known is not None:
                    known = ontology.propagate(known, mode="max")
            if propagate_pred:
                mode = propagate_pred if isinstance(propagate_pred, str) else "max"
                pred = ontology.propagate(pred, mode=mode)

        # --- columns: union of both term spaces, truth first --------------------------------
        t_terms = truth.terms.terms.tolist()
        seen = set(t_terms)
        extra = [t for t in pred.terms.terms.tolist() if t not in seen]
        cols = TermSpace(truth.terms.ontology, t_terms + extra)
        self.terms: list[str] = cols.terms.tolist()
        ia_vec = _ia_vector(ia, ia_terms, truth.terms, self.terms)

        # `cols` is the union of both term spaces: a column missing from `pred` is a term only the
        # ground truth has (prediction 0, "not predicted"), a column missing from `truth` is a term
        # only the prediction has (label 0, a false positive).  Neither is an error.
        truth = truth.select_terms(cols, missing="empty") if truth.terms != cols else truth
        pred = pred.select_terms(cols, missing="empty") if pred.terms != cols else pred
        if not _same_ids(pred.proteins, truth.proteins):
            pred = pred.select_proteins(truth.proteins, missing="empty")
        if known is not None:
            known = known.select_terms(cols, missing="empty") if known.terms != cols else known
            known = known.select_proteins(truth.proteins, missing="empty")

        self.proteins = truth.proteins
        self.pred = _csr(pred.matrix)
        self.truth = _csr(truth.matrix)
        self.known = _csr(known.matrix) if known is not None else None
        self.ia = ia_vec

        # --- aspects --------------------------------------------------------------------------
        ns_of = _namespace_of(ontology, self.terms)
        if per_aspect:
            self.aspects = sorted({n for n in ns_of if n is not None})
        else:
            self.aspects = ["all"]
        idx = {a: i for i, a in enumerate(self.aspects)}
        if per_aspect:
            self.aspect_full = np.array([idx.get(n, -1) for n in ns_of], dtype=np.int32)
        else:
            self.aspect_full = np.where(np.array([n is not None for n in ns_of]), 0, -1).astype(np.int32)
        self.roots = _roots(ontology)
        self.n_aspects = len(self.aspects)
        self.toi_u = self.aspect_full
        self.toi_w = self.aspect_full

    def toi(self, exclude_roots: bool) -> np.ndarray:
        """Aspect id per column for the unweighted metrics (-1 = outside the evaluated set)."""
        a = self.aspect_full.copy()
        if exclude_roots and self.roots:
            for i, t in enumerate(self.terms):
                if t in self.roots:
                    a[i] = -1
        return a

    def toi_ia(self) -> np.ndarray:
        """Aspect id per column for the IA-weighted metrics: only terms with IA > 0.

        CAFA-evaluator builds ``toi_ia`` as ``nonzero(ia > 0)`` and does *not* intersect it with
        the root/orphan exclusion, because the roots have IA 0 anyway.  We do the same.
        """
        a = self.aspect_full.copy()
        a[~(self.ia > 0)] = -1
        return a


def _same_ids(a: np.ndarray, b: np.ndarray) -> bool:
    return len(a) == len(b) and bool(np.all(a == b))


def _csr(m: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = m.tocsr()
    m.sort_indices()
    return (
        np.ascontiguousarray(m.indptr, dtype=np.int64),
        np.ascontiguousarray(m.indices, dtype=np.int32),
        np.ascontiguousarray(m.data, dtype=np.float32),
    )


def _namespace_of(ontology: Any, terms: Sequence[str]) -> list[str | None]:
    if ontology is None:
        return ["all"] * len(terms)
    out = []
    for t in terms:
        try:
            out.append(ontology.namespace(t))
        except KeyError:
            out.append(None)
    return out


def _roots(ontology: Any) -> set[str]:
    if ontology is None:
        return set()
    try:
        return set(ontology.namespaces().values())
    except (AttributeError, NotImplementedError):  # pragma: no cover - defensive
        return set()


def _ia_vector(
    ia: np.ndarray | None,
    ia_terms: TermSpace | Sequence[str] | None,
    truth_terms: TermSpace,
    cols: Sequence[str],
) -> np.ndarray:
    """Spread the given IA values over the evaluated column space (missing terms -> 0)."""
    if ia is None:
        return np.zeros(len(cols), dtype=np.float64)
    ia = np.asarray(ia, dtype=np.float64)
    if ia_terms is None:
        names = truth_terms.terms.tolist()
    elif isinstance(ia_terms, TermSpace):
        names = ia_terms.terms.tolist()
    else:
        names = list(ia_terms)
    if len(names) != len(ia):
        raise ValueError(f"ia has {len(ia)} values but {len(names)} terms")
    ia = np.nan_to_num(ia, nan=0.0, posinf=0.0, neginf=0.0)
    lookup = dict(zip(names, ia.tolist()))
    return np.array([lookup.get(t, 0.0) for t in cols], dtype=np.float64)


# ---------------------------------------------------------------------------------------------
# the sweep and its normalisation
# ---------------------------------------------------------------------------------------------
def _sweep(
    a: _Aligned, col_aspect: np.ndarray, weights: np.ndarray | None, thresholds: np.ndarray, gate: int
):
    return _rs.sweep_py(
        a.pred,
        a.truth,
        a.known,
        np.ascontiguousarray(col_aspect, dtype=np.int32),
        np.ascontiguousarray(a.aspect_full, dtype=np.int32),
        None if weights is None else np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(thresholds, dtype=np.float64),
        a.n_aspects,
        gate,
    )


def _normalize(stats: np.ndarray, ne: float, n_tau: int, normalization: str) -> dict[str, np.ndarray]:
    """CAFA-evaluator's ``normalize``: which denominator each raw sum gets."""
    out = {}
    n = stats[:, 0]
    for i, name in enumerate(_STAT_COLS):
        if name == "n":
            out[name] = n
            continue
        den = np.full(n_tau, float(ne))
        if normalization == "pred" or (normalization == "cafa" and name == "pr"):
            den = n
        out[name] = np.divide(stats[:, i], den, out=np.zeros(n_tau), where=den > 0)
    out["cov"] = np.divide(n, float(ne), out=np.zeros(n_tau), where=ne > 0)
    out["ru"] = out["fn"]
    out["mi"] = out["fp"]
    out["f"] = _f(out["pr"], out["rc"])
    out["s"] = np.sqrt(out["ru"] ** 2 + out["mi"] ** 2)
    return out


_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 compatibility


def _f(pr: np.ndarray, rc: np.ndarray) -> np.ndarray:
    d = pr + rc
    return np.divide(2 * pr * rc, d, out=np.zeros_like(d, dtype=float), where=d != 0)


def _ne(gate: int, n_any: int, n_toi: int, n_rows: int) -> int:
    """Number of benchmark proteins of the aspect, i.e. the recall/coverage denominator."""
    if gate == _GATE_ALL:
        return n_rows
    if gate == _GATE_ANY:
        return n_any
    return n_toi  # GATE_TOI and GATE_PK both normalise by the proteins left after the exclusions


def _curve_block(a: _Aligned, thresholds: np.ndarray, ia: bool, normalization: str, gate: int):
    """Unweighted and (optionally) IA-weighted curves for every aspect."""
    n_tau = len(thresholds)
    st_u, any_u, toi_u = _sweep(a, a.toi_u, None, thresholds, gate)
    res = {}
    for i, asp in enumerate(a.aspects):
        ne = _ne(gate, any_u[i], toi_u[i], len(a.proteins))
        block = st_u[i * n_tau : (i + 1) * n_tau]
        res[asp] = {"ne": float(ne), **_normalize(block, ne, n_tau, normalization)}
    if ia:
        st_w, any_w, toi_w = _sweep(a, a.toi_w, a.ia, thresholds, gate)
        for i, asp in enumerate(a.aspects):
            ne = _ne(gate, any_w[i], toi_w[i], len(a.proteins))
            block = st_w[i * n_tau : (i + 1) * n_tau]
            w = _normalize(block, ne, n_tau, normalization)
            res[asp].update({f"{k}_w": v for k, v in w.items()})
            res[asp]["ne_w"] = float(ne)
    return res


# ---------------------------------------------------------------------------------------------
# CAFA
# ---------------------------------------------------------------------------------------------
def _prepare_cafa(pred, truth, ontology, *, ia, ia_terms, propagate_pred, propagate_truth,
                  exclude_roots, per_aspect, known) -> _Aligned:
    a = _Aligned(
        pred, truth, ontology,
        known=known,
        propagate_pred=propagate_pred,
        propagate_truth=propagate_truth,
        per_aspect=per_aspect,
        ia=ia,
        ia_terms=ia_terms,
    )
    a.toi_u = a.toi(exclude_roots)
    a.toi_w = a.toi_ia()
    return a


def cafa_curves(
    pred: ProteinTermMatrix,
    truth: ProteinTermMatrix,
    ontology: Any,
    *,
    ia: np.ndarray | None = None,
    ia_terms: TermSpace | Sequence[str] | None = None,
    propagate_pred: str | bool = "max",
    propagate_truth: bool = True,
    exclude_roots: bool = True,
    thresholds: np.ndarray = CAFA_THRESHOLDS,
    per_aspect: bool = True,
    known: ProteinTermMatrix | None = None,
    normalization: str = "cafa",
) -> pl.DataFrame:
    """Full precision/recall/ru/mi curves, one row per aspect and threshold.

    Columns: ``aspect, threshold, n, n_proteins, precision, recall, coverage, f,
    wprecision, wrecall, wcoverage, wf, ru, mi, s, precision_micro, recall_micro, f_micro``.
    ``ru``/``mi``/``s`` are IA-weighted when ``ia`` is given and plain term counts otherwise
    (this is exactly what CAFA-evaluator reports as ``ru``/``mi``/``s`` resp. ``ru_w``/``mi_w``).
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    a = _prepare_cafa(pred, truth, ontology, ia=ia, ia_terms=ia_terms, propagate_pred=propagate_pred,
                      propagate_truth=propagate_truth, exclude_roots=exclude_roots,
                      per_aspect=per_aspect, known=known)
    gate = _GATE_PK if known is not None else _GATE_ANY
    res = _curve_block(a, thresholds, ia is not None, normalization, gate)
    rows = []
    for asp in a.aspects:
        r = res[asp]
        has_w = "f_w" in r
        rows.append(
            pl.DataFrame(
                {
                    "aspect": [asp] * len(thresholds),
                    "threshold": thresholds,
                    "n": r["n"],
                    "n_proteins": np.full(len(thresholds), r["ne"]),
                    "precision": r["pr"],
                    "recall": r["rc"],
                    "coverage": r["cov"],
                    "f": r["f"],
                    "wprecision": r["pr_w"] if has_w else np.zeros(len(thresholds)),
                    "wrecall": r["rc_w"] if has_w else np.zeros(len(thresholds)),
                    "wcoverage": r["cov_w"] if has_w else np.zeros(len(thresholds)),
                    "wf": r["f_w"] if has_w else np.zeros(len(thresholds)),
                    "ru": r["ru_w"] if has_w else r["ru"],
                    "mi": r["mi_w"] if has_w else r["mi"],
                    "s": r["s_w"] if has_w else r["s"],
                    "precision_micro": _micro(r, "pr"),
                    "recall_micro": _micro(r, "rc"),
                    "f_micro": _f(_micro(r, "pr"), _micro(r, "rc")),
                }
            )
        )
    return pl.concat(rows)


def _micro(r: dict[str, np.ndarray], which: str) -> np.ndarray:
    tp, fp, fn = r["tp"], r["fp"], r["fn"]
    den = tp + fp if which == "pr" else tp + fn
    return np.divide(tp, den, out=np.zeros_like(tp), where=den > 0)


def cafa_eval(
    pred: ProteinTermMatrix,
    truth: ProteinTermMatrix,
    ontology: Any,
    *,
    ia: np.ndarray | None = None,
    ia_terms: TermSpace | Sequence[str] | None = None,
    propagate_pred: str | bool = "max",
    propagate_truth: bool = True,
    exclude_roots: bool = True,
    thresholds: np.ndarray = CAFA_THRESHOLDS,
    per_aspect: bool = True,
    known: ProteinTermMatrix | None = None,
    n_bootstrap: int = 0,
    seed: int = 0,
    normalization: str = "cafa",
    ci: tuple[float, float] = (2.5, 97.5),
) -> pl.DataFrame:
    """CAFA Fmax / weighted Fmax / Smin, one row per aspect.

    Follows CAFA-evaluator (Piovesan et al. 2024) exactly; see ``docs/metrics.md`` for every
    convention.  ``known`` switches to the partial-knowledge protocol of de Paolis Kaluza et al.
    (2026): the terms known for a protein at t0 are removed from both sides for that protein.

    Columns: ``aspect, n_proteins, fmax, fmax_threshold, precision, recall, coverage, cov_max,
    wfmax, wfmax_threshold, wprecision, wrecall, smin, smin_threshold, ru, mi`` and, with
    ``n_bootstrap > 0``, ``fmax_lo/hi``, ``wfmax_lo/hi``, ``smin_lo/hi``.
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    a = _prepare_cafa(pred, truth, ontology, ia=ia, ia_terms=ia_terms, propagate_pred=propagate_pred,
                      propagate_truth=propagate_truth, exclude_roots=exclude_roots,
                      per_aspect=per_aspect, known=known)
    gate = _GATE_PK if known is not None else _GATE_ANY
    res = _curve_block(a, thresholds, ia is not None, normalization, gate)

    rows = []
    for asp in a.aspects:
        r = res[asp]
        has_w = "f_w" in r
        ok = r["cov"] > 0  # CAFA-evaluator drops rows without coverage before taking the best
        row: dict[str, Any] = {"aspect": asp, "n_proteins": r["ne"]}
        i_f = _argbest(r["f"], ok, "max")
        row |= {
            "fmax": _at(r["f"], i_f),
            "fmax_threshold": _at(thresholds, i_f),
            "precision": _at(r["pr"], i_f),
            "recall": _at(r["rc"], i_f),
            "coverage": _at(r["cov"], i_f),
            "cov_max": float(r["cov"][ok].max()) if ok.any() else 0.0,
        }
        if has_w:
            i_w = _argbest(r["f_w"], ok, "max")
            row |= {
                "wfmax": _at(r["f_w"], i_w),
                "wfmax_threshold": _at(thresholds, i_w),
                "wprecision": _at(r["pr_w"], i_w),
                "wrecall": _at(r["rc_w"], i_w),
            }
            ru, mi, s = r["ru_w"], r["mi_w"], r["s_w"]
        else:
            row |= {"wfmax": None, "wfmax_threshold": None, "wprecision": None, "wrecall": None}
            ru, mi, s = r["ru"], r["mi"], r["s"]
        i_s = _argbest(s, ok, "min")
        row |= {
            "smin": _at(s, i_s),
            "smin_threshold": _at(thresholds, i_s),
            "ru": _at(ru, i_s),
            "mi": _at(mi, i_s),
        }
        rows.append(row)

    df = pl.DataFrame(rows)
    if n_bootstrap:
        df = df.hstack(_bootstrap_cafa(a, thresholds, ia is not None, normalization, gate,
                                       n_bootstrap, seed, ci))
    return df


def _argbest(v: np.ndarray, ok: np.ndarray, how: str) -> int | None:
    if not ok.any():
        return None
    idx = np.flatnonzero(ok)
    j = int(np.argmax(v[idx])) if how == "max" else int(np.argmin(v[idx]))
    return int(idx[j])


def _at(v: np.ndarray, i: int | None) -> float | None:
    return None if i is None else float(v[i])


# ---------------------------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------------------------
def _bootstrap_cafa(a: _Aligned, thresholds, has_ia, normalization, gate, n, seed, ci) -> pl.DataFrame:
    """Paired bootstrap over proteins from per-protein per-threshold sufficient statistics.

    Each replicate is a plain sum of already-computed per-protein statistics, so no metric is
    ever recomputed from the matrices.  The resample indices are drawn once and shared by all
    aspects and all metrics, which makes the intervals paired.
    """
    n_tau = len(thresholds)
    rng = np.random.default_rng(seed)
    cols: dict[str, list[float | None]] = {}
    for ai, asp in enumerate(a.aspects):
        stats_u, sel_u = _per_protein(a, a.toi_u, None, thresholds, gate, ai)
        n_sel = len(sel_u)
        if n_sel == 0:
            for k in ("fmax", "wfmax", "smin"):
                cols.setdefault(f"{k}_lo", []).append(None)
                cols.setdefault(f"{k}_hi", []).append(None)
            continue
        idx = rng.integers(0, n_sel, size=(n, n_sel), dtype=np.int64)
        agg_u = _rs.resample_sum_py(np.ascontiguousarray(stats_u), idx).reshape(n, n_tau, 6)
        ne = float(n_sel)
        pr = _safe_div(agg_u[:, :, 4], agg_u[:, :, 0] if normalization != "gt" else ne)
        rc = _safe_div(agg_u[:, :, 5], ne if normalization != "pred" else agg_u[:, :, 0])
        cov = agg_u[:, :, 0] / ne
        f = _f(pr, rc)
        ru, mi = agg_u[:, :, 3] / ne, agg_u[:, :, 2] / ne

        if has_ia:
            stats_w, sel_w = _per_protein(a, a.toi_w, a.ia, thresholds, gate, ai)
            pos = {int(p): j for j, p in enumerate(sel_w.tolist())}
            take = np.array([pos.get(int(p), -1) for p in sel_u.tolist()], dtype=np.int64)
            full_w = np.zeros((n_sel, n_tau * 6))
            have = take >= 0
            full_w[have] = stats_w[take[have]]
            agg_w = _rs.resample_sum_py(np.ascontiguousarray(full_w), idx).reshape(n, n_tau, 6)
            ne_w = have[idx].sum(axis=1).astype(float)[:, None]
            pr_w = _safe_div(agg_w[:, :, 4], agg_w[:, :, 0] if normalization != "gt" else ne_w)
            rc_w = _safe_div(agg_w[:, :, 5], ne_w if normalization != "pred" else agg_w[:, :, 0])
            f_w = _f(pr_w, rc_w)
            ru, mi = _safe_div(agg_w[:, :, 3], ne_w), _safe_div(agg_w[:, :, 2], ne_w)
        else:
            f_w = None
        s = np.sqrt(ru**2 + mi**2)

        ok = cov > 0
        _add_ci(cols, "fmax", _best(f, ok, "max"), ci)
        _add_ci(cols, "wfmax", _best(f_w, ok, "max") if f_w is not None else None, ci)
        _add_ci(cols, "smin", _best(s, ok, "min"), ci)
    return pl.DataFrame(cols)


def _safe_div(a: np.ndarray, b) -> np.ndarray:
    b = np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def _best(v: np.ndarray | None, ok: np.ndarray, how: str) -> np.ndarray | None:
    if v is None:
        return None
    fill = -np.inf if how == "max" else np.inf
    w = np.where(ok, v, fill)
    out = w.max(axis=1) if how == "max" else w.min(axis=1)
    return np.where(np.isfinite(out), out, 0.0)


def _add_ci(cols: dict[str, list[float | None]], name: str, v: np.ndarray | None, ci) -> None:
    lo, hi = (None, None) if v is None else (float(np.percentile(v, ci[0])), float(np.percentile(v, ci[1])))
    cols.setdefault(f"{name}_lo", []).append(lo)
    cols.setdefault(f"{name}_hi", []).append(hi)


def _per_protein(a: _Aligned, col_aspect, weights, thresholds, gate, aspect):
    return _rs.sweep_per_protein_py(
        a.pred,
        a.truth,
        a.known,
        np.ascontiguousarray(col_aspect, dtype=np.int32),
        np.ascontiguousarray(a.aspect_full, dtype=np.int32),
        None if weights is None else np.ascontiguousarray(weights, dtype=np.float64),
        np.ascontiguousarray(thresholds, dtype=np.float64),
        a.n_aspects,
        gate,
        aspect,
    )


def bootstrap(
    fn: Callable[..., Any],
    pred: ProteinTermMatrix,
    truth: ProteinTermMatrix,
    n: int = 1000,
    seed: int = 0,
    ci: tuple[float, float] = (2.5, 97.5),
    **kw: Any,
) -> pl.DataFrame:
    """Paired bootstrap of any metric over proteins.

    The same resample indices are used for every replicate of every output column, so
    differences between two methods evaluated with the same ``seed`` are paired.
    ``cafa_eval`` and ``cafa_curves`` are special-cased onto the fast path that resamples
    per-protein sufficient statistics; anything else is re-evaluated per replicate on
    resampled copies of the matrices (duplicated proteins get a ``#k`` suffix in their id).

    Returns one row per replicate with every numeric column of ``fn``'s output, plus an
    ``aspect`` column if the output has one; use ``.group_by("aspect").agg(...)`` or the
    ``*_lo``/``*_hi`` columns of :func:`cafa_eval` for intervals.
    """
    if fn is cafa_eval:
        return fn(pred, truth, n_bootstrap=n, seed=seed, ci=ci, **kw)
    rng = np.random.default_rng(seed)
    n_prot = len(truth.proteins)
    out = []
    for b in range(n):
        idx = rng.integers(0, n_prot, size=n_prot, dtype=np.int64)
        p_b, t_b = _resample(pred, truth, idx)
        df = fn(p_b, t_b, **kw)
        if not isinstance(df, pl.DataFrame):
            df = pl.DataFrame({"value": [float(df)]})
        out.append(df.with_columns(pl.lit(b).alias("replicate")))
    return pl.concat(out)


def _resample(pred: ProteinTermMatrix, truth: ProteinTermMatrix, idx: np.ndarray):
    p = pred.select_proteins(truth.proteins, missing="empty")
    names = np.array([f"{t}#{k}" for k, t in enumerate(truth.proteins[idx].tolist())], dtype=object)
    return (
        ProteinTermMatrix(names, p.terms, p.matrix[idx], p.kind, dict(p.meta)),
        ProteinTermMatrix(names, truth.terms, truth.matrix[idx], truth.kind, dict(truth.meta)),
    )


# ---------------------------------------------------------------------------------------------
# DeepGOPlus / DeepGOZero / DeepGO-SE
# ---------------------------------------------------------------------------------------------
def _dense_zero_stats(a: _Aligned, pred: ProteinTermMatrix, thresholds, unweighted, weighted, zero_terms=None):
    """At zero all output terms pass, including scores omitted from sparse storage.

    Compute the six sweep totals algebraically. No protein-by-term dense array is needed.
    Truth-only columns and proteins with no prediction row must stay unpredicted.
    """
    at_zero = np.flatnonzero(thresholds == 0)
    if not len(at_zero):
        return
    ptr, cols, data = a.truth
    labels = sp.csr_matrix((data != 0, cols, ptr), shape=(len(a.proteins), len(a.terms)))
    output = set(pred.terms.terms if zero_terms is None else zero_terms)
    present = set(pred.proteins)
    has_row = np.array([p in present for p in a.proteins])
    has_col = np.array([t in output for t in a.terms], dtype=bool)
    # A mixed predictor can also contain search hits outside the dense output vocabulary.
    # Count these once per row, without expanding the full protein by ontology matrix.
    extra = sp.csr_matrix(labels.shape, dtype=bool)
    if zero_terms is not None:
        rowptr, indices, scores = a.pred
        extra = sp.csr_matrix(((scores > 0) & ~has_col[indices], indices, rowptr), shape=labels.shape)
        extra.eliminate_zeros()
    extra_true = labels.multiply(extra)
    for i in range(a.n_aspects):
        valid = a.toi_u == i
        predicted = valid & has_col
        eligible = (labels @ valid.astype(float)) > 0
        covered = eligible & has_row & (predicted.any() | ((extra @ valid.astype(float)) > 0))
        for stats, weights in ((unweighted, None), (weighted, a.ia)):
            if stats is None:
                continue
            w = np.ones(len(valid)) if weights is None else weights
            total = (labels @ (w * valid))[eligible]
            mass = w * predicted
            tp = (((labels @ mass) + extra_true @ (w * valid)) * covered)[eligible]
            n = int(covered.sum())
            size = ((mass.sum() + extra @ (w * valid)) * covered)[eligible]
            stats[i * len(thresholds) + at_zero] = (
                n, tp.sum(), size.sum() - tp.sum(), (total - tp).sum(),
                np.divide(tp, size, out=np.zeros_like(tp), where=size > 0).sum(),
                np.divide(tp, total, out=np.zeros_like(tp), where=total > 0).sum(),
            )


def deepgo_eval(
    pred: ProteinTermMatrix,
    truth: ProteinTermMatrix,
    ontology: Any,
    ia: np.ndarray | None = None,
    thresholds: np.ndarray = DEEPGO_THRESHOLDS,
    *,
    ia_terms: TermSpace | Sequence[str] | None = None,
    propagate_pred: str | bool = "max",
    propagate_truth: bool = True,
    per_aspect: bool = True,
    dense_zero: bool = False,
    zero_terms: Sequence[str] | None = None,
) -> pl.DataFrame:
    """The evaluation of ``evaluate.py`` / ``deepgo/metrics.py`` of the DeepGO papers.

    ``ia`` is DeepGO's *information content* ``ic(t) = log2(min_p count(p) / count(t))``, not the
    CAFA information accretion; pass whichever array the caller computed.  Differences to
    :func:`cafa_eval` are listed in ``docs/metrics.md``.

    With ``dense_zero=True``, the zero threshold includes every output column of
    each prediction row, matching the dense DeepGOZero and DeepGO-SE evaluators.
    Use only with the original output vocabulary and nonnegative scores.
    For expanded predictions, pass the propagated dense vocabulary as
    ``zero_terms``. Stored positive search hits outside it remain row-specific.

    Columns: ``aspect, n_proteins, fmax, fmax_threshold, precision, recall, smin,
    smin_threshold, ru, mi, wfmax, wfmax_threshold, aupr``.
    """
    thresholds = np.asarray(thresholds, dtype=np.float64)
    a = _Aligned(pred, truth, ontology, propagate_pred=propagate_pred,
                 propagate_truth=propagate_truth, per_aspect=per_aspect, ia=ia, ia_terms=ia_terms)
    # DeepGO evaluates the terms of the aspect without its root, and skips proteins whose ground
    # truth becomes empty after that filter -> GATE_TOI on the root-free term set.
    a.toi_u = a.toi(exclude_roots=True)
    a.toi_w = a.toi_u  # weights are applied to *all* terms of the aspect, also those with ic 0
    n_tau = len(thresholds)
    st_u, _any, toi_u = _sweep(a, a.toi_u, None, thresholds, _GATE_TOI)
    st_w = None
    if ia is not None:
        st_w, _any_w, _toi_w = _sweep(a, a.toi_w, a.ia, thresholds, _GATE_TOI)

    if dense_zero or zero_terms is not None:
        _dense_zero_stats(a, pred, thresholds, st_u, st_w, zero_terms)

    rows = []
    for i, asp in enumerate(a.aspects):
        total = float(toi_u[i])
        b = st_u[i * n_tau : (i + 1) * n_tau]
        n_pred = b[:, 0]
        pr = np.divide(b[:, 4], n_pred, out=np.zeros(n_tau), where=n_pred > 0)
        rc = np.divide(b[:, 5], total, out=np.zeros(n_tau), where=total > 0)
        f = _f(pr, rc)
        i_f = int(np.argmax(f))
        row: dict[str, Any] = {
            "aspect": asp,
            "n_proteins": total,
            "fmax": float(f[i_f]),
            "fmax_threshold": float(thresholds[i_f]),
            "precision": float(pr[i_f]),
            "recall": float(rc[i_f]),
        }
        if st_w is not None:
            w = st_w[i * n_tau : (i + 1) * n_tau]
            ru = np.divide(w[:, 3], total, out=np.zeros(n_tau), where=total > 0)
            mi = np.divide(w[:, 2], total, out=np.zeros(n_tau), where=total > 0)
            s = np.sqrt(ru**2 + mi**2)
            # DeepGO divides the weighted precision by the *unweighted* number of proteins with
            # at least one predicted term, and the weighted recall by `total`.
            wp = np.divide(w[:, 4], n_pred, out=np.zeros(n_tau), where=n_pred > 0)
            wr = np.divide(w[:, 5], total, out=np.zeros(n_tau), where=total > 0)
            wf = _f(wp, wr)
            i_s, i_w = int(np.argmin(s)), int(np.argmax(wf))
            row |= {
                "smin": float(s[i_s]), "smin_threshold": float(thresholds[i_s]),
                "ru": float(ru[i_s]), "mi": float(mi[i_s]),
                "wfmax": float(wf[i_w]), "wfmax_threshold": float(thresholds[i_w]),
            }
        else:
            ru = np.divide(b[:, 3], total, out=np.zeros(n_tau), where=total > 0)
            mi = np.divide(b[:, 2], total, out=np.zeros(n_tau), where=total > 0)
            s = np.sqrt(ru**2 + mi**2)
            i_s = int(np.argmin(s))
            row |= {
                "smin": float(s[i_s]), "smin_threshold": float(thresholds[i_s]),
                "ru": float(ru[i_s]), "mi": float(mi[i_s]),
                "wfmax": None, "wfmax_threshold": None,
            }
        order = np.argsort(rc)
        row["aupr"] = float(_trapezoid(pr[order], rc[order]))
        rows.append(row)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# flat / term-centric / pair-centric
# ---------------------------------------------------------------------------------------------
def _align_flat(pred: ProteinTermMatrix, truth: ProteinTermMatrix):
    """Row and column alignment only -- no ontology, no propagation, no aspects.

    Returns ``(pred_csr, truth_csr, column_terms)``.
    """
    truth.terms.check_same_release(pred.terms)
    t_terms = truth.terms.terms.tolist()
    seen = set(t_terms)
    cols = TermSpace(truth.terms.ontology, t_terms + [t for t in pred.terms.terms.tolist() if t not in seen])
    tr = truth if truth.terms == cols else truth.select_terms(cols, missing="empty")
    # as in `_Aligned`: a column of the union that `pred` lacks is simply not predicted (score 0),
    # one that `truth` lacks is a term that is not annotated (label 0)
    pr = pred if pred.terms == cols else pred.select_terms(cols, missing="empty")
    if not _same_ids(pr.proteins, tr.proteins):
        pr = pr.select_proteins(tr.proteins, missing="empty")
    return pr.matrix.tocsr(), tr.matrix.tocsr(), cols.terms.tolist()


def flat_fmax(
    pred: ProteinTermMatrix,
    truth: ProteinTermMatrix,
    thresholds: np.ndarray | None = DEEPGO_THRESHOLDS,
) -> float:
    """Protein-centric Fmax on a flat label list -- no ontology, no propagation, no aspects.

    Precision is averaged over the proteins with at least one prediction above the threshold and
    recall over *all* rows, which is TorchDrug's ``metrics.f1_max`` (used by GearNet and the
    DeepFRI-style benchmarks).  ``thresholds=None`` uses TorchDrug's threshold set -- every
    distinct predicted score, plus 0 -- with tied scores grouped. TorchDrug can split ties and
    return a different value.
    """
    p, t, _cols = _align_flat(pred, truth)
    if thresholds is None:
        thresholds = np.unique(np.concatenate([[0.0], p.data.astype(np.float64)]))
    thresholds = np.asarray(thresholds, dtype=np.float64)
    n_col = p.shape[1]
    stats, _any, _toi = _rs.sweep_py(
        _csr(p), _csr(t), None,
        np.zeros(n_col, dtype=np.int32), np.zeros(n_col, dtype=np.int32),
        None, np.ascontiguousarray(thresholds), 1, _GATE_ALL,
    )
    n_prot = float(p.shape[0])
    n = stats[:, 0]
    prec = np.divide(stats[:, 4], n, out=np.zeros(len(thresholds)), where=n > 0)
    rec = stats[:, 5] / n_prot
    return float(_f(prec, rec).max())


def _groups(scores: np.ndarray, pos_scores: np.ndarray, n_total: int, n_pos: int):
    """Score groups in descending order, as (cum_items, cum_positives) after each group.

    The implicit zeros of the sparse matrix form the last group.  Tied scores are treated as one
    group, which is what scikit-learn's ``precision_recall_curve`` does.
    """
    vals, cnt = np.unique(scores, return_counts=True)
    pvals, pcnt = np.unique(pos_scores, return_counts=True)
    pos = np.zeros_like(cnt)
    if len(pvals):
        pos[np.searchsorted(vals, pvals)] = pcnt
    vals, cnt, pos = vals[::-1], cnt[::-1], pos[::-1]
    c_items = np.cumsum(cnt)
    c_pos = np.cumsum(pos)
    n_explicit = int(c_items[-1]) if len(c_items) else 0
    if n_total > n_explicit:  # the implicit zeros are one final group of tied scores
        c_items = np.append(c_items, n_total)
        c_pos = np.append(c_pos, n_pos)
    return c_items, c_pos


def _average_precision(scores: np.ndarray, pos_scores: np.ndarray, n_total: int, n_pos: int) -> float:
    """scikit-learn's ``average_precision_score`` for one sparse column / pair list."""
    if n_pos == 0:
        return float("nan")
    c_items, c_pos = _groups(scores, pos_scores, n_total, n_pos)
    d_pos = np.diff(np.concatenate([[0], c_pos]))
    return float(np.sum(d_pos / n_pos * (c_pos / c_items)))


def _auroc(scores: np.ndarray, pos_scores: np.ndarray, n_total: int, n_pos: int) -> float:
    """scikit-learn's ``roc_auc_score`` (mid-ranks for ties) for one sparse column."""
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    c_items, c_pos = _groups(scores, pos_scores, n_total, n_pos)
    cnt = np.diff(np.concatenate([[0], c_items]))
    pos = np.diff(np.concatenate([[0], c_pos]))
    # ranks counted from the lowest score, so walk the groups backwards
    start_low = np.cumsum(cnt[::-1]) - cnt[::-1]
    rank_sum = float(np.sum(pos[::-1] * (start_low + (cnt[::-1] + 1) / 2)))
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def term_centric(pred: ProteinTermMatrix, truth: ProteinTermMatrix, *, min_pos: int = 1) -> pl.DataFrame:
    """Per-term AUROC and average precision (= AUPR), one row per term.

    Identical to ``sklearn.metrics.roc_auc_score`` / ``average_precision_score`` applied to each
    column, with the implicit zeros of the sparse matrices counted as score 0.  Terms with fewer
    than ``min_pos`` positives are dropped; AUROC is null for terms with no negatives.
    """
    p, t, terms = _align_flat(pred, truth)
    n_prot = p.shape[0]
    pc, tc = p.tocsc(), t.tocsc()
    inter = sp.csc_matrix(pc.multiply(tc.astype(bool)))
    inter.eliminate_zeros()
    rows = []
    for j in range(p.shape[1]):
        n_pos = int(tc.indptr[j + 1] - tc.indptr[j])
        if n_pos < min_pos:
            continue
        s = pc.data[pc.indptr[j] : pc.indptr[j + 1]].astype(np.float64)
        ps = inter.data[inter.indptr[j] : inter.indptr[j + 1]].astype(np.float64)
        rows.append(
            {
                "term": terms[j],
                "n_pos": n_pos,
                "auroc": _nan_to_none(_auroc(s, ps, n_prot, n_pos)),
                "aupr": _nan_to_none(_average_precision(s, ps, n_prot, n_pos)),
            }
        )
    return pl.DataFrame(rows, schema={"term": pl.Utf8, "n_pos": pl.Int64, "auroc": pl.Float64,
                                      "aupr": pl.Float64})


def _nan_to_none(x: float) -> float | None:
    return None if np.isnan(x) else float(x)


def term_centric_macro(
    pred: ProteinTermMatrix, truth: ProteinTermMatrix, *, min_pos: int = 1
) -> dict[str, float]:
    """Unweighted means of :func:`term_centric` over the terms where the metric is defined."""
    df = term_centric(pred, truth, min_pos=min_pos)
    return {
        "auroc_macro": float(df["auroc"].drop_nulls().mean() or float("nan")),
        "aupr_macro": float(df["aupr"].drop_nulls().mean() or float("nan")),
        "n_terms": float(len(df)),
    }


def macro_aupr(pred: ProteinTermMatrix, truth: ProteinTermMatrix, *, min_pos: int = 1) -> float:
    """DeepFRI's function-centric AUPR: average precision per term, averaged over terms.

    Equal to ``sklearn.metrics.average_precision_score(truth, pred, average="macro")`` restricted
    to the terms that have at least ``min_pos`` positives.
    """
    return term_centric_macro(pred, truth, min_pos=min_pos)["aupr_macro"]


def pair_aupr(pred: ProteinTermMatrix, truth: ProteinTermMatrix) -> float:
    """Micro AUPR over all protein-term pairs (DeepFRI ``micro_aupr``, TorchDrug ``area_under_prc``).

    Equal to ``sklearn.metrics.average_precision_score(truth.ravel(), pred.ravel())``.  TorchDrug's
    ``area_under_prc`` gives the same number when all scores are distinct; for tied scores it
    depends on the sort order, while this implementation groups ties (the scikit-learn rule).
    """
    p, t, _cols = _align_flat(pred, truth)
    n_total = p.shape[0] * p.shape[1]
    n_pos = int(t.nnz)
    inter = sp.csr_matrix(p.multiply(t.astype(bool)))
    inter.eliminate_zeros()
    return _average_precision(p.data.astype(np.float64), inter.data.astype(np.float64), n_total, n_pos)


# ---------------------------------------------------------------------------------------------
# registry: name -> callable(pred, truth, ontology=None, **kw) -> dict[str, float]
# ---------------------------------------------------------------------------------------------
def _per_aspect_dict(df: pl.DataFrame, column: str) -> dict[str, float]:
    return {str(a): (None if v is None else float(v)) for a, v in zip(df["aspect"], df[column])}


def _cafa_metric(column: str) -> Callable[..., dict[str, float]]:
    def metric(pred, truth, ontology=None, **kw) -> dict[str, float]:
        return _per_aspect_dict(cafa_eval(pred, truth, ontology, **kw), column)

    return metric


def _deepgo_metric(column: str) -> Callable[..., dict[str, float]]:
    def metric(pred, truth, ontology=None, **kw) -> dict[str, float]:
        return _per_aspect_dict(deepgo_eval(pred, truth, ontology, **kw), column)

    return metric


cafa_fmax = register("metric", "cafa.fmax")(_cafa_metric("fmax"))
cafa_wfmax = register("metric", "cafa.wfmax")(_cafa_metric("wfmax"))
cafa_smin = register("metric", "cafa.smin")(_cafa_metric("smin"))
deepgo_fmax = register("metric", "deepgo.fmax")(_deepgo_metric("fmax"))
deepgo_smin = register("metric", "deepgo.smin")(_deepgo_metric("smin"))
deepgo_aupr = register("metric", "deepgo.aupr")(_deepgo_metric("aupr"))


@register("metric", "term.auroc_macro")
def term_auroc_macro(pred, truth, ontology=None, **kw) -> dict[str, float]:
    return {"all": term_centric_macro(pred, truth, **kw)["auroc_macro"]}


@register("metric", "term.auroc")
def term_auroc(pred, truth, ontology=None, terms=None, **kw) -> dict[str, float]:
    """The class-centric AUROC of every term of ``terms`` (default: all terms), one column per term id.  Terms
    without positive or without negative proteins are left out."""
    if terms is not None:
        keep = TermSpace(truth.terms.ontology, np.asarray(list(terms), dtype=object))
        pred, truth = pred.select_terms(keep, missing="empty"), truth.select_terms(keep, missing="empty")
    df = term_centric(pred, truth, **kw).drop_nulls("auroc")
    return dict(zip(df["term"].to_list(), df["auroc"].to_list()))


term_auroc.one_column_per_key = True  # the recipe runner reports every key as a column of its own


@register("metric", "term.aupr_macro")
def term_aupr_macro(pred, truth, ontology=None, **kw) -> dict[str, float]:
    return {"all": term_centric_macro(pred, truth, **kw)["aupr_macro"]}


@register("metric", "flat.fmax")
def flat_fmax_metric(pred, truth, ontology=None, **kw) -> dict[str, float]:
    return {"all": flat_fmax(pred, truth, **kw)}


@register("metric", "pair.aupr_micro")
def pair_aupr_micro(pred, truth, ontology=None, **kw) -> dict[str, float]:
    return {"all": pair_aupr(pred, truth, **kw)}


def _tale_rows(pred, truth):
    """The TALE evaluator excludes rows with no true labels from both metrics."""
    keep = truth.proteins[np.diff(truth.matrix.indptr) > 0]
    if not len(keep):
        raise ValueError("TALE needs at least one labelled protein")
    if len(keep) != len(truth.proteins):
        truth = truth.select_proteins(keep)
        pred = pred.select_proteins(keep, missing="empty")
    return pred, truth


@register("metric", "tale.fmax")
def tale_fmax(pred, truth, ontology=None) -> dict[str, float]:
    """TALE src/Utils/metric.py compares float32 scores strictly above 0.01, ..., 1.00."""
    grid = np.arange(1, 101, dtype=np.float32) / 100
    thresholds = np.nextafter(grid, np.float32(np.inf)).astype(np.float64)
    return {"all": flat_fmax(*_tale_rows(pred, truth), thresholds=thresholds)}


@register("metric", "tale.auprc")
def tale_auprc(pred, truth, ontology=None) -> dict[str, float]:
    """Trapezoidal area on the flattened precision-recall curve, including the zero-score group."""
    p, t, _ = _align_flat(*_tale_rows(pred, truth))
    hits = p.multiply(t.astype(bool))
    hits.eliminate_zeros()
    n, tp = _groups(p.data, hits.data, p.shape[0] * p.shape[1], t.nnz)
    area = _trapezoid(np.r_[1.0, tp / n], np.r_[0.0, tp / t.nnz])
    return {"all": float(area)}


@register("metric", "flat.weighted_f1")
def weighted_f1(pred, truth, ontology=None) -> dict[str, float]:
    """CLEAN-style F1 of binary calls, averaged over terms by their true support."""
    p, t, _ = _align_flat(pred, truth)
    if not t.nnz or np.any(p.data != 1):
        raise ValueError("weighted F1 needs nonempty truth and binary predictions")
    support = np.bincount(t.indices, minlength=t.shape[1])
    calls = np.bincount(p.indices, minlength=p.shape[1])
    tp = np.asarray(p.multiply(t.astype(bool)).sum(axis=0)).ravel()
    f1 = 2 * tp / np.maximum(1, support + calls)
    return {"all": float(support @ f1 / t.nnz)}


def available_metrics() -> Iterable[str]:
    from deepgolab.registry import available

    return available("metric")


@register("metric", "pair.fmax_micro")
def pair_fmax_micro(pred, truth, ontology=None) -> dict[str, float]:
    """Best pooled F1 over distinct scores, including tied implicit zeros."""
    p, t, _ = _align_flat(pred, truth)
    if not t.nnz:
        return {"all": 0.0}
    items, positives = _groups(p.data, p.multiply(t).data, p.shape[0] * p.shape[1], t.nnz)
    return {"all": float(np.max(2 * positives / (items + t.nnz)))}


@register("metric", "deepgraphgo.fmax")
def deepgraphgo_fmax(pred, truth, ontology=None) -> dict[str, float]:
    """DeepGraphGO's saved-score format. Absent pairs in a scored row get -inf.

    The released reader gives entirely absent rows zeros, so only these rows
    predict all terms at zero. Exclude GO roots before calling this function.
    """
    p, t, _ = _align_flat(pred, truth)
    counts = np.diff(t.indptr)
    if not len(counts) or counts.min() == 0 or np.any(p.data <= 0):
        raise ValueError("Need labelled rows and positive saved predictions")
    nonempty = np.diff(p.indptr) > 0
    overlap = np.asarray(p.astype(bool).multiply(t).sum(axis=1)).ravel()
    denominators = np.where(nonempty, np.diff(p.indptr), p.shape[1])
    correct = np.where(nonempty, overlap, counts)
    precision, recall = np.mean(correct / denominators), np.mean(correct / counts)
    zero = 2 * precision * recall / (precision + recall) if precision + recall else 0
    positive = flat_fmax(pred, truth, thresholds=np.arange(1, 101) / 100)
    return {"all": max(float(zero), positive)}


@register("metric", "pfresgo.fmax")
def pfresgo_fmax(pred, truth, ontology=None) -> dict[str, float]:
    """PFresGO's 99 strict thresholds. Empty truth stays in the recall denominator."""
    if ontology is None:
        raise ValueError("PFresGO needs the evaluation graph")
    full = ontology.term_space()
    pred = pred.select_proteins(truth.proteins, missing="empty")
    for matrix in (pred, truth):
        if not set(matrix.terms.terms).issubset(full.terms):
            raise ValueError("Unknown term in PFresGO evaluation graph")
    pred = ontology.propagate(pred.select_terms(full, missing="empty"))
    truth = ontology.propagate(truth.select_terms(full, missing="empty"))
    roots = set(ontology.namespaces().values())
    cols = [t for t in truth.terms.terms if t not in roots]
    truth, pred = truth.select_terms(cols), pred.select_terms(cols)
    valid = np.diff(truth.matrix.indptr) > 0
    pred.matrix = pred.matrix.multiply(valid[:, None]).tocsr()
    pred.matrix.eliminate_zeros()
    grid = np.arange(1, 100, dtype=np.float32) / 100
    thresholds = np.nextafter(grid, np.float32(np.inf)).astype(np.float64)
    return {"all": flat_fmax(pred, truth, thresholds=thresholds)}


@register("metric","gearnet.fmax")
def gearnet_fmax(pred,truth,ontology=None):
    """TorchDrug f1_max on CPU. Its two independent sorts can split score ties."""
    import torch

    p, t, _ = _align_flat(pred,truth)
    scores = torch.from_numpy(p.toarray())
    labels = torch.from_numpy(t.toarray())
    # For each protein compute the change in precision and recall when the next
    # ranked function is called. Reorder changes by the global flat sort.
    local = torch.argsort(scores,dim=1,descending=True)
    hits = labels.gather(1,local).cumsum(1)
    counts = torch.arange(1, 1+scores.shape[1],dtype=hits.dtype)
    precision = hits/counts
    recall = hits/(labels.sum(1,keepdim=True)+1e-10)
    global_order = scores.flatten().argsort(descending=True)
    ranks = torch.empty_like(local).scatter_(1,local,torch.arange(scores.shape[1]).expand_as(local))
    first = (ranks.flatten()[global_order] == 0).cumsum(0)

    def sweep(values):
        delta = torch.diff(values,dim=1,prepend=torch.zeros_like(values[:,:1]))
        increments = delta.gather(1,ranks).flatten()[global_order]
        return increments.cumsum(0)

    pr, rc = sweep(precision)/first, sweep(recall)/len(scores)
    return {"all": float((2*pr*rc/(pr+rc+1e-10)).max())}


@register("metric", "term.aupr_macro_zero")
def term_aupr_macro_zero(pred, truth, ontology=None) -> dict[str, float]:
    """TorchEval MultilabelAUPRC counts unobserved label columns as zero AP."""
    table = term_centric(pred, truth, min_pos=0)
    return {"all": float(table["aupr"].fill_null(0).mean())}
