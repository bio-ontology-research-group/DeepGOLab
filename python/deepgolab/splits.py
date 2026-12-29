"""Train/validation/test splits of protein sets, with similarity-aware variants and a leak report.

All functions return a :class:`deepgolab.types.Split` whose ``meta`` records the method, its parameters,
the seed, the versions of the tools that produced the hit table and the resulting counts. Similarity is
always taken from a :class:`deepgolab.hits.HitTable` (DIAMOND or MMseqs2 output, see ``deepgolab.tools``):
two proteins are *similar* when a hit between them (either direction) has ``pident >= min_identity`` and
both coverages ``>= min_coverage`` (``strict=True``: ``pident > min_identity``). The graph algorithms
run in Rust (``deepgolab._core.split``).
"""
from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from deepgolab._core import split as _core
from deepgolab.hits import HitTable
from deepgolab.registry import register
from deepgolab.types import ProteinTermMatrix, Split

DEFAULT_FRACTIONS = {"train": 0.8, "valid": 0.1, "test": 0.1}
DROPPED = "dropped"
_NO_FOLD = np.uint32(0xFFFFFFFF)

__all__ = [
    "DROPPED",
    "TermHoldout",
    "fixed_split",
    "group_split",
    "identity_groups",
    "identity_split",
    "leak_report",
    "max_identity_to_fold",
    "random_split",
    "species_split",
    "term_holdout",
    "time_split",
]


# ---------------------------------------------------------------------------------------------------
# helpers

def _ids(proteins: Iterable[str] | Any) -> np.ndarray:
    """Protein ids as an object array; accepts a ProteinSet (its ``ids``), a list or an array."""
    if hasattr(proteins, "ids") and not isinstance(proteins, np.ndarray):
        proteins = proteins.ids
    a = np.asarray(list(proteins) if not isinstance(proteins, np.ndarray) else proteins, dtype=object)
    if a.ndim != 1:
        raise ValueError("proteins must be 1-d")
    if len(set(a.tolist())) != len(a):
        raise ValueError("duplicate protein ids")
    return a


def _fractions(fractions: Mapping[str, float] | None) -> tuple[list[str], list[float]]:
    f = dict(DEFAULT_FRACTIONS if fractions is None else fractions)
    if not f or any(v < 0 for v in f.values()) or sum(f.values()) <= 0:
        raise ValueError("fractions must be non-negative with a positive sum")
    if DROPPED in f:
        raise ValueError("'dropped' is reserved")
    s = float(sum(f.values()))
    return list(f), [v / s for v in f.values()]


def _fold_sizes(n: int, fr: Sequence[float]) -> list[int]:
    """Largest-remainder rounding of n * fractions to integers that sum to n."""
    raw = np.asarray(fr) * n
    sz = np.floor(raw).astype(int)
    rest = n - int(sz.sum())
    order = np.argsort(-(raw - sz), kind="stable")
    sz[order[:rest]] += 1
    return sz.tolist()


def _tool_meta(hits: HitTable | None) -> dict[str, Any]:
    if hits is None:
        return {}
    m = hits.meta or {}
    return {"hits_tool": m.get("tool"), "hits_version": m.get("version"), "hits_command": m.get("command")}


def _finish(ids: np.ndarray, fold: np.ndarray, meta: dict[str, Any], names: Sequence[str] = ()) -> Split:
    sp = Split(ids, fold, meta)
    counts = sp.counts()
    n = max(len(ids), 1)
    sp.meta["counts"] = counts
    sp.meta["fractions_actual"] = {k: counts.get(k, 0) / n for k in list(names) + ([DROPPED] if DROPPED in counts else [])}
    return sp


def _edge_arrays(hits: HitTable, ids: np.ndarray, min_coverage: float = 0.0):
    """(q, t, w, cov) numpy arrays of the hits between members of ``ids`` (node = position in ids)."""
    t = hits.table
    have_cov = "qcov" in t.columns and "tcov" in t.columns
    lookup = pl.DataFrame({"protein": ids.astype(str).tolist(), "i": np.arange(len(ids), dtype=np.uint32)})
    cov = pl.min_horizontal(pl.col("qcov"), pl.col("tcov")).fill_null(100.0) if have_cov else pl.lit(100.0)
    if min_coverage > 0 and not have_cov:
        raise ValueError("min_coverage given but the hit table has no qcov/tcov columns")
    e = (
        t.lazy()
        .select(pl.col("query"), pl.col("target"), pl.col("pident").cast(pl.Float32).alias("w"),
                cov.cast(pl.Float32).alias("cov"))
        .join(lookup.lazy().rename({"i": "q"}), left_on="query", right_on="protein")
        .join(lookup.lazy().rename({"i": "t"}), left_on="target", right_on="protein")
        .select("q", "t", "w", "cov")
        .collect()
    )
    return (e["q"].to_numpy(), e["t"].to_numpy(), e["w"].to_numpy().astype(np.float32, copy=False),
            e["cov"].to_numpy().astype(np.float32, copy=False))


def _threshold(min_identity: float, strict: bool) -> np.float32:
    x = np.float32(min_identity)
    return np.nextafter(x, np.float32(np.inf)) if strict else x


def _relabel(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(dense group index per protein in order of first appearance, group sizes)."""
    _, first, inv = np.unique(np.asarray(groups).astype(str), return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    dense = rank[inv.reshape(-1)]
    return dense, np.bincount(dense, minlength=len(first)).astype(np.uint64)


# ---------------------------------------------------------------------------------------------------
# random and group splits

@register("split", "random")
def random_split(proteins, fractions: Mapping[str, float] | None = None, seed: int = 0) -> Split:
    """Uniform random assignment with exact fold sizes (largest-remainder rounding of ``fractions``)."""
    ids = _ids(proteins)
    names, fr = _fractions(fractions)
    sizes = _fold_sizes(len(ids), fr)
    perm = np.random.default_rng(seed).permutation(len(ids))
    fold = np.empty(len(ids), dtype=object)
    start = 0
    for name, s in zip(names, sizes):
        fold[perm[start:start + s]] = name
        start += s
    meta = {"method": "random", "fractions": dict(zip(names, fr)), "seed": seed}
    return _finish(ids, fold, meta, names)


@register("split", "group")
def group_split(proteins, groups, fractions: Mapping[str, float] | None = None, seed: int = 0) -> Split:
    """Whole groups go to one fold. ``groups``: one label per protein (any hashable). Groups are assigned
    largest first to the fold with the largest deficit (Rust); ties are broken by the seed. Fold sizes
    therefore match the fractions only as far as the group sizes allow (see ``meta['fractions_actual']``)."""
    ids = _ids(proteins)
    names, fr = _fractions(fractions)
    groups = np.asarray(groups)
    if len(groups) != len(ids):
        raise ValueError("groups must have one entry per protein")
    dense, sizes = _relabel(groups)
    gf = np.asarray(_core.assign_groups(sizes, fr, int(seed)))
    fold = np.asarray(names, dtype=object)[gf[dense]]
    meta = {"method": "group", "fractions": dict(zip(names, fr)), "seed": seed, "n_groups": len(sizes),
            "largest_group": int(sizes.max()) if len(sizes) else 0}
    return _finish(ids, fold, meta, names)


# ---------------------------------------------------------------------------------------------------
# identity (similarity) based splits

def _cluster_labels(clusters, ids: np.ndarray) -> np.ndarray:
    """Group label per protein from a (rep, member) table; proteins not listed form singleton groups."""
    if not isinstance(clusters, pl.DataFrame):
        clusters = pl.DataFrame(clusters)
    if not {"rep", "member"} <= set(clusters.columns):
        raise ValueError("cluster table needs columns rep and member")
    m = dict(zip(clusters["member"].to_list(), clusters["rep"].to_list()))
    return np.asarray([m.get(p, p) for p in ids.tolist()], dtype=object)


@register("split", "identity_groups")
def identity_groups(hits, proteins, min_identity: float = 50.0, min_coverage: float = 0.0,
                    method: str = "components", *, clusters=None, strict: bool = False) -> np.ndarray:
    """Group label (int, 0..n_groups-1 in order of first protein) for every protein.

    ``components``: connected components of the graph with an edge wherever a hit has
    ``pident >= min_identity`` (``> `` with ``strict``) and query and target coverage ``>= min_coverage``
    (DeepGOZero-style grouping). Proteins without such a hit are singletons.
    ``cluster``: groups from a representative -> member table (CD-HIT, MMseqs2, UniRef style), given as
    ``clusters`` or as ``hits`` itself (polars frame with columns ``rep``, ``member``)."""
    ids = _ids(proteins)
    if method == "components":
        if not isinstance(hits, HitTable):
            raise TypeError("method='components' needs a HitTable")
        q, t, w, c = _edge_arrays(hits, ids, min_coverage)
        return np.asarray(_core.components(len(ids), q, t, w, c, float(_threshold(min_identity, strict)),
                                           float(min_coverage)))
    if method == "cluster":
        table = clusters if clusters is not None else hits
        return _relabel(_cluster_labels(table, ids))[0]
    raise ValueError("method must be 'components' or 'cluster'")


@register("split", "identity")
def identity_split(proteins, hits: HitTable | None, min_identity: float = 50.0,
                   fractions: Mapping[str, float] | None = None, seed: int = 0, method: str = "components",
                   *, min_coverage: float = 0.0, strict: bool = False, clusters=None, move: bool = True,
                   max_group_size: int | None = None) -> Split:
    """Split so that no train-test (and train-valid, valid-test) pair is similar at ``min_identity``.

    ``method="components"``: connected components of the similarity graph are the groups; groups are
    assigned to folds as in :func:`group_split`. Separation is complete by construction, but one giant
    component can make the fractions unreachable (see ``meta['fractions_actual']``, ``largest_group``).

    ``method="prune"`` (GraphPart, Teufel et al. 2023): start from groups that are *smaller* than a
    component (``clusters`` if given, else single linkage in order of decreasing identity capped at
    ``max_group_size``, default the size of the smallest fold), assign them to folds, then iteratively
    move proteins to the fold where they have most neighbours or drop them (fold ``"dropped"``) until no
    cross-fold pair is similar. ``meta['prune']`` holds the number of moved and dropped proteins.
    """
    ids = _ids(proteins)
    names, fr = _fractions(fractions)
    if method not in ("components", "prune"):
        raise ValueError("method must be 'components' or 'prune'")
    if hits is None and clusters is None:
        raise ValueError("a HitTable is needed")
    meta: dict[str, Any] = {
        "method": f"identity_{method}", "min_identity": min_identity, "min_coverage": min_coverage,
        "strict": strict, "fractions": dict(zip(names, fr)), "seed": seed, **_tool_meta(hits),
    }
    n = len(ids)
    if method == "components":
        if hits is None:
            raise ValueError("method='components' needs a HitTable")
        groups = identity_groups(hits, ids, min_identity, min_coverage, "components", strict=strict)
        sp = group_split(ids, groups, dict(zip(names, fr)), seed)
        meta.update(n_groups=sp.meta["n_groups"], largest_group=sp.meta["largest_group"])
        return _finish(ids, sp.fold, meta, names)

    if hits is None:
        raise ValueError("method='prune' needs a HitTable")
    q, t, w, c = _edge_arrays(hits, ids, min_coverage)
    thr = float(_threshold(min_identity, strict))
    if clusters is not None:
        dense, sizes = _relabel(_cluster_labels(clusters, ids))
        meta["initial_groups"] = "clusters"
    else:
        cap = max_group_size or max(1, int(np.floor(min(f for f in fr if f > 0) * n)))
        dense = np.asarray(_core.capped_single_linkage(n, q, t, w, c, thr, float(min_coverage), int(cap)))
        sizes = np.bincount(dense).astype(np.uint64)
        meta.update(initial_groups="capped_single_linkage", max_group_size=int(cap))
    gf = np.asarray(_core.assign_groups(sizes, fr, int(seed)))
    init = gf[dense].astype(np.uint32)
    fold_idx, stats = _core.prune(n, q, t, w, c, thr, float(min_coverage), init, len(names), int(seed), bool(move))
    fold_idx = np.asarray(fold_idx)
    names_arr = np.asarray(names + [DROPPED], dtype=object)
    fold = names_arr[np.where(fold_idx == _NO_FOLD, len(names), fold_idx).astype(np.int64)]
    meta.update(n_groups=len(sizes), largest_group=int(sizes.max()) if len(sizes) else 0, move=bool(move),
                prune=dict(stats), initial_counts={nm: int((init == i).sum()) for i, nm in enumerate(names)})
    return _finish(ids, fold, meta, names)


# ---------------------------------------------------------------------------------------------------
# time, species, fixed

@register("split", "time")
def time_split(targets: pl.DataFrame, t0_proteins, *, knowledge: Sequence[str] | None = None,
               aspects: Sequence[str] | None = None, valid_fraction: float = 0.0, seed: int = 0) -> Split:
    """CAFA-style temporal split from an already computed targets table.

    ``targets``: polars frame ``protein, aspect, knowledge`` with ``knowledge`` in NK/LK/PK (from
    ``deepgolab.annotations.time_split_targets``); ``t0_proteins``: proteins with annotation at t0.
    Test = proteins that are targets in a selected aspect and knowledge class. Train = the other t0
    proteins (a PK target already has labels at t0: it is *test* here, and its t0 labels belong in the
    metric's ``known`` argument, ids in ``meta['pk_proteins']``). With ``valid_fraction`` that share of
    train is drawn at random as ``valid``. ``meta['knowledge']`` records, per aspect, the number of
    targets per class, and ``meta['test_knowledge']`` the class of every test protein per aspect."""
    need = {"protein", "aspect", "knowledge"}
    if not need <= set(targets.columns):
        raise ValueError(f"targets lacks columns {sorted(need - set(targets.columns))}")
    tg = targets
    if knowledge is not None:
        bad = set(knowledge) - {"NK", "LK", "PK"}
        if bad:
            raise ValueError(f"unknown knowledge classes {sorted(bad)}")
        tg = tg.filter(pl.col("knowledge").is_in(list(knowledge)))
    if aspects is not None:
        tg = tg.filter(pl.col("aspect").is_in(list(aspects)))
    t0 = _ids(t0_proteins)
    test = sorted(set(tg["protein"].to_list()))
    test_set = set(test)
    train = [p for p in t0.tolist() if p not in test_set]
    per: dict[str, dict[str, str]] = {}
    for p, a, k in tg.select("protein", "aspect", "knowledge").iter_rows():
        per.setdefault(p, {})[a] = k
    counts: dict[str, dict[str, int]] = {}
    for row in tg.group_by("aspect", "knowledge").len().iter_rows():
        counts.setdefault(row[0], {})[row[1]] = row[2]
    ids = np.asarray(train + test, dtype=object)
    fold = np.asarray(["train"] * len(train) + ["test"] * len(test), dtype=object)
    names = ["train", "test"]
    if valid_fraction > 0:
        rng = np.random.default_rng(seed)
        k = round(valid_fraction * len(train))
        fold[rng.permutation(len(train))[:k]] = "valid"
        names = ["train", "valid", "test"]
    meta = {
        "method": "time", "seed": seed, "valid_fraction": valid_fraction, "knowledge_filter": list(knowledge or ()),
        "aspects": sorted(counts), "knowledge": counts, "test_knowledge": per,
        "pk_proteins": sorted(p for p, d in per.items() if "PK" in d.values()),
        "n_t0_proteins": len(t0),
    }
    return _finish(ids, fold, meta, names)


@register("split", "species")
def species_split(proteins, taxa, test_taxa: Iterable[Any] | None = None, holdout_fraction: float | None = None,
                  *, valid_fraction: float = 0.0, taxon_groups: Mapping[Any, Any] | None = None,
                  seed: int = 0) -> Split:
    """Hold out whole taxa. ``taxa``: one taxon id per protein (or a mapping protein -> taxon).

    ``test_taxa``: these taxa are the test set. ``holdout_fraction``: taxa are visited in seeded random
    order and added to test while the test set stays at most that fraction of the proteins (a taxon that
    would exceed it is skipped, so test may be somewhat smaller). ``taxon_groups`` maps a taxon to a
    group (a clade, a genus ...); all taxa of a group are held out together. Proteins with no taxon
    (``None``) stay in train (``meta['n_no_taxon']``). ``valid_fraction`` draws validation taxa (groups)
    from the remaining ones the same way, as a fraction of all proteins."""
    ids = _ids(proteins)
    if (test_taxa is None) == (holdout_fraction is None):
        raise ValueError("give exactly one of test_taxa and holdout_fraction")
    if isinstance(taxa, Mapping):
        tx = [taxa.get(p) for p in ids.tolist()]
    else:
        tx = list(taxa)
        if len(tx) != len(ids):
            raise ValueError("taxa must have one entry per protein")
    tg = taxon_groups or {}
    unit = [None if x is None else tg.get(x, x) for x in tx]
    sizes: dict[Any, int] = {}
    for u in unit:
        if u is not None:
            sizes[u] = sizes.get(u, 0) + 1
    rng = np.random.default_rng(seed)

    def draw(frac: float, pool: list) -> list:
        order = [pool[i] for i in rng.permutation(len(pool))]
        budget, chosen = frac * len(ids), []
        used = 0
        for u in order:
            if used + sizes[u] <= budget:
                chosen.append(u)
                used += sizes[u]
        return chosen

    if test_taxa is not None:
        test_units = {tg.get(x, x) for x in test_taxa}
        unknown = test_units - set(sizes)
        if unknown:
            raise ValueError(f"test taxa not present among the proteins: {sorted(map(str, unknown))[:5]}")
    else:
        test_units = set(draw(float(holdout_fraction), sorted(sizes, key=str)))
    valid_units: set = set()
    if valid_fraction > 0:
        valid_units = set(draw(float(valid_fraction), sorted(set(sizes) - test_units, key=str)))
    fold = np.asarray(
        ["test" if u in test_units else "valid" if u in valid_units else "train" for u in unit], dtype=object
    )
    meta = {
        "method": "species", "seed": seed, "holdout_fraction": holdout_fraction, "valid_fraction": valid_fraction,
        "test_groups": sorted(map(str, test_units)), "valid_groups": sorted(map(str, valid_units)),
        "grouped": bool(taxon_groups), "n_no_taxon": sum(u is None for u in unit),
    }
    return _finish(ids, fold, meta, ["train", "valid", "test"] if valid_units else ["train", "test"])


@register("split", "fixed")
def fixed_split(table=None, files: Mapping[str, str | Path] | None = None, *, protein_col: str = "protein",
                fold_col: str = "fold", source: str | None = None) -> Split:
    """A published split. ``table``: polars/pyarrow frame with protein and fold columns, a mapping
    protein -> fold, or an iterable of (protein, fold). ``files``: mapping fold -> text file with one
    protein id per line (first whitespace-separated token; blank lines and ``#`` lines ignored).
    A protein listed in two folds is an error."""
    if (table is None) == (files is None):
        raise ValueError("give exactly one of table and files")
    pairs: list[tuple[str, str]] = []
    if files is not None:
        for fold, path in files.items():
            for line in Path(path).read_text().splitlines():
                tok = line.split()
                if tok and not tok[0].startswith("#"):
                    pairs.append((tok[0], fold))
    elif isinstance(table, Mapping):
        pairs = [(str(k), str(v)) for k, v in table.items()]
    elif hasattr(table, "to_pylist"):  # pyarrow
        pairs = [(r[protein_col], r[fold_col]) for r in table.to_pylist()]
    elif isinstance(table, pl.DataFrame):
        pairs = list(zip(table[protein_col].to_list(), table[fold_col].to_list()))
    else:
        pairs = [(str(a), str(b)) for a, b in table]
    seen: dict[str, str] = {}
    for p, f in pairs:
        if p in seen and seen[p] != f:
            raise ValueError(f"protein {p!r} is listed in folds {seen[p]!r} and {f!r}")
        seen[p] = f
    ids = np.asarray(list(seen), dtype=object)
    fold = np.asarray(list(seen.values()), dtype=object)
    meta = {"method": "fixed", "source": source or (sorted(map(str, files.values())) if files else None)}
    return _finish(ids, fold, meta, sorted(set(fold.tolist())))


# ---------------------------------------------------------------------------------------------------
# zero-shot term holdout

@dataclass
class TermHoldout:
    """Result of :func:`term_holdout`."""

    train: ProteinTermMatrix          # labels without the held-out terms (columns removed)
    heldout: ProteinTermMatrix        # only the held-out terms, same proteins as ``train``
    terms: list[str]                  # the held-out terms
    n_positive: dict[str, int]        # positives per held-out term in the input labels
    meta: dict[str, Any] = field(default_factory=dict)


@register("split", "term_holdout")
def term_holdout(labels: ProteinTermMatrix, terms: Sequence[str] | None = None, n: int | None = None, *,
                 min_pos: int = 1, seed: int = 0, drop_proteins: bool = False) -> TermHoldout:
    """Zero-shot setting: remove terms from the training labels so a model never sees them.

    ``terms``: these terms, or ``n``: that many terms drawn at random among terms with at least
    ``min_pos`` positives. ``drop_proteins``: also remove the proteins that carry a held-out term from
    ``train`` (otherwise they stay with their other labels). Pass already propagated labels to hold out
    a term together with the knowledge of its descendants; if descendants are kept as columns they imply
    the held-out term, which is the intended zero-shot cue for ontology-aware models."""
    if (terms is None) == (n is None):
        raise ValueError("give exactly one of terms and n")
    m = labels.matrix.tocsc()
    pos = np.diff(m.indptr)
    ti = labels.terms.index()
    if terms is not None:
        missing = [t for t in terms if t not in ti]
        if missing:
            raise KeyError(f"terms not in label space: {missing[:5]}")
        held = list(dict.fromkeys(terms))
    else:
        cand = np.flatnonzero(pos >= min_pos)
        if n > len(cand):
            raise ValueError(f"only {len(cand)} terms have >= {min_pos} positives, asked for {n}")
        pick = np.sort(np.random.default_rng(seed).choice(cand, size=n, replace=False))
        held = [labels.terms.terms[i] for i in pick]
    hidx = np.asarray([ti[t] for t in held], dtype=np.int64)
    keep_terms = [t for t in labels.terms.terms.tolist() if t not in set(held)]
    train = labels.select_terms(keep_terms)
    heldout = labels.select_terms(held)
    dropped = 0
    if drop_proteins:
        has = np.asarray(m[:, hidx].sum(axis=1)).ravel() > 0
        dropped = int(has.sum())
        keep = labels.proteins[~has]
        train, heldout = train.select_proteins(keep), heldout.select_proteins(keep)
    meta = {"method": "term_holdout", "seed": seed, "n_terms": len(held), "min_pos": min_pos,
            "drop_proteins": drop_proteins, "n_proteins_dropped": dropped}
    return TermHoldout(train, heldout, held, {t: int(pos[ti[t]]) for t in held}, meta)


# ---------------------------------------------------------------------------------------------------
# leak report

def max_identity_to_fold(split: Split, hits: HitTable, from_fold: str = "test", to_fold: str = "train",
                         min_coverage: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(ids of ``from_fold``, their maximum identity (%) to any protein of ``to_fold``; 0 if no hit).
    Hits are used in both directions (query -> target and target -> query)."""
    ids = split.proteins
    names = sorted(set(split.fold.tolist()), key=str)
    code = {nm: i for i, nm in enumerate(names)}
    if from_fold not in code or to_fold not in code:
        raise KeyError(f"split has folds {names}, not {from_fold!r} and {to_fold!r}")
    q, t, w, c = _edge_arrays(hits, ids, min_coverage)
    fold = np.asarray([code[f] for f in split.fold.tolist()], dtype=np.uint32)
    mx = np.asarray(_core.max_identity_between(len(ids), q, t, w, c, float(min_coverage), fold,
                                               code[from_fold], code[to_fold]))
    sel = fold == code[from_fold]
    return ids[sel], mx[sel]


def _summarize(mx: np.ndarray, bins: Sequence[float]) -> dict[str, Any]:
    b = [float(x) for x in bins]
    edges = [0.0] + b
    labels = [f"<{b[0]:g}"] + [f"{lo:g}-{hi:g}" for lo, hi in itertools.pairwise(b)] + [f">={b[-1]:g}"]
    idx = np.searchsorted(np.asarray(b), mx, side="right")
    hist = np.bincount(idx, minlength=len(b) + 1)
    n = len(mx)
    return {
        "n": int(n),
        "max_identity": float(mx.max()) if n else 0.0,
        "n_with_hit": int((mx > 0).sum()),
        "bins": b,
        "histogram": dict(zip(labels, hist.astype(int).tolist())),
        "fraction_at_or_above": {f"{x:g}": (float((mx >= x).mean()) if n else 0.0) for x in b},
        "edges": edges,
    }


@register("split", "leak_report")
def leak_report(split: Split, hits: HitTable, bins: Sequence[float] = (30, 40, 50, 70, 90, 95), *,
                min_coverage: float = 0.0, train_fold: str = "train", test_fold: str = "test") -> dict[str, Any]:
    """For every test protein the maximum identity to any train protein (0 if no hit).

    Returns (and stores in ``split.leak_report``) a dict with, for test vs train: ``n``, ``max_identity``,
    ``n_with_hit``, ``histogram`` over the bins (``"<30"``, ``"30-40"`` ... ``">=95"``) and
    ``fraction_at_or_above`` each bin edge, plus ``hits_tool``/``hits_version``/``hits_command``.
    ``pairs`` repeats the summary for valid vs train and test vs valid when those folds exist.
    A hit table can only reveal leaks that it contains: a search with a low ``max_target_seqs`` or a
    less sensitive setting than the one used to build the split underestimates leakage; the count of
    test proteins that occur in the table at all is ``n_in_hits``."""
    ids, mx = max_identity_to_fold(split, hits, test_fold, train_fold, min_coverage)
    out = _summarize(mx, bins)
    seen = set(hits.table["query"].unique().to_list()) | set(hits.table["target"].unique().to_list())
    out["n_in_hits"] = int(sum(p in seen for p in ids.tolist()))
    m = hits.meta or {}
    out.update(hits_tool=m.get("tool"), hits_version=m.get("version"), hits_command=m.get("command"),
               min_coverage=min_coverage, folds={"test": test_fold, "train": train_fold})
    pairs = {f"{test_fold}_vs_{train_fold}": {k: out[k] for k in ("n", "max_identity", "n_with_hit", "histogram")}}
    present = set(split.fold.tolist())
    for a, b in (("valid", train_fold), (test_fold, "valid")):
        if a in present and b in present and a != b:
            _, m2 = max_identity_to_fold(split, hits, a, b, min_coverage)
            s = _summarize(m2, bins)
            pairs[f"{a}_vs_{b}"] = {k: s[k] for k in ("n", "max_identity", "n_with_hit", "histogram")}
    out["pairs"] = pairs
    split.leak_report = out
    return out
