"""Splits: expected values are hand-computed in the comments; no external tools needed."""
import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from deepgolab._core import split as core
from deepgolab.hits import HitTable
from deepgolab.registry import resolve
from deepgolab.splits import (
    DROPPED,
    fixed_split,
    group_split,
    identity_groups,
    identity_split,
    leak_report,
    max_identity_to_fold,
    random_split,
    species_split,
    term_holdout,
    time_split,
)
from deepgolab.types import ProteinTermMatrix, Split, TermSpace


def hits(rows, meta=None):
    """rows: (query, target, pident[, qcov, tcov])"""
    full = [(r + (100.0, 100.0))[:5] if len(r) == 3 else r for r in rows]
    t = pl.DataFrame(full, schema=["query", "target", "pident", "qcov", "tcov"], orient="row")
    t = t.with_columns(bitscore=pl.col("pident"))
    return HitTable(t, meta or {"tool": "handmade", "version": "0", "command": "-"})


IDS = ["A", "B", "C", "D", "E", "F"]
# A-B 60, B-C 40, D-E 90, C-D 55 with coverage 30 %, F isolated
H = hits([("A", "B", 60.0), ("B", "C", 40.0), ("E", "D", 90.0), ("C", "D", 55.0, 30.0, 100.0), ("A", "ZZZ", 99.0)])


# ---- identity groups --------------------------------------------------------------------------------
def test_components_hand_graph():
    g = identity_groups(H, IDS, 50.0)           # edges: A-B (60), D-E (90), C-D (55, cov ok at min_cov 0)
    assert g.tolist() == [0, 0, 1, 1, 1, 2]     # {A,B} {C,D,E} {F}
    g = identity_groups(H, IDS, 40.0)           # + B-C (40): {A,B,C,D,E} {F}
    assert g.tolist() == [0, 0, 0, 0, 0, 1]
    g = identity_groups(H, IDS, 40.0, min_coverage=50.0)   # C-D has coverage 30 -> dropped
    assert g.tolist() == [0, 0, 0, 1, 1, 2]
    g = identity_groups(H, IDS, 60.0)           # boundary: 60 >= 60 counts
    assert g.tolist() == [0, 0, 1, 2, 2, 3]
    g = identity_groups(H, IDS, 60.0, strict=True)   # strictly above 60: nothing but D-E
    assert g.tolist() == [0, 1, 2, 3, 3, 4]


def test_cluster_groups():
    cl = pl.DataFrame({"rep": ["A", "A", "D", "D"], "member": ["A", "B", "D", "E"]})
    assert identity_groups(cl, IDS, method="cluster").tolist() == [0, 0, 1, 2, 2, 3]  # C and F singletons
    assert identity_groups(None, IDS, method="cluster", clusters=cl).tolist() == [0, 0, 1, 2, 2, 3]


# ---- random / group ---------------------------------------------------------------------------------
def test_random_split_exact_sizes_and_determinism():
    ids = [f"P{i}" for i in range(103)]
    s = random_split(ids, seed=3)
    # largest remainder of 103 * (.8, .1, .1) = 82.4, 10.3, 10.3 -> 82, 10, 10 and the extra one to the
    # largest remainder (train .4)
    assert s.counts() == {"test": 10, "train": 83, "valid": 10}
    assert s.meta["method"] == "random" and s.meta["seed"] == 3
    assert random_split(ids, seed=3).fold.tolist() == s.fold.tolist()
    assert random_split(ids, seed=4).fold.tolist() != s.fold.tolist()
    assert sorted(s.proteins.tolist()) == sorted(ids)


def test_group_split_hand_example():
    # groups of 50, 30, 10, 5, 5 proteins, targets 80/10/10: 50 -> train (deficit 80), 30 -> train (30),
    # 10 -> valid (10 vs test 10, tie -> first), 5 -> test, 5 -> test  => 80 / 10 / 10
    sizes = [50, 30, 10, 5, 5]
    groups = np.repeat(np.arange(5), sizes)
    ids = [f"P{i}" for i in range(100)]
    s = group_split(ids, groups, seed=0)
    assert s.counts() == {"test": 10, "train": 80, "valid": 10}
    for g in range(5):  # whole groups only
        assert len(set(s.fold[groups == g].tolist())) == 1
    assert set(s.fold[groups == 2].tolist()) == {"valid"}


def test_fractions_within_tolerance_on_sparse_graph():
    rng = np.random.default_rng(0)
    n = 2000
    ids = [f"P{i}" for i in range(n)]
    a = rng.integers(0, n, 300)
    b = rng.integers(0, n, 300)
    h = hits([(ids[i], ids[j], 80.0) for i, j in zip(a, b)])
    s = identity_split(ids, h, 50.0, seed=1)
    for k, f in {"train": 0.8, "valid": 0.1, "test": 0.1}.items():
        assert abs(s.counts()[k] / n - f) < 0.01
    assert s.meta["hits_tool"] == "handmade"


# ---- identity split ---------------------------------------------------------------------------------
def test_identity_split_components_keeps_groups_whole_and_leak_free():
    fam = [(f"F{f}", 12 + 3 * f) for f in range(8)]
    ids, rows = [], []
    for name, size in fam:
        members = [f"{name}_{i}" for i in range(size)]
        ids += members
        rows += [(a, b, 70.0) for a in members for b in members if a != b]
    h = hits(rows)
    s = identity_split(ids, h, 50.0, {"train": 0.5, "test": 0.5}, seed=2)
    for name, _ in fam:
        assert len({f for p, f in zip(s.proteins, s.fold) if p.startswith(name + "_")}) == 1
    r = leak_report(s, h)
    assert r["max_identity"] == 0.0 and r["n_with_hit"] == 0
    assert s.leak_report is r and s.meta["method"] == "identity_components"


def test_identity_split_prune_bridge_by_hand():
    # triangles {P0,P1,P2} and {P3,P4,P5} at 90 %, bridge P2-P3 at 55 %. min_identity 50 -> one component of
    # 6; with two folds of target 3 the capped linkage (cap 3) merges the 90 % edges first, refuses the bridge,
    # assigns the two triangles to the two folds, and prune must drop exactly one end of the bridge.
    ids = [f"P{i}" for i in range(6)]
    tri = [("P0", "P1"), ("P1", "P2"), ("P0", "P2"), ("P3", "P4"), ("P4", "P5"), ("P3", "P5")]
    h = hits([(a, b, 90.0) for a, b in tri] + [("P2", "P3", 55.0)])
    s = identity_split(ids, h, 50.0, {"a": 0.5, "b": 0.5}, seed=0, method="prune")
    assert s.counts().get(DROPPED) == 1 and s.meta["prune"]["dropped"] == 1 and s.meta["prune"]["moved"] == 0
    assert s.ids(DROPPED)[0] in ("P2", "P3")
    assert sorted(s.ids("a").tolist() + s.ids("b").tolist() + s.ids(DROPPED).tolist()) == ids
    assert {"P0", "P1"} <= set(s.ids("a").tolist()) | set(s.ids("b").tolist())
    # components would put everything into one fold instead of pruning
    c = identity_split(ids, h, 50.0, {"a": 0.5, "b": 0.5}, seed=0)
    assert len(set(c.fold.tolist())) == 1
    # leak report on a split with folds named train/test needs those names
    s2 = identity_split(ids, h, 50.0, {"train": 0.5, "test": 0.5}, seed=0, method="prune")
    assert leak_report(s2, h)["max_identity"] == 0.0


def _random_hits(n, m, seed, lo=20.0, hi=100.0):
    rng = np.random.default_rng(seed)
    ids = [f"P{i}" for i in range(n)]
    q, t = rng.integers(0, n, m), rng.integers(0, n, m)
    w = np.round(rng.uniform(lo, hi, m), 1)
    return ids, hits([(ids[a], ids[b], float(x)) for a, b, x in zip(q, t, w)])


@pytest.mark.parametrize("seed", range(12))
def test_property_prune_leaves_no_cross_pair_and_components_stay_whole(seed):
    n = 60 + 25 * seed
    ids, h = _random_hits(n, n * (1 + seed % 3), seed)
    thr = 50.0 + 5 * (seed % 4)
    # components never separate a similar pair
    s = identity_split(ids, h, thr, seed=seed)
    g = identity_groups(h, ids, thr)
    fold = dict(zip(s.proteins.tolist(), s.fold.tolist()))
    for q, t, w in h.table.select("query", "target", "pident").iter_rows():
        if w >= thr:
            assert fold[q] == fold[t]
    # prune: no similar pair across any two folds; kept proteins keep a valid fold
    for move in (True, False):
        p = identity_split(ids, h, thr, {"train": 0.6, "valid": 0.2, "test": 0.2}, seed=seed, method="prune",
                           move=move)
        fold = dict(zip(p.proteins.tolist(), p.fold.tolist()))
        for q, t, w in h.table.select("query", "target", "pident").iter_rows():
            if w >= thr and DROPPED not in (fold[q], fold[t]):
                assert fold[q] == fold[t], (q, t, w)
        r = leak_report(p, h)
        assert r["max_identity"] < thr
        assert all(v["max_identity"] < thr for v in r["pairs"].values())
        assert p.meta["prune"]["dropped"] == p.counts().get(DROPPED, 0)
    assert len(g) == n


def test_determinism_and_seed_dependence():
    ids, h = _random_hits(300, 200, 7, lo=60.0)
    for method in ("components", "prune"):
        a = identity_split(ids, h, 50.0, seed=5, method=method)
        b = identity_split(ids, h, 50.0, seed=5, method=method)
        c = identity_split(ids, h, 50.0, seed=6, method=method)
        assert a.fold.tolist() == b.fold.tolist() and a.meta == b.meta
        assert a.fold.tolist() != c.fold.tolist()


def test_prune_from_given_clusters():
    # one cluster table, the two clusters are 3-and-3, same bridge as above
    ids = [f"P{i}" for i in range(6)]
    h = hits([("P0", "P1", 90.0), ("P2", "P3", 55.0), ("P4", "P5", 90.0)])
    cl = pl.DataFrame({"rep": ["P0", "P0", "P4", "P4"], "member": ["P0", "P1", "P4", "P5"]})
    s = identity_split(ids, h, 50.0, {"a": 0.5, "b": 0.5}, method="prune", clusters=cl)
    assert s.meta["initial_groups"] == "clusters"
    fold = dict(zip(s.proteins.tolist(), s.fold.tolist()))
    assert fold["P2"] == fold["P3"] or DROPPED in (fold["P2"], fold["P3"])


def test_core_prune_direct():
    # Hand case from the Rust tests, through the binding: node 2 sits in fold 0 but its three neighbours
    # (a triangle 3,4,5) are in fold 1 -> it is moved, nothing dropped.
    q = np.array([0, 3, 4, 3, 2, 2, 2], dtype=np.uint32)
    t = np.array([1, 4, 5, 5, 3, 4, 5], dtype=np.uint32)
    w = np.full(7, 80.0, dtype=np.float32)
    c = np.full(7, 100.0, dtype=np.float32)
    fold, st = core.prune(6, q, t, w, c, 50.0, 0.0, np.array([0, 0, 0, 1, 1, 1], dtype=np.uint32), 2, 1, True)
    assert fold.tolist() == [0, 0, 1, 1, 1, 1]
    assert (st["moved"], st["dropped"]) == (1, 0)
    with pytest.raises(ValueError):
        core.components(3, np.array([0], dtype=np.uint32), np.array([9], dtype=np.uint32), w[:1], c[:1], 0.0, 0.0)


# ---- leak report ------------------------------------------------------------------------------------
def test_leak_report_hand_table():
    ids = ["a", "b", "v1", "t1", "t2", "t3", "t4"]
    fold = ["train", "train", "valid", "test", "test", "test", "test"]
    s = Split(np.array(ids, dtype=object), np.array(fold, dtype=object))
    h = hits([
        ("t1", "a", 97.0),          # t1 -> train 97
        ("t2", "b", 45.0),          # t2 -> train 45
        ("t3", "a", 28.0), ("t3", "v1", 99.0),   # t3: 28 to train; the 99 is to VALID and must not count
        ("b", "t4", 66.0),          # reverse direction: train query, test target -> t4 = 66
        ("t2", "a", 80.0, 40.0, 100.0),  # low coverage (40 %): only counts when min_coverage <= 40
    ], {"tool": "diamond", "version": "9.9", "command": "diamond blastp ..."})
    r = leak_report(s, h)
    ids_t, mx = max_identity_to_fold(s, h)
    assert dict(zip(ids_t.tolist(), mx.tolist())) == {"t1": 97.0, "t2": 80.0, "t3": 28.0, "t4": 66.0}
    # with the 80 % hit (coverage 40) maxima are 97, 80, 28, 66
    assert r["histogram"] == {"<30": 1, "30-40": 0, "40-50": 0, "50-70": 1, "70-90": 1, "90-95": 0, ">=95": 1}
    assert r["fraction_at_or_above"] == {"30": 0.75, "40": 0.75, "50": 0.75, "70": 0.5, "90": 0.25, "95": 0.25}
    assert r["max_identity"] == 97.0 and r["n"] == 4 and r["n_with_hit"] == 4
    assert (r["hits_tool"], r["hits_version"]) == ("diamond", "9.9")
    assert r["pairs"]["valid_vs_train"]["max_identity"] == 0.0
    assert r["pairs"]["test_vs_valid"]["max_identity"] == 99.0
    r2 = leak_report(s, h, min_coverage=50.0)   # the coverage-40 hit disappears: t2 back to 45
    assert r2["histogram"]["40-50"] == 1 and r2["histogram"]["70-90"] == 0 and r2["fraction_at_or_above"]["50"] == 0.5
    assert s.leak_report is r2


def test_leak_report_no_hits_is_zero():
    s = Split(np.array(["a", "t"], dtype=object), np.array(["train", "test"], dtype=object))
    r = leak_report(s, hits([("x", "y", 99.0)]))
    assert r["max_identity"] == 0.0 and r["n_in_hits"] == 0 and r["histogram"]["<30"] == 1


# ---- time / species / fixed / term holdout ----------------------------------------------------------
def test_time_split():
    tg = pl.DataFrame({
        "protein": ["P1", "P2", "P3", "P3", "P6"],
        "aspect": ["F", "F", "F", "P", "C"],
        "knowledge": ["NK", "LK", "PK", "LK", "NK"],
    })
    t0 = ["P2", "P3", "P4", "P5"]
    s = time_split(tg, t0)
    assert sorted(s.ids("test").tolist()) == ["P1", "P2", "P3", "P6"]
    assert sorted(s.ids("train").tolist()) == ["P4", "P5"]
    assert s.meta["knowledge"] == {"F": {"NK": 1, "LK": 1, "PK": 1}, "P": {"LK": 1}, "C": {"NK": 1}}
    assert s.meta["test_knowledge"]["P3"] == {"F": "PK", "P": "LK"}
    assert s.meta["pk_proteins"] == ["P3"]
    nk = time_split(tg, t0, knowledge=["NK"])
    assert sorted(nk.ids("test").tolist()) == ["P1", "P6"]
    assert sorted(nk.ids("train").tolist()) == ["P2", "P3", "P4", "P5"]
    f = time_split(tg, t0, aspects=["P"])
    assert f.ids("test").tolist() == ["P3"]
    v = time_split(tg, [f"P{i}" for i in range(10, 30)], valid_fraction=0.25, seed=1)
    assert v.counts()["valid"] == 5
    with pytest.raises(ValueError):
        time_split(tg, t0, knowledge=["XX"])


def test_species_split_whole_taxa():
    taxa = [9606] * 40 + [10090] * 30 + [7227] * 20 + [559292] * 10
    ids = [f"P{i}" for i in range(100)]
    s = species_split(ids, taxa, test_taxa=[7227, 559292])
    assert s.counts() == {"test": 30, "train": 70}
    h = species_split(ids, taxa, holdout_fraction=0.3, seed=0)
    ta = np.asarray(taxa)
    for tx in set(taxa):  # a taxon is never split
        assert len(set(h.fold[ta == tx].tolist())) == 1
    assert h.counts().get("test", 0) <= 30
    # clade map: mouse and human together as "mammal"
    g = species_split(ids, taxa, test_taxa=[10090], taxon_groups={10090: "mammal", 9606: "mammal"})
    assert g.counts() == {"test": 70, "train": 30}
    m = species_split(ids, dict(zip(ids, taxa)), test_taxa=[9606])
    assert m.counts() == {"test": 40, "train": 60}
    with pytest.raises(ValueError):
        species_split(ids, taxa, test_taxa=[1])
    with pytest.raises(ValueError):
        species_split(ids, taxa)


def test_fixed_split_files_and_table(tmp_path):
    (tmp_path / "tr.txt").write_text("P1\nP2 extra\n\n# c\nP3\n")
    (tmp_path / "te.txt").write_text("P4\n")
    s = fixed_split(files={"train": tmp_path / "tr.txt", "test": tmp_path / "te.txt"})
    assert s.counts() == {"test": 1, "train": 3} and s.meta["method"] == "fixed"
    t = fixed_split(pl.DataFrame({"protein": ["a", "b"], "fold": ["train", "test"]}))
    assert t.ids("test").tolist() == ["b"]
    assert fixed_split({"a": "train"}).ids("train").tolist() == ["a"]
    (tmp_path / "bad.txt").write_text("P1\n")
    with pytest.raises(ValueError, match="P1"):
        fixed_split(files={"train": tmp_path / "tr.txt", "test": tmp_path / "bad.txt"})


def test_term_holdout_by_hand():
    terms = TermSpace("go:test:00000000", np.array(["T1", "T2", "T3", "T4"], dtype=object))
    # P1: T1 T2 | P2: T2 | P3: T3 T4 | P4: T4
    m = sp.csr_matrix(np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]], dtype=np.float32))
    lab = ProteinTermMatrix(np.array(["P1", "P2", "P3", "P4"], dtype=object), terms, m, kind="labels")
    r = term_holdout(lab, terms=["T2", "T4"])
    assert r.terms == ["T2", "T4"] and r.n_positive == {"T2": 2, "T4": 2}
    assert r.train.terms.terms.tolist() == ["T1", "T3"] and r.train.terms.ontology == terms.ontology
    assert r.train.matrix.toarray().tolist() == [[1, 0], [0, 0], [0, 1], [0, 0]]
    assert r.heldout.matrix.toarray().tolist() == [[1, 0], [1, 0], [0, 1], [0, 1]]
    d = term_holdout(lab, terms=["T2"], drop_proteins=True)   # P1 and P2 carry T2
    assert d.train.proteins.tolist() == ["P3", "P4"] and d.meta["n_proteins_dropped"] == 2
    a = term_holdout(lab, n=2, seed=0)
    assert a.terms == term_holdout(lab, n=2, seed=0).terms and len(a.terms) == 2
    with pytest.raises(ValueError):
        term_holdout(lab, n=5)
    with pytest.raises(KeyError):
        term_holdout(lab, terms=["T9"])


def test_registered():
    for name, fn in [("random", random_split), ("group", group_split), ("identity", identity_split),
                     ("time", time_split), ("species", species_split), ("fixed", fixed_split),
                     ("term_holdout", term_holdout), ("leak_report", leak_report),
                     ("identity_groups", identity_groups)]:
        assert resolve("split", name) is fn
