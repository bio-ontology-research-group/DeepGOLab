"""Tests for GeneMANIA and FastSinkSource recipes, I/O contracts and mathematical propagation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.optimize as sopt
import scipy.sparse as sp
import yaml
from deepgolab import fastsinksource, genemania

ROOT = Path(__file__).resolve().parents[2]
GENEMANIA_RECIPE = ROOT / "recipes/methods/genemania.yaml"
FASTSINKSOURCE_RECIPE = ROOT / "recipes/methods/fastsinksource.yaml"


def _assert_no_arrays_in_json_tree(obj: Any) -> None:
    """Ensure summary dicts returned by run() contain only plain JSON scalars, lists and dicts."""
    assert not isinstance(obj, (np.ndarray, sp.spmatrix, np.generic))
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert isinstance(k, str)
            _assert_no_arrays_in_json_tree(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_arrays_in_json_tree(item)
    else:
        assert obj is None or isinstance(obj, (bool, int, float, str))


def _bruteforce_genemania_weights(
    networks: list[np.ndarray],
    pos_idx: list[int],
    neg_idx: list[int],
    *,
    reg_scale: float = 0.0,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    """Independent pair-by-pair reference implementation of Mostafavi et al. (2008) Eq. (3)."""
    d = len(networks)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    total = float(n_pos + n_neg)
    t_pp = (n_neg / total) ** 2
    t_pn = -(n_pos * n_neg) / (total**2)

    rows_omega: list[list[float]] = []
    targets: list[float] = []
    pos_set = set(pos_idx)
    neg_set = set(neg_idx)
    n_nodes = networks[0].shape[0]

    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            if i in pos_set and j in pos_set:
                rows_omega.append([1.0, *[float(net[i, j]) for net in networks]])
                targets.append(t_pp)
            elif (i in pos_set and j in neg_set) or (i in neg_set and j in pos_set):
                rows_omega.append([1.0, *[float(net[i, j]) for net in networks]])
                targets.append(t_pn)

    omega = np.asarray(rows_omega, dtype=np.float64)
    t_vec = np.asarray(targets, dtype=np.float64)
    traces = np.array([float(np.sum(net * net)) for net in networks], dtype=np.float64)
    s_full = np.zeros(d + 1, dtype=np.float64)
    a_prior = np.zeros(d + 1, dtype=np.float64)
    if reg_scale > 0.0:
        s_full[1:] = reg_scale * traces
        a_prior[1:] = np.full(d, 1.0 / d) if prior is None else prior

    active = list(range(1, d + 1))
    while active:
        cols = [0, *active]
        om = omega[:, cols]
        s_mat = np.diag(s_full[cols])
        lhs = om.T @ om + s_mat
        rhs = om.T @ t_vec + s_mat @ a_prior[cols]
        try:
            sol = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        neg_cols = [c for idx_c, c in enumerate(active) if sol[idx_c + 1] < -1e-12]
        if not neg_cols:
            out = np.zeros(d, dtype=np.float64)
            for idx_c, c in enumerate(active):
                out[c - 1] = max(0.0, float(sol[idx_c + 1]))
            if out.sum() <= 1e-15:
                break
            return out / out.sum()
        active = [c for c in active if c not in neg_cols]
    return np.full(d, 1.0 / d, dtype=np.float64)


@pytest.mark.parametrize(
    "recipe_path,expected_method,defaults",
    [
        (GENEMANIA_RECIPE, "genemania", genemania.DEFAULT_PARAMS),
        (FASTSINKSOURCE_RECIPE, "fastsinksource", fastsinksource.DEFAULT_PARAMS),
    ],
)
def test_recipe_yaml_strict_top_keys_and_defaults(recipe_path: Path, expected_method: str, defaults: dict):
    raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    expected = {"method", "protocol", "params", "benchmark"}
    if expected_method == "genemania":
        expected.add("mips_split")
    assert set(raw) == expected
    assert raw["method"] == expected_method
    assert raw["protocol"] == "reference"
    assert raw["params"] == defaults


def test_genemania_hand_rational_path_and_star(tmp_path: Path):
    # 1. 4-node path p1 -- q1 -- q2 -- p2 without degree normalization:
    # (I + D - W) f = [1, 0, 0, -1]^T -> exact solution f = [4/7, 1/7, -1/7, -4/7]^T.
    root = tmp_path / "path_in"
    out = tmp_path / "path_out" / "mf"
    root.mkdir()
    out.mkdir(parents=True)

    np.savez_compressed(
        root / "mf.npz",
        nodes=np.array(["p1", "q1", "q2", "p2"], dtype=str),
        row=np.array([0, 1, 2], dtype=np.int64),
        col=np.array([1, 2, 3], dtype=np.int64),
        weight=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        train_ids=np.array(["p1", "p2"], dtype=str),
        test_ids=np.array(["q1", "q2"], dtype=str),
        terms=np.array(["GO:0000001"], dtype=str),
        train_labels=np.array([[1], [0]], dtype=np.int8),
    )

    cfg = dict(genemania.DEFAULT_PARAMS, normalize_networks=False, tol=1e-13)
    summary = genemania.run(root, out, "mf", cfg)
    _assert_no_arrays_in_json_tree(summary)
    json.dumps(summary, allow_nan=False)

    with np.load(out / "predictions.npz", allow_pickle=False) as preds:
        assert preds["ids"].tolist() == ["q1", "q2"]
        assert preds["terms"].tolist() == ["GO:0000001"]
        np.testing.assert_allclose(preds["discriminants"][:, 0], [1.0 / 7.0, -1.0 / 7.0], atol=1e-6)
        np.testing.assert_allclose(preds["scores"][:, 0], [4.0 / 7.0, 3.0 / 7.0], atol=1e-6)

    # 2. 5-node unbalanced star: center q1 linked to p1(+1), p2(-1), p3(-1), p4(-1).
    # Degree-normalized edge weights = 1/sqrt(4*1) = 1/2, prior k = (1 - 3)/(1 + 3) = -1/2.
    # Exact analytical solution: f(q1) = -1/2, unit score = 1/4, and sum_i f_i == 5 * (-1/2) = -2.5.
    star_adj = np.zeros((5, 5), dtype=np.float64)
    for leaf in range(1, 5):
        star_adj[0, leaf] = 1.0
        star_adj[leaf, 0] = 1.0
    w_norm = genemania.sanitize_network(star_adj, normalize=True)
    f_star, _, ok = genemania.propagate_labels(
        w_norm,
        np.array([1]),
        np.array([2, 3, 4]),
        tol=1e-13,
    )
    assert ok
    assert f_star[0] == pytest.approx(-0.5, abs=1e-11)
    assert f_star[1] == pytest.approx(0.5, abs=1e-11)
    np.testing.assert_allclose(f_star[2:], [-5.0 / 6.0, -5.0 / 6.0, -5.0 / 6.0], atol=1e-11)
    assert float(f_star.sum()) == pytest.approx(5.0 * (-0.5), abs=1e-11)


def test_genemania_matches_independent_quadratic_objective():
    # Verify CG solver minimizes Mostafavi et al. (2008) Eq. (1)-(2):
    # J(f) = sum_i (f_i - y_i)^2 + 0.5 * sum_{i,j} W_{ij} (f_i - f_j)^2.
    raw = np.array(
        [
            [0.0, 2.0, 0.5, 0.0, 0.0, 0.0],
            [2.0, 0.0, 1.2, 0.4, 0.0, 0.0],
            [0.5, 1.2, 0.0, 0.9, 0.3, 0.0],
            [0.0, 0.4, 0.9, 0.0, 1.5, 0.7],
            [0.0, 0.0, 0.3, 1.5, 0.0, 2.2],
            [0.0, 0.0, 0.0, 0.7, 2.2, 0.0],
        ],
        dtype=np.float64,
    )
    w = genemania.sanitize_network(raw, normalize=True)
    w_dense = w.toarray()
    pos = np.array([0, 2])
    neg = np.array([4, 5])
    y = np.array([1.0, 0.0, 1.0, 0.0, -1.0, -1.0], dtype=np.float64)  # n+ == n- == 2 -> k = 0

    f_cg, steps, ok = genemania.propagate_labels(w, pos, neg, solver="cg", tol=1e-12)
    f_direct, _, _ = genemania.propagate_labels(w, pos, neg, solver="direct")
    assert ok and steps >= 1

    # Independent dense reference system (I + D - W) f = y
    lap = np.diag(w_dense.sum(axis=1)) - w_dense
    f_ref = np.linalg.solve(np.eye(6) + lap, y)
    np.testing.assert_allclose(f_cg, f_ref, atol=1e-10)
    np.testing.assert_allclose(f_direct, f_ref, atol=1e-12)

    def energy(vec: np.ndarray) -> float:
        diff = vec[:, None] - vec[None, :]
        return float(np.sum((vec - y) ** 2) + 0.5 * np.sum(w_dense * (diff**2)))

    opt = sopt.minimize(energy, x0=np.zeros(6), method="BFGS", options={"gtol": 1e-10})
    np.testing.assert_allclose(f_cg, opt.x, atol=1e-7)
    rng = np.random.default_rng(7)
    for _ in range(10):
        delta = 1e-3 * rng.standard_normal(6)
        assert energy(f_cg) < energy(f_cg + delta)


def test_genemania_network_weights_match_bruteforce_pairs_and_drop_noise():
    # Three 6-node networks: net0 connects positives strongly, net1 connects different positives,
    # net2 connects positives exclusively to negatives (should be clamped to 0).
    a0 = np.zeros((6, 6), dtype=np.float64)
    a0[0, 1] = a0[1, 0] = 1.0
    a0[1, 2] = a0[2, 1] = 0.6
    a0[3, 4] = a0[4, 3] = 0.9  # (-, -) edge: must be ignored by GeneMANIA regression!

    a1 = np.zeros((6, 6), dtype=np.float64)
    a1[0, 2] = a1[2, 0] = 0.8
    a1[0, 3] = a1[3, 0] = 0.1

    a2 = np.zeros((6, 6), dtype=np.float64)
    a2[0, 3] = a2[3, 0] = 1.0
    a2[1, 4] = a2[4, 1] = 1.0

    nets = [genemania.sanitize_network(a, normalize=True) for a in (a0, a1, a2)]
    dense_nets = [n.toarray() for n in nets]
    pos_a, neg_a = [0, 1, 2], [3, 4]
    pos_b, neg_b = [0, 2], [3, 4, 5]

    for mode, reg in [("class_ols", 0.0), ("class_ridge", 0.5)]:
        w_got, eff = genemania.fit_network_weights(
            nets,
            [np.array(pos_a), np.array(pos_b)],
            [np.array(neg_a), np.array(neg_b)],
            mode=mode,
            reg_scale=reg,
        )
        assert eff == mode
        ref_a = _bruteforce_genemania_weights(dense_nets, pos_a, neg_a, reg_scale=reg)
        ref_b = _bruteforce_genemania_weights(dense_nets, pos_b, neg_b, reg_scale=reg)
        np.testing.assert_allclose(w_got[0], ref_a, atol=1e-12)
        np.testing.assert_allclose(w_got[1], ref_b, atol=1e-12)
        if mode == "class_ols":
            assert w_got[0, 2] == 0.0  # pure cross-class noise network eliminated
            assert w_got[0, 0] > 0.0 and w_got[0, 1] > 0.0

    # Verify (-, -) invariance: changing edge (3, 4) between two negative nodes does not alter weights.
    a0_alt = a0.copy()
    a0_alt[3, 4] = a0_alt[4, 3] = 0.0
    nets_same_norm = [sp.csr_matrix(a0), sp.csr_matrix(a1), sp.csr_matrix(a2)]
    nets_alt_norm = [sp.csr_matrix(a0_alt), sp.csr_matrix(a1), sp.csr_matrix(a2)]
    w1, _ = genemania.fit_network_weights(
        nets_same_norm, [np.array(pos_a)], [np.array(neg_a)], mode="class_ols"
    )
    w2, _ = genemania.fit_network_weights(
        nets_alt_norm, [np.array(pos_a)], [np.array(neg_a)], mode="class_ols"
    )
    np.testing.assert_allclose(w1, w2, atol=1e-13)

    # Also verify class_mean_prior (GeneMANIAEntry-2) and simultaneous (SW, Mostafavi & Morris 2010)
    ols_pair, _ = genemania.fit_network_weights(
        nets, [np.array(pos_a), np.array(pos_b)], [np.array(neg_a), np.array(neg_b)], mode="class_ols"
    )
    mean_prior = ols_pair.mean(axis=0)
    w_mp, eff_mp = genemania.fit_network_weights(
        nets,
        [np.array(pos_a), np.array(pos_b)],
        [np.array(neg_a), np.array(neg_b)],
        mode="class_mean_prior",
        reg_scale=0.5,
    )
    assert eff_mp == "class_mean_prior"
    ref_mp_a = _bruteforce_genemania_weights(dense_nets, pos_a, neg_a, reg_scale=0.5, prior=mean_prior)
    np.testing.assert_allclose(w_mp[0], ref_mp_a, atol=1e-12)

    w_sw, eff_sw = genemania.fit_network_weights(
        nets, [np.array(pos_a), np.array(pos_b)], [np.array(neg_a), np.array(neg_b)], mode="simultaneous"
    )
    assert eff_sw == "simultaneous"
    np.testing.assert_allclose(w_sw[0], w_sw[1], atol=1e-15)
    assert float(w_sw[0].sum()) == pytest.approx(1.0)


def test_genemania_run_uses_available_network_weights_and_evaluates(tmp_path: Path):
    root = tmp_path / "shared"
    out = tmp_path / "runs" / "bp"
    root.mkdir()
    out.mkdir(parents=True)

    # Shared multi-network file with pre-supplied network weights [0.75, 0.25]
    nodes = np.array(["t1", "t2", "t3", "q1", "q2"], dtype=str)
    np.savez_compressed(
        root / "networks.npz",
        nodes=nodes,
        row=np.array([0, 1, 0, 2], dtype=np.int64),
        col=np.array([3, 3, 4, 4], dtype=np.int64),
        weight=np.array([1.0, 1.0, 0.2, 1.0], dtype=np.float64),
        net_idx=np.array([0, 0, 1, 1], dtype=np.int64),
        network_names=np.array(["coexp", "ppi"], dtype=str),
        network_weights=np.array([3.0, 1.0], dtype=np.float64),
    )

    # Sparse CSR labels + out-of-network query q_missing
    csr_train = sp.csr_matrix(np.array([[1, 0], [1, 1], [0, 1]], dtype=np.float64))
    np.savez_compressed(
        root / "bp.npz",
        train_ids=np.array(["t1", "t2", "t3"], dtype=str),
        test_ids=np.array(["q1", "q2", "q_missing"], dtype=str),
        terms=np.array(["GO:0008150", "GO:0009987"], dtype=str),
        train_labels_data=csr_train.data,
        train_labels_indices=csr_train.indices,
        train_labels_indptr=csr_train.indptr,
        test_labels=np.array([[1, 0], [0, 1], [0, 0]], dtype=np.int8),
    )

    recipe = yaml.safe_load(GENEMANIA_RECIPE.read_text(encoding="utf-8"))
    summary = genemania.run(root, out, "bp", recipe["params"])
    _assert_no_arrays_in_json_tree(summary)
    assert summary["effective_weighting"] == "precomputed"
    assert summary["network_weights_summary"] == pytest.approx({"coexp": 0.75, "ppi": 0.25})
    assert summary["counts"]["test_in_network"] == 2
    assert summary["counts"]["test_not_in_network"] == 1
    assert summary["metrics"]["mean_term_roc_auc"] == pytest.approx(1.0)

    with np.load(out / "predictions.npz", allow_pickle=False) as preds:
        scores = preds["scores"]
        assert scores.shape == (3, 2)
        assert scores[0, 0] > scores[1, 0]
        # Out-of-network protein q_missing gets exact prior (k + 1)/2 = n+ / (n+ + n-) = 2/3
        np.testing.assert_allclose(scores[2], [2.0 / 3.0, 2.0 / 3.0], atol=1e-6)

    with np.load(out / "network_weights.npz", allow_pickle=False) as nw:
        np.testing.assert_allclose(nw["mean_weights"], [0.75, 0.25])


def test_fastsinksource_hand_rational_values_via_run(tmp_path: Path):
    # 4-node path p1 -- q1 -- q2 -- p2
    root = tmp_path / "fss_in"
    root.mkdir()
    np.savez_compressed(
        root / "mf.npz",
        nodes=np.array(["p1", "q1", "q2", "p2"], dtype=str),
        row=np.array([0, 1, 2], dtype=np.int64),
        col=np.array([1, 2, 3], dtype=np.int64),
        weight=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        train_ids=np.array(["p1", "p2"], dtype=str),
        test_ids=np.array(["q1", "q2", "q_outside"], dtype=str),
        terms=np.array(["GO:0003677"], dtype=str),
        train_labels=np.array([[1], [0]], dtype=np.int8),
        test_labels=np.array([[1], [0], [0]], dtype=np.int8),
    )

    # Case A: Classic SinkSource (alpha=1.0, lambda_sink=0.0, use_negatives=True)
    # Exact harmonic values: r(q1) = 2/3, r(q2) = 1/3, r(q_outside) = 0.
    out_ss = tmp_path / "out_ss" / "mf"
    out_ss.mkdir(parents=True)
    sum_ss = fastsinksource.run(
        root,
        out_ss,
        "mf",
        {"alpha": 1.0, "lambda_sink": 0.0, "use_negatives": True, "tol": 1e-11, "max_iters": 500},
    )
    _assert_no_arrays_in_json_tree(sum_ss)
    assert sum_ss["variant"] == "SinkSource"
    assert sum_ss["counts"]["test_not_in_network"] == 1
    assert sum_ss["metrics"]["mean_term_roc_auc"] == pytest.approx(1.0)
    with np.load(out_ss / "predictions.npz", allow_pickle=False) as preds:
        np.testing.assert_allclose(preds["scores"][:, 0], [2.0 / 3.0, 1.0 / 3.0, 0.0], atol=1e-6)

    # Case B: FastSinkSource+ (alpha=0.8, lambda_sink=1.0, use_negatives=False)
    # Exact rational solution: r(q1) = 268/925, r(q2) = 16/185, r(q_outside) = 0.
    out_fss = tmp_path / "out_fss" / "mf"
    out_fss.mkdir(parents=True)
    sum_fss = fastsinksource.run(
        root,
        out_fss,
        "mf",
        {"alpha": 0.8, "lambda_sink": 1.0, "use_negatives": False, "tol": 1e-11, "max_iters": 500},
    )
    _assert_no_arrays_in_json_tree(sum_fss)
    json.dumps(sum_fss, allow_nan=False)
    assert sum_fss["variant"] == "FastSinkSource+"
    assert sum_fss["convergence_summary"]["all_converged"] is True
    with np.load(out_fss / "predictions.npz", allow_pickle=False) as preds:
        np.testing.assert_allclose(preds["scores"][:, 0], [268.0 / 925.0, 16.0 / 185.0, 0.0], atol=1e-6)
        assert np.all(preds["upper_bounds"] >= preds["scores"])
    with np.load(out_fss / "convergence.npz", allow_pickle=False) as conv:
        assert conv["converged"].tolist() == [True]
        assert float(conv["max_upper_error"][0]) <= 1e-11


def test_fastsinksource_bounds_invariant_and_dirichlet_energy():
    # Build an irregular weighted graph and check:
    # 1. Every power iteration satisfies 0 <= L^(k-1) <= L^(k) <= r* <= U^(k) (Law, Kale & Murali, 2021).
    # 2. At alpha = 1, SinkSource+ minimizes Murali et al. (2011) Dirichlet + artificial-sink energy.
    adj = np.array(
        [
            [0.0, 1.5, 0.4, 0.0, 0.0, 0.0],
            [1.5, 0.0, 0.8, 1.1, 0.0, 0.0],
            [0.4, 0.8, 0.0, 0.6, 0.9, 0.0],
            [0.0, 1.1, 0.6, 0.0, 0.7, 1.3],
            [0.0, 0.0, 0.9, 0.7, 0.0, 0.5],
            [0.0, 0.0, 0.0, 1.3, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    w = sp.csr_matrix(adj)
    pos = np.array([0])
    unk = np.array([1, 2, 3, 4, 5])

    alpha = 0.85
    lam = 0.5
    # Independent exact linear solve: r_0* = (I - alpha P)^-1 f
    deg = adj.sum(axis=1) + lam
    p_full = adj / deg[:, None]
    p_sub = p_full[np.ix_(unk, unk)]
    inflow = alpha * p_full[np.ix_(unk, pos)].sum(axis=1)
    r_exact = np.linalg.solve(np.eye(unk.size) - alpha * p_sub, inflow)

    traced = fastsinksource.fastsinksource_single_term(
        w,
        pos,
        alpha=alpha,
        lambda_sink=lam,
        tol=1e-9,
        max_iters=200,
        trace_history=True,
    )
    assert traced.converged
    assert traced.history is not None and len(traced.history) > 3
    prev_low = np.zeros_like(r_exact)
    for low_k, up_k, err_k in traced.history:
        assert np.all(low_k >= prev_low - 1e-15)
        assert np.all(low_k <= r_exact + 1e-13)
        assert np.all(r_exact <= up_k + 1e-13)
        assert err_k >= 0.0
        prev_low = low_k
    np.testing.assert_allclose(traced.scores[unk], r_exact, atol=1e-9)

    # Independent Dirichlet energy minimization for SinkSource+ (alpha=1.0, lambda_sink=0.5):
    # E(r_unk) = 0.25 * sum_{u,v} W_{uv} (r_u - r_v)^2 + 0.5 * lambda * sum_{v in V^0} r_v^2
    ss_plus = fastsinksource.fastsinksource_single_term(
        w,
        pos,
        alpha=1.0,
        lambda_sink=lam,
        tol=1e-11,
        max_iters=400,
    )
    assert ss_plus.converged

    def dirichlet_energy(r_u: np.ndarray) -> float:
        r_full = np.zeros(6, dtype=np.float64)
        r_full[pos] = 1.0
        r_full[unk] = r_u
        diff = r_full[:, None] - r_full[None, :]
        return float(0.25 * np.sum(adj * (diff**2)) + 0.5 * lam * np.sum(r_u**2))

    opt = sopt.minimize(dirichlet_energy, x0=np.zeros(unk.size), method="BFGS", options={"gtol": 1e-10})
    np.testing.assert_allclose(ss_plus.scores[unk], opt.x, atol=1e-7)


def test_youngs_non_ancestral_negatives_and_tsv_loading(tmp_path: Path):
    # Term 0 is root, Term 1 and Term 2 are children of Term 0 (siblings of each other).
    # p1 annotated to {0, 1}; p2 annotated to {0, 2}; p3 unannotated; p4 shallowly annotated only to root {0}.
    binary = np.array([[1, 1, 0], [1, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.int8)
    ternary = fastsinksource.select_non_ancestral_negatives(binary, ancestors={1: [0], 2: [0]})
    # p4 has most-specific annotation at ancestor 0, so it stays 0 (uncertain) for children 1 and 2!
    expected = np.array([[1, 1, -1], [1, -1, 1], [0, 0, 0], [1, 0, 0]], dtype=np.int8)
    np.testing.assert_array_equal(ternary, expected)

    # Also test TSV network input + recipe defaults for fastsinksource.run()
    root = tmp_path / "tsv_in"
    out = tmp_path / "tsv_out" / "cc"
    root.mkdir()
    out.mkdir(parents=True)
    (root / "network.tsv").write_text(
        "source\ttarget\tweight\np1\tq1\t0.9\np2\tq2\t0.9\nq1\tq2\t0.1\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        root / "cc.npz",
        train_ids=np.array(["p1", "p2", "p3", "p4"], dtype=str),
        test_ids=np.array(["q1", "q2"], dtype=str),
        terms=np.array(["GO:0005575", "GO:0005634", "GO:0005737"], dtype=str),
        train_labels=ternary,
    )

    recipe = yaml.safe_load(FASTSINKSOURCE_RECIPE.read_text(encoding="utf-8"))
    cfg = dict(recipe["params"], use_negatives=True)
    summary = fastsinksource.run(root, out, "cc", cfg)
    assert summary["counts"]["explicit_negative_annotations_in_network"] == 2
    with np.load(out / "predictions.npz", allow_pickle=False) as preds:
        # q1 linked to p1 (positive for term 1, negative for term 2) -> higher on term 1 than term 2
        assert preds["scores"][0, 1] > preds["scores"][0, 2]
        assert preds["scores"][1, 2] > preds["scores"][1, 1]


def test_protfunc_no_train_guard_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "guard_in"
    root.mkdir()
    np.savez_compressed(
        root / "mf.npz",
        nodes=np.array(["p1", "q1"], dtype=str),
        adjacency=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64),
        train_ids=np.array(["p1"], dtype=str),
        test_ids=np.array(["q1"], dtype=str),
        terms=np.array(["GO:0003674"], dtype=str),
        train_labels=np.array([[1]], dtype=np.int8),
    )

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    for mod, name in [(genemania, "gm"), (fastsinksource, "fss")]:
        dest = tmp_path / name / "mf"
        dest.mkdir(parents=True)
        with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
            mod.run(root, dest, "mf", {})
        assert not (dest / "predictions.npz").exists()

    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    with pytest.raises(ValueError, match="Unknown GeneMANIA"):
        genemania.run(root, tmp_path / "gm" / "mf", "mf", {"bad_param": 1})
    with pytest.raises(ValueError, match="Positive-only SinkSource\\+"):
        fastsinksource.run(
            root,
            tmp_path / "fss" / "mf",
            "mf",
            {"alpha": 1.0, "lambda_sink": 0.0, "use_negatives": False},
        )


@pytest.mark.parametrize(
    "doc_path",
    [
        ROOT / "docs/reproductions/genemania.md",
        ROOT / "docs/reproductions/fastsinksource.md",
    ],
)
def test_markdown_python_examples_are_runnable(doc_path: Path):
    text = doc_path.read_text(encoding="utf-8")
    blocks = []
    in_py = False
    cur: list[str] = []
    for line in text.splitlines():
        if line.strip() == "```python":
            in_py = True
            cur = []
        elif in_py and line.strip() == "```":
            in_py = False
            blocks.append("\n".join(cur))
        elif in_py:
            cur.append(line)
    assert blocks, f"Expected a runnable ```python block in {doc_path}"
    for code in blocks:
        ns: dict[str, Any] = {}
        exec(compile(code, str(doc_path), "exec"), ns)
