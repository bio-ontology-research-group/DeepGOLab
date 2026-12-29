"""Deterministic unit and end-to-end tests for GOLabeler (You 2018) and NetGO 1.0 (You 2019)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from deepgolab import golabeler, netgo
from deepgolab.types import ProteinTermMatrix

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLABELER_RECIPE = REPO_ROOT / "recipes/methods/golabeler.yaml"
NETGO_RECIPE = REPO_ROOT / "recipes/methods/netgo.yaml"


def test_recipe_yaml_contracts() -> None:
    for path, expected_method, resolver in (
        (GOLABELER_RECIPE, "golabeler", golabeler.resolve_config),
        (NETGO_RECIPE, "netgo", netgo.resolve_netgo_config),
    ):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
        assert raw["method"] == expected_method
        assert raw["protocol"] == "reference"
        assert isinstance(raw["params"], dict)
        cfg = resolver(raw["params"])
        assert cfg["candidate_top_k"] == 30
        assert cfg["ltr_max_depth"] == 4
        assert cfg["blast_max_evalue"] == pytest.approx(0.001)
        assert cfg["top_k_predictions"] == 100

    go_cfg = yaml.safe_load(GOLABELER_RECIPE.read_text(encoding="utf-8"))["params"]
    net_cfg = yaml.safe_load(NETGO_RECIPE.read_text(encoding="utf-8"))["params"]
    assert tuple(go_cfg["components"]) == golabeler.GOLABELER_COMPONENTS
    assert tuple(net_cfg["components"]) == netgo.NETGO_COMPONENTS
    assert net_cfg["exclude_textmining"] is True
    assert "textmining" not in net_cfg["string_channels"]


def test_naive_blast_knn_and_kmer_exact_numerical_values() -> None:
    # 4 training proteins x 4 GO terms
    train_ids = ["T0", "T1", "T2", "T3"]
    y_train = sp.csr_matrix(
        [
            [1, 1, 0, 1],
            [1, 1, 0, 0],
            [1, 1, 1, 0],
            [1, 0, 0, 1],
        ],
        dtype=np.float32,
    )

    # 1. Naive exact frequencies: N_{G_i} / 4 = [1.0, 0.75, 0.25, 0.5]
    naive = golabeler.NaiveComponent().fit(y_train)
    naive_pred = naive.predict(2).toarray()
    expected_naive = np.array([[1.0, 0.75, 0.25, 0.5], [1.0, 0.75, 0.25, 0.5]], dtype=np.float32)
    np.testing.assert_allclose(naive_pred, expected_naive, rtol=0, atol=1e-7)

    # 2. BLAST-KNN exact weighted vote:
    # Q0 hits:
    #   - T0 duplicate HSPs (40.0 and 60.0 at e=1e-5) -> deduplicated max = 60.0
    #   - T2 (20.0 at e=1e-3, on boundary <= 1e-3) -> kept = 20.0
    #   - T3 (100.0 at e=5e-3 > 1e-3) -> dropped by e-value
    #   - Q0 self-hit (200.0 at e=0.0) -> dropped as self-hit
    #   - UNK non-training protein (80.0 at e=1e-6) -> ignored
    # Remaining for Q0: T0 (60, labels [1,1,0,1]) and T2 (20, labels [1,1,1,0]), denom = 80:
    #   term 0: (60 + 20)/80 = 1.0
    #   term 1: (60 + 20)/80 = 1.0
    #   term 2: 20/80 = 0.25
    #   term 3: 60/80 = 0.75
    # Q1 has no passing hits -> [0, 0, 0, 0]
    hits = golabeler.AlignmentHits(
        query=["Q0", "Q0", "Q0", "Q0", "Q0", "Q0", "Q1"],
        target=["T0", "T0", "T2", "T3", "Q0", "UNK", "T1"],
        bitscore=[40.0, 60.0, 20.0, 100.0, 200.0, 80.0, 50.0],
        evalue=[1e-4, 1e-5, 1e-3, 5e-3, 0.0, 1e-6, 2e-3],
    )
    bknn = golabeler.BlastKNNComponent(max_evalue=1e-3).fit(train_ids, y_train)
    b_scores, b_stats = bknn.predict(["Q0", "Q1"], hits)
    np.testing.assert_allclose(
        b_scores.toarray(),
        np.array([[1.0, 1.0, 0.25, 0.75], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        rtol=0,
        atol=1e-7,
    )
    assert b_stats == {
        "total_hits": 7,
        "dropped_evalue": 2,
        "dropped_self": 1,
        "ignored_non_training_target": 1,
        "queries_with_hits": 1,
        "queries_without_hits": 1,
    }

    # 3. 3-mer frequencies for "AAACAAA":
    # Windows: AAA (0), AAC (1), ACA (20), CAA (400), AAA (0) -> 5 valid windows
    kmers = golabeler.extract_kmer_frequencies(["AAACAAA", "AXA"], k=3)
    assert kmers.shape == (2, 8000)
    row0 = kmers.getrow(0)
    assert row0.indices.tolist() == [0, 1, 20, 400]
    np.testing.assert_allclose(row0.data, np.array([0.4, 0.2, 0.2, 0.2], dtype=np.float32), atol=1e-7)
    assert kmers.getrow(1).nnz == 0  # ambiguous residue X breaks the single 3-mer window


def test_string_network_noisy_or_and_textmining_exclusion_exact_values() -> None:
    # Edge (A, B) has experimental=600 (0.6), coexpression=500 (0.5), and textmining=990 (0.99).
    # Excluding textmining gives noisy-OR = 1 - (1 - 0.6)*(1 - 0.5) = 0.80.
    # Edge (B, C) has database=250 (0.25) and fusion=200 (0.20) -> 1 - 0.75*0.80 = 0.40.
    # Self-loop (A, A) must be stripped.
    nodes, adj, info = netgo.combine_string_networks(
        sources=["A", "B", "A"],
        targets=["B", "C", "A"],
        channel_weights={
            "experimental": [600.0, 0.0, 900.0],
            "coexpression": [500.0, 0.0, 0.0],
            "database": [0.0, 250.0, 0.0],
            "fusion": [0.0, 200.0, 0.0],
            "textmining": [990.0, 950.0, 990.0],
        },
        exclude_textmining=True,
        score_scale="auto",
    )
    assert nodes.tolist() == ["A", "B", "C"]
    assert info["score_scale"] == 1000.0
    assert info["channels_excluded"] == ["textmining"]
    assert info["undirected_edges"] == 2
    expected_adj = np.array(
        [
            [0.0, 0.8, 0.0],
            [0.8, 0.0, 0.4],
            [0.0, 0.4, 0.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(adj.toarray(), expected_adj, rtol=0, atol=1e-6)

    with pytest.raises(ValueError, match="textmining"):
        netgo.resolve_netgo_config({"string_channels": ["experimental", "textmining"]})


def test_net_knn_stri_homo_noho_exact_numerical_values() -> None:
    # Network nodes PV = ["Q_stri", "T1", "T2", "U1"]
    # Training set D = ["T1", "T2"] with 3 GO terms:
    #   T1: [1, 1, 0]
    #   T2: [1, 0, 1]
    # U1 is in STRING PV but NOT in training set D (unannotated neighbor).
    # Edges:
    #   Q_stri -- T1 (0.6), Q_stri -- T2 (0.2), Q_stri -- U1 (0.2) -> degree(Q_stri) = 1.0
    #   U1 -- T1 (0.3), U1 -- T2 (0.5) (+ U1 -- Q_stri (0.2))      -> degree(U1) = 1.0
    nodes = ["Q_stri", "T1", "T2", "U1"]
    w = sp.csr_matrix(
        [
            [0.0, 0.6, 0.2, 0.2],
            [0.6, 0.0, 0.0, 0.3],
            [0.2, 0.0, 0.0, 0.5],
            [0.2, 0.3, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    y_train = sp.csr_matrix([[1, 1, 0], [1, 0, 1]], dtype=np.float32)

    # Homology hits to STRING:
    # Q_homo is absent from PV; hits T1 with bitscore=200 but evalue=0.05 (> 1e-3, rejected),
    # and hits U1 with bitscore=90, evalue=1e-5 (accepted -> mapped to U1).
    # Q_noho is absent from PV; only hit has evalue=0.02 (> 1e-3) -> NOHO.
    s_hits = golabeler.AlignmentHits(
        query=["Q_homo", "Q_homo", "Q_noho"],
        target=["T1", "U1", "T2"],
        bitscore=[200.0, 90.0, 75.0],
        evalue=[0.05, 1e-5, 0.02],
    )

    # Published Eq. (1): denominator sums over all neighbors in PV (only_training_neighbours=False)
    # Q_stri -> node Q_stri (deg 1.0): num = 0.6*[1,1,0] + 0.2*[1,0,1] = [0.8, 0.6, 0.2]
    # Q_homo -> node U1 (deg 1.0):     num = 0.3*[1,1,0] + 0.5*[1,0,1] = [0.8, 0.3, 0.5]
    # Q_noho -> unmapped:              [0.0, 0.0, 0.0]
    nk_eq1 = netgo.NetKNNComponent(homology_max_evalue=1e-3, only_training_neighbours=False).fit(
        ["T1", "T2"], y_train, nodes, w
    )
    scores_eq1, diag_eq1 = nk_eq1.predict(["Q_stri", "Q_homo", "Q_noho"], s_hits)
    np.testing.assert_allclose(
        scores_eq1.toarray(),
        np.array([[0.8, 0.6, 0.2], [0.8, 0.3, 0.5], [0.0, 0.0, 0.0]], dtype=np.float32),
        rtol=0,
        atol=1e-6,
    )
    assert diag_eq1["stri_count"] == 1
    assert diag_eq1["homo_count"] == 1
    assert diag_eq1["noho_count"] == 1
    assert diag_eq1["mean_weighted_degree"] == pytest.approx(1.0)

    # Training-neighbors-only normalization variant:
    # Q_stri training neighbor sum = 0.6 + 0.2 = 0.8 -> [0.8/0.8, 0.6/0.8, 0.2/0.8] = [1.0, 0.75, 0.25]
    # Q_homo (via U1) training neighbor sum = 0.3 + 0.5 = 0.8 -> [1.0, 0.375, 0.625]
    nk_tr = netgo.NetKNNComponent(homology_max_evalue=1e-3, only_training_neighbours=True).fit(
        ["T1", "T2"], y_train, nodes, w
    )
    scores_tr, _ = nk_tr.predict(["Q_stri", "Q_homo", "Q_noho"], s_hits)
    np.testing.assert_allclose(
        scores_tr.toarray(),
        np.array([[1.0, 0.75, 0.25], [1.0, 0.375, 0.625], [0.0, 0.0, 0.0]], dtype=np.float32),
        rtol=0,
        atol=1e-6,
    )


def test_candidate_union_preserves_non_top_k_component_features() -> None:
    # 1 protein, 5 terms, 3 components, top_k=2:
    # Comp 0 scores: [0.90, 0.80, 0.10, 0.15, 0.05] -> top-2 = {0, 1}
    # Comp 1 scores: [0.05, 0.70, 0.00, 0.95, 0.00] -> top-2 = {3, 1}
    # Comp 2 scores: [0.00, 0.00, 0.00, 0.00, 0.00] -> abstains (0 terms nominated)
    # Candidate union must be sorted {0, 1, 3}, and term 3 must STILL carry Comp 0's 0.15!
    c0 = np.array([[0.90, 0.80, 0.10, 0.15, 0.05]], dtype=np.float32)
    c1 = np.array([[0.05, 0.70, 0.00, 0.95, 0.00]], dtype=np.float32)
    c2 = np.zeros((1, 5), dtype=np.float32)

    cands = golabeler.generate_candidates([c0, c1, c2], ["c0", "c1", "c2"], top_k=2)
    assert cands.group_sizes.tolist() == [3]
    assert cands.query_indices.tolist() == [0, 0, 0]
    assert cands.term_indices.tolist() == [0, 1, 3]
    expected_features = np.array(
        [
            [0.90, 0.05, 0.00],  # term 0
            [0.80, 0.70, 0.00],  # term 1
            [0.15, 0.95, 0.00],  # term 3 (Comp 0's 0.15 preserved!)
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(cands.features, expected_features, rtol=0, atol=1e-7)


def test_dag_propagation_and_top_k_ancestor_consistency() -> None:
    terms = ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"]
    # Diamond DAG: GO:0000004 -> GO:0000002 & GO:0000003 -> GO:0000001 (root)
    edges = [
        ("GO:0000002", "GO:0000001"),
        ("GO:0000003", "GO:0000001"),
        ("GO:0000004", "GO:0000002"),
        ("GO:0000004", "GO:0000003"),
    ]
    dag = golabeler.TermDAG(terms, edges)
    assert dag.depth.tolist() == [0, 1, 1, 2]

    # Propagate leaf score 0.85 while GO:0000002 already had 0.92
    raw = sp.csr_matrix([[0.10, 0.92, 0.20, 0.85]], dtype=np.float32)
    prop = dag.propagate_max(raw)
    np.testing.assert_allclose(prop.toarray(), [[0.92, 0.92, 0.85, 0.85]], rtol=0, atol=1e-7)

    # Top-3 truncation on [0.92, 0.92, 0.85, 0.85] must keep GO:1, GO:2, GO:3 (depth 1) over GO:4 (depth 2)
    top3 = golabeler.top_k_predictions_per_protein(prop, k=3, term_depths=dag.depth)
    np.testing.assert_allclose(top3.toarray(), [[0.92, 0.92, 0.85, 0.0]], rtol=0, atol=1e-7)

    with pytest.raises(ValueError, match="Cycle"):
        golabeler.TermDAG(["A", "B"], [("A", "B"), ("B", "A")])


def test_temporal_split_rejects_id_overlap_and_timestamp_leakage() -> None:
    y2 = np.array([[1, 0], [0, 1]], dtype=np.float32)
    with pytest.raises(ValueError, match="Data leakage"):
        golabeler.validate_temporal_split(
            train_ids=["P1", "P2"],
            train_labels=y2,
            ltr1_ids=["P2", "P3"],
            ltr1_labels=y2,
            test_ids=["P4", "P5"],
            terms=["GO:1", "GO:2"],
        )

    with pytest.raises(ValueError, match="Temporal split leakage"):
        golabeler.validate_temporal_split(
            train_ids=["P1", "P2"],
            train_labels=y2,
            ltr1_ids=["P3", "P4"],
            ltr1_labels=y2,
            test_ids=["P5", "P6"],
            terms=["GO:1", "GO:2"],
            train_timestamps=np.array(["2014-06", "2015-03"]),
            ltr1_timestamps=np.array(["2015-02", "2015-11"]),
            test_timestamps=np.array(["2016-01", "2016-08"]),
        )


@pytest.mark.parametrize("noise", [0.0, 0.02])
def test_ltr_beats_averaging_when_multiple_components_are_noisy(noise: float) -> None:
    # Construct 12 LTR proteins and 8 test proteins over 6 GO terms with 5 components:
    # Component 3 ("informative") cleanly separates true terms (0.85) from false terms (0.08),
    # while the other 4 components assign anti-correlated / high false-positive decoy scores (0.90)
    # on wrong terms so uniform averaging, consensus, and one-vote fail, whereas the pairwise ranker learns
    # to trust Component 3.
    rng = np.random.default_rng(12345)
    n_ltr, n_test, n_terms = 12, 8, 6

    y_ltr = np.zeros((n_ltr, n_terms), dtype=np.float32)
    y_test = np.zeros((n_test, n_terms), dtype=np.float32)
    for i in range(n_ltr):
        y_ltr[i, i % n_terms] = 1.0
        y_ltr[i, (i + 1) % n_terms] = 1.0
    for i in range(n_test):
        y_test[i, (2 * i) % n_terms] = 1.0
        y_test[i, (2 * i + 1) % n_terms] = 1.0

    def make_views(y: np.ndarray) -> list[np.ndarray]:
        good = np.where(y > 0, 0.85, 0.08) + rng.uniform(-noise, noise, size=y.shape)
        # 4 decoy components place high confidence on shifted negative terms
        decoys = []
        for shift in (2, 3, 4, 5):
            shifted = np.roll(y, shift=shift, axis=1)
            d = np.where(shifted > 0, 0.92, 0.15) + rng.uniform(-0.02, 0.02, size=y.shape)
            decoys.append(np.clip(d, 0.01, 0.99).astype(np.float32))
        return [decoys[0], decoys[1], decoys[2], np.clip(good, 0.01, 0.99).astype(np.float32), decoys[3]]

    ltr_views = make_views(y_ltr)
    test_views = make_views(y_test)
    names = ["c0", "c1", "c2", "informative", "c4"]

    ltr_cands = golabeler.generate_candidates(ltr_views, names, top_k=6)
    ranker = golabeler.PairwiseRanker(
        max_depth=4,
        n_estimators=40,
        learning_rate=0.15,
        seed=42,
    ).fit(ltr_cands, sp.csr_matrix(y_ltr))

    test_cands = golabeler.generate_candidates(test_views, names, top_k=6)
    ltr_pred, _, _ = ranker.predict_matrix(test_cands, n_test, n_terms)
    avg_pred = golabeler.combine_weighted_voting(test_views)
    one_vote_pred = golabeler.combine_one_vote(test_views)
    consensus_pred = golabeler.combine_consensus(test_views)

    ltr_aupr = golabeler.pair_sorted_aupr(ltr_pred, y_test)
    avg_aupr = golabeler.pair_sorted_aupr(avg_pred, y_test)
    ov_aupr = golabeler.pair_sorted_aupr(one_vote_pred, y_test)
    con_aupr = golabeler.pair_sorted_aupr(consensus_pred, y_test)

    assert ranker.feature_importances[3] > 0.80
    if noise == 0:
        assert ltr_aupr == pytest.approx(1.0, abs=1e-6)
    else:
        # A new positive may fall just below the lowest training positive in a histogram split.
        assert ltr_aupr > 0.90
    assert avg_aupr < 0.40
    assert ov_aupr < 0.40
    assert con_aupr < 0.40


def _build_deterministic_fixture(
    root: Path,
    *,
    difficult_test: bool = False,
    with_network: bool = False,
) -> dict[str, list[str]]:
    """Build a small deterministic multi-modal GO benchmark directory using pickle-free NPZ files.

    GO DAG (6 terms):
      GO:0000001 (aspect root)
        ├── GO:0000010 (family A parent) ── GO:0000011 (family A leaf)
        │                               └── GO:0000012 (family A specific leaf)
        └── GO:0000020 (family B parent) ── GO:0000021 (family B leaf)
    """
    terms = [
        "GO:0000001",
        "GO:0000010",
        "GO:0000011",
        "GO:0000012",
        "GO:0000020",
        "GO:0000021",
    ]
    np.savez_compressed(
        root / "ontology_edges.npz",
        child_terms=np.array(
            ["GO:0000010", "GO:0000011", "GO:0000012", "GO:0000020", "GO:0000021"], dtype=str
        ),
        parent_terms=np.array(
            ["GO:0000001", "GO:0000010", "GO:0000010", "GO:0000001", "GO:0000020"], dtype=str
        ),
        ontology_id=np.asarray("go:2018-06-01:fixture"),
    )

    train_ids = [f"TR_A{i}" for i in range(5)] + [f"TR_B{i}" for i in range(5)]
    ltr1_ids = [f"L1_A{i}" for i in range(4)] + [f"L1_B{i}" for i in range(4)]
    ltr2_ids = ["L2_A0", "L2_B0"]
    test_ids = ["TE_A0", "TE_A1", "TE_B0", "TE_B1"]

    def make_leaf_labels(ids: list[str]) -> np.ndarray:
        # Provide only leaf annotations to verify true-path ancestor propagation up to GO:0000001!
        y = np.zeros((len(ids), len(terms)), dtype=np.float32)
        for idx, pid in enumerate(ids):
            if "_A" in pid:
                y[idx, 2] = 1.0  # GO:0000011 -> propagates to GO:0000010, GO:0000001
                if idx % 2 == 0:
                    y[idx, 3] = 1.0  # GO:0000012
            else:
                y[idx, 5] = 1.0  # GO:0000021 -> propagates to GO:0000020, GO:0000001
        return y

    golabeler.save_dataset_npz(
        root / "dataset.npz",
        train_ids=train_ids,
        train_labels=make_leaf_labels(train_ids),
        ltr1_ids=ltr1_ids,
        ltr1_labels=make_leaf_labels(ltr1_ids),
        ltr2_ids=ltr2_ids,
        ltr2_labels=make_leaf_labels(ltr2_ids),
        test_ids=test_ids,
        test_labels=make_leaf_labels(test_ids),
        terms=terms,
        train_timestamps=["2014-01"] * len(train_ids),
        ltr1_timestamps=["2015-04"] * len(ltr1_ids),
        ltr2_timestamps=["2015-09"] * len(ltr2_ids),
        test_timestamps=["2016-06"] * len(test_ids),
    )

    all_ids = train_ids + ltr1_ids + ltr2_ids + test_ids
    seq_a = "MKKWQHCAWQHCAWQHCAVVVLLLAAAGGSTTT"
    seq_b = "MDDRCNFTDRCNFTDRCNFTEEEDDDKKKRRRP"
    seq_ambig = "MGGGGGGGGSSSSSSSSAAAAAAAATTTTTTTT"

    sequences: list[str] = []
    ipr_features: list[list[float]] = []
    profet_features: list[list[float]] = []
    # When difficult_test=True, half of LTR proteins (indices 2, 3) and all test proteins are
    # homology-free ("difficult"), mirroring CAFA time-delayed splits where LTR contains low-identity
    # proteins that teach the ranker to rely on Net-KNN when sequence homology abstains.
    difficult_ids = set(test_ids + ["L1_A2", "L1_A3", "L1_B2", "L1_B3"]) if difficult_test else set()
    for pid in all_ids:
        if pid in difficult_ids:
            sequences.append(seq_ambig)
            ipr_features.append([0.0, 0.0, 0.0, 0.0])
            profet_features.append([0.0, 0.0, 0.5])
        elif "_A" in pid:
            sequences.append(seq_a + ("A" if pid.endswith("0") else "V"))
            ipr_features.append([1.0, 1.0 if pid.endswith(("0", "2", "4")) else 0.0, 0.0, 0.0])
            profet_features.append([1.2, -0.8, 0.3])
        else:
            sequences.append(seq_b + ("K" if pid.endswith("0") else "R"))
            ipr_features.append([0.0, 0.0, 1.0, 1.0])
            profet_features.append([-1.1, 0.9, 0.7])

    np.savez_compressed(
        root / "sequences.npz",
        ids=np.asarray(all_ids, dtype=str),
        sequences=np.asarray(sequences, dtype=str),
    )
    np.savez_compressed(
        root / "interpro.npz",
        ids=np.asarray(all_ids, dtype=str),
        **golabeler.csr_to_npz_dict(np.asarray(ipr_features, dtype=np.float32), "features"),
    )
    np.savez_compressed(
        root / "profet.npz",
        ids=np.asarray(all_ids, dtype=str),
        features=np.asarray(profet_features, dtype=np.float32),
    )

    # BLAST hits from non-difficult LTR/Test proteins to Train
    q_hits, t_hits, b_hits, e_hits = [], [], [], []
    query_pool = [q for q in (ltr1_ids + ltr2_ids + test_ids) if q not in difficult_ids]
    for qid in query_pool:
        if "_A" in qid:
            for tid, bs in (("TR_A0", 140.0), ("TR_A2", 110.0)):
                q_hits.append(qid)
                t_hits.append(tid)
                b_hits.append(bs)
                e_hits.append(1e-12)
        else:
            for tid, bs in (("TR_B0", 145.0), ("TR_B1", 115.0)):
                q_hits.append(qid)
                t_hits.append(tid)
                b_hits.append(bs)
                e_hits.append(1e-12)
    np.savez_compressed(
        root / "blast_hits.npz",
        query=np.asarray(q_hits, dtype=str),
        target=np.asarray(t_hits, dtype=str),
        bitscore=np.asarray(b_hits, dtype=np.float32),
        evalue=np.asarray(e_hits, dtype=np.float32),
    )

    if with_network:
        # Build multi-channel STRING network connecting family A proteins together (+ unannotated HUB_A
        # and HUB_B nodes for HOMO transfer!) and family B proteins together, plus noisy textmining
        # cross-family edges that MUST be ignored when exclude_textmining=True!
        sources, targets = [], []
        exp_ch, coexp_ch, db_ch, tm_ch = [], [], [], []

        def add_edge(u: str, v: str, exp: float, coexp: float, db: float, tm: float = 0.0) -> None:
            sources.append(u)
            targets.append(v)
            exp_ch.append(exp)
            coexp_ch.append(coexp)
            db_ch.append(db)
            tm_ch.append(tm)

        # Intra-family A STRING links (including LTR proteins, TE_A0 as STRI, and unannotated HUB_A)
        for node_a in [*train_ids[:5], *ltr1_ids[:4], "L2_A0", "TE_A0", "HUB_A"]:
            for tr_a in ("TR_A0", "TR_A1", "TR_A2"):
                if node_a != tr_a:
                    add_edge(node_a, tr_a, 700.0, 500.0, 400.0, 100.0)
        # Intra-family B STRING links (including LTR proteins, TE_B0 as STRI, and unannotated HUB_B)
        for node_b in [*train_ids[5:], *ltr1_ids[4:], "L2_B0", "TE_B0", "HUB_B"]:
            for tr_b in ("TR_B0", "TR_B1", "TR_B2"):
                if node_b != tr_b:
                    add_edge(node_b, tr_b, 750.0, 450.0, 350.0, 100.0)
        # Cross-family decoy edges present ONLY in textmining (must be excluded -> 0 weight!)
        add_edge("TE_A0", "TR_B0", 0.0, 0.0, 0.0, 990.0)
        add_edge("TE_B0", "TR_A0", 0.0, 0.0, 0.0, 990.0)

        netgo.save_string_network_npz(
            root / "string_network.npz",
            sources=sources,
            targets=targets,
            channels={
                "experimental": exp_ch,
                "coexpression": coexp_ch,
                "database": db_ch,
                "textmining": tm_ch,
            },
        )
        # TE_A1 and TE_B1 are NOT in STRING: TE_A1 maps to HUB_A via HOMO (e=1e-6),
        # while TE_B1 maps to HUB_B via HOMO (e=2e-5).
        np.savez_compressed(
            root / "string_hits.npz",
            query=np.array(["TE_A1", "TE_B1"], dtype=str),
            target=np.array(["HUB_A", "HUB_B"], dtype=str),
            bitscore=np.array([95.0, 92.0], dtype=np.float32),
            evalue=np.array([1e-6, 2e-5], dtype=np.float32),
        )

    return {"train": train_ids, "ltr1": ltr1_ids, "ltr2": ltr2_ids, "test": test_ids, "terms": terms}


def test_golabeler_run_end_to_end_and_no_train_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "inputs"
    out = tmp_path / "out/mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)
    _build_deterministic_fixture(root)

    params = yaml.safe_load(GOLABELER_RECIPE.read_text(encoding="utf-8"))["params"]
    summary = golabeler.run(root, out, "mf", params)

    # Summary must be strictly JSON-serializable with no NaNs or matrices
    serialized = json.dumps(summary, allow_nan=False)
    assert json.loads(serialized)["method"] == "golabeler"
    saved = json.loads((out / "ranker_model.json").read_text())
    assert saved["learner"]["objective"]["name"] == "rank:pairwise"
    assert summary["counts"] == {
        "train_proteins": 10,
        "ltr_proteins": 10,
        "ltr1_proteins": 8,
        "ltr2_proteins": 2,
        "test_proteins": 4,
        "active_terms": 6,
        "dag_edges": 5,
        "ltr_candidate_pairs": 60,
        "ltr_positive_pairs": 33,
        "test_candidate_pairs": 24,
        "predicted_nonzero_pairs": 24,
    }
    assert summary["split_checks"] == {
        "disjoint_partitions": True,
        "timestamps_verified": True,
        "use_ltr2": True,
    }
    assert summary["evaluation"]["fmax"] == pytest.approx(1.0, abs=1e-6)
    assert summary["evaluation"]["pair_aupr"] == pytest.approx(1.0, abs=1e-6)

    # Every NPZ output must load with allow_pickle=False
    for npz_name in ("predictions.npz", "candidates.npz", "components_state.npz"):
        with np.load(out / npz_name, allow_pickle=False) as z:
            assert len(z.files) > 0

    ptm = ProteinTermMatrix.load(out / "predictions")
    pred_dense = ptm.matrix.toarray()
    assert ptm.proteins.tolist() == ["TE_A0", "TE_A1", "TE_B0", "TE_B1"]
    assert np.all((pred_dense > 0.0) & (pred_dense < 1.0))

    # True-path inequality: parent score >= child score for every test protein and DAG edge
    assert np.all(pred_dense[:, 0] >= pred_dense[:, 1])  # GO:0000001 >= GO:0000010
    assert np.all(pred_dense[:, 1] >= pred_dense[:, 2])  # GO:0000010 >= GO:0000011
    assert np.all(pred_dense[:, 1] >= pred_dense[:, 3])  # GO:0000010 >= GO:0000012
    assert np.all(pred_dense[:, 0] >= pred_dense[:, 4])  # GO:0000001 >= GO:0000020
    assert np.all(pred_dense[:, 4] >= pred_dense[:, 5])  # GO:0000020 >= GO:0000021

    # Family A test proteins assign high probability to GO:0000010/11 and low probability to GO:0000020/21
    assert pred_dense[0, 2] > 0.85 and pred_dense[0, 5] < 0.15
    assert pred_dense[2, 5] > 0.85 and pred_dense[2, 2] < 0.15

    # Repeat run in a second directory must be bit-identical
    out_repeat = tmp_path / "out_repeat/mf"
    out_repeat.mkdir(parents=True)
    golabeler.run(root, out_repeat, "mf", params)
    repeat_dense = ProteinTermMatrix.load(out_repeat / "predictions").matrix.toarray()
    np.testing.assert_array_equal(pred_dense, repeat_dense)

    # PROTFUNC_NO_TRAIN=1 blocks training before touching output directory, but permits saved-model inference
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    blocked_out = tmp_path / "blocked/mf"
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        golabeler.run(root, blocked_out, "mf", params)
    assert not (blocked_out / "predictions.npz").exists()

    infer_out = tmp_path / "infer/mf"
    infer_out.mkdir(parents=True)
    infer_summary = golabeler.run(root, infer_out, "mf", {**params, "pretrained_dir": str(out)})
    assert infer_summary["mode"] == "inference_from_saved"
    infer_dense = ProteinTermMatrix.load(infer_out / "predictions").matrix.toarray()
    np.testing.assert_array_equal(pred_dense, infer_dense)


def test_netgo_run_end_to_end_rescues_difficult_proteins(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "netgo_inputs"
    out_go = tmp_path / "out_golabeler/bp"
    out_net = tmp_path / "out_netgo/bp"
    root.mkdir(parents=True)
    out_go.mkdir(parents=True)
    out_net.mkdir(parents=True)

    # Difficult test proteins lack BLAST hits and lack informative sequences/InterPro domains,
    # so sequence-only GOLabeler has no family signal on test, whereas NetGO rescues TE_A0 & TE_B0
    # via STRI and rescues TE_A1 & TE_B1 via HOMO through unannotated STRING hubs HUB_A & HUB_B!
    _build_deterministic_fixture(root, difficult_test=True, with_network=True)

    go_params = yaml.safe_load(GOLABELER_RECIPE.read_text(encoding="utf-8"))["params"]
    net_params = yaml.safe_load(NETGO_RECIPE.read_text(encoding="utf-8"))["params"]

    go_summary = golabeler.run(root, out_go, "bp", go_params)
    net_summary = netgo.run(root, out_net, "bp", net_params)

    assert json.loads(json.dumps(net_summary, allow_nan=False))["method"] == "netgo"
    assert net_summary["network"]["channels_excluded"] == ["textmining"]
    assert set(net_summary["network"]["channels_used"]) == {"experimental", "coexpression", "database"}
    assert net_summary["network"]["score_scale"] == 1000.0
    assert net_summary["network"]["test_resolution"]["stri_count"] == 2  # TE_A0, TE_B0
    assert net_summary["network"]["test_resolution"]["homo_count"] == 2  # TE_A1, TE_B1
    assert net_summary["network"]["test_resolution"]["noho_count"] == 0

    for npz_name in ("predictions.npz", "candidates.npz", "components_state.npz"):
        with np.load(out_net / npz_name, allow_pickle=False) as z:
            assert len(z.files) > 0

    assert net_summary["evaluation"]["pair_aupr"] > go_summary["evaluation"]["pair_aupr"] + 0.15
    assert net_summary["evaluation"]["fmax"] >= 0.90

    net_pred = ProteinTermMatrix.load(out_net / "predictions").matrix.toarray()
    # Both STRI (TE_A0, row 0) and HOMO (TE_A1, row 1) separate family A (col 2) from family B (col 5)
    assert net_pred[0, 2] > net_pred[0, 5] + 0.30
    assert net_pred[1, 2] > net_pred[1, 5] + 0.30
    assert net_pred[2, 5] > net_pred[2, 2] + 0.30
    assert net_pred[3, 5] > net_pred[3, 2] + 0.30

    # Verify PROTFUNC_NO_TRAIN guard and saved-model inference for NetGO as well
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        netgo.run(root, tmp_path / "blocked_net/bp", "bp", net_params)

    infer_net_out = tmp_path / "infer_net/bp"
    infer_net_out.mkdir(parents=True)
    infer_net_summary = netgo.run(root, infer_net_out, "bp", {**net_params, "pretrained_dir": str(out_net)})
    assert infer_net_summary["mode"] == "inference_from_saved"
    np.testing.assert_array_equal(
        net_pred, ProteinTermMatrix.load(infer_net_out / "predictions").matrix.toarray()
    )


def test_builtin_biophysical_fallback_tsv_fasta_and_obo_cafa_eval(tmp_path: Path) -> None:
    root = tmp_path / "obo_inputs"
    out = tmp_path / "obo_out/mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    # Write a minimal valid OBO file for MF with 4 terms
    obo_text = """format-version: 1.2
data-version: releases/2018-06-01

[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0005488
name: binding
namespace: molecular_function
is_a: GO:0003674 ! molecular_function

[Term]
id: GO:0003677
name: DNA binding
namespace: molecular_function
is_a: GO:0005488 ! binding

[Term]
id: GO:0003824
name: catalytic activity
namespace: molecular_function
is_a: GO:0003674 ! molecular_function
"""
    (root / "ontology.obo").write_text(obo_text, encoding="utf-8")
    terms = ["GO:0003674", "GO:0005488", "GO:0003677", "GO:0003824"]

    tr_ids = ["TR0", "TR1", "TR2", "TR3", "TR4", "TR5"]
    l1_ids = ["LT0", "LT1", "LT2", "LT3"]
    l2_ids = ["LT4", "LT5"]
    te_ids = ["TE0", "TE1"]

    def labels_for(ids: list[str]) -> np.ndarray:
        y = np.zeros((len(ids), len(terms)), dtype=np.float32)
        for i in range(len(ids)):
            # Even proteins: DNA binding leaf (GO:0003677); Odd proteins: catalytic activity (GO:0003824)
            y[i, 2 if i % 2 == 0 else 3] = 1.0
        return y

    golabeler.save_dataset_npz(
        root / "dataset.npz",
        train_ids=tr_ids,
        train_labels=labels_for(tr_ids),
        ltr1_ids=l1_ids,
        ltr1_labels=labels_for(l1_ids),
        ltr2_ids=l2_ids,
        ltr2_labels=labels_for(l2_ids),
        test_ids=te_ids,
        test_labels=labels_for(te_ids),
        terms=terms,
    )

    all_ids = tr_ids + l1_ids + l2_ids + te_ids
    fasta_lines: list[str] = []
    ipr_lines = ["protein\tsignature"]
    for idx, pid in enumerate(all_ids):
        seq = "MKKKRKRRKWWWQQQHHHCCC" if idx % 2 == 0 else "MDDDEEEFFFLLLIIIVVVAA"
        fasta_lines.append(f">{pid}\n{seq}")
        ipr_lines.append(f"{pid}\t{'IPR0001' if idx % 2 == 0 else 'IPR0002'}")
    # Add a test-only domain signature to ensure training vocabulary ignores unseen test signatures
    ipr_lines.append("TE0\tIPR_TEST_ONLY")
    (root / "sequences.fasta").write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    (root / "interpro.tsv").write_text("\n".join(ipr_lines) + "\n", encoding="utf-8")

    hit_lines = ["query\ttarget\tbitscore\tevalue"]
    for idx, qid in enumerate(l1_ids + l2_ids + te_ids):
        target = "TR0" if idx % 2 == 0 else "TR1"
        hit_lines.append(f"{qid}\t{target}\t120.5\t1e-10")
    (root / "blast_hits.tsv").write_text("\n".join(hit_lines) + "\n", encoding="utf-8")

    # Verify deterministic 66-feature biophysical vector values directly
    bio = golabeler.extract_biophysical_features(["AAAA", "DDDD"])
    assert bio.shape == (2, 66)
    assert bio[0, 0] == pytest.approx(1.0)  # 100% Alanine
    assert bio[1, 2] == pytest.approx(1.0)  # 100% Aspartate
    assert bio[0, 48] == pytest.approx(1.8, abs=1e-5)  # Kyte-Doolittle hydropathy of Alanine
    assert bio[1, 48] == pytest.approx(-3.5, abs=1e-5)  # Kyte-Doolittle hydropathy of Aspartate

    params = yaml.safe_load(GOLABELER_RECIPE.read_text(encoding="utf-8"))["params"]
    summary = golabeler.run(root, out, "mf", {**params, "use_ltr2": False})

    assert summary["counts"]["ltr_proteins"] == 4
    assert summary["counts"]["ltr2_proteins"] == 0
    assert summary["components"]["lr_profet"]["source"] == "fitted_from_builtin_biophysical_features"
    assert summary["components"]["lr_profet"]["n_features"] == 66
    assert summary["components"]["lr_interpro"]["n_features"] == 2
    assert any("66-feature biophysical" in lim for lim in summary["limitations"])
    assert summary["evaluation"]["cafa_fmax"] == pytest.approx(1.0, abs=1e-6)
    assert "cafa_smin" in summary["evaluation"]
    assert "cafa_wfmax" in summary["evaluation"]


def test_precomputed_components_and_string_detailed_tsv(tmp_path: Path) -> None:
    root = tmp_path / "tsv_netgo"
    out = tmp_path / "tsv_out/cc"
    root.mkdir(parents=True)
    out.mkdir(parents=True)
    fixture = _build_deterministic_fixture(root, with_network=False)

    # Write a STRING protein.links.detailed.txt table with combined_score & textmining columns
    lines = [
        "protein1 protein2 neighborhood fusion cooccurence coexpression experimental database "
        "textmining combined_score"
    ]
    for node_a in [*fixture["train"][:5], *fixture["ltr1"][:4], "L2_A0", "TE_A0", "TE_A1"]:
        lines.append(f"{node_a} TR_A0 0 0 0 500 600 0 990 998")
        lines.append(f"{node_a} TR_A1 0 0 0 400 700 0 990 998")
    for node_b in [*fixture["train"][5:], *fixture["ltr1"][4:], "L2_B0", "TE_B0", "TE_B1"]:
        lines.append(f"{node_b} TR_B0 0 0 0 500 650 0 990 998")
        lines.append(f"{node_b} TR_B1 0 0 0 450 700 0 990 998")
    # Textmining-only cross-talk edge that must be zeroed after stripping combined_score & textmining
    lines.append("TE_A0 TR_B0 0 0 0 0 0 0 980 980")
    (root / "protein.links.detailed.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Also test precomputed component override via component_naive.npz
    n_ltr = len(fixture["ltr1"]) + len(fixture["ltr2"])
    n_test = len(fixture["test"])
    n_terms = len(fixture["terms"])
    pre_naive_ltr = np.full((n_ltr, n_terms), 0.5, dtype=np.float32)
    pre_naive_test = np.full((n_test, n_terms), 0.5, dtype=np.float32)
    np.savez_compressed(
        root / "component_naive.npz",
        ltr_ids=np.asarray(fixture["ltr1"] + fixture["ltr2"], dtype=str),
        test_ids=np.asarray(fixture["test"], dtype=str),
        terms=np.asarray(fixture["terms"], dtype=str),
        ltr=pre_naive_ltr,
        test=pre_naive_test,
    )

    net_params = yaml.safe_load(NETGO_RECIPE.read_text(encoding="utf-8"))["params"]
    summary = netgo.run(root, out, "cc", net_params)
    assert summary["components"]["naive"]["source"] == "precomputed_scores"
    assert summary["network"]["source_file"] == "protein.links.detailed.txt"
    assert summary["network"]["channels_excluded"] == ["textmining"]
    assert summary["evaluation"]["fmax"] == pytest.approx(1.0, abs=1e-6)
