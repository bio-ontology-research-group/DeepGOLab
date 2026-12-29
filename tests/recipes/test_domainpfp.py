"""Deterministic numerical unit and end-to-end tests for Domain-PFP (Ibtehaz et al. 2023)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import yaml
from deepgolab import domainpfp

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = REPO_ROOT / "recipes/methods/domainpfp.yaml"


def test_recipe_yaml_contract_and_published_defaults() -> None:
    raw = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
    assert raw["method"] == "domainpfp"
    assert raw["protocol"] == "reference"
    assert isinstance(raw["params"], dict)

    cfg = domainpfp.resolve_params(raw["params"])
    assert cfg["embedding_dim"] == 256
    assert cfg["k_neighbors"] is None
    assert cfg["k_neighbors_by_aspect"] == {"mf": 1000, "bp": 800, "cc": 1200}
    assert cfg["knn_weighting"] == "inverse_distance"
    assert cfg["zero_distance_weight"] == pytest.approx(1000.0)
    assert cfg["thresholds_by_aspect"] == {"mf": 0.36, "bp": 0.31, "cc": 0.36}
    assert cfg["use_blast"] is False
    assert cfg["use_ppi"] is False


def test_domaingo_prob_forward_and_eq7_concat_mean_norm() -> None:
    # Eq. 3: f(phi(d), psi(g)) = W2 * ReLU(W1 * (phi(d) (*) psi(g)) + b1) + b2
    phi = np.array([2.0, -1.0, 0.5], dtype=np.float64)
    psi = np.array([0.5, -2.0, 4.0], dtype=np.float64)
    # Hadamard = [1.0, 2.0, 2.0]
    w1 = np.array([[1.0, 0.5, -0.5], [-2.0, 0.5, 0.0]], dtype=np.float64)
    b1 = np.array([0.2, 0.5], dtype=np.float64)
    # pre-ReLU = [1 + 1 - 1 + 0.2, -2 + 1 + 0 + 0.5] = [1.2, -0.5] -> ReLU = [1.2, 0.0]
    w2 = np.array([[0.5, 3.0]], dtype=np.float64)
    b2 = 0.15
    # output = 0.5 * 1.2 + 0.15 = 0.75
    score = domainpfp.domaingo_prob_forward(phi, psi, w1, b1, w2, b2)
    assert float(score) == pytest.approx(0.75, abs=1e-12)

    # Clipping to [0, 1]
    clipped = domainpfp.domaingo_prob_forward(phi, psi, w1, b1, np.array([[2.0, 0.0]]), 0.5)
    assert float(clipped) == pytest.approx(1.0, abs=1e-12)

    # Eq. 7: MeanNorm(Concat(D_MF, D_BP, D_CC))
    mf = np.array([[1.0, 5.0], [3.0, 5.0]], dtype=np.float64)
    bp = np.array([[0.0], [4.0]], dtype=np.float64)
    cc = np.array([[2.0], [6.0]], dtype=np.float64)
    normed = domainpfp.concat_and_mean_normalize(mf, bp, cc)
    # Col 0: [1, 3], mean=2, span=2 -> [-0.5, 0.5]
    # Col 1: [5, 5], constant -> [0.0, 0.0]
    # Col 2: [0, 4], mean=2, span=4 -> [-0.5, 0.5]
    # Col 3: [2, 6], mean=4, span=4 -> [-0.5, 0.5]
    expected = np.array([[-0.5, 0.0, -0.5, -0.5], [0.5, 0.0, 0.5, 0.5]], dtype=np.float64)
    np.testing.assert_allclose(normed, expected, rtol=0, atol=1e-12)


def test_domain_minmax_and_protein_embedding_generation_exact(tmp_path: Path) -> None:
    # 3 domains x 4 dimensions; column 3 is constant so min-max maps it to 0.0
    domains = ["IPR000001", "IPR000002", "IPR000003"]
    raw_weights = np.array(
        [
            [0.0, 10.0, -2.0, 7.0],
            [2.0, 20.0, 0.0, 7.0],
            [4.0, 30.0, 2.0, 7.0],
        ],
        dtype=np.float64,
    )
    # Scaled weights:
    # IPR000001 -> [0.0, 0.0, 0.0, 0.0]
    # IPR000002 -> [0.5, 0.5, 0.5, 0.0]
    # IPR000003 -> [1.0, 1.0, 1.0, 0.0]
    table = domainpfp.DomainEmbeddingTable.create(domains, raw_weights, minmax_scale=True)
    np.testing.assert_allclose(
        table.weights,
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5, 0.0],
                [1.0, 1.0, 1.0, 0.0],
            ]
        ),
        rtol=0,
        atol=1e-12,
    )

    # InterProScan 12-column TSV:
    # P1 has IPR000002 twice + IPR000003 + '-' -> deduplicated {IPR000002, IPR000003}
    #   -> mean [0.75, 0.75, 0.75, 0.0]
    # P2 has only unknown IPR999999 -> [0, 0, 0, 0]
    # P3 has no hits -> [0, 0, 0, 0]
    ipr_tsv = tmp_path / "interproscan.tsv"
    rows = [
        [
            "sp|P1|PROT1",
            "md5",
            "100",
            "Pfam",
            "PF1",
            "desc",
            "1",
            "50",
            "1e-9",
            "T",
            "01-01-2023",
            "IPR000002",
        ],
        ["P1", "md5", "100", "SMART", "SM1", "desc", "2", "49", "1e-8", "T", "01-01-2023", "IPR000002"],
        ["P1", "md5", "100", "Pfam", "PF2", "desc", "55", "95", "1e-7", "T", "01-01-2023", "IPR000003"],
        ["P1", "md5", "100", "MobiDBLite", "mob", "desc", "1", "20", "-", "T", "01-01-2023", "-"],
        ["P2", "md5", "80", "Pfam", "PF9", "desc", "1", "70", "1e-5", "T", "01-01-2023", "IPR999999"],
    ]
    ipr_tsv.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")

    parsed_hits = domainpfp.load_domain_hits(ipr_tsv)
    emb, counts, stats = domainpfp.compute_protein_embeddings_from_domains(
        ["P1", "P2", "P3"],
        parsed_hits,
        table,
        deduplicate_domains=True,
    )
    np.testing.assert_allclose(
        emb,
        np.array(
            [
                [0.75, 0.75, 0.75, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ]
        ),
        rtol=0,
        atol=1e-12,
    )
    assert counts.tolist() == [2, 0, 0]
    assert stats == {
        "proteins": 3,
        "proteins_with_known_domains": 1,
        "proteins_without_domains": 1,
        "proteins_only_unknown_domains": 1,
        "total_assigned_domains": 3,
        "total_known_domains": 2,
    }


def test_weighted_knn_and_blast_ppi_fusion_exact_values() -> None:
    # 3 training proteins in 2-D embedding space, 3 GO terms
    train_ids = ["T0", "T1", "T2"]
    x_train = np.array(
        [
            [0.0, 0.0],
            [3.0, 4.0],  # distance 5 from [0, 0]
            [0.0, 2.0],  # distance 2 from [0, 0]
        ],
        dtype=np.float64,
    )
    y_train = np.array(
        [
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
        ],
        dtype=np.float32,
    )
    terms = ["GO:0000001", "GO:0000002", "GO:0000003"]

    # Query Q0 = [0.0, 1.0]: distances to T0=1.0, T1=sqrt(9+9)=sqrt(18), T2=1.0.
    # With k=2: nearest are T0 (d=1, w=1) and T2 (d=1, w=1), denom = 2.0.
    #   GO1: (1 + 1)/2 = 1.0; GO2: (0 + 1)/2 = 0.5; GO3: (1 + 0)/2 = 0.5
    # Query Q1 = [0.0, 0.0]: exact match to T0 (d=0 -> w=1000.0) and T2 (d=2 -> w=0.5), denom = 1000.5.
    #   GO1: 1000.5 / 1000.5 = 1.0
    #   GO2: 0.5 / 1000.5
    #   GO3: 1000.0 / 1000.5
    knn = domainpfp.WeightedDomainKNN(
        k_neighbors=2, weighting="inverse_distance", zero_distance_weight=1000.0
    )
    knn.fit(train_ids, x_train, y_train, terms)
    q_emb = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    s_d = knn.predict_scores(q_emb)
    expected_sd = np.array(
        [
            [1.0, 0.5, 0.5],
            [1.0, 0.5 / 1000.5, 1000.0 / 1000.5],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(s_d, expected_sd, rtol=0, atol=1e-6)

    # Contrast with literal manuscript Eq. 5 (squared distance numerator):
    # for Q1, d(Q1,T0)^2=0, d(Q1,T2)^2=4 -> copies T2!
    knn_eq5 = domainpfp.WeightedDomainKNN(k_neighbors=2, weighting="paper_eq5_literal")
    knn_eq5.fit(train_ids, x_train, y_train, terms)
    s_eq5 = knn_eq5.predict_scores(np.array([[0.0, 0.0]], dtype=np.float64))
    np.testing.assert_allclose(s_eq5, np.array([[1.0, 1.0, 0.0]], dtype=np.float32), rtol=0, atol=1e-6)

    # Eq. 8 BLAST transfer: Q0 hits T1 (bitscore 60) and T2 (bitscore 40); Q1 has no BLAST hits.
    # S_B(Q0) = (60*[0,1,1] + 40*[1,1,0]) / 100 = [0.4, 1.0, 0.6], I_B = [True, False]
    y_csr = sp.csr_matrix(y_train)
    s_b, i_b = domainpfp.score_blast_transfer(
        ["Q0", "Q1"],
        train_ids,
        y_csr,
        [("Q0", "T1", 60.0), ("Q0", "T2", 40.0), ("Q0", "UNSEEN", 999.0)],
    )
    assert i_b.tolist() == [True, False]
    np.testing.assert_allclose(s_b[0], np.array([0.4, 1.0, 0.6], dtype=np.float32), rtol=0, atol=1e-6)
    np.testing.assert_allclose(s_b[1], np.zeros(3, dtype=np.float32), rtol=0, atol=1e-6)

    # Eq. 9 PPI transfer: Q0 has edge to T0 (0.8); Q1 has edge to T1 (0.5).
    # S_N(Q0) = [1, 0, 1], S_N(Q1) = [0, 1, 1], I_N = [True, True]
    s_n, i_n = domainpfp.score_ppi_transfer(
        ["Q0", "Q1"],
        train_ids,
        y_csr,
        [("Q0", "T0", 0.8), ("Q1", "T1", 0.5)],
    )
    assert i_n.tolist() == [True, True]

    # Eq. 10 combined:
    # Q0 has Domain + BLAST + PPI -> divide by 3: ([1.0,0.5,0.5] + [0.4,1.0,0.6] + [1.0,0.0,1.0]) / 3
    # Q1 has Domain + PPI (no BLAST) -> divide by 2: (S_D[1] + [0.0,1.0,1.0]) / 2
    combined = domainpfp.combine_modality_scores(
        s_d,
        blast_scores=s_b,
        has_blast=i_b,
        ppi_scores=s_n,
        has_ppi=i_n,
    )
    np.testing.assert_allclose(
        combined[0],
        np.array([2.4 / 3.0, 1.5 / 3.0, 2.1 / 3.0], dtype=np.float32),
        rtol=0,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        combined[1],
        0.5 * (expected_sd[1] + np.array([0.0, 1.0, 1.0], dtype=np.float32)),
        rtol=0,
        atol=1e-6,
    )


def test_released_feature_adapter_and_pickle_rejection(tmp_path: Path) -> None:
    # 1. Read 768-d concatenated PROBE CSV and auto-slice aspect blocks (mf=0:256, bp=256:512, cc=512:768)
    rng = np.random.default_rng(7)
    vecs_768 = rng.normal(size=(2, 768)).astype(np.float64)
    csv_path = tmp_path / "probe_embeddings.csv"
    header = "protein_id," + ",".join(f"f{i}" for i in range(768))
    line0 = "sp|P10001|HUMAN," + ",".join(f"{v:.8f}" for v in vecs_768[0])
    line1 = "P10002," + ",".join(f"{v:.8f}" for v in vecs_768[1])
    csv_path.write_text("\n".join([header, line0, line1]) + "\n", encoding="utf-8")

    ids_bp, bp_slice = domainpfp.load_released_feature_vectors(
        csv_path, aspect="bp", slice_mode="auto", expected_dim=256
    )
    assert ids_bp.tolist() == ["P10001", "P10002"]
    np.testing.assert_allclose(bp_slice, vecs_768[:, 256:512], rtol=0, atol=1e-6)

    # 2. Read .npy + JSON mapper {id: index}
    npy_path = tmp_path / "vectors.npy"
    mapper_json = tmp_path / "mapper.json"
    small = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    np.save(npy_path, small, allow_pickle=False)
    mapper_json.write_text(json.dumps({"Q2": 1, "Q1": 0}), encoding="utf-8")
    ids_npy, mat_npy = domainpfp.load_released_feature_vectors(
        npy_path, aspect="mf", ids_path=mapper_json, expected_dim=3
    )
    assert ids_npy.tolist() == ["Q1", "Q2"]
    np.testing.assert_allclose(mat_npy, small, rtol=0, atol=1e-6)

    # 3. Reject .p / .pkl extensions
    bad_ext = tmp_path / "knn_netgo_mf.p"
    bad_ext.write_bytes(b"not even pickle")
    with pytest.raises(ValueError, match="pickle extension"):
        domainpfp.assert_not_pickled(bad_ext)

    # 4. Reject raw pickle magic disguised with .npz extension
    disguised_pkl = tmp_path / "disguised.npz"
    disguised_pkl.write_bytes(b"\x80\x04\x95\x05\x00\x00\x00\x00\x00\x00\x00.")
    with pytest.raises(ValueError, match="pickle"):
        domainpfp.load_released_feature_vectors(disguised_pkl, aspect="mf", expected_dim=None)

    # 5. Reject PyTorch-style zip archive containing embedded data.pkl
    zip_pkl = tmp_path / "checkpoint_ disguised.npz"
    with zipfile.ZipFile(zip_pkl, "w") as zf:
        zf.writestr("archive/data.pkl", "untrusted")
    with pytest.raises(ValueError, match="pickled payload"):
        domainpfp.assert_not_pickled(zip_pkl)


def test_end_to_end_run_from_domains_and_protfunc_no_train_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    out = tmp_path / "out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    # Domain weights: 2 domains x 4-d
    np.savez(
        root / "mf_domain_weights.npz",
        domains=np.array(["IPR000100", "IPR000200"]),
        weights=np.array([[0.0, 2.0, 0.0, 4.0], [2.0, 0.0, 4.0, 4.0]], dtype=np.float32),
    )
    # T_NO_DOM has no domain hits -> dropped under drop_domainless_train=True
    (root / "domain_hits.tsv").write_text(
        "protein_id\tdomain_id\nT0\tIPR000100\nT1\tIPR000200\nQ0\tIPR000100\nQ1\tIPR000100;IPR000200\n",
        encoding="utf-8",
    )
    np.savez(
        root / "mf_labels.npz",
        train_ids=np.array(["T0", "T1", "T_NO_DOM"]),
        test_ids=np.array(["Q0", "Q1"]),
        terms=np.array(["GO:0003674", "GO:0005488"]),
        train_labels=np.array([[1, 1], [1, 0], [0, 1]], dtype=np.uint8),
        truth=np.array([[1, 1], [1, 0]], dtype=np.uint8),
    )

    params = {"embedding_dim": 4, "k_neighbors": 2}

    # Fitting must fail when PROTFUNC_NO_TRAIN=1
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        domainpfp.run(root, out, "mf", params)

    # Allow fitting and run end-to-end
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    summary = domainpfp.run(root, out, "mf", params)
    assert json.loads(json.dumps(summary, allow_nan=False))["method"] == "domainpfp"
    assert summary["feature_source"] == "domains"
    assert summary["counts"]["train_proteins"] == 2
    assert summary["domain_embedding_generation"]["dropped_domainless_train"] == 1
    assert summary["metrics"] is not None
    assert 0.0 <= summary["metrics"]["fmax"] <= 1.0

    pred_file = out / "predictions.npz"
    assert pred_file.is_file()
    with np.load(pred_file, allow_pickle=False) as z:
        assert set(z.files) == {"ids", "terms", "scores", "truth"}
        assert z["ids"].tolist() == ["Q0", "Q1"]
        assert z["terms"].tolist() == ["GO:0003674", "GO:0005488"]
        scores = z["scores"]
        truth = z["truth"]
        assert scores.shape == (2, 2)
        assert truth.tolist() == [[1, 1], [1, 0]]
        # Scaled weights: IPR000100 -> [0, 1, 0, 0], IPR000200 -> [1, 0, 1, 0]
        # Q0 = [0, 1, 0, 0] matches T0 at d=0 (w=1000) and T1 at d=sqrt(3) (w=1/sqrt(3))
        w_t1 = 1.0 / np.sqrt(3.0)
        np.testing.assert_allclose(
            scores[0],
            np.array([1.0, 1000.0 / (1000.0 + w_t1)], dtype=np.float32),
            rtol=0,
            atol=1e-5,
        )
        # Q1 = [0.5, 0.5, 0.5, 0] is equidistant to T0 and T1 -> GO:0005488 score = 0.5
        np.testing.assert_allclose(scores[1], np.array([1.0, 0.5], dtype=np.float32), rtol=0, atol=1e-6)

    # Pretrained KNN inference & evaluate_only must both succeed under PROTFUNC_NO_TRAIN=1
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    out_pre = tmp_path / "out_pretrained" / "mf"
    out_pre.mkdir(parents=True)
    pre_summary = domainpfp.run(
        root,
        out_pre,
        "mf",
        {"embedding_dim": 4, "k_neighbors": 2, "pretrained_knn": str(out / "knn_index.npz")},
    )
    assert pre_summary["mode"] == "pretrained_predict"
    with np.load(out_pre / "predictions.npz", allow_pickle=False) as zp:
        np.testing.assert_allclose(zp["scores"], scores, rtol=0, atol=1e-6)

    eval_summary = domainpfp.run(root, out_pre, "mf", {"evaluate_only": True})
    assert eval_summary["mode"] == "evaluate_only"
    assert eval_summary["metrics"] == pre_summary["metrics"]


def test_strict_input_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported aspect"):
        domainpfp.run(tmp_path, tmp_path, "ec", {})
    with pytest.raises(ValueError, match="Unknown domainpfp config"):
        domainpfp.resolve_params({"unexpected_key": 1})
    with pytest.raises(ValueError, match="k_neighbors"):
        domainpfp.resolve_params({"k_neighbors": 0})
    with pytest.raises(ValueError, match="duplicate"):
        domainpfp.WeightedDomainKNN(k_neighbors=1).fit(
            ["T0", "T0"], np.ones((2, 3)), np.ones((2, 1)), ["GO:0000001"]
        )
    with pytest.raises(ValueError, match="NaN or infinite"):
        domainpfp.WeightedDomainKNN(k_neighbors=1).fit(
            ["T0"], np.array([[np.nan, 1.0]]), np.ones((1, 1)), ["GO:0000001"]
        )
    with pytest.raises(ValueError, match="binary"):
        domainpfp.WeightedDomainKNN(k_neighbors=1).fit(
            ["T0"], np.ones((1, 2)), np.array([[0.5]]), ["GO:0000001"]
        )
    with pytest.raises(ValueError, match=">= 0"):
        domainpfp.score_blast_transfer(["Q0"], ["T0"], sp.csr_matrix([[1.0]]), [("Q0", "T0", -5.0)])
    with pytest.raises(FileNotFoundError, match="already exist"):
        domainpfp.run(tmp_path, tmp_path / "missing_out", "mf", {})


def test_end_to_end_run_precomputed_embeddings_with_blast_and_ppi(tmp_path: Path) -> None:
    root = tmp_path / "root"
    out = tmp_path / "out" / "cc"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    np.savez(
        root / "cc_inputs.npz",
        train_ids=np.array(["T0", "T1"]),
        test_ids=np.array(["Q0"]),
        terms=np.array(["GO:0005575", "GO:0005634"]),
        train_embeddings=np.array([[0.0, 0.0, 1.0], [0.0, 2.0, 1.0]], dtype=np.float32),
        test_embeddings=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        train_labels=np.array([[1, 1], [1, 0]], dtype=np.uint8),
    )
    (root / "cc_blast_hits.tsv").write_text("Q0\tT1\t50.0\t95.0\n", encoding="utf-8")
    (root / "cc_ppi_edges.tsv").write_text("Q0\tT0\t0.9\n", encoding="utf-8")

    summary = domainpfp.run(
        root,
        out,
        "cc",
        {"embedding_dim": 3, "k_neighbors": 1, "use_blast": True, "use_ppi": True},
    )
    assert summary["feature_source"] == "embeddings"
    assert summary["metrics"] is None
    assert summary["modalities"]["queries_with_blast_hits"] == 1
    assert summary["modalities"]["queries_with_ppi_neighbors"] == 1

    with np.load(out / "predictions.npz", allow_pickle=False) as z:
        # truth omitted when test labels are absent
        assert set(z.files) == {"ids", "terms", "scores"}
        # S_D(Q0) with k=1 picks T0 -> [1, 1]; S_B(Q0) -> T1 [1, 0]; S_N(Q0) -> T0 [1, 1]
        # Eq. 10 mean over 3 modalities -> [1.0, 2/3]
        np.testing.assert_allclose(
            z["scores"],
            np.array([[1.0, 2.0 / 3.0]], dtype=np.float32),
            rtol=0,
            atol=1e-6,
        )


def test_upstream_zero_based_cutoff_includes_ties():
    model = domainpfp.WeightedDomainKNN(k_neighbors=1, tie_policy="upstream", weighting="uniform")
    model.fit(
        ["a", "b", "c", "d"],
        np.array([[1.0], [2.0], [-2.0], [3.0]]),
        np.array([[1], [0], [0], [1]]),
        ["GO:0000001"],
    )
    np.testing.assert_allclose(model.predict_scores(np.zeros((1, 1))), [[1 / 3]])
