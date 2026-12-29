"""Unit and end-to-end tests for Original DeepGO (2018) and Original DeepEC (2019)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from deepgolab import deepec, deepgo

ROOT = Path(__file__).resolve().parents[2]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# Recipe YAML schema tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected_defaults",
    [
        ("deepgo", deepgo.DEFAULT_PARAMS),
        ("deepec", deepec.DEFAULT_PARAMS),
    ],
)
def test_recipe_yaml_top_keys_and_defaults(name: str, expected_defaults: dict):
    path = ROOT / "recipes" / "methods" / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
    assert raw["method"] == name
    assert raw["protocol"] == "reference"
    assert isinstance(raw["params"], dict)
    assert raw["params"] == expected_defaults


# ---------------------------------------------------------------------------
# Original DeepGO (Kulmanov 2018) tests
# ---------------------------------------------------------------------------


def test_deepgo_trigram_vocab_and_padding_modes():
    vocab = deepgo.build_trigram_vocab(3)
    assert len(vocab) == 8000
    assert vocab["AAA"] == 1
    assert vocab["AAC"] == 2
    assert vocab["YYY"] == 8000

    post = deepgo.encode_trigrams(["AAAC", "YY"], vocab, max_seq_len=6, max_ngrams=4, pad_mode="post")
    pre = deepgo.encode_trigrams(["AAAC", "YY"], vocab, max_seq_len=6, max_ngrams=4, pad_mode="pre")
    np.testing.assert_array_equal(post, np.array([[1, 2, 0, 0], [0, 0, 0, 0]], dtype=np.int64))
    np.testing.assert_array_equal(pre, np.array([[0, 0, 1, 2], [0, 0, 0, 0]], dtype=np.int64))

    with pytest.raises(ValueError, match="ambiguous"):
        deepgo.encode_trigrams(["ACUX"], vocab, max_seq_len=6, max_ngrams=4)
    with pytest.raises(ValueError, match="overlength"):
        deepgo.encode_trigrams(["AAAAAAA"], vocab, max_seq_len=6, max_ngrams=4, strict=True)

    truncated = deepgo.encode_trigrams(
        ["AAACYYY"], vocab, max_seq_len=4, max_ngrams=2, pad_mode="post", strict=False
    )
    np.testing.assert_array_equal(truncated, np.array([[1, 2]], dtype=np.int64))


def test_deepgo_preprint_dimensions_and_cycle_rejection():
    terms = ["GO:0005488", "GO:0003824", "GO:0016740"]
    hierarchy = deepgo.build_hierarchy(terms, is_a_edges=[[2, 1]])
    net = deepgo.DeepGONetwork(hierarchy, architecture="preprint")
    assert net.seq_feature_dim == 832
    assert net.merged_dim == 832 + 256
    assert net.node_hidden[0].in_features == 1088
    assert net.node_hidden[1].in_features == 1088
    assert net.node_hidden[2].in_features == 1088 + 256

    seq_only = deepgo.DeepGONetwork(hierarchy, use_ppi=False, architecture="preprint")
    assert seq_only.merged_dim == 832
    assert seq_only.node_hidden[2].in_features == 832 + 256

    with pytest.raises(ValueError, match="Cycle"):
        deepgo.build_hierarchy(["GO:0000001", "GO:0000002"], is_a_edges=[[0, 1], [1, 0]])


def test_deepgo_ontology_integration():
    from deepgolab.ontology import Ontology

    obo_path = ROOT / "tests" / "fixtures" / "data" / "mini.obo"
    ont = Ontology.load(obo_path, relations=("is_a",))
    mf_terms = [t for t in ont.terms.tolist() if ont.namespace(t) == "molecular_function"][:5]
    assert len(mf_terms) >= 2
    hierarchy = deepgo.build_hierarchy(mf_terms, ontology=ont)
    assert hierarchy.terms == tuple(mf_terms)
    assert len(hierarchy.topo_order) == len(mf_terms)


def test_deepgo_exact_numerical_forward_and_run(tmp_path: Path):
    """Verify exact hand-calculated probabilities through trigram CNN, PPI fusion, and GO DAG max."""
    root = tmp_path / "deepgo_in"
    out = tmp_path / "deepgo_out" / "mf"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    # Chain hierarchy: GO:0000003 is_a GO:0000002 is_a GO:0000001
    terms = ["GO:0000001", "GO:0000002", "GO:0000003"]
    edges = np.array([[1, 0], [2, 1]], dtype=np.int64)
    hierarchy = deepgo.build_hierarchy(terms, is_a_edges=edges)
    vocab = deepgo.vocab_from_list(["AAA", "CCC"])

    # Small deterministic dimensions:
    # max_ngrams=4, conv_kernel=2 -> conv_len=3; pool_length=2, pool_stride=1 -> pool_steps=2.
    # conv_filters=2 -> seq_feature_dim = 2 * 2 = 4; ppi_dim=2 -> merged_dim = 6; node_dim=2.
    model = deepgo.DeepGONetwork(
        hierarchy,
        vocab_size=len(vocab),
        max_ngrams=4,
        embedding_dim=2,
        embedding_dropout=0.0,
        conv_filters=2,
        conv_kernel=2,
        pool_length=2,
        pool_stride=1,
        use_ppi=True,
        ppi_dim=2,
        hierarchical=True,
        architecture="preprint",
        node_dim=2,
    )
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # Token 0 (pad) -> [0, 0]; Token 1 ("AAA") -> [1, 0]; Token 2 ("CCC") -> [0, 1]
        model.embedding.weight.copy_(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
        # Filter 0 sums dim-0 across 2 adjacent trigrams; Filter 1 sums dim-1 across 2 trigrams.
        model.conv.weight.copy_(
            torch.tensor(
                [
                    [[1.0, 1.0], [0.0, 0.0]],
                    [[0.0, 0.0], [1.0, 1.0]],
                ]
            )
        )
        # For P1 ("AAAAA" -> tokens [1, 1, 1, 0]):
        #   conv filter 0 over windows (1,1),(1,1),(1,0) -> [2, 2, 1]; pooled (len 2, stride 1) -> [2, 2]
        #   conv filter 1 -> [0, 0, 0]; pooled -> [0, 0]
        #   time-major flatten -> [2, 0, 2, 0]. With PPI [0.5, -1.0] -> merged = [2, 0, 2, 0, 0.5, -1.0].
        # For P2 ("CCCC" -> tokens [2, 2, 0, 0], unmapped PPI -> [0, 0]):
        #   conv filter 0 -> [0, 0, 0]; conv filter 1 -> [2, 1, 0]; pooled -> [2, 1]
        #   time-major flatten -> [0, 2, 0, 1]. With zero PPI -> merged = [0, 2, 0, 1, 0, 0].

        # Term 0 (root child, in_dim=6 -> 2): h0 = [ReLU(merged[0]), ReLU(merged[4])]
        model.node_hidden[0].weight[0, 0] = 1.0
        model.node_hidden[0].weight[1, 4] = 1.0
        # raw0 = sigmoid(-1.0 + 0.5 * h0[1]):
        #   P1: h0 = [2.0, 0.5] -> logit0 = -0.75 -> sigmoid(-0.75)
        #   P2: h0 = [0.0, 0.0] -> logit0 = -1.0  -> sigmoid(-1.0)
        model.node_out[0].bias.fill_(-1.0)
        model.node_out[0].weight[0, 1] = 0.5

        # Term 1 (parent=0, in_dim=6+2=8 -> 2): h1 = [ReLU(merged[1]), ReLU(h0[0])]
        model.node_hidden[1].weight[0, 1] = 1.0
        model.node_hidden[1].weight[1, 6] = 1.0  # index 6 is h0[0]
        # raw1 = sigmoid(-0.5 + 1.0 * h1[0]):
        #   P1: h1 = [0.0, 2.0] -> logit1 = -0.5 -> sigmoid(-0.5)
        #   P2: h1 = [2.0, 0.0] -> logit1 = +1.5 -> sigmoid(1.5)
        model.node_out[1].bias.fill_(-0.5)
        model.node_out[1].weight[0, 0] = 1.0

        # Term 2 (leaf, parent=1, in_dim=6+2=8 -> 2): h2 = [ReLU(h1[1]), 0]
        model.node_hidden[2].weight[0, 7] = 1.0  # index 7 is h1[1]
        # raw2 = sigmoid(-1.0 + 1.5 * h2[0]):
        #   P1: h2 = [2.0, 0.0] -> logit2 = +2.0 -> sigmoid(2.0) = 0.88079708
        #   P2: h2 = [0.0, 0.0] -> logit2 = -1.0 -> sigmoid(-1.0) = 0.26894142
        model.node_out[2].bias.fill_(-1.0)
        model.node_out[2].weight[0, 0] = 1.5

    deepgo.save_weights_npz(model, root / "mf_weights.npz")
    np.savez(
        root / "mf_terms.npz",
        terms=np.array(terms, dtype="U32"),
        is_a_edges=edges,
        ngrams=np.array(["AAA", "CCC"], dtype="U8"),
    )
    np.savez(
        root / "ppi.npz",
        ids=np.array(["STR_P1"], dtype="U32"),
        vectors=np.array([[0.5, -1.0]], dtype=np.float32),
    )
    (root / "ppi_mapping.tsv").write_text("P1\tSTR_P1\n", encoding="utf-8")
    (root / "mf.fasta").write_text(
        ">P1\nAAAAA\n>P2\nCCCC\n>P_LONG\nAAAAAAA\n>P_AMB\nAAUAA\n",
        encoding="utf-8",
    )
    np.savez(
        root / "mf_labels.npz",
        ids=np.array(["P1", "P2"], dtype="U32"),
        labels=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )

    summary = deepgo.run(
        root,
        out,
        "mf",
        {
            "max_seq_len": 6,
            "ngram_len": 3,
            "max_ngrams": 4,
            "pad_mode": "post",
            "strict_sequences": True,
            "embedding_dim": 2,
            "embedding_dropout": 0.0,
            "conv_filters": 2,
            "conv_kernel": 2,
            "pool_length": 2,
            "pool_stride": 1,
            "use_ppi": True,
            "ppi_dim": 2,
            "hierarchical": True,
            "architecture": "preprint",
            "node_dim": 2,
            "threshold": 0.5,
        },
    )

    # Summary contract: JSON-serializable, no matrices, accurate skip/PPI counts
    serialized = json.dumps(summary, allow_nan=False)
    assert isinstance(json.loads(serialized), dict)
    assert summary["total_input_sequences"] == 4
    assert summary["valid_sequences"] == 2
    assert summary["skipped_overlength"] == 1
    assert summary["skipped_ambiguous"] == 1
    assert summary["ppi_mapped_count"] == 1
    assert summary["ppi_zero_filled_count"] == 1
    assert summary["positive_calls_at_threshold"] == 5
    assert summary["metrics"]["fmax"] == pytest.approx(1.0, abs=1e-6)

    # Exact bottom-up transitive max-merge numerical verification:
    # P1: raw = [sigmoid(-0.75), sigmoid(-0.5), sigmoid(2.0)] -> leaf sigmoid(2.0) lifts all 3!
    # P2: raw = [sigmoid(-1.0), sigmoid(1.5), sigmoid(-1.0)] -> term1 sigmoid(1.5) lifts term0!
    expected_scores = np.array(
        [
            [_sigmoid(2.0), _sigmoid(2.0), _sigmoid(2.0)],
            [_sigmoid(1.5), _sigmoid(1.5), _sigmoid(-1.0)],
        ],
        dtype=np.float32,
    )
    with np.load(out / "predictions.npz", allow_pickle=False) as preds:
        assert preds["ids"].tolist() == ["P1", "P2"]
        assert preds["terms"].tolist() == terms
        np.testing.assert_allclose(preds["scores"], expected_scores, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(preds["ppi_mapped"], np.array([True, False]))
        np.testing.assert_array_equal(preds["binary_calls"], np.array([[1, 1, 1], [1, 1, 0]], dtype=np.uint8))


def test_deepgo_keras_weight_import_parity():
    terms = ["GO:0000010", "GO:0000020"]
    hierarchy = deepgo.build_hierarchy(terms, is_a_edges=[[1, 0]])
    model = deepgo.DeepGONetwork(
        hierarchy,
        vocab_size=2,
        max_ngrams=4,
        embedding_dim=2,
        embedding_dropout=0.0,
        conv_filters=2,
        conv_kernel=2,
        pool_length=2,
        pool_stride=1,
        use_ppi=False,
        architecture="preprint",
        node_dim=2,
    )
    emb_w = np.array([[0.0, 0.0], [0.5, -0.5], [1.0, 0.25]], dtype=np.float32)
    # Keras 1 Conv1D kernel shape (K=2, 1, C_in=2, C_out=2)
    conv_k = np.array(
        [[[[1.0, -0.5], [0.2, 0.4]]], [[[0.5, 0.5], [-0.1, 0.3]]]],
        dtype=np.float32,
    )
    conv_b = np.array([0.1, -0.2], dtype=np.float32)
    # seq_feature_dim = 2 * 2 = 4 -> node 0 hidden (4, 2), node 1 hidden (4 + 2, 2)
    h0_k = np.full((4, 2), 0.25, dtype=np.float32)
    h0_b = np.array([0.1, -0.1], dtype=np.float32)
    o0_k = np.array([[0.5], [-0.5]], dtype=np.float32)
    o0_b = np.array([-0.2], dtype=np.float32)
    h1_k = np.full((6, 2), 0.5, dtype=np.float32)
    h1_b = np.array([0.0, 0.2], dtype=np.float32)
    o1_k = np.array([[1.0], [0.5]], dtype=np.float32)
    o1_b = np.array([0.1], dtype=np.float32)

    keras_layers = {
        "embedding_1": [emb_w],
        "convolution1d_1": [conv_k, conv_b],
        "0000010": [h0_k, h0_b],
        "0000010_out": [o0_k, o0_b],
        "0000020": [h1_k, h1_b],
        "0000020_out": [o1_k, o1_b],
    }
    deepgo.load_keras_weights(model, keras_layers)
    model.eval()

    x = np.array([[1, 2, 1, 0]], dtype=np.int64)
    with torch.no_grad():
        got = model(torch.as_tensor(x)).numpy()

    # Independent NumPy channels-last Keras reference computation
    seq_emb = emb_w[x[0]]  # (4, 2)
    k3 = conv_k[:, 0, :, :]  # (2, 2, 2)
    conv_out = np.maximum(
        0.0,
        np.stack([np.tensordot(seq_emb[t : t + 2], k3, axes=([0, 1], [0, 1])) + conv_b for t in range(3)]),
    )  # (3, 2)
    pooled = np.stack([conv_out[0:2].max(axis=0), conv_out[1:3].max(axis=0)])  # (2, 2)
    flat = pooled.reshape(-1)  # time-major (4,)
    h0 = np.maximum(0.0, flat @ h0_k + h0_b)
    r0 = 1.0 / (1.0 + np.exp(-(h0 @ o0_k + o0_b)))[0]
    h1 = np.maximum(0.0, np.concatenate([flat, h0]) @ h1_k + h1_b)
    r1 = 1.0 / (1.0 + np.exp(-(h1 @ o1_k + o1_b)))[0]
    expected = np.array([[max(r0, r1), r1]], dtype=np.float32)
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)


def test_deepgo_no_train_guard_and_toy_cpu_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    hierarchy = deepgo.build_hierarchy(["GO:0000001", "GO:0000002"], is_a_edges=[[1, 0]])
    model = deepgo.DeepGONetwork(
        hierarchy,
        vocab_size=10,
        max_ngrams=6,
        embedding_dim=4,
        conv_filters=2,
        conv_kernel=3,
        pool_length=2,
        pool_stride=1,
        use_ppi=False,
        node_dim=4,
    )
    x = np.array([[1, 2, 3, 1, 2, 0], [4, 5, 6, 4, 5, 0], [1, 2, 3, 2, 1, 0], [4, 5, 6, 5, 4, 0]])
    y = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        deepgo.fit_deepgo(model, x, y, epochs=2, batch_size=2)

    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    history = deepgo.fit_deepgo(model, x, y, epochs=4, batch_size=2, learning_rate=0.01, seed=7)
    assert history["epochs_ran"] == 4
    assert 1 <= history["best_epoch"] <= 4
    probs = deepgo.predict_batches(model, x, batch_size=2)
    assert np.all(probs[:, 0] >= probs[:, 1])


# ---------------------------------------------------------------------------
# Original DeepEC (Ryu 2019) tests
# ---------------------------------------------------------------------------


def test_deepec_windowing_encoding_and_prefix_matching():
    ids = ["SHORT", "BAD_AA", "NORMAL", "LONG"]
    seqs = ["ACDEFGHIK", "ACDEFGHIKU", "ACDEFGHIKX", "A" * 1250]
    win = deepec.preprocess_windows(ids, seqs, min_seq_len=10, window_len=1000, window_stride=100)
    assert win.valid_ids == ("NORMAL", "LONG")
    assert win.skipped_short == 1
    assert win.skipped_invalid_aa == 1
    assert win.windowed_long_queries == 1
    assert win.c_terminal_remainder_queries == 1
    # 1 window for NORMAL + 3 windows (0..1000, 100..1100, 200..1200) for LONG = 4
    assert len(win.window_sequences) == 4
    np.testing.assert_array_equal(win.window_to_query, np.array([0, 1, 1, 1]))

    enc = deepec.encode_deepec_onehot(["ACX"], window_len=5)
    assert enc.shape == (1, 21, 5)
    assert enc[0, 0, 0] == 1.0  # 'A' -> ch 0
    assert enc[0, 1, 1] == 1.0  # 'C' -> ch 1
    assert enc[0, 20, 2] == 1.0  # 'X' -> ch 20
    assert float(enc[0, :, 3:].sum()) == 0.0  # right-padded '_' positions are all zero
    assert deepec.to_keras_nhwc(enc).shape == (1, 5, 21, 1)

    # Exact 3-digit parent matching prevents upstream substring bug (EC:1.1.1 vs EC:1.1.10.1)
    exact_map = deepec.match_ec3_to_ec4(
        ["EC:1.1.1", "EC:1.1.10"], ["EC:1.1.1.1", "EC:1.1.10.1"], mode="exact"
    )
    assert exact_map == ((0,), (1,))
    sub_map = deepec.match_ec3_to_ec4(
        ["EC:1.1.1", "EC:1.1.10"], ["EC:1.1.1.1", "EC:1.1.10.1"], mode="substring"
    )
    assert sub_map == ((0,), (0, 1))


def _set_identity_bn(bn: torch.nn.BatchNorm1d) -> None:
    bn.weight.fill_(1.0)
    bn.bias.zero_()
    bn.running_mean.zero_()
    bn.running_var.fill_(1.0 - bn.eps)


def test_deepec_exact_numerical_cascade_and_homology_fallback(tmp_path: Path):
    """Test all 3 CNNs, 3d-4d hierarchy gating, non-enzyme suppression, and homology fallback."""
    root = tmp_path / "deepec_in"
    out = tmp_path / "deepec_out" / "ec"
    root.mkdir(parents=True)
    out.mkdir(parents=True)

    common = dict(
        window_len=16,
        conv_filters=2,
        kernel_sizes=(4, 8, 12),
        hidden_dim=2,
        hidden_layers=2,
        bn_eps=1e-3,
    )
    bin_cnn = deepec.DeepECCNN(2, **common)
    ec3_cnn = deepec.DeepECCNN(3, **common)  # EC:1.1.1, EC:1.1.10, EC:2.7.1
    ec4_cnn = deepec.DeepECCNN(3, **common)  # EC:1.1.1.1, EC:1.1.10.1, EC:2.7.1.1

    # Craft deterministic motif-detector weights:
    # Branch 0 (k=4), filter 0 detects 'AAAA' (ch 0 = 'A', weight 0.25 -> max pool = 1.0 on 'AAAA')
    # Branch 0 (k=4), filter 1 detects 'CCCC' (ch 1 = 'C', weight 0.25 -> max pool = 1.0 on 'CCCC')
    # All BatchNorms set to exact identity (var = 1 - eps -> scale 1.0), fc1 & fc2 pass [f_A, f_C].
    for net in (bin_cnn, ec3_cnn, ec4_cnn):
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            for bn in (*net.conv_bns, *net.fc_bns):
                _set_identity_bn(bn)
            net.convs[0].weight[0, 0, :] = 0.25  # 'A' detector -> pooled[0] = 1 iff 'AAAA' present
            net.convs[0].weight[1, 1, :] = 0.25  # 'C' detector -> pooled[1] = 1 iff 'CCCC' present
            net.fcs[0].weight[0, 0] = 1.0
            net.fcs[0].weight[1, 1] = 1.0
            net.fcs[1].weight[0, 0] = 1.0
            net.fcs[1].weight[1, 1] = 1.0

    with torch.no_grad():
        # CNN-1 enzyme logit (index 1): -2.0 + 4.0 * f_A + 4.0 * f_C
        # -> 'AAAA' or 'CCCC' gives logit +2.0 (sigmoid(2.0) = 0.88079708 > 0.5, Enzyme)
        # -> neither ('GGGG...') gives logit -2.0 (sigmoid(-2.0) = 0.11920292 <= 0.5, Non-enzyme)
        bin_cnn.head.bias.copy_(torch.tensor([2.0, -2.0]))
        bin_cnn.head.weight.copy_(torch.tensor([[-4.0, -4.0], [4.0, 4.0]]))

        # CNN-2 (3-digit: [EC:1.1.1, EC:1.1.10, EC:2.7.1]):
        # For 'AAAA' (f_A=1, f_C=0): logits = [+1.5, -2.0, -2.0] -> ONLY EC:1.1.1 >= 0.5!
        # For 'CCCC' (f_A=0, f_C=1): logits = [-2.0, -2.0, -1.0] -> NO 3-digit EC >= 0.5!
        # For 'GGGG' (f_A=0, f_C=0): bias makes EC:2.7.1 = +1.0 if not suppressed? No, test non-enzyme
        # suppression by giving EC:1.1.1 positive bias on a third motif? Better: let 'GGGG' trigger
        # branch 1 filter 0 so CNN-2 and CNN-3 both fire >= 0.5 on 'GGGG', proving CNN-1 blocks it!
        ec3_cnn.convs[1].weight[0, 5, :] = 0.125  # ch 5 = 'G', k=8 -> 1.0 on 'GGGGGGGG'
        ec4_cnn.convs[1].weight[0, 5, :] = 0.125
        ec3_cnn.fcs[0].weight[0, 2] = 1.0  # 'GGGGGGGG' also activates h[0]!
        ec4_cnn.fcs[0].weight[0, 2] = 1.0

        ec3_cnn.head.bias.copy_(torch.tensor([-2.0, -2.0, -2.0]))
        ec3_cnn.head.weight.copy_(torch.tensor([[3.5, 0.0], [0.0, 0.0], [0.0, 1.0]]))

        # CNN-3 (4-digit: [EC:1.1.1.1, EC:1.1.10.1, EC:2.7.1.1]):
        # For 'AAAA' (h=[1, 0]): logits = [+1.0, +1.2, -2.0]
        #   -> CNN-3 calls BOTH EC:1.1.1.1 (sigmoid(1.0)=0.7310586) and EC:1.1.10.1 (sigmoid(1.2)=0.7685248),
        #      but CNN-2 only called EC:1.1.1 (NOT EC:1.1.10), so ONLY EC:1.1.1.1 passes the 3d-4d gate!
        # For 'CCCC' (h=[0, 1]): logits = [-2.0, -2.0, +1.5]
        #   -> CNN-3 calls EC:2.7.1.1 (sigmoid(1.5)), but CNN-2 rejected EC:2.7.1 (-1.0 -> 0.2689 < 0.5),
        #      so 0 CNN calls pass -> routed to homology fallback!
        # For 'GGGGGGGG' (h=[1, 0] in CNN-2/3, [0, 0] in CNN-1):
        #   -> CNN-2 and CNN-3 both fire >= 0.5 AND homology has a high hit, YET CNN-1 says Non-enzyme!
        ec4_cnn.head.bias.copy_(torch.tensor([-2.0, -2.0, -2.0]))
        ec4_cnn.head.weight.copy_(torch.tensor([[3.0, 0.0], [3.2, 0.0], [0.0, 3.5]]))

    cascade = deepec.DeepECCascade(
        binary_cnn=bin_cnn,
        ec3_cnn=ec3_cnn,
        ec4_cnn=ec4_cnn,
        terms_3d=("EC:1.1.1", "EC:1.1.10", "EC:2.7.1"),
        terms_4d=("EC:1.1.1.1", "EC:1.1.10.1", "EC:2.7.1.1"),
    )
    deepec.save_cascade_npz(cascade, root / "cascade_weights.npz")

    np.savez(
        root / "inputs.npz",
        ids=np.array(["Q_ENZ_CNN", "Q_ENZ_HOM", "Q_NON_ENZ", "Q_SHORT", "Q_BAD"]),
        sequences=np.array(
            [
                "AAAADDDDDD",  # 10 aa: enzyme, CNN-2+3 match on EC:1.1.1.1
                "CCCCDDDDDD",  # 10 aa: enzyme, 3d-4d mismatch -> homology fallback
                "GGGGGGGGDD",  # 10 aa: non-enzyme in CNN-1 -> blocked from CNN & homology
                "AAAADD",  # 6 aa: skipped_short
                "AAAADDDDDU",  # 10 aa with 'U': skipped_invalid_aa
            ]
        ),
    )

    # DIAMOND outfmt-6 hits: qseqid sseqid evalue score qlen slen length pident
    (root / "hits.tsv").write_text(
        "\n".join(
            [
                # Low identity (45% < 50%) -> rejected
                "Q_ENZ_HOM\tsp|EC:9.9.9.9\t1e-20\t300.0\t10\t10\t10\t45.0",
                # Low coverage (7/10 = 70% < 75%) -> rejected
                "Q_ENZ_HOM\tsp|EC:8.8.8.8\t1e-20\t250.0\t10\t10\t7\t90.0",
                # Valid hit 1 (score 140.0)
                "Q_ENZ_HOM\tsp|EC:2.7.1.1\t1e-12\t140.0\t10\t10\t8\t65.0",
                # Valid hit 2 (higher score 195.5 -> winner, out-of-vocab EC:4.1.1.1)
                "Q_ENZ_HOM\tsp|EC:4.1.1.1\t1e-18\t195.5\t10\t10\t9\t80.0",
                # High-scoring hit on Q_NON_ENZ -> must be ignored because CNN-1 classified Non-enzyme!
                "Q_NON_ENZ\tsp|EC:1.1.1.1\t1e-30\t500.0\t10\t10\t10\t99.0",
                # High-scoring hit on Q_ENZ_CNN -> must be ignored because CNN cascade already succeeded!
                "Q_ENZ_CNN\tsp|EC:4.1.1.1\t1e-30\t500.0\t10\t10\t10\t99.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="aspect='ec'"):
        deepec.run(root, out, "mf", {})

    summary = deepec.run(
        root,
        out,
        "ec",
        {
            "min_seq_len": 10,
            "window_len": 16,
            "window_stride": 4,
            "enzyme_threshold": 0.5,
            "ec_threshold": 0.5,
            "parent_match": "exact",
        },
    )

    serialized = json.dumps(summary, allow_nan=False)
    assert isinstance(json.loads(serialized), dict)
    assert summary["total_queries"] == 5
    assert summary["valid_queries"] == 3
    assert summary["skipped_short"] == 1
    assert summary["skipped_invalid_aa"] == 1
    assert summary["predicted_enzymes"] == 2
    assert summary["cnn_assigned_queries"] == 1
    assert summary["cnn_total_ec_calls"] == 1
    assert summary["homology_candidates"] == 1
    assert summary["homology_assigned_queries"] == 1
    assert summary["unassigned_enzymes"] == 0
    assert summary["total_final_ec_calls"] == 2

    with np.load(out / "predictions.npz", allow_pickle=False) as preds:
        assert preds["ids"].tolist() == ["Q_ENZ_CNN", "Q_ENZ_HOM", "Q_NON_ENZ"]
        np.testing.assert_allclose(
            preds["enzyme_scores"],
            np.array([_sigmoid(2.0), _sigmoid(2.0), _sigmoid(-2.0)], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_array_equal(preds["is_enzyme"], np.array([True, True, False]))
        np.testing.assert_allclose(
            preds["scores_4d"][0],
            np.array([_sigmoid(1.0), _sigmoid(1.2), _sigmoid(-2.0)], dtype=np.float32),
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            preds["dl_calls_4d"],
            np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.uint8),
        )
        np.testing.assert_array_equal(preds["used_homology"], np.array([False, True, False]))

    tsv_lines = (out / "DeepEC_Result.tsv").read_text(encoding="utf-8").strip().splitlines()
    assert tsv_lines[0] == "Query ID\tPredicted EC number\tScore\tSource"
    assert len(tsv_lines) == 3
    q1_fields = tsv_lines[1].split("\t")
    assert q1_fields[:2] == ["Q_ENZ_CNN", "EC:1.1.1.1"]
    assert float(q1_fields[2]) == pytest.approx(_sigmoid(1.0), abs=1e-6)
    assert q1_fields[3] == "cnn"
    q2_fields = tsv_lines[2].split("\t")
    assert q2_fields[:2] == ["Q_ENZ_HOM", "EC:4.1.1.1"]
    assert float(q2_fields[2]) == pytest.approx(195.5, abs=1e-6)
    assert q2_fields[3] == "homology"


def test_deepec_keras_weight_loader_parity():
    rng = np.random.default_rng(42)
    net = deepec.DeepECCNN(
        3,
        window_len=20,
        conv_filters=4,
        kernel_sizes=(4, 8, 16),
        hidden_dim=5,
        hidden_layers=2,
        bn_eps=1e-3,
    )
    layers: dict[str, list[np.ndarray]] = {}
    for idx, k in enumerate((4, 8, 16), start=1):
        layers[f"conv2d_{idx}"] = [
            rng.normal(0, 0.2, size=(k, 21, 1, 4)).astype(np.float32),
            rng.normal(0, 0.1, size=(4,)).astype(np.float32),
        ]
        layers[f"batch_normalization_{idx}"] = [
            rng.uniform(0.8, 1.2, size=(4,)).astype(np.float32),
            rng.normal(0, 0.1, size=(4,)).astype(np.float32),
            rng.normal(0, 0.1, size=(4,)).astype(np.float32),
            rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32),
        ]
    for h_idx, in_d in enumerate((12, 5), start=1):
        layers[f"dense_{h_idx}"] = [
            rng.normal(0, 0.2, size=(in_d, 5)).astype(np.float32),
            rng.normal(0, 0.1, size=(5,)).astype(np.float32),
        ]
        layers[f"batch_normalization_{3 + h_idx}"] = [
            rng.uniform(0.8, 1.2, size=(5,)).astype(np.float32),
            rng.normal(0, 0.1, size=(5,)).astype(np.float32),
            rng.normal(0, 0.1, size=(5,)).astype(np.float32),
            rng.uniform(0.5, 1.5, size=(5,)).astype(np.float32),
        ]
    layers["dense_3"] = [
        rng.normal(0, 0.2, size=(5, 3)).astype(np.float32),
        rng.normal(0, 0.1, size=(3,)).astype(np.float32),
    ]

    deepec.load_keras_deepec(net, layers)
    net.eval()

    x_ncl = deepec.encode_deepec_onehot(["ACDEFGHIKLMNPQRSTVWY"], window_len=20)
    with torch.no_grad():
        got = net(torch.as_tensor(x_ncl)).numpy()

    # Reference Keras NHWC (1, 20, 21, 1) calculation in pure NumPy
    x_nhwc = deepec.to_keras_nhwc(x_ncl)[0]  # (20, 21, 1)
    branch_vecs = []
    for idx, k in enumerate((4, 8, 16), start=1):
        ck, cb = layers[f"conv2d_{idx}"]
        steps = [np.sum(x_nhwc[t : t + k, :, :, None] * ck, axis=(0, 1, 2)) + cb for t in range(20 - k + 1)]
        pooled = np.maximum(0.0, np.stack(steps, axis=0)).max(axis=0)
        gamma, beta, mean, var = layers[f"batch_normalization_{idx}"]
        branch_vecs.append(gamma * (pooled - mean) / np.sqrt(var + 1e-3) + beta)
    h = np.concatenate(branch_vecs)
    for h_idx in (1, 2):
        dw, db = layers[f"dense_{h_idx}"]
        gamma, beta, mean, var = layers[f"batch_normalization_{3 + h_idx}"]
        h = np.maximum(0.0, gamma * ((h @ dw + db) - mean) / np.sqrt(var + 1e-3) + beta)
    hw, hb = layers["dense_3"]
    expected = (1.0 / (1.0 + np.exp(-(h @ hw + hb))))[None, :]
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


def test_deepec_no_train_guard_and_toy_cpu_fit(monkeypatch: pytest.MonkeyPatch):
    common = dict(window_len=16, conv_filters=2, kernel_sizes=(4, 8), hidden_dim=4, hidden_layers=1)
    cascade = deepec.DeepECCascade(
        binary_cnn=deepec.DeepECCNN(2, **common),
        ec3_cnn=deepec.DeepECCNN(2, **common),
        ec4_cnn=deepec.DeepECCNN(2, **common),
        terms_3d=("EC:1.1.1", "EC:2.7.1"),
        terms_4d=("EC:1.1.1.1", "EC:2.7.1.1"),
    )
    seqs = ["ACDEFGHIKL", "MNPQRSTVWY", "ACDEFGHIKM", "MNPQRSTVWA"]
    y4 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32)

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        deepec.fit_deepec_cascade(cascade, seqs, y4, epochs=2, batch_size=2)

    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    logs = deepec.fit_deepec_cascade(cascade, seqs, y4, epochs=3, batch_size=2, seed=5)
    assert set(logs.keys()) == {"binary_cnn", "ec3_cnn", "ec4_cnn"}
    assert logs["binary_cnn"]["epochs_ran"] == 3


def test_run_train_and_predict_modes_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # DeepGO train_and_predict via run()
    dg_root = tmp_path / "dg_train"
    dg_out = tmp_path / "dg_out" / "cc"
    dg_root.mkdir(parents=True)
    dg_out.mkdir(parents=True)
    np.savez(
        dg_root / "cc_terms.npz",
        terms=np.array(["GO:0005622", "GO:0005737"], dtype="U32"),
        is_a_edges=np.array([[1, 0]], dtype=np.int64),
    )
    np.savez(
        dg_root / "cc_train.npz",
        sequences=np.array(["MKTAYIAKQR", "ACDEFGHIKL", "MKTAYIAKQS", "ACDEFGHIKM"]),
        labels=np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
    )
    np.savez(
        dg_root / "cc_inputs.npz",
        ids=np.array(["T1", "T2"]),
        sequences=np.array(["MKTAYIAKQR", "ACDEFGHIKL"]),
    )
    dg_cfg = {
        "train": True,
        "use_ppi": False,
        "max_seq_len": 12,
        "max_ngrams": 10,
        "embedding_dim": 4,
        "conv_filters": 2,
        "conv_kernel": 3,
        "pool_length": 2,
        "pool_stride": 1,
        "node_dim": 4,
        "epochs": 2,
        "batch_size": 2,
    }
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        deepgo.run(dg_root, dg_out, "cc", dg_cfg)
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    dg_summary = deepgo.run(dg_root, dg_out, "cc", dg_cfg)
    assert dg_summary["mode"] == "train_and_predict"
    assert (dg_out / "cc_weights.npz").is_file()

    # DeepEC train_and_predict via run()
    ec_root = tmp_path / "ec_train"
    ec_out = tmp_path / "ec_out" / "ec"
    ec_root.mkdir(parents=True)
    ec_out.mkdir(parents=True)
    np.savez(
        ec_root / "train.npz",
        sequences=np.array(["MKTAYIAKQRQISF", "ACDEFGHIKLMNPQ", "MKTAYIAKQRQISW", "ACDEFGHIKLMNPR"]),
        terms_3d=np.array(["EC:1.1.1", "EC:2.7.1"], dtype="U32"),
        terms_4d=np.array(["EC:1.1.1.1", "EC:2.7.1.1"], dtype="U32"),
        labels_4d=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
    )
    np.savez(
        ec_root / "inputs.npz",
        ids=np.array(["E1", "E2"]),
        sequences=np.array(["MKTAYIAKQRQISF", "ACDEFGHIKLMNPQ"]),
        labels_4d=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )
    ec_cfg = {
        "train": True,
        "window_len": 16,
        "conv_filters": 2,
        "kernel_sizes": [4, 8],
        "hidden_dim": 4,
        "hidden_layers": 1,
        "epochs": 2,
        "batch_size": 2,
    }
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        deepec.run(ec_root, ec_out, "ec", ec_cfg)
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    ec_summary = deepec.run(ec_root, ec_out, "ec", ec_cfg)
    assert ec_summary["mode"] == "train_and_predict"
    assert ec_summary["metrics"] is not None
    assert (ec_out / "cascade_weights.npz").is_file()


@pytest.mark.parametrize("doc_name", ["deepgo.md", "deepec.md"])
def test_documentation_python_examples_runnable(
    doc_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    text = (ROOT / "docs" / "reproductions" / doc_name).read_text(encoding="utf-8")
    start = text.index("```python\n") + len("```python\n")
    end = text.index("\n```", start)
    code = text[start:end]
    namespace: dict[str, object] = {}
    exec(compile(code, doc_name, "exec"), namespace)
