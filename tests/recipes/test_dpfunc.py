"""Deterministic unit, weight-compatibility, validation, and micro-pipeline tests for DPFunc."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from deepgolab import dpfunc

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_PATH = REPO_ROOT / "recipes" / "methods" / "dpfunc.yaml"

# Exact state_dict key contract of upstream CSUBioGroup/DPFunc combine_inter_model(head=4)
UPSTREAM_STATE_KEYS_4HEAD: tuple[str, ...] = (
    "inter_embedding.embedding_layer.weight",
    "inter_embedding.linearLayer.0.weight",
    "inter_embedding.linearLayer.0.bias",
    "inter_embedding.linearLayer.3.weight",
    "inter_embedding.linearLayer.3.bias",
    "GNN.bn1.weight",
    "GNN.bn1.bias",
    "GNN.bn1.running_mean",
    "GNN.bn1.running_var",
    "GNN.bn1.num_batches_tracked",
    "GNN.bn2.weight",
    "GNN.bn2.bias",
    "GNN.bn2.running_mean",
    "GNN.bn2.running_var",
    "GNN.bn2.num_batches_tracked",
    "GNN.conv1.weight",
    "GNN.conv1.bias",
    "GNN.conv2.weight",
    "GNN.conv2.bias",
    "GNN.transformer_block.trans_q_list.0.weight",
    "GNN.transformer_block.trans_q_list.1.weight",
    "GNN.transformer_block.trans_q_list.2.weight",
    "GNN.transformer_block.trans_q_list.3.weight",
    "GNN.transformer_block.trans_k_list.0.weight",
    "GNN.transformer_block.trans_k_list.1.weight",
    "GNN.transformer_block.trans_k_list.2.weight",
    "GNN.transformer_block.trans_k_list.3.weight",
    "GNN.transformer_block.trans_v_list.0.weight",
    "GNN.transformer_block.trans_v_list.1.weight",
    "GNN.transformer_block.trans_v_list.2.weight",
    "GNN.transformer_block.trans_v_list.3.weight",
    "GNN.transformer_block.concat_trans.weight",
    "GNN.transformer_block.ff.0.weight",
    "GNN.transformer_block.ff.0.bias",
    "GNN.transformer_block.ff.2.weight",
    "GNN.transformer_block.ff.2.bias",
    "GNN.transformer_block.layernorm.weight",
    "GNN.transformer_block.layernorm.bias",
    "classify.0.weight",
    "classify.0.bias",
    "classify.0.running_mean",
    "classify.0.running_var",
    "classify.0.num_batches_tracked",
    "classify.1.weight",
    "classify.1.bias",
    "classify.4.weight",
    "classify.4.bias",
    "classify.7.weight",
    "classify.7.bias",
)


class _UnsafePicklePayload:
    pass


def _set_identity_bn(bn: torch.nn.BatchNorm1d) -> None:
    bn.weight.fill_(1.0)
    bn.bias.zero_()
    bn.running_mean.zero_()
    bn.running_var.fill_(1.0 - bn.eps)


def test_recipe_yaml_matches_published_defaults() -> None:
    raw = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {"method", "protocol", "params", "benchmark"}
    assert raw["method"] == "dpfunc"
    assert raw["protocol"] == "reference"
    assert raw["params"] == dpfunc.DEFAULT_PARAMS
    resolved = dpfunc.resolve_params(raw["params"])
    assert resolved["inter_size"] == 22369
    assert resolved["inter_hid"] == 1280
    assert resolved["graph_size"] == 1280
    assert resolved["graph_hid"] == 1280
    assert resolved["heads"] == 4
    assert resolved["dropout"] == pytest.approx(0.3)
    assert resolved["focal_gamma"] == pytest.approx(2.0)
    assert resolved["learning_rate"] == pytest.approx(1e-4)
    assert resolved["batch_size"] == 64
    assert resolved["epochs"] == 15
    assert resolved["ensemble_last_k"] == 3


def test_upstream_state_dict_parity_and_pt_checkpoint_loading(tmp_path: Path) -> None:
    model = dpfunc.DPFuncModel(
        inter_size=12,
        inter_hid=4,
        graph_size=4,
        graph_hid=4,
        label_num=3,
        head=4,
    )
    assert tuple(model.state_dict().keys()) == UPSTREAM_STATE_KEYS_4HEAD
    # Verify DGL GraphConv weight layout is (in_feats, out_feats), NOT nn.Linear's (out, in)
    assert tuple(model.GNN.conv1.weight.shape) == (4, 4)
    assert tuple(model.classify[1].weight.shape) == (16, 8)
    assert tuple(model.classify[7].weight.shape) == (3, 16)

    # Simulate upstream torch.save({'epoch': 14, 'model_state_dict': ..., 'optimizer_state_dict': ...})
    torch.manual_seed(99)
    src_model = dpfunc.DPFuncModel(
        inter_size=12,
        inter_hid=4,
        graph_size=4,
        graph_hid=4,
        label_num=3,
        head=4,
    )
    opt = torch.optim.AdamW(src_model.parameters(), lr=1e-4)
    ckpt_pt = tmp_path / "DPFunc_mf_0of3model.pt"
    torch.save(
        {
            "epoch": 14,
            "model_state_dict": src_model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
        },
        ckpt_pt,
    )

    dst_model = dpfunc.DPFuncModel(
        inter_size=12,
        inter_hid=4,
        graph_size=4,
        graph_hid=4,
        label_num=3,
        head=4,
    )
    meta = dpfunc.load_checkpoint_into_model(dst_model, ckpt_pt)
    assert meta["epoch"] == 14
    for key, src_val in src_model.state_dict().items():
        torch.testing.assert_close(dst_model.state_dict()[key], src_val)


def test_graph_conv_and_segment_softmax_exact_numerical_values() -> None:
    # Graph 0: 3-node path 0 <-> 1 <-> 2 (undirected -> 4 directed edges: 0->1, 1->0, 1->2, 2->1)
    #   degrees: deg(0)=1, deg(1)=2, deg(2)=1
    # Graph 1: 2 isolated nodes (nodes 3 and 4, 0 edges)
    g = dpfunc.BatchedGraph(
        num_graphs=2,
        node_counts=torch.tensor([3, 2], dtype=torch.long),
        graph_ids=torch.tensor([0, 0, 0, 1, 1], dtype=torch.long),
        edge_src=torch.tensor([0, 1, 1, 2], dtype=torch.long),
        edge_dst=torch.tensor([1, 0, 2, 1], dtype=torch.long),
        features=torch.tensor(
            [
                [2.0, 0.0],  # node 0
                [0.0, 4.0],  # node 1
                [6.0, 0.0],  # node 2
                [5.0, 5.0],  # node 3 (isolated)
                [1.0, 3.0],  # node 4 (isolated)
            ],
            dtype=torch.float32,
        ),
    )
    conv = dpfunc.GraphConvLayer(2, 2)
    with torch.no_grad():
        conv.weight.copy_(torch.eye(2))
        conv.bias.copy_(torch.tensor([0.5, -0.5]))
        out = conv(g, g.features).numpy()

    # Exact hand-calculated DGL norm='both' output:
    # node 0 receives from 1: feat[1] / sqrt(deg(1)*deg(0)) = [0, 4] / sqrt(2) + bias
    # node 1 receives from 0 & 2: ([2, 0]/1 + [6, 0]/1) / sqrt(2) + bias = [8/sqrt(2), 0] + bias
    # node 2 receives from 1: [0, 4] / sqrt(2) + bias
    # isolated nodes 3, 4 receive only bias = [0.5, -0.5]
    s2 = math.sqrt(2.0)
    expected = np.array(
        [
            [0.5, 4.0 / s2 - 0.5],
            [8.0 / s2 + 0.5, -0.5],
            [0.5, 4.0 / s2 - 0.5],
            [0.5, -0.5],
            [0.5, -0.5],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)

    # Disjoint segment softmax across Graph 0 (3 nodes) and Graph 1 (2 nodes)
    logits = torch.tensor([[0.0], [math.log(2.0)], [math.log(5.0)], [10.0], [10.0]], dtype=torch.float32)
    probs = dpfunc.segment_softmax(logits, g.graph_ids, 2).squeeze(1).numpy()
    np.testing.assert_allclose(probs, np.array([0.125, 0.25, 0.625, 0.5, 0.5], dtype=np.float32), atol=1e-6)


def test_full_dpfunc_forward_focal_loss_and_hotspot_detection_exact_numbers() -> None:
    # 1-head tiny DPFuncModel with identity projections & LayerNorm disabled via zero/unit weights
    model = dpfunc.DPFuncModel(
        inter_size=3,
        inter_hid=2,
        graph_size=2,
        graph_hid=2,
        label_num=2,
        head=1,
        dropout=0.0,
        attention_scale=4.0,  # sqrt(scale) = 2.0
    )
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        _set_identity_bn(model.GNN.bn1)
        _set_identity_bn(model.GNN.bn2)
        _set_identity_bn(model.classify[0])

        # Domain 0 -> [2.0, 0.0], Domain 1 -> [0.0, 2.0]; linearLayer = identity on positive inputs
        model.inter_embedding.embedding_layer.weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]))
        model.inter_embedding.linearLayer[0].weight.copy_(torch.eye(2))
        model.inter_embedding.linearLayer[3].weight.copy_(torch.eye(2))

        # Zero GraphConv weights -> residual GCN keeps initial residue features h unchanged!
        # Attention Q, K, V, concat_trans = identity; ff = 0; layernorm: weight=0, bias=0?
        # Keep LayerNorm standard (weight=1, bias=0): for 2D vector [a, b], LN([a, b]) = [+1, -1] if a>b.
        tb = model.GNN.transformer_block
        tb.trans_q_list[0].weight.copy_(torch.eye(2))
        tb.trans_k_list[0].weight.copy_(torch.eye(2))
        tb.trans_v_list[0].weight.copy_(torch.eye(2))
        tb.concat_trans.weight.copy_(torch.eye(2))
        tb.layernorm.weight.fill_(1.0)
        tb.layernorm.bias.zero_()

        # Classifier: pass concatenated (init_avg_h [2], readout [2]) -> hidden -> logits
        model.classify[1].weight[:4, :4].copy_(torch.eye(4))
        model.classify[4].weight[:4, :4].copy_(torch.eye(4))
        # Output 0 reads readout[0] (col 2), Output 1 reads init_avg[1] (col 1)
        model.classify[7].weight[0, 2] = 1.0
        model.classify[7].weight[1, 1] = 1.0

    model.eval()
    # Single protein with 2 residues: r0 = [2.0, 0.0], r1 = [0.0, 2.0], no edges, domain 0 active ([2, 0]).
    # Dot products with domain [2, 0] divided by sqrt(4)=2:
    #   att(r0) = (2*2 + 0)/2 = 2.0; att(r1) = 0.0 -> alpha = [e^2/(e^2+1), 1/(e^2+1)].
    g = dpfunc.BatchedGraph(
        num_graphs=1,
        node_counts=torch.tensor([2], dtype=torch.long),
        graph_ids=torch.tensor([0, 0], dtype=torch.long),
        edge_src=torch.empty(0, dtype=torch.long),
        edge_dst=torch.empty(0, dtype=torch.long),
        features=torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float32),
    )
    inter_bag = (
        torch.tensor([0], dtype=torch.long),
        torch.tensor([0, 1], dtype=torch.long),
        torch.tensor([1.0], dtype=torch.float32),
    )
    with torch.no_grad():
        logits, alphas = model.forward_with_attention(inter_bag, g)

    a0 = math.exp(2.0) / (math.exp(2.0) + 1.0)
    a1 = 1.0 / (math.exp(2.0) + 1.0)
    np.testing.assert_allclose(alphas.squeeze(1).numpy(), [a0, a1], rtol=1e-6, atol=1e-6)
    # For r0: merged = [2*(1+a0), 0] -> LN = [+1, -1]; For r1: merged = [0, 2*(1+a1)] -> LN = [-1, +1]
    # readout = sum_nodes(LN) = [0, 0]; init_avg_h = [1.0, 1.0].
    # After ReLU classifier: readout[0]=0 -> logit0=0; init_avg_h[1]=1/sqrt(1-1e-5) -> logit1 ~= 1.0!
    expected_logit1 = 1.0 / math.sqrt(1.0 - 1e-5)
    np.testing.assert_allclose(logits.numpy(), [[0.0, expected_logit1]], rtol=1e-5, atol=1e-5)

    # FocalLoss exact check at logit=0 (p=0.5), gamma=2: -(0.5)^2 * log(0.5) = 0.25 * ln(2)
    fl = dpfunc.FocalLoss(gamma=2.0)
    loss_val = float(fl(torch.zeros((1, 2)), torch.tensor([[1.0, 0.0]])).item())
    assert loss_val == pytest.approx(0.25 * math.log(2.0), rel=1e-6)

    # Hotspot detection (Methods p. 10) with pLDDT < 50 filtering
    # Sorted head-0 scores: [0.50, 0.46, 0.10, 0.08, 0.06] -> gaps = [0.04, 0.36, 0.02, 0.02], mean = 0.11
    # Gap at index 1 (0.36 > 0.11) cuts after top-2 residues (2 and 0); pLDDT drops index 0 (42 < 50).
    att_mat = np.array([[0.46], [0.08], [0.50], [0.06], [0.10]], dtype=np.float32)
    plddt = np.array([42.0, 90.0, 88.0, 95.0, 91.0], dtype=np.float32)
    assert dpfunc.detect_significant_residues(att_mat) == [[2, 0]]
    assert dpfunc.detect_significant_residues(att_mat, plddt=plddt, min_plddt=50.0) == [[2]]


def test_strict_input_validation_rejects_pickled_and_malformed_inputs(tmp_path: Path) -> None:
    # 1. Pickled object array in NPZ must be rejected
    pickled_npz = tmp_path / "pickled.npz"
    np.savez(pickled_npz, ids=np.array([{"bad": 1}], dtype=object))
    with pytest.raises(ValueError, match="pickled"):
        dpfunc.load_split_npz(pickled_npz)

    # 2. Out-of-bounds edge index
    bad_edge_npz = tmp_path / "bad_edges.npz"
    np.savez(
        bad_edge_npz,
        ids=np.array(["P1"]),
        node_ptr=np.array([0, 3]),
        residue_features=np.ones((3, 4), dtype=np.float32),
        edge_ptr=np.array([0, 1]),
        edge_src=np.array([0]),
        edge_dst=np.array([5]),  # >= 3 residues
        domain_indptr=np.array([0, 1]),
        domain_indices=np.array([0]),
        inter_size=np.asarray(4),
    )
    with pytest.raises(ValueError, match="bounds"):
        dpfunc.load_split_npz(bad_edge_npz, expected_graph_size=4, expected_inter_size=4)

    # 3. Non-binary labels and NaN features
    bad_lbl_npz = tmp_path / "bad_labels.npz"
    np.savez(
        bad_lbl_npz,
        ids=np.array(["P1"]),
        node_ptr=np.array([0, 2]),
        residue_features=np.ones((2, 4), dtype=np.float32),
        edge_ptr=np.array([0, 0]),
        edge_src=np.empty(0, dtype=np.int64),
        edge_dst=np.empty(0, dtype=np.int64),
        domain_indptr=np.array([0, 0]),
        domain_indices=np.empty(0, dtype=np.int64),
        inter_size=np.asarray(4),
        labels=np.array([[0.3, 1.0]], dtype=np.float32),
        terms=np.array(["GO:0000001", "GO:0000002"]),
    )
    with pytest.raises(ValueError, match="binary"):
        dpfunc.load_split_npz(bad_lbl_npz, expected_graph_size=4, expected_inter_size=4)

    # 4. Unsafe arbitrary Python object saved in a .pt file must be blocked by weights_only=True
    unsafe_pt = tmp_path / "unsafe.pt"
    torch.save(_UnsafePicklePayload(), unsafe_pt)
    dummy = dpfunc.DPFuncModel(4, 4, 4, 4, 2, head=1)
    with pytest.raises((pickle.UnpicklingError, RuntimeError, ValueError)):
        dpfunc.load_checkpoint_into_model(dummy, unsafe_pt)

    # 5. Cycle in GO hierarchy edges must be rejected
    with pytest.raises(ValueError, match="Cycle"):
        dpfunc.build_term_hierarchy(["GO:1", "GO:2"], parent_edges=[[0, 1], [1, 0]])


def _write_tiny_split(
    path: Path,
    ids: list[str],
    terms: list[str],
    *,
    with_labels: bool = True,
) -> None:
    # 4-dim residue features, 6-dim InterPro vocabulary, 3D C-alpha coordinates generating contact graphs
    node_ptr = [0]
    feats = []
    coords = []
    dom_indptr = [0]
    dom_indices = []
    labels = np.zeros((len(ids), len(terms)), dtype=np.float32)

    for idx, pid in enumerate(ids):
        is_a = "A" in pid
        # 3 residues per protein; residues 0 and 1 are 3.8 A apart (connected), residue 2 is 20 A away
        pts = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32)
        f = (
            np.array(
                [[1.5, 0.5, -0.5, -1.0], [1.2, 0.8, -0.4, -0.8], [0.5, 0.2, 0.0, -0.2]], dtype=np.float32
            )
            if is_a
            else np.array(
                [[-1.0, -0.5, 1.4, 0.9], [-0.8, -0.4, 1.1, 1.2], [-0.2, 0.0, 0.4, 0.6]], dtype=np.float32
            )
        )
        feats.append(f)
        coords.append(pts)
        node_ptr.append(node_ptr[-1] + 3)

        doms = [0, 1] if is_a else [3, 4]
        dom_indices.extend(doms)
        dom_indptr.append(len(dom_indices))

        # Leaf GO annotations only (term 1 for family A, term 2 for family B; term 0 is parent root)
        labels[idx, 1 if is_a else 2] = 1.0

    payload: dict[str, np.ndarray] = {
        "ids": np.asarray(ids, dtype="U32"),
        "node_ptr": np.asarray(node_ptr, dtype=np.int64),
        "residue_features": np.vstack(feats),
        "ca_coords": np.vstack(coords),
        "contact_threshold": np.asarray(10.0, dtype=np.float32),
        "domain_indptr": np.asarray(dom_indptr, dtype=np.int64),
        "domain_indices": np.asarray(dom_indices, dtype=np.int64),
        "inter_size": np.asarray(6, dtype=np.int64),
        "terms": np.asarray(terms, dtype="U32"),
    }
    if with_labels:
        payload["labels"] = labels
    np.savez(path, **payload)


def test_run_inference_ensemble_hierarchy_and_no_train_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "dpfunc_root"
    out_train = tmp_path / "out_train" / "mf"
    out_infer = tmp_path / "out_infer" / "mf"
    root.mkdir(parents=True)
    out_train.mkdir(parents=True)
    out_infer.mkdir(parents=True)

    terms = ["GO:0003674", "GO:0003677", "GO:0003824"]
    # GO:0003677 and GO:0003824 are children of GO:0003674
    np.savez(
        root / "mf_terms.npz",
        terms=np.asarray(terms, dtype="U32"),
        parent_edges=np.array([[1, 0], [2, 0]], dtype=np.int64),
    )
    _write_tiny_split(root / "mf_train.npz", ["TR_A0", "TR_A1", "TR_B0", "TR_B1"], terms)
    _write_tiny_split(root / "mf_valid.npz", ["VA_A0", "VA_B0"], terms)
    _write_tiny_split(root / "mf_test.npz", ["TE_A0", "TE_B0"], terms)

    tiny_cfg = {
        "inter_size": 6,
        "inter_hid": 4,
        "graph_size": 4,
        "graph_hid": 4,
        "heads": 2,
        "attention_scale": 4.0,
        "batch_size": 2,
        "epochs": 2,
        "ensemble_last_k": 2,
        "learning_rate": 0.01,
        "train": True,
        "seed": 7,
    }

    # 1. PROTFUNC_NO_TRAIN must block fitting before writing artifacts
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        dpfunc.run(root, out_train, "mf", tiny_cfg)
    assert not (out_train / "predictions.npz").exists()

    # 2. Micro 2-epoch fit on 4 tiny synthetic proteins (completes in <50 ms)
    monkeypatch.delenv("PROTFUNC_NO_TRAIN", raising=False)
    train_summary = dpfunc.run(root, out_train, "mf", tiny_cfg)
    assert json.loads(json.dumps(train_summary, allow_nan=False))["mode"] == "train_and_predict"
    assert train_summary["counts"]["ensemble_members"] == 2
    assert train_summary["counts"]["hierarchy_edges"] == 2
    assert train_summary["metrics"] is not None

    with np.load(out_train / "predictions.npz", allow_pickle=False) as pred_z:
        assert pred_z["ids"].tolist() == ["TE_A0", "TE_B0"]
        assert pred_z["terms"].tolist() == terms
        scores_train = pred_z["scores"]
        truth_train = pred_z["truth"]
        assert scores_train.shape == (2, 3)
        # True-path inequality: parent GO:0003674 >= both child terms
        assert np.all(scores_train[:, 0] >= scores_train[:, 1])
        assert np.all(scores_train[:, 0] >= scores_train[:, 2])
        # Leaf truth annotations propagated to parent GO:0003674
        np.testing.assert_array_equal(truth_train, np.array([[1, 1, 0], [1, 0, 1]], dtype=np.uint8))

    # 3. Pure inference works even when PROTFUNC_NO_TRAIN=1 and matches saved 2-checkpoint ensemble exactly
    for ckpt_file in out_train.glob("DPFunc_mf_*of2model.npz"):
        (root / ckpt_file.name).write_bytes(ckpt_file.read_bytes())

    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    infer_summary = dpfunc.run(root, out_infer, "mf", {**tiny_cfg, "train": False})
    assert infer_summary["mode"] == "inference"
    assert infer_summary["counts"]["ensemble_members"] == 2
    with np.load(out_infer / "predictions.npz", allow_pickle=False) as infer_z:
        np.testing.assert_allclose(infer_z["scores"], scores_train, rtol=0, atol=1e-7)


def test_documentation_python_example_runnable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    doc_path = REPO_ROOT / "docs" / "reproductions" / "dpfunc.md"
    text = doc_path.read_text(encoding="utf-8")
    start = text.index("```python\n") + len("```python\n")
    end = text.index("\n```", start)
    namespace: dict[str, object] = {}
    exec(compile(text[start:end], "dpfunc.md", "exec"), namespace)
