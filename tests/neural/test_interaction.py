import json

import numpy as np
import pytest
import scipy.sparse as sp

torch = pytest.importorskip("torch")

from deepgolab import interaction  # noqa: E402
from deepgolab.nn.interaction import InteractionNetwork, incoming, neighbourhood  # noqa: E402


def test_top_ties_and_direction():
    # Pin the asymmetric degree order and larger index on a tie.
    x = sp.csr_matrix([[0, 0.3, 0.3], [0.3, 0, 0.1], [0.3, 0.1, 0]])
    a = np.array([[1, 0, 0.3], [0.3, 1, 0], [0.3, 0, 1]])
    expected = np.diag(a.sum(0) ** -0.5) @ a @ np.diag(a.sum(1) ** -0.5)
    assert np.allclose(incoming(x, 2).toarray(), expected)


def test_blocks_match_dense_graph_and_gradients():
    torch.manual_seed(8)
    graph = incoming(sp.csr_matrix([[0, 0.2, 0], [0.2, 0, 0.7], [0, 0.7, 0]]), 3)
    feats = sp.csr_matrix([[1, 2], [0, 1], [1, 0]], dtype="f4")
    model = InteractionNetwork(2, 3, hidden=7, depth=2, dropout=0)
    nodes = [1, 2, 1]
    observed = model(neighbourhood(graph, feats, nodes, 2))
    x = torch.relu(torch.tensor(feats.toarray()) @ model.domains.weight + model.bias)
    for layer in model.layers:
        x = x + torch.relu(layer(torch.tensor(graph.toarray()) @ x))
    expected = model.head(x[nodes])
    torch.testing.assert_close(observed, expected)
    actual_grad = torch.autograd.grad(observed.sum(), list(model.parameters()))
    expected_grad = torch.autograd.grad(expected.sum(), list(model.parameters()))
    for a, b in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, b)


def test_real_workflow_on_tiny_graph(tmp_path):
    root = tmp_path
    out = tmp_path / "runs"
    out.mkdir()
    for name, keys in {
        "ppi": ["A", "B", "C"],
        "mf_train": ["A", "B"],
        "mf_valid": ["C"],
        "mf_test": ["D", "E"],
    }.items():
        (root / f"{name}_pid_list.txt").write_text("".join(k + "\n" for k in keys))
        (root / f"{name}.fasta").write_text("".join(f">{k}\nMKT\n" for k in keys))
    (root / "mf_train_go.txt").write_text("A X\nB Y\nabsent LEAK\n")
    (root / "mf_valid_go.txt").write_text("C X\n")
    (root / "matched.tsv").write_text("D A 1\nD B 2\n")
    sp.save_npz(root / "ppi_mat.npz", sp.csr_matrix(np.ones((3, 3)) * 0.1))
    sp.save_npz(root / "ppi_interpro.npz", sp.eye(3, format="csr"))
    cfg = dict(top=3, hidden=8, depth=2, dropout=0.0, epochs=1, batch_size=2, seeds=[0, 1, 2])
    interaction.prepare(root, out, "mf", cfg)
    split = np.load(out / "split.npz")
    assert split["terms"].tolist() == ["X", "Y"]
    assert split["test_nodes"].tolist() == [1, -1]
    interaction.train(out, cfg, 1, check=True)
    assert not list(out.glob("*.pt"))
    (root / "mf_test_go.txt").write_text("D X\nE Z\n")

    def save(i, x):
        np.savez(
            out / f"member-{i}.npz",
            scores=np.array(x),
            seed=i - 1,
            config=json.dumps(cfg),
            inputs=interaction.fingerprint(out),
        )

    for i in (1, 2, 3):
        save(i, [[0.8, 0.1], [0, 0]])
    report = interaction.score(root, out, "mf", cfg, 2 / 3)
    assert report["proteins"] == 2 and report["within_tolerance"]
    save(2, [[0.8, 0.1], [0.2, 0]])
    with pytest.raises(ValueError, match="unmapped"):
        interaction.score(root, out, "mf", cfg, 2 / 3)


def test_training_threshold_grid_matches_numpy():
    rng = np.random.default_rng(3)
    truth = np.eye(8, dtype="f4")
    x = rng.random((8, 8), dtype="f4")
    x[0, :] = 0
    assert interaction.tensor_fmax(torch.tensor(truth), torch.tensor(x)) == pytest.approx(
        interaction.validation_fmax(truth, x)
    )
