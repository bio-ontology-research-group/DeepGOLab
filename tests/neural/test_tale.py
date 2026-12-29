import runpy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from deepgolab.nn.tale import TALE  # noqa: E402


def test_tale_joint_attention_and_gradient():
    cfg = dict(
        hidden_size=8,
        length=14,
        num_heads=2,
        filter_size=8,
        dropout=0.0,
        num_hidden_layers=1,
        joint_similarity_filter_size=3,
        joint_similarity_kernel_size=10,
    )
    m = TALE(cfg, [[0, 3], [0, 1], [0, 2]], [[0, 1], [0, 2]])
    x = torch.tensor([[1, 5, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [3, 5, 2, 3, 4, 6, 9, 0, 0, 0, 0, 0, 0, 0]])
    logits = m(x)
    encoded = m.norm(m.layers[0](m.tokens(x) * m.scale + m.pos, x.ne(0)))
    sim = (encoded @ (m.labels(m.ancestors).sum(1) * m.scale).T).softmax(-1)
    pooled = m.conv(torch.nn.functional.pad(sim.transpose(1, 2), (4, 5)))
    weights = pooled.relu().amax(1).softmax(-1)
    expected = m.classifier((encoded * weights.unsqueeze(-1)).sum(1))
    torch.testing.assert_close(logits, expected)
    y = torch.zeros_like(logits)
    loss = m.loss(logits, y, 0.5)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_tale_no_cross_protein_tokens():
    fn = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/tale.py"))["batch_tokens"]
    tok = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0, 0, 0])
    off = torch.tensor([0, 2, 7])
    assert fn(tok, off, torch.arange(2), torch.arange(3), False).tolist() == [[1, 2, 0], [3, 4, 5]]


def test_tale_filter_and_clipped_bce():
    root = Path(__file__).resolve().parents[2]
    eligible = runpy.run_path(str(root / "benchmarks/tale_filter.py"))["eligible"]
    import numpy as np

    # The first row is exactly at the maximum. The fourth is shorter than it.
    tokens = np.array([1, 20, 3, 21, 4, 5, 6, 7, 0, 0])
    offsets = np.array([0, 2, 4, 7, 8])
    np.testing.assert_array_equal(eligible(tokens, offsets, 2), [0, 3])
    cfg = dict(
        hidden_size=8,
        length=14,
        num_heads=2,
        filter_size=8,
        dropout=0.0,
        num_hidden_layers=1,
        joint_similarity_filter_size=3,
        joint_similarity_kernel_size=10,
        bce_epsilon=1e-7,
    )
    m = TALE(cfg, [[0, 3], [0, 1], [0, 2]], [[0, 1], [0, 2]])
    z = torch.tensor([[-25.0, 25.0, 0.0]], requires_grad=True)
    y = torch.tensor([[1.0, 0.0, 0.0]])
    value = m.loss(z, y, 0)
    expected = torch.nn.functional.binary_cross_entropy(z.sigmoid().clamp(1e-7, 1 - 1e-7), y)
    torch.testing.assert_close(value, expected)
    value.backward()
    torch.testing.assert_close(z.grad, torch.tensor([[0.0, 0.0, 1 / 6]]))
