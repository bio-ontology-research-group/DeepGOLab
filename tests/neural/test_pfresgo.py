import numpy as np
import pytest

torch = pytest.importorskip("torch")
from deepgolab.nn.pfresgo import FunctionDecoder  # noqa: E402


def test_padding_does_not_change_decoding():
    torch.manual_seed(2)
    decoder = FunctionDecoder(torch.randn(5, 128), 2).eval()
    aa = torch.randn(2, 5, 26)
    x = torch.randn(2, 5, 1024, requires_grad=True)
    mask = torch.tensor([[False, False, True, True, True], [False] * 5])
    y = decoder(aa, x, mask)
    ref = decoder(aa[:1, :2], x[:1, :2], mask[:1, :2])
    torch.testing.assert_close(y[:1], ref)
    y.sum().backward()
    assert x.grad[mask].count_nonzero() == 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in decoder.parameters())


def test_packed_projections_match_keras_layout():
    class Group(dict):
        def __init__(self, values):
            super().__init__(enumerate(values))
            self.attrs = {"weight_names": list(self)}

    torch.manual_seed(321)
    model = FunctionDecoder(torch.randn(5, 128), 1)

    def dense(m):
        return [m.weight.detach().numpy().T, m.bias.detach().numpy()]

    weights = {
        "AA_embedding": Group([model.aa.weight.detach().T.numpy()]),
        "model": Group(sum([dense(model.encode[i]) for i in [0, 2, 4]], [])),
        "group_wise_linear": Group(
            [model.weights.detach().numpy(), model.bias.detach().numpy(), *dense(model.output)]
        ),
    }
    p = []
    layer = model.decoder[0]
    for block in [layer.self_attn, layer.multihead_attn]:
        for w, b in zip(block.in_proj_weight.chunk(3), block.in_proj_bias.chunk(3), strict=True):
            p.extend([w.detach().T.numpy(), b.detach().numpy()])
        p.extend(dense(block.out_proj))
    for block in [layer.linear1, layer.linear2, layer.norm1, layer.norm2, layer.norm3]:
        p.extend(dense(block))
    weights["decoder_1"] = Group(p)
    restored = FunctionDecoder(model.queries, 1)
    restored.load_keras(weights)
    for x, y in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(x, y)
    with pytest.raises(ValueError, match="depth"):
        FunctionDecoder(np.zeros((5, 128)), 2).load_keras(weights)
