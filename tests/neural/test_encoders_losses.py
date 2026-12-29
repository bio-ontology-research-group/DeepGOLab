import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from deepgolab.nn.encoders import DeepGOCNN, MLPBlock, MLPEncoder, Residual
from deepgolab.nn.losses import ASL, BCE, Focal, WeightedBCE
from deepgolab.nn.scorers import FlatScorer
from deepgolab.registry import available, build
from deepgolab.types import TermSpace

# ---------------------------------------------------------------- encoders


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_deepgocnn_paper_preset_parameter_count_and_shapes():
    """Hand derivation. Kernels 8,16,...,128 (16 of them, sum = 8 * 136 = 1088), 512 filters, 21 input channels:
    conv weights 21 * 512 * 1088 = 11,698,176 ; conv biases 16 * 512 = 8,192 ; total 11,706,368.
    Feature vector 16 * 512 = 8192; flat scorer with T terms adds 8192 * T + T."""
    enc = DeepGOCNN((21, 2000), preset="deepgoplus")
    assert enc.kernels == list(range(8, 129, 8)) and len(enc.kernels) == 16
    assert enc.out_dim == 8192
    assert n_params(enc) == 21 * 512 * 1088 + 16 * 512 == 11_706_368
    sc = FlatScorer(enc.out_dim, TermSpace("go:t:0", [f"GO:{i}" for i in range(100)]))
    assert n_params(sc) == 8192 * 100 + 100


def test_deepgocnn_deepgo2_preset_adds_hidden_layer():
    # deepgo2 DGCNNModel: 22 channels, MAXLEN 1000, fc1 8192 -> 1024: conv 22*512*1088 + 8192, fc 8192*1024 + 1024
    enc = DeepGOCNN((22, 1000), preset="deepgo2")
    assert n_params(enc) == 22 * 512 * 1088 + 16 * 512 + 8192 * 1024 + 1024
    assert enc.out_dim == 1024


def test_deepgocnn_forward_shape_and_equals_maxpool_formulation():
    torch.manual_seed(0)
    enc = DeepGOCNN((5, 40), max_kernel=17, n_filters=7)  # kernels 8, 16
    x = torch.randn(3, 5, 40)
    y = enc(x)
    assert y.shape == (3, 14)
    ref = torch.cat([torch.nn.MaxPool1d(40 - c.kernel_size[0] + 1)(c(x)).flatten(1) for c in enc.convs], 1)
    torch.testing.assert_close(y, ref)


def test_deepgocnn_hand_computed_motif_detector():
    """One kernel of size 8, one filter, all-ones weights, bias 0 -> output = max over windows of the number
    of non-zero entries in the window (hand count below)."""
    enc = DeepGOCNN((1, 20), max_kernel=9, n_filters=1)
    with torch.no_grad():
        enc.convs[0].weight.fill_(1.0)
        enc.convs[0].bias.zero_()
    x = torch.zeros(1, 1, 20)
    x[0, 0, [3, 4, 5, 6, 7, 12]] = 1  # window 0..7 holds 5 ones (3..7); window 4..11 holds 4; best is 5
    assert enc(x).item() == pytest.approx(5.0)
    x[0, 0, [8, 9]] = 1  # window 3..10 now holds 3,4,5,6,7,8,9 = 7 ones
    assert enc(x).item() == pytest.approx(7.0)


def test_deepgocnn_glorot_normal_init_statistics():
    torch.manual_seed(0)
    enc = DeepGOCNN((21, 200), max_kernel=17, n_filters=64)
    w = enc.convs[1].weight  # k = 16: fan_in 21*16, fan_out 64*16 -> std = sqrt(2 / (fan_in + fan_out))
    assert w.std().item() == pytest.approx(math.sqrt(2 / (21 * 16 + 64 * 16)), rel=0.05)
    assert enc.convs[1].bias.abs().max().item() == 0


def test_mlp_deepgo2_form_by_hand():
    """MLPBlock(x) = Dropout(LayerNorm(ReLU(Wx + b))); Residual(f)(x) = x + f(x) (deepgo2 base.py)."""
    torch.manual_seed(1)
    enc = MLPEncoder((6,), hidden=4, dropout=0.0).eval()
    assert n_params(enc) == (6 * 4 + 4 + 2 * 4) + (4 * 4 + 4 + 2 * 4)  # 36 + 28
    x = torch.randn(3, 6)
    b1, res = enc.net[0], enc.net[1]
    h = F.layer_norm(F.relu(x @ b1.linear.weight.T + b1.linear.bias), (4,), b1.norm.weight, b1.norm.bias)
    b2 = res.fn
    h2 = h + F.layer_norm(F.relu(h @ b2.linear.weight.T + b2.linear.bias), (4,), b2.norm.weight, b2.norm.bias)
    torch.testing.assert_close(enc(x), h2)
    assert enc.out_dim == 4


def test_mlp_plain_and_batchnorm_variants():
    plain = MLPEncoder((10,), hidden=(8, 5), residual=False, norm=None, dropout=0.0)
    assert n_params(plain) == (10 * 8 + 8) + (8 * 5 + 5) and plain.out_dim == 5
    bn = MLPBlock(4, 4, norm="batch", dropout=0.0)
    assert isinstance(bn.norm, torch.nn.BatchNorm1d)
    assert isinstance(Residual(bn).fn, MLPBlock)


def test_registry_names():
    assert {"mlp", "deepgocnn"} <= set(available("encoder"))
    assert {"bce", "weighted_bce", "focal", "asl"} <= set(available("loss"))
    assert "flat" in available("scorer")
    assert isinstance(build("encoder", {"name": "mlp", "hidden": 3}, input_shape=(5,)), MLPEncoder)


# ---------------------------------------------------------------- losses
# Two cells: logit 0 with target 1, logit 2 with target 0.  p = sigmoid(z): 0.5 and 1 / (1 + e^-2).
Z = torch.tensor([[0.0, 2.0]])
Y = torch.tensor([[1.0, 0.0]])
P2 = 1 / (1 + math.exp(-2))


def test_bce_by_hand():
    expected = (-math.log(0.5) + -math.log(1 - P2)) / 2  # = (0.693147 + 2.126928) / 2
    assert BCE()(Z, Y).item() == pytest.approx(expected, rel=1e-6)
    assert expected == pytest.approx(1.410038, abs=1e-6)
    assert BCE(reduction="sum")(Z, Y).item() == pytest.approx(2 * expected, rel=1e-6)


def test_weighted_bce_by_hand_and_auto_weights():
    expected = (3 * -math.log(0.5) + -math.log(1 - P2)) / 2
    assert WeightedBCE(pos_weight=3.0)(Z, Y).item() == pytest.approx(expected, rel=1e-6)
    # auto: n = 4 proteins; term 0 has 1 positive -> (4 - 1) / 1 = 3; term 1 has 4 positives -> 0/4 -> floored at 1
    lab = sp.csr_matrix(np.array([[1, 1], [0, 1], [0, 1], [0, 1]], dtype=np.float32))
    w = WeightedBCE("auto")
    w.prepare(lab)
    assert w.pos_weight.tolist() == [3.0, 1.0]
    assert w(Z, Y).item() == pytest.approx(expected, rel=1e-6)


def test_focal_by_hand():
    g = 2.0
    pos = (1 - 0.5) ** g * -math.log(0.5)  # p_t = 0.5
    neg = (P2) ** g * -math.log(1 - P2)  # p_t = 1 - p, (1 - p_t) = p
    assert Focal(gamma=g)(Z, Y).item() == pytest.approx((pos + neg) / 2, rel=1e-5)
    assert Focal(gamma=0.0)(Z, Y).item() == pytest.approx(BCE()(Z, Y).item(), rel=1e-6)
    # alpha = 0.25 weights positives by 0.25 and negatives by 0.75
    assert Focal(gamma=g, alpha=0.25)(Z, Y).item() == pytest.approx((0.25 * pos + 0.75 * neg) / 2, rel=1e-5)


def test_asl_by_hand():
    """Ridnik et al. Eq. 4-6: L+ = (1-p)^g+ log p, L- = p_m^g- log(1 - p_m), p_m = max(p - m, 0)."""
    gp, gn, m = 1.0, 4.0, 0.05
    pm = P2 - m
    expected = (-(1 - 0.5) ** gp * math.log(0.5) + -(pm**gn) * math.log(1 - pm)) / 2
    assert ASL(gamma_pos=gp, gamma_neg=gn, margin=m)(Z, Y).item() == pytest.approx(expected, rel=1e-5)
    # defaults g+ = 0, g- = 4, m = 0.05
    exp2 = (-math.log(0.5) + -(pm**4) * math.log(1 - pm)) / 2
    assert ASL()(Z, Y).item() == pytest.approx(exp2, rel=1e-5)
    # a negative with p < m (logit -4 -> p = 0.018) is discarded completely
    assert ASL()(torch.tensor([[-4.0]]), torch.tensor([[0.0]])).item() == 0.0
    # gamma = 0, m = 0 is plain BCE
    assert ASL(0, 0, 0)(Z, Y).item() == pytest.approx(BCE()(Z, Y).item(), rel=1e-5)


def test_losses_have_gradients_pointing_the_right_way():
    for loss in (BCE(), WeightedBCE(2.0), Focal(), ASL()):
        z = torch.tensor([[0.3, 0.3]], requires_grad=True)
        loss(z, torch.tensor([[1.0, 0.0]])).backward()
        assert z.grad[0, 0] < 0 < z.grad[0, 1]  # raise the positive logit, lower the negative one
