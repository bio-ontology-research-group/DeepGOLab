from pathlib import Path

import numpy as np
import pytest
from deepgolab.recipe import Recipe
from deepgolab.registry import build
from deepgolab.types import TermSpace

torch = pytest.importorskip("torch")


def test_special_residues_and_gap():
    feat = build("featurizer", {"name": "proteinfer", "max_len": 9})
    encoded = feat.encode(["CUOXBZ."])[0]
    np.testing.assert_array_equal(encoded[:20, 0], encoded[:20, 1])
    np.testing.assert_allclose(encoded[:20, 2:4], 0.05)
    assert set(np.flatnonzero(encoded[:20, 4])) == {2, 11}
    assert set(np.flatnonzero(encoded[:20, 5])) == {3, 13}
    assert encoded[:20, 6:].sum() == 0 and encoded[-1].sum() == 7
    with pytest.raises(ValueError):
        feat.encode(["X" * 10])
    with pytest.raises(ValueError):
        feat.encode(["?"])


@pytest.mark.parametrize(
    "spec",
    [
        dict(name="proteinfer", filters=8, kernel_size=3, num_layers=2),
        dict(name="residue_transformer", width=8, heads=2, layers=2, inner=12),
    ],
)
def test_mask_invariance_and_gradients(spec):
    feat = build("featurizer", {"name": "proteinfer", "max_len": 13})
    encoder = build("encoder", spec, input_shape=feat.output_shape).eval()
    x = torch.tensor(feat.encode(["ABZ", "AYLDP."]))
    y = encoder(x)
    torch.testing.assert_close(y[0], encoder(x[:1, :, :3])[0], atol=1e-5, rtol=1e-5)
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())


def test_comparison_builds_both_models():
    recipe = Recipe.load(Path(__file__).parents[2] / "recipes/comparisons/residue_models_deepfri.yaml")
    for spec in recipe.predictors:
        model = build("predictor", dict(name=spec.name, **spec.params))
        net = model._build_net(TermSpace("test", ["a", "b"])).eval()
        x = torch.tensor(model.featurizer.encode(["ACDEF"]))[:, :, :5]
        assert net(x).shape == (1, 2)


def test_clean_projection_matches_published_layer_order():
    from deepgolab.clean import project

    net = torch.nn.Sequential()
    for i, (a, b) in enumerate([(8, 6), (6, 6), (6, 3)], 1):
        net.add_module("fc" + str(i), torch.nn.Linear(a, b))
        if i < 3:
            net.add_module("ln" + str(i), torch.nn.LayerNorm(b))
            net.add_module("dropout" + str(i), torch.nn.Dropout(0.1))
            net.add_module("relu" + str(i), torch.nn.ReLU())
    x = torch.randn(4, 8)
    torch.testing.assert_close(project(net.state_dict(), x), net.eval()(x))
