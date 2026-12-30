"""DeepGOZero tutorial and optional mOWL integration. No optimizer steps."""

import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest
import yaml
from deepgolab.recipe import Recipe
from deepgolab.types import OntologyMismatch, ProteinSet, TermSpace

ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "examples/tutorial"
requires_mowl = pytest.mark.skipif(importlib.util.find_spec("mowl") is None, reason="needs the owl extra")
torch = pytest.importorskip("torch")
TERMS = TermSpace("toy", ["GO:0000001", "GO:0000002"])


@pytest.mark.parametrize("zero_shot", [False, True])
def test_zero_tutorial_recipes(zero_shot):
    assemble = runpy.run_path(str(EX / "zero.py"))["assemble"]
    data, params = assemble(zero_shot)
    recipe = Recipe.parse(yaml.safe_dump(data))
    assert params["scorer"]["name"] == "mowl_elem"
    assert params["trainer"]["num_workers"] == 0
    assert not recipe.targets
    if zero_shot:
        assert len(params["hold_out"]) == 16
        assert recipe.predictors[0].name == "neural_zero_shot"
    else:
        assert recipe.combiner.params == {"alpha": 0.5}


def test_validate_before_loading_backend(tmp_path):
    from deepgolab.nn.mowl_el import MOWLELEmScorer

    with pytest.raises(OntologyMismatch):
        MOWLELEmScorer(3, TERMS, EX / "toy.norm", axiom_release="other")
    with pytest.raises(ValueError, match="sha256"):
        MOWLELEmScorer(3, TERMS, EX / "toy.norm", axioms_sha256="0" * 64)
    empty = tmp_path / "empty.norm"
    empty.write_text("")
    with pytest.raises(ValueError, match="at least one"):
        MOWLELEmScorer(3, TERMS, empty)


@requires_mowl
def test_elem_uses_mowl_losses_and_shared_embeddings():
    from deepgolab.nn.mowl_el import MOWLELEmScorer

    head = MOWLELEmScorer(3, TERMS, EX / "toy.norm")
    from mowl.nn import ELEmModule

    elem = head.elem
    assert isinstance(elem, ELEmModule)
    assert elem.gci1_radius_term
    rows = {
        "gci0": [[2, 0]],
        "gci1": [[0, 1, 2]],
        "gci1_bot": [[1, 2]],
        "gci3": [[0, 1, 0]],
        "gci2": [[2, 0, 1]],
    }
    assert set(head.forms) == set(rows)
    expected = elem.regularization_loss()
    for form, indices in rows.items():
        assert getattr(head, form).tolist() == indices
        expected = expected + elem(torch.tensor(indices), form).mean()
    torch.testing.assert_close(head.regularizer(), expected)
    h = torch.tensor([[1.0, 2.0, -1.0]])
    ids = torch.tensor([2, 0])
    logits = h @ (elem.class_embed(ids) + elem.rel_embed.weight[1]).T + elem.class_rad(ids).abs().T
    torch.testing.assert_close(head.score_classes(h, ids), logits)
    assert head(h).shape == (1, 2)
    # The held-out class can get a gradient from GO even with no supervised column.
    with torch.no_grad():
        elem.class_embed.weight[2].fill_(4.0)
    head.regularizer().backward()
    assert elem.class_embed.weight.grad[2].norm() > 0
    assert torch.count_nonzero(elem.rel_embed.weight.grad[-1]) == 0


@requires_mowl
@pytest.mark.parametrize("zero_shot", [False, True])
def test_mowl_weights_round_trip(tmp_path, zero_shot):
    from deepgolab.nn.predictor import NeuralPredictor
    from deepgolab.registry import build

    class Features:
        def get(self, ids):
            return np.ones((len(ids), 4), dtype=np.float32)

    kw = {"name": "neural"}
    if zero_shot:
        kw = {"name": "neural_zero_shot", "hold_out": ["GO:0000003"]}
    predictor = build(
        "predictor",
        kw,
        featurizer={"name": "view", "view": "domains", "shape": [4]},
        encoder={"name": "mlp", "hidden": 3},
        scorer={"name": "mowl_elem", "axioms": str(EX / "toy.norm")},
        trainer={"device": "cpu"},
        floor=0,
    )
    predictor.term_space = TERMS
    predictor.net = predictor._build_net(TERMS).eval()
    if zero_shot:
        predictor.full_space = TermSpace("toy", ["GO:0000001", "GO:0000003", "GO:0000002"])
        predictor.held = predictor.hold_out
    inputs = ProteinSet(["p"], {"domains": Features()})
    expected = predictor.predict(inputs)
    predictor.save(tmp_path)
    restored = NeuralPredictor.load(tmp_path)
    actual = restored.predict(inputs)
    assert type(restored) is type(predictor)
    assert actual.terms.terms.tolist() == expected.terms.terms.tolist()
    np.testing.assert_array_equal(actual.matrix.toarray(), expected.matrix.toarray())
