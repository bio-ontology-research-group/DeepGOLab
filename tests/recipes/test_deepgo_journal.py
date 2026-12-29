"""Exercise the network layout of journal section 2.6, including its Keras weight mapping."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from deepgolab import deepgo
from deepgolab.methods import execute

ROOT = Path(__file__).resolve().parents[2]


def test_deepgo_shared_layer_and_end_to_end_recipe(tmp_path):
    hierarchy = deepgo.build_hierarchy(["GO:0005488", "GO:0005515"], is_a_edges=[[1, 0]])
    net = deepgo.DeepGONetwork(hierarchy)
    assert net.architecture == "journal"
    assert net.flat_hidden.weight.shape == (1024, 1088)
    assert net.flat_out.weight.shape == (2, 1024)
    # Single path from the first interaction feature through hidden unit 0 into both heads.
    kernel = np.zeros((1088, 1024), dtype=np.float32)
    kernel[832, 0] = 2.0
    head = np.eye(1024, 1)
    layers = {
        "embedding_1": [np.zeros((8001, 128))],
        "convolution1d_1": [np.zeros((128, 128, 32)), np.zeros(32)],
        "dense_1": [kernel, np.zeros(1024)],
        "0005488_out": [-head, np.zeros(1)],
        "0005515_out": [head, np.zeros(1)],
    }
    deepgo.load_keras_weights(net, layers)
    ppi = np.eye(2, 256, dtype=np.float32)
    with torch.no_grad():
        net.eval()
        probs, raw = net(torch.zeros(2, 1000, dtype=torch.long), torch.from_numpy(ppi), return_raw=True)
    expected = torch.sigmoid(torch.tensor([[-2.0, 2.0], [0.0, 0.0]]))
    torch.testing.assert_close(raw, expected)
    torch.testing.assert_close(probs, expected[:, 1:].expand_as(expected))
    archive = tmp_path / "mf_weights.npz"
    deepgo.save_weights_npz(net, archive)
    with pytest.raises(ValueError, match="architecture"):
        deepgo.load_weights_npz(deepgo.DeepGONetwork(hierarchy, architecture="preprint"), archive)
    np.savez(tmp_path / "mf_inputs.npz", ids=["a", "b"], sequences=["AAAA", "AYY"], ppi=ppi)
    recipe = ROOT / "recipes/methods/deepgo.yaml"
    result = execute(recipe, "run", tmp_path, tmp_path, "mf", ROOT)
    summary = json.loads((tmp_path / "mf" / "summary.json").read_text())
    assert summary == result["result"]
    assert summary["architecture"] == "journal"
    with np.load(tmp_path / "mf" / "predictions.npz") as preds:
        np.testing.assert_allclose(preds["scores"], probs.numpy(), atol=1e-6)
