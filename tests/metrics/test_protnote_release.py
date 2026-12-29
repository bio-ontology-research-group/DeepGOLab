from contextlib import nullcontext

import numpy as np
import pytest
from deepgolab.protnote import SEEDS, combine, evaluate


def test_histogram_agrees_with_sklearn_including_ties():
    torch = pytest.importorskip("torch")
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(43)
    logits = rng.choice([-7, -1, 1, 3, 30, 40], size=(11, 257)).astype(np.float16)
    truth = rng.integers(0, 2, size=logits.shape)
    truth[:, 2] = 0
    prob = torch.from_numpy(logits.astype("f")).sigmoid().numpy()
    result = evaluate(logits, truth)
    for name in ["micro", "macro"]:
        with pytest.warns(UserWarning) if name == "macro" else nullcontext():
            ref = metrics.average_precision_score(truth, prob.astype(np.float64), average=name)
        assert result[name + "_map"] == pytest.approx(ref, abs=1e-9)
    logits[2, 2] = np.nan
    with pytest.raises(ValueError, match="Invalid"):
        evaluate(logits, truth)


def test_only_labeled_five_run_average():
    rows = [dict(annotations=2, macro_map=i / 10, micro_map=1 - i / 10, seed=s) for i, s in enumerate(SEEDS)]
    refs = {k: [r[k] for r in rows] for k in ("macro_map", "micro_map")}
    out = combine(rows, {}, refs)
    assert out["macro_map"] == pytest.approx(0.2)
    assert out["micro_map"] == pytest.approx(0.8)
    assert out["micro_map_max_difference"] == 0
    with pytest.raises(ValueError):
        combine(rows[::-1], {}, refs)
