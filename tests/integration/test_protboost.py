import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_grouped_folds_and_recorded_membership():
    path = Path(__file__).resolve().parents[2] / "benchmarks/protboost.py"
    spec = importlib.util.spec_from_file_location("protboost", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ids = np.array(list("abcdefg"))
    x = np.array([[0, 1], [1, 0], [0, 2], [1, 2], [3, 1], [5, 0], [0, 5]], dtype=np.float32)
    expected = np.array([3, 3, 0, 2, 4, 1, 1])
    np.testing.assert_array_equal(module.grouped_folds(x), expected)
    rows = [{"train": list(ids[expected != i]), "held": list(ids[expected == i])} for i in range(5)]
    assert module.audit(ids, x, expected, {"baseline": rows})["fold_sizes"] == [1, 2, 1, 2, 1]
    rows[0]["train"].extend(rows[0]["held"])
    with pytest.raises(ValueError, match="leakage"):
        module.audit(ids, x, expected, {"baseline": rows})
