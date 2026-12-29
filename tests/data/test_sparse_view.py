"""SparseView.get: order, duplicates and unknown ids (rows expected by hand from the 3 x 4 matrix below)."""
import numpy as np
import scipy.sparse as sp

from deepgolab.datasets.base import SparseView


def test_get_keeps_order_duplicates_and_gives_empty_rows_for_unknown_ids():
    m = sp.csr_matrix(np.array([[1, 0, 0, 2], [0, 3, 0, 0], [0, 0, 0, 0]], dtype=np.float32))
    v = SparseView(["a", "b", "c"], ["w", "x", "y", "z"], m)
    got = v.get(["b", "zzz", "a", "b", "c"])
    assert sp.issparse(got) and got.shape == (5, 4) and got.dtype == np.float32
    assert got.toarray().tolist() == [[0, 3, 0, 0], [0, 0, 0, 0], [1, 0, 0, 2], [0, 3, 0, 0], [0, 0, 0, 0]]
    assert v.get([]).shape == (0, 4)
