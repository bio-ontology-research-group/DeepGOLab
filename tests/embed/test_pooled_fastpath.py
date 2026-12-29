"""The device-side mean pooling (`_forward_pooled`) must equal the per-residue CPU pooling.

The reference is the generic path of `_embed_iter` (hidden states to CPU, numpy mean over the
residue positions), which is itself checked against a direct `AutoModel` forward pass in
`tests/neural`. Both paths run here on the same tiny ESM-2 with the same batching, so any
difference is in the pooling, not in the model.
"""
from __future__ import annotations

import numpy as np
import pytest
from deepgolab.features.plm import PLMEmbedding

SEQS = ["MKV", "MKVALITER" * 3, "ACDEFGHIKLMNPQRSTVWY", "M" * 40, "MKWVTFISLLFLFSSAYSRGV"]


def _feat(tiny_esm, tmp_path, **kw):
    return PLMEmbedding(tiny_esm, dtype="float32", device="cpu", store_root=tmp_path / "store",
                        local_files_only=True, token_budget=64, max_batch=3, **kw)


@pytest.mark.parametrize("max_len", [1022, 10])
def test_device_pooling_equals_per_residue_pooling(tiny_esm, tmp_path, max_len):
    f = _feat(tiny_esm, tmp_path, max_len=max_len)
    fast = f.embed(SEQS)

    slow = np.zeros_like(fast)
    for i, s in enumerate(SEQS):                       # the generic path, batch of one
        h = f._forward([s[:max_len]]).numpy()[0]       # [T, D] float32 on the CPU
        n = min(len(s), max_len)
        slow[i] = h[f.prefix:f.prefix + n].mean(axis=0)

    assert fast.shape == (len(SEQS), f.dim)
    np.testing.assert_allclose(fast, slow, rtol=0, atol=2e-6)


def test_truncation_is_the_only_difference_for_long_sequences(tiny_esm, tmp_path):
    """Row of a truncated sequence == row of its first `max_len` residues (so the fast mask is right)."""
    f = _feat(tiny_esm, tmp_path, max_len=10)
    long_seq = "ACDEFGHIKLMNPQRSTVWY"
    got = f.embed([long_seq, long_seq[:10]])
    np.testing.assert_allclose(got[0], got[1], rtol=0, atol=1e-6)


def test_window_pooling_still_uses_the_per_residue_path(tiny_esm, tmp_path):
    """`long="window"` has several chunks per sequence, so the fast path must not be taken."""
    f = _feat(tiny_esm, tmp_path, max_len=10, long="window", stride=5)
    long_seq = "ACDEFGHIKLMNPQRSTVWY"
    windowed = f.embed([long_seq])[0]
    truncated = _feat(tiny_esm, tmp_path, max_len=10).embed([long_seq])[0]
    assert not np.allclose(windowed, truncated, atol=1e-4)   # it saw all 20 residues, not the first 10
