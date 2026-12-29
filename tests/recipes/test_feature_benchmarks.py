"""Small checks for the paper-specific evaluation paths."""

import numpy as np
import pytest
from deepgolab.features.store import seq_key

from benchmarks.domainpfp_netgo import export_hits, measure
from benchmarks.hifinn_example import queries


def test_exact_domain_mapping_roundtrip(tmp_path):
    train = {"A": ["IPR000002"], "B": []}
    test = {"C": ["IPR000003", "IPR000004"]}
    assert export_hits(tmp_path, "mf", train, test) == (train, test)
    with pytest.raises(ValueError):
        export_hits(tmp_path, "mf", train, train)


def test_netgo_score_curve_accounts_for_omitted_terms():
    rows = [({"root"}, [1.0]), ({"a", "b"}, [0.6]), ({"a"}, [0.7])]
    n, (f, area, smin) = measure(rows, ["a"], {"a", "b"}, {"a": 1.0, "b": 2.0})
    assert n == 2
    assert f == pytest.approx(2 * 0.75 / 1.75)
    assert smin == pytest.approx(1.0)
    assert area >= 0


def test_residue_feature_layer_and_keys(tmp_path):
    p = tmp_path / "queries.npz"
    fasta = tmp_path / "queries.fa"
    fasta.write_text(">A\nAA\n")
    fields = dict(
        ids=["A"],
        keys=[seq_key("AA")],
        lengths=[2],
        model="facebook/esm2_t33_650M_UR50D",
        residue_embeddings=np.zeros((2, 1280), dtype=np.float16),
    )
    np.savez(p, layer=33, **fields)
    with pytest.raises(ValueError, match="layer"):
        queries(p, fasta)
    np.savez(p, layer=32, **fields)
    assert queries(p, fasta).residues[0].shape == (2, 1280)
    fasta.write_text(">A\nAG\n")
    with pytest.raises(ValueError, match="mismatch"):
        queries(p, fasta)
