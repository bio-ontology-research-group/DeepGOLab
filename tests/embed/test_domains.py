import numpy as np
import pytest
from deepgolab.features.domains import DomainStore, build
from deepgolab.features.store import seq_key
from deepgolab.pretrained import digest
from scipy.sparse import csr_matrix


def example():
    return DomainStore(
        ["a", "b"], [seq_key("AAD"), seq_key("GLY")], ["IPR000001", "IPR000003"], csr_matrix([[1, 1], [0, 0]])
    )


def test_sequence_alignment_and_export(tmp_path):
    s = example()
    m = s.save(tmp_path)
    assert m["empty"] == 1 and m["memberships"] == 2 and "source" not in m
    path = tmp_path / m["file"]
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == {"ids", "terms", "keys", "indices", "indptr"}
    s = DomainStore.load(path, m["sha256"])
    ids, seq = ["b", "a"], ["gly", " AAD "]
    np.testing.assert_array_equal(s.rows(ids, seq).toarray(), [[0, 0], [1, 1]])
    out = tmp_path / "hits.tsv"
    s.write_hits(out, ids, seq)
    assert out.read_text() == "a\tIPR000001\na\tIPR000003\n"
    with pytest.raises(KeyError):
        s.rows(["missing"], ["AAD"])
    with pytest.raises(ValueError):
        s.rows(["a"], ["GLY"])
    with pytest.raises(ValueError):
        s.rows(["a"], [])
    with pytest.raises(ValueError):
        build(path)
    with pytest.raises(ValueError):
        DomainStore.load(path, "a" * 64)


def test_duplicate_proteins_and_bad_feature_files(tmp_path):
    s = example()
    with pytest.raises(ValueError):
        DomainStore(["a", "a"], s.keys, s.terms, s.matrix)
    with pytest.raises(ValueError):
        DomainStore(s.ids, s.keys, s.terms, 2 * s.matrix)
    with pytest.raises(ValueError):
        DomainStore(s.ids, s.keys, ["GO:1", "GO:2"], s.matrix)
    p = tmp_path / "bad.npz"
    for idx, ptr in [([0, 0], [0, 2, 2]), ([1], [0, 1, 2]), ([3], [0, 1, 1])]:
        np.savez(p, ids=s.ids, keys=s.keys, terms=s.terms, indices=idx, indptr=ptr)
        with pytest.raises(ValueError):
            DomainStore.load(p, digest(p))
