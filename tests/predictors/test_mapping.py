"""Hand-computed values for the signature -> term transfer.

Toy signature membership over the four training proteins and three queries of tests/fixtures/transfer:

    t1 {D1}      t2 {D1, D2}    t3 {D2}     t4 {D3}
    q1 {D1}      q2 {D2, D3}    q3 {}

with the training labels t1 {T1,T2}  t2 {T1,T3}  t3 {T4}  t4 {T4,T5}.

Learned mapping p(f | d) = |proteins with d and f| / |proteins with d|:
    D1 (t1, t2): T1 2/2 = 1, T2 1/2, T3 1/2
    D2 (t2, t3): T1 1/2, T3 1/2, T4 1/2
    D3 (t4):     T4 1, T5 1
"""
import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.predictors import MappingTransfer, read_mapping
from deepgolab.types import ProteinSet
from transfer_standin import dense, read_labels

SIGS = ["D1", "D2", "D3"]
MEMBER = {"t1": [0], "t2": [0, 1], "t3": [1], "t4": [2], "q1": [0], "q2": [1, 2], "q3": []}


class DomainView:
    """A sparse 0-1 membership view with a `vocab`, like the DeepGOZero `domains` view."""

    vocab = SIGS

    def get(self, ids):
        ids = list(ids)
        r = [i for i, p in enumerate(ids) for _ in MEMBER[p]]
        c = [j for p in ids for j in MEMBER[p]]
        return sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(ids), len(SIGS)))


@pytest.fixture()
def data():
    view = DomainView()
    return (ProteinSet(["t1", "t2", "t3", "t4"], {"domains": view}), read_labels(),
            ProteinSet(["q1", "q2", "q3"], {"domains": view}))


def test_learned_mapping_max(data):
    train, labels, test = data
    p = MappingTransfer("domains", "learned").fit(train, labels).predict(test)
    # q1 has D1 only          -> [1, 1/2, 1/2, 0, 0]
    # q2 has D2 and D3, max   -> T1 1/2, T3 1/2, T4 max(1/2, 1) = 1, T5 1
    # q3 has no signature     -> all zero
    exp = [[1, 0.5, 0.5, 0, 0], [0.5, 0, 0.5, 1, 1], [0, 0, 0, 0, 0]]
    assert np.allclose(dense(p), exp)
    assert p.meta["queries_without_signature"] == 1


def test_learned_mapping_mean(data):
    train, labels, test = data
    p = MappingTransfer("domains", "learned", combine="mean").fit(train, labels).predict(test)
    # q2 averages D2 and D3: T1 (1/2+0)/2 = 1/4, T3 1/4, T4 (1/2+1)/2 = 3/4, T5 (0+1)/2 = 1/2
    assert np.allclose(dense(p)[1], [0.25, 0, 0.25, 0.75, 0.5])


def test_learned_mapping_noisy_or(data):
    train, labels, test = data
    p = MappingTransfer("domains", "learned", combine="noisy_or").fit(train, labels).predict(test)
    # q2: T4 = 1 - (1-1/2)(1-1) = 1 ; T1 = 1 - (1-1/2) = 1/2 ; T5 = 1
    assert np.allclose(dense(p)[1], [0.5, 0, 0.5, 1.0, 1.0], atol=1e-6)


def test_min_proteins_drops_rare_signatures(data):
    train, labels, test = data
    p = MappingTransfer("domains", "learned", min_proteins=2).fit(train, labels).predict(test)
    # D3 is seen in one training protein only and is ignored; q2 keeps D2 alone
    assert np.allclose(dense(p)[1], [0.5, 0, 0.5, 0.5, 0])


def test_explicit_mapping_file(data, tmp_path):
    train, labels, test = data
    f = tmp_path / "sig2go.txt"
    f.write_text(
        "!date: 2026/01/01\n"
        "InterPro:D1 some family > GO:first thing ; T1\n"
        "InterPro:D1 some family > GO:second thing ; T2\n"
        "InterPro:D3 other family > GO:fifth thing ; T5\n"
        "InterPro:D9 unknown family > GO:nothing ; T3\n"
    )
    mapping = read_mapping(f)
    assert mapping == {"D1": ["T1", "T2"], "D3": ["T5"], "D9": ["T3"]}
    p = MappingTransfer("domains", f).fit(train, labels).predict(test)
    # q1 has D1 -> T1, T2 = 1 ; q2 has D3 -> T5 = 1 (D2 is not in the file) ; q3 nothing
    assert np.allclose(dense(p), [[1, 1, 0, 0, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0]])
    assert p.meta["signatures_in_mapping"] == 3


def test_mapping_file_needs_the_go_format(tmp_path):
    f = tmp_path / "bad.txt"
    f.write_text("IPR000001\tGO:0003677\n")
    with pytest.raises(ValueError, match="no .<db>"):
        read_mapping(f)


def test_save_and_load_round_trip(data, tmp_path):
    train, labels, test = data
    m = MappingTransfer("domains", "learned").fit(train, labels)
    m.save(tmp_path / "s")
    again = MappingTransfer.load(tmp_path / "s")
    assert np.allclose(dense(again.predict(test)), dense(m.predict(test)))
