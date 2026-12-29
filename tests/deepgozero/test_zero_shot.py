"""``neural_zero_shot`` on the 5-class toy ontology of test_el_scorer.py: class D = GO:0000004 is held out.

After a one-epoch fit the encoder is replaced by the identity and the class parameters by the toy values
(centres A (0,0) B (3,4) C (1,0) D (0,2) E (0,5); radii .5 1 .2 .3 .4; f(hasFunction) = (.5,-1)), so for the protein
h = (2, 1) the logits are, by hand:
    A: h.(f(A)+f(hF)) + |r_A| = (2,1).(.5,-1) + .5 = 0 + .5 = 0.5        sigmoid = 0.622459
    C: (2,1).(1.5,-1) + .2 = 2.2                                           sigmoid = 0.900250
    D: (2,1).((0,2)+(.5,-1)) + .3 = (2,1).(.5,1) + .3 = 2.3                sigmoid = 0.908877  (never trained on)
"""
import numpy as np
import pytest
import scipy.sparse as sp
import torch
from deepgolab.features import Precomputed
from deepgolab.nn import NeuralPredictor
from deepgolab.nn.el_zero import ZeroShotNeural
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace
from torch import nn

REL = "toy:2021-11-16:abcd1234"
IDS = [f"GO:000000{i}" for i in range(1, 6)]
TERMS = TermSpace(REL, np.array(IDS, dtype=object))
NORM = """\
GO_0000001 SubClassOf GO_0000002
GO_0000001 and GO_0000002 SubClassOf GO_0000003
RO_0002211 some GO_0000003 SubClassOf GO_0000004
GO_0000004 SubClassOf RO_0002211 some GO_0000005
GO_0000002 SubClassOf GO_0000003
GO_0000002 and GO_0000003 SubClassOf GO_0000005
RO_0002211 some GO_0000001 SubClassOf GO_0000002
GO_0000002 SubClassOf RO_0002211 some GO_0000003
"""   # two axioms per normal form: the batch normalisation of the class centres needs more than one row


def make(tmp_path):
    p = tmp_path / "go.norm"
    p.write_text(NORM)
    feat = Precomputed("toy2", (2,))
    x = np.array([[2.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]], dtype=np.float32)

    class View:
        def get(self, ids):
            return x[[int(k[1:]) for k in ids]]

    ids = ["P0", "P1", "P2", "P3"]
    ps = ProteinSet(ids, {feat.view_name: View()})
    y = sp.csr_matrix(np.array([[1, 1, 0, 1, 0], [1, 0, 0, 0, 1], [0, 1, 1, 0, 0], [1, 0, 1, 0, 0]], dtype=np.float32))
    labels = ProteinTermMatrix(ids, TERMS, y, "labels")
    pred = ZeroShotNeural(feat, {"name": "mlp", "hidden": 2, "residual": False, "norm": None, "dropout": 0},
                          {"name": "el_embedding", "axioms": str(p)}, "bce",
                          {"epochs": 1, "batch_size": 2, "early_stopping": None, "device": "cpu"},
                          floor=0.0, hold_out=["GO:0000004"])
    return pred, ps, labels


def test_held_out_class_is_scored_from_its_embedding(tmp_path):
    pred, ps, labels = make(tmp_path)
    pred.fit(ps, labels)
    sc = pred.net.scorer
    assert sc.n_terms == 4 and sc.n_classes == 5 and pred.term_space.terms.tolist() == [
        "GO:0000001", "GO:0000002", "GO:0000003", "GO:0000005"]          # D is not a trained term
    cidx = sc.axioms.class_index()
    assert cidx["GO:0000004"] == 4                                          # an extra class after the 4 trained ones
    pred.net.encoder = nn.Identity()
    with torch.no_grad():
        for cls, (c, r) in zip(IDS, [((0, 0), .5), ((3, 4), 1.), ((1, 0), .2), ((0, 2), .3), ((0, 5), .4)]):
            sc.go_embed.weight[cidx[cls]] = torch.tensor(c, dtype=torch.float32)
            sc.go_rad.weight[cidx[cls]] = r
        sc.rel_embed.weight[sc.has_function] = torch.tensor([.5, -1.0])
    out = pred.predict(ProteinSet(["P0"], ps.views))
    assert out.terms.terms.tolist() == IDS                                  # the whole term space, D in place
    row = dict(zip(IDS, out.matrix.toarray().ravel().tolist()))
    assert row["GO:0000001"] == pytest.approx(0.622459, abs=1e-5)
    assert row["GO:0000003"] == pytest.approx(0.900250, abs=1e-5)
    assert row["GO:0000004"] == pytest.approx(0.908877, abs=1e-5)


def test_requires_hold_out_and_el_scorer():
    feat = Precomputed("toy2", (2,))
    with pytest.raises(ValueError, match="hold_out"):
        ZeroShotNeural(feat, "mlp", {"name": "el_embedding"}, "bce")
    with pytest.raises(ValueError, match="el_embedding"):
        ZeroShotNeural(feat, "mlp", "flat", "bce", hold_out=["GO:0000004"])


def test_plain_neural_predictor_is_unchanged():
    assert issubclass(ZeroShotNeural, NeuralPredictor)


def test_no_train_guard(tmp_path, monkeypatch):
    # PROTFUNC_NO_TRAIN makes a cache miss of a neural predictor an error instead of a training run
    pred, ps, labels = make(tmp_path)
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="PROTFUNC_NO_TRAIN"):
        pred.fit(ps, labels)
