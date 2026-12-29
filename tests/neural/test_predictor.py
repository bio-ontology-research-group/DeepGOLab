import json
import time

import numpy as np
import pytest
import scipy.sparse as sp
from deepgolab.features import OneHot, Precomputed
from deepgolab.nn import NeuralPredictor, TrainerConfig
from deepgolab.registry import build
from deepgolab.types import OntologyMismatch, ProteinSet, ProteinTermMatrix, TermSpace

AA = "ACDEFGHIKLMNPQRSTVWY"
MOTIFS = ["WQWHC", "KPYYM", "DRCNFT"]  # planted motifs, one per term
TS = TermSpace("go:test:2026-01-01:deadbeef", ["GO:0000001", "GO:0000002", "GO:0000003"])


def planted(n, seed, length=80):
    """Random sequences; each motif is inserted independently with probability 1/2 (label = motif present)."""
    rs = np.random.RandomState(seed)
    seqs, y = [], np.zeros((n, len(MOTIFS)), dtype=np.float32)
    for i in range(n):
        s = list(rs.choice(list(AA), length))
        for j, m in enumerate(MOTIFS):
            if rs.rand() < 0.5:
                p = rs.randint(0, length - len(m))
                s[p:p + len(m)] = list(m)
                y[i, j] = 1
        seqs.append("".join(s))
    ids = [f"S{seed}_{i}" for i in range(n)]
    return ProteinSet(ids, {"sequence": dict(zip(ids, seqs))}), ProteinTermMatrix(ids, TS, sp.csr_matrix(y), "labels")


def accuracy(pred: ProteinTermMatrix, truth: ProteinTermMatrix, thr=0.5):
    p = pred.select_proteins(truth.proteins).matrix.toarray() >= thr
    return float((p == (truth.matrix.toarray() > 0)).mean())


def cnn_predictor(**kw):
    trainer = TrainerConfig(epochs=40, batch_size=32, lr=3e-3, seed=0, early_stopping={"patience": 6})
    return NeuralPredictor(OneHot("deepgoplus", max_len=100), {"name": "deepgocnn", "max_kernel": 17, "n_filters": 32},
                           "flat", "bce", trainer, **kw)


@pytest.fixture(scope="module")
def trained_cnn():
    tr, ytr = planted(600, 1)
    va, yva = planted(150, 2)
    t0 = time.time()
    pred = cnn_predictor().fit(tr, ytr, va, yva)
    return pred, time.time() - t0


def test_deepgocnn_learns_planted_motifs_in_under_a_minute(trained_cnn):
    pred, seconds = trained_cnn
    te, yte = planted(300, 3)
    out = pred.predict(te)
    acc = accuracy(out, yte)
    print(f"planted-motif test accuracy {acc:.4f}, fit {seconds:.1f} s, epochs {len(pred.fit_info['history'])}")
    assert seconds < 60
    assert acc >= 0.95  # chance for these label frequencies is 0.5; measured value is in reports/neural.md
    assert out.kind == "scores" and out.terms == TS and list(out.proteins) == list(te.ids)
    assert out.matrix.data.min() >= 0.01 and out.matrix.data.max() <= 1.0


def test_early_stopping_restores_best_validation_state(trained_cnn):
    pred, _ = trained_cnn
    h = pred.fit_info["history"]
    best = int(np.argmin([r["val_loss"] for r in h]))
    assert pred.fit_info["best_epoch"] == best
    va, yva = planted(150, 2)
    # re-evaluating the restored net on the validation set gives the minimum recorded validation loss
    import torch
    from deepgolab.nn.data import make_loader
    from deepgolab.nn.losses import BCE
    from deepgolab.nn.trainer import Trainer

    dl, _ = make_loader(pred._view(va), va.ids, yva.matrix, 64, False)
    got = Trainer(pred.trainer_cfg).evaluate_loss(pred.net.to("cpu"), BCE(), dl)
    assert got == pytest.approx(min(r["val_loss"] for r in h), rel=1e-4)
    assert torch.is_grad_enabled()


def test_save_load_gives_identical_predictions(trained_cnn, tmp_path):
    pred, _ = trained_cnn
    te, _ = planted(40, 4)
    a = pred.predict(te)
    pred.save(tmp_path / "m")
    cfg = json.loads((tmp_path / "m" / "config.json").read_text())
    assert cfg["term_space"]["ontology"] == TS.ontology and cfg["term_space"]["terms"] == list(TS.terms)
    assert (tmp_path / "m" / "model.safetensors").exists()
    b = NeuralPredictor.load(tmp_path / "m").predict(te)
    assert (a.matrix != b.matrix).nnz == 0 and b.terms == TS
    with pytest.raises(OntologyMismatch):
        class Onto:
            release_id = "go:other:00000000"
        NeuralPredictor.load(tmp_path / "m", ontology=Onto())


def test_fit_is_deterministic_under_seed():
    tr, ytr = planted(120, 5)
    te, _ = planted(30, 6)
    cfg = TrainerConfig(epochs=3, batch_size=16, lr=3e-3, seed=7, early_stopping=None)
    outs = []
    for _ in range(2):
        p = NeuralPredictor(OneHot("deepgoplus", max_len=100), {"name": "deepgocnn", "max_kernel": 17, "n_filters": 8},
                            trainer=cfg, floor=0.0)
        outs.append(p.fit(tr, ytr).predict(te).matrix.toarray())
    np.testing.assert_array_equal(outs[0], outs[1])
    p3 = NeuralPredictor(OneHot("deepgoplus", max_len=100), {"name": "deepgocnn", "max_kernel": 17, "n_filters": 8},
                         trainer=cfg.model_copy(update={"seed": 8}), floor=0.0)
    assert not np.array_equal(outs[0], p3.fit(tr, ytr).predict(te).matrix.toarray())


# ------------------------------------------------------------------ MLP on random embeddings, planted linear labels
D, T = 32, 12


def embeddings(n, seed, w):
    rs = np.random.RandomState(seed)
    x = rs.randn(n, D).astype(np.float32)
    y = (x @ w > 0.5).astype(np.float32)
    ids = [f"E{seed}_{i}" for i in range(n)]
    ts = TermSpace("go:test:2026-01-01:deadbeef", [f"GO:{i:07d}" for i in range(T)])
    feat = Precomputed("rand32", (D,))

    class View:
        def get(self, i):
            return x[[int(k.split("_")[1]) for k in i]]

    return ProteinSet(ids, {feat.view_name: View()}), ProteinTermMatrix(ids, ts, sp.csr_matrix(y), "labels"), y, feat


def test_mlp_learns_planted_linear_labels(tmp_path):
    w = np.random.RandomState(0).randn(D, T).astype(np.float32) / np.sqrt(D) * 2
    tr, ytr, _, feat = embeddings(3000, 1, w)
    va, yva, _, _ = embeddings(500, 2, w)
    te, yte, _, _ = embeddings(1000, 3, w)
    pred = NeuralPredictor(feat, {"name": "mlp", "hidden": 128}, "flat", "bce",
                           TrainerConfig(epochs=60, batch_size=64, lr=2e-3, seed=0, early_stopping={"patience": 8}),
                           floor=0.0)
    pred.fit(tr, ytr, va, yva)
    out = pred.predict(te)
    acc = accuracy(out, yte)
    print(f"planted-linear MLP test accuracy {acc:.4f}, epochs {len(pred.fit_info['history'])}")
    assert acc >= 0.93
    # save/load keeps predictions identical, including the Precomputed featurizer spec
    pred.save(tmp_path / "mlp")
    again = NeuralPredictor.load(tmp_path / "mlp").predict(te)
    assert (again.matrix != out.matrix).nnz == 0


def test_floor_metric_callable_and_other_losses():
    w = np.random.RandomState(0).randn(D, T).astype(np.float32) / np.sqrt(D) * 2
    tr, ytr, _, feat = embeddings(600, 1, w)
    va, yva, _, _ = embeddings(200, 2, w)
    calls = []

    def metric(pred, truth):  # higher is better: here the plain accuracy at 0.5
        calls.append(1)
        return accuracy(pred, truth)

    for loss in ("weighted_bce", "focal", "asl"):
        p = NeuralPredictor(feat, {"name": "mlp", "hidden": 32, "residual": False, "dropout": 0.0}, "flat", loss,
                            TrainerConfig(epochs=4, batch_size=64, lr=3e-3, early_stopping={"patience": 2}),
                            floor=0.2, metric=metric)
        p.fit(tr, ytr, va, yva)
        out = p.predict(va)
        assert out.matrix.data.min() >= 0.2  # the floor is applied
        assert p.trainer_cfg.early_stopping.metric == "custom"
        h = p.fit_info["history"]
        assert p.fit_info["best_epoch"] == int(np.argmax([r["val_metric"] for r in h]))
    assert calls


def test_valid_labels_from_other_release_are_refused():
    w = np.random.RandomState(0).randn(D, T).astype(np.float32)
    tr, ytr, _, feat = embeddings(60, 1, w)
    va, yva, _, _ = embeddings(20, 2, w)
    yva = ProteinTermMatrix(yva.proteins, TermSpace("go:other:2027-01-01:00000000", yva.terms.terms), yva.matrix, "labels")
    p = NeuralPredictor(feat, "mlp", trainer=TrainerConfig(epochs=1))
    with pytest.raises(OntologyMismatch):
        p.fit(tr, ytr, va, yva)


def test_registry_builds_neural_predictor():
    p = build("predictor", {"name": "neural", "featurizer": {"name": "onehot", "preset": "deepgo2"},
                            "encoder": {"name": "deepgocnn", "preset": "deepgo2"}, "trainer": {"epochs": 1}})
    assert isinstance(p, NeuralPredictor) and p.input_shape == (22, 1000)


def test_adam_epsilon_is_configurable_and_defaults_to_torch():
    """`deepgoplus.py` trains in Keras, whose Adam epsilon is 1e-7 while torch's is 1e-8; the
    value is recorded in the authors' own model.h5.  `TrainerConfig.eps` carries it, and the
    default stays torch's so that no existing recipe changes."""
    import torch
    from deepgolab.nn.trainer import make_optimizer

    w = [torch.nn.Parameter(torch.zeros(2))]
    assert make_optimizer(w, TrainerConfig()).param_groups[0]["eps"] == pytest.approx(1e-8)
    for name in ("adam", "adamw"):
        opt = make_optimizer(w, TrainerConfig(optimizer=name, eps=1e-7))
        assert opt.param_groups[0]["eps"] == pytest.approx(1e-7)


def test_describe_carries_the_training_history():
    """The per-epoch train/validation loss of a fitted neural predictor reaches the run manifest,
    so a reproduction can be compared with the authors' own training log (their `training.csv`)."""
    tr, ytr = planted(64, 11)
    va, yva = planted(32, 12)
    trainer = TrainerConfig(epochs=2, batch_size=16, device="cpu", num_workers=0, seed=0)
    p = NeuralPredictor(OneHot("deepgoplus", max_len=100),
                        {"name": "deepgocnn", "max_kernel": 17, "n_filters": 8},
                        "flat", "bce", trainer).fit(tr, ytr, va, yva)
    hist = p.describe()["fit_info"]["history"]
    assert [r["epoch"] for r in hist] == [0, 1]
    assert all("train_loss" in r and "val_loss" in r for r in hist)


def test_keep_terms_retains_small_scores_across_save_load(tmp_path):
    tr, labels, _, feat = embeddings(8, 1, np.ones((D, T)))
    term = labels.terms.terms[0]
    predictor = NeuralPredictor(feat, {"name": "mlp", "hidden": 8}, floor=1.0, keep_terms=[term, "absent"],
                                trainer=TrainerConfig(device="cpu"))
    predictor.term_space = labels.terms
    predictor.net = predictor._build_net(labels.terms)
    predictor.save(tmp_path)
    saved = NeuralPredictor.load(tmp_path)
    saved.floor = 0.0
    all_scores = saved.predict(tr).matrix.toarray()
    saved.floor = 1.0
    sparse = saved.predict(tr).matrix.toarray()
    np.testing.assert_array_equal(sparse[:, 0], all_scores[:, 0])
    assert (sparse[:, 0] > 0).all() and not sparse[:, 1:].any()
