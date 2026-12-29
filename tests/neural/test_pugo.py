import importlib.util
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from deepgolab.nn.losses import PURankingMulti


def helper(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_priors_and_signed_ranking():
    loss = PURankingMulti(0.25, 0.1)
    y = torch.tensor([[1, 0, 0], [0, 1, 1]], dtype=torch.float32)
    loss.prepare(sp.csr_matrix([[1, 0, 0], [1, 1, 0]]))
    x = torch.tensor([[1, 2, 3], [0, 1, 2]], dtype=torch.float32, requires_grad=True)
    np.testing.assert_allclose(loss.priors, [0.25, 0.125, 0])
    observed = loss(x, y)
    value = 0
    for j, prior in enumerate([0.25, 0.125, 0]):
        vals = x.detach().numpy()[:, j]
        pos = y.numpy()[:, j].astype(bool)
        a = np.logaddexp(0, -vals[pos]).sum() / 3
        b = np.logaddexp(0, vals[pos]).sum() / 3
        u = np.logaddexp(0, np.where(pos, -vals, vals)).sum() / 3
        value += prior * a + max(0, u - prior * b + 0.025)
    assert observed.item() == pytest.approx(value)
    observed.backward()
    assert torch.isfinite(x.grad).all()


def test_selection_and_schedule():
    run = helper("pugo_train")
    assert (
        run.pooled_fmax(
            torch.tensor([0.9, 0.7, 0.7, 0.0, 0.0, 0.0]), torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        )
        == 0.667
    )
    cfg = dict(max_lr=0.01, min_lr_factor=0.1)
    actual = run.rates(cfg, 3, 5, 2)
    opt = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
    sch = torch.optim.lr_scheduler.CyclicLR(
        opt, base_lr=0.001, max_lr=0.01, step_size_up=6, cycle_momentum=False
    )
    for lr in actual:
        assert lr == pytest.approx(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()


def test_uneven_validation_batches():
    paired = helper("paired_validation")
    scores = paired.summarize([0.1, 0.8], [37, 4])
    assert scores == pytest.approx({"protein": 6.9 / 41, "batch": 0.45})


def test_ensemble_checks_seeds_and_selects_by_validation(tmp_path, monkeypatch):
    import hashlib
    import json

    from deepgolab.types import ProteinTermMatrix, TermSpace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import score_pugo_run as mod

    d = tmp_path / "mf"
    d.mkdir()
    hashes = {}
    for fold in ("train", "valid", "test"):
        raw = fold.encode()
        (d / (fold + "_data.pkl")).write_bytes(raw)
        hashes[fold] = hashlib.sha256(raw).hexdigest()
    space = TermSpace("toy", ["a", "b"])
    truth = ProteinTermMatrix(["x"], space, [[1, 1]], kind="labels")
    np.savez(
        d / "data.npz",
        terms=["a", "b"],
        test=["x"],
        **{f + "_sha256": h for f, h in hashes.items()},
    )
    cfg = dict(members=list(range(1, 11)), loss="pu", baseline="bce")
    monkeypatch.setattr(mod, "test_inputs", lambda *args: (cfg, None, space, None, truth))
    monkeypatch.setattr(mod, "propagation", lambda *args: [[0, 1], [1]])
    monkeypatch.setattr(mod, "score", lambda x, *args: {"fmax": float(x[0, 0])})
    for n in range(10):
        folder = tmp_path / f"pugo-mf-{n}"
        folder.mkdir()
        for loss in ("pu", "bce"):
            data = dict(
                seed=n,
                aspect="mf",
                config=cfg,
                datasets=hashes,
                loss=loss,
                best={"epoch": 1, "score": 0.8},
                validation=[0.8, 0.8],
            )
            (folder / (loss + ".json")).write_text(json.dumps(data))
            np.save(folder / (loss + ".npy"), np.array([[n % 2, 1 - n % 2]], dtype="f4"))
    result = mod.evaluate(tmp_path, tmp_path, tmp_path, "mf", 0, ensemble=True)
    assert result["pu"]["raw_mean"]["fmax"] == result["pu"]["mean_then_propagate"]["fmax"] == 0.5
    assert result["pu"]["propagate_then_mean"]["fmax"] == 1
    data["seed"] = 2
    (folder / "bce.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="metadata"):
        mod.evaluate(tmp_path, tmp_path, tmp_path, "mf", 0, ensemble=True)


def test_held_out_rankings_use_all_scores_without_propagation(monkeypatch):
    from types import SimpleNamespace

    from deepgolab.types import ProteinTermMatrix, TermSpace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import score_paired

    terms = TermSpace("release", ["held"])
    truth = ProteinTermMatrix(["p", "q"], terms, [[1], [0]], kind="labels")
    targets = [SimpleNamespace(metric="zero_auc", column="held", value=1, tolerance=0.005)]
    x = np.array([[0.005], [0.001]], dtype="f4")
    observed = score_paired.evaluate(x, truth, None, terms, None, targets)
    assert observed["held"]["passed"]
    assert observed["held"]["value"] == 1
    with pytest.raises(ValueError, match="No evaluation"):
        score_paired.evaluate(x, truth, None, terms, None, [])


def test_predict_only_held_classes():
    from types import SimpleNamespace

    pair = helper("paired_validation")
    scorer = SimpleNamespace(score_classes=lambda h, idx: h[:, idx])
    net = SimpleNamespace(encoder=lambda x: x, scorer=scorer)
    x = torch.tensor([[2.0, 4.0, 1.0]])
    idx = torch.tensor([2, 0])
    torch.testing.assert_close(pair.predict(net, x, idx), x[:, [2, 0]].sigmoid())
