from functools import partial

import numpy as np
import pytest
from deepgolab import pfp
from deepgolab.predictors.naive import NaivePredictor
from deepgolab.types import OntologyMismatch, ProteinSet, ProteinTermMatrix, Split, TermSpace

from examples.python.predict import by_family, data, neighbours


def problem():
    ids = ["a", "b", "c", "d"]
    proteins = ProteinSet(ids, {"tokens": dict(zip(ids, range(4), strict=True))})
    terms = TermSpace("r1", ["held", "seen", "validation"])
    labels = ProteinTermMatrix(ids[::-1], terms, np.eye(3)[[0, 2, 1, 1]], "labels")
    return proteins, labels, Split(ids, ["train", "train", "valid", "test"])


def test_fit_boundary_and_vocabulary():
    proteins, labels, split = problem()

    labels.meta["full_panel"] = labels.proteins

    def fit(train, valid):
        assert not train.labels.meta and not valid.labels.meta
        assert train.proteins.view("tokens") == [0, 1]
        assert train.terms.terms.tolist() == ["seen"]
        assert valid.terms == train.terms
        assert valid.labels.matrix.nnz == 0
        with pytest.raises(ValueError, match="outside"):
            train.proteins.subset(["d"]).view("tokens")
        assert valid.proteins.view("tokens") == [2]
        return lambda query: ProteinTermMatrix(query.ids, train.terms, [[1.0]])

    def mean_score(pred, truth, ontology):
        assert truth.terms == pred.terms
        assert truth.matrix.nnz == 1
        return pred.matrix.sum()

    out = pfp.run(proteins, labels, split=split, fit=fit, metrics=["fmax", mean_score])
    assert out.report["coverage"]["missing_terms"] == ["held"]
    assert out.report["metrics"] == {"fmax": 0, "mean_score": 1}
    assert out.scores.proteins.tolist() == ["d"]
    assert "full_panel" in labels.meta


def test_explicit_terms_and_postprocessing():
    proteins, labels, split = problem()
    terms = TermSpace("r1", ["extra", "held", "seen"])
    out = pfp.run(
        proteins,
        labels,
        split=split,
        terms=terms,
        fit=pfp.from_predictor(NaivePredictor),
        postprocess=lambda m: m.select_terms(["held", "seen"]),
    )
    assert out.scores.terms.terms.tolist() == ["held", "seen"]
    np.testing.assert_equal(out.scores.matrix.toarray(), [[0, 1]])
    with pytest.raises(OntologyMismatch):
        pfp.run(
            proteins,
            labels,
            split=split,
            terms=TermSpace("r2", ["seen"]),
            fit=pfp.from_predictor(NaivePredictor),
        )


@pytest.mark.parametrize("bad", ["missing", "invalid", "empty", "unknown"])
def test_reject_bad_splits(bad):
    proteins, labels, split = problem()
    if bad == "missing":
        split = Split(["a", "b"], ["train", "test"])
    elif bad == "invalid":
        split.fold[0] = "Train"
    elif bad == "empty":
        split.fold[-1] = "valid"
    elif bad == "unknown":
        split.proteins[-1] = "alien"
    with pytest.raises(ValueError):
        pfp.run(proteins, labels, split=split, fit=lambda *_: pytest.fail("must not fit"))


@pytest.mark.parametrize("term,score", [("held", 0.4), ("seen", -1), ("seen", float("nan"))])
def test_reject_bad_predictions(term, score):
    proteins, labels, split = problem()
    with pytest.raises(ValueError):
        pfp.run(
            proteins,
            labels,
            split=split,
            fit=lambda *_: lambda q: ProteinTermMatrix(q.ids, TermSpace("r1", [term]), [[score]]),
        )


def test_custom_split_and_cross_validation():
    proteins, labels = data()
    fit = partial(neighbours, k=3)
    result = pfp.run(proteins, labels, split=by_family, fit=fit)
    assert result.report["proteins"] == 3
    folds = [
        Split(proteins.ids, ["test" if f == i else "train" for f in proteins.view("family")])
        for i in range(6)
    ]
    scores, report = pfp.cross_validate(proteins, labels, splits=reversed(folds), fit=fit)
    np.testing.assert_equal(scores.proteins, proteins.ids)
    assert report["folds_scored"] == {"fmax": 6}
    with pytest.raises(ValueError, match="exactly once"):
        pfp.cross_validate(proteins, labels, splits=[folds[0]] * 6, fit=fit)


def test_training_guard(monkeypatch):
    monkeypatch.setenv("PROTFUNC_NO_TRAIN", "1")
    with pytest.raises(RuntimeError, match="disabled"):
        pfp.run(*data(), split=by_family, fit=neighbours)
