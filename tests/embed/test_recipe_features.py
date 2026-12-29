"""The two runner additions of this work package, end to end on the synthetic dataset:

* ``features:`` -- a featurizer whose output is attached to the dataset as a view before the run,
  with ``precomputed: true`` refusing to compute anything that is not already in the store;
* ``--predictions-from DIR`` -- score matrices that were produced elsewhere (a GPU cluster) are
  used instead of fitting the predictor.

The expected goPredSim scores are recomputed here from the embeddings with plain numpy
(``_expected_scores``), independently of ``deepgolab.predictors.knn``: nearest training protein by
Euclidean distance, RI(p) = (1/k) sum_{i<=l} 0.5/(0.5 + d) over the hits (ties at the k-th distance
count, so k is the number of hits, not the requested 1), Eqn. 5 of Littmann et al. 2021.
"""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from mini_dataset import PROPAGATED, TEST, TRAIN
from mini_seq_dataset import sequences  # noqa: F401  (registers the `mini_go_seq` dataset)
from deepgolab.recipe import Recipe
from deepgolab.run import RecipeError, run_recipe

MF_TERMS = ["GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005"]

RECIPE = """
name: mini_embed
description: embedding kNN on the synthetic dataset
dataset: mini_go_seq
ontology: {relations: [is_a]}
labels: {which: propagated, terms: all, predict_terms: same}
split: {name: mini, fit_folds: [train], valid_fold: valid, test_fold: test}
aspects: [mf]
features:
  - view: "embedding:tiny"
    name: plm
    precomputed: %(precomputed)s
    params: {model: "%(model)s", pooling: mean, dtype: float32, max_len: 1022,
             local_files_only: true, store_root: "%(store)s"}
predictors:
  - {id: knn, name: embedding_knn,
     params: {view: "embedding:tiny", k: 1, metric: euclidean, weighting: gopredsim}}
metrics:
  - id: cafa_eval
    name: cafa_eval
    params: {propagate_pred: false, propagate_truth: false}
"""


def _recipe(model: str, store, precomputed: bool = False) -> Recipe:
    return Recipe.parse(RECIPE % {"model": model, "store": str(store),
                                  "precomputed": "true" if precomputed else "false"})


def _expected_scores(model: str, store) -> dict[str, dict[str, float]]:
    """goPredSim k=1 scores of every test protein, computed with numpy from the raw embeddings."""
    from deepgolab.features import PLMEmbedding

    feat = PLMEmbedding(model, pooling="mean", dtype="float32", local_files_only=True,
                        store_root=str(store))
    seqs = sequences()
    emb = {p: v for p, v in zip(PROTEINS_ALL, feat.embed([seqs[p] for p in PROTEINS_ALL]))}
    out: dict[str, dict[str, float]] = {}
    for q in TEST:
        d = np.array([float(np.linalg.norm(emb[q].astype(np.float64) - emb[t].astype(np.float64)))
                      for t in TRAIN])
        hits = [TRAIN[i] for i in np.flatnonzero(d <= d.min())]       # ties at the 1st distance
        k = len(hits)
        scores: dict[str, float] = {}
        for h in hits:
            w = 0.5 / (0.5 + d[TRAIN.index(h)])
            for term in PROPAGATED[h]:
                scores[term] = scores.get(term, 0.0) + w / k
        out[q] = scores
    return out


PROTEINS_ALL = TRAIN + [f"P{i:02d}" for i in range(20, 24)] + TEST


def test_features_section_attaches_the_view_and_knn_scores_match_numpy(tiny_esm, tmp_path):
    """The whole path: featurizer -> EmbeddingStore -> dataset view -> EmbeddingKNN -> metrics."""
    store = tmp_path / "store"
    report = run_recipe(_recipe(tiny_esm, store), tmp_path / "run",
                        cache_root=tmp_path / "cache", log=lambda *a, **k: None)
    assert report.manifest["features"]["embedding:tiny"]["featurizer"] == "plm"
    assert report.manifest["features"]["embedding:tiny"]["output_shape"] == [32]

    m = report.predictions[("knn", "mf", "test")]
    got = {p: dict(zip(m.terms.terms.tolist(), row))
           for p, row in zip(m.proteins.tolist(), m.matrix.toarray())}
    exp = _expected_scores(tiny_esm, store)
    for p in TEST:
        for term in MF_TERMS:
            assert got[p].get(term, 0.0) == pytest.approx(exp[p].get(term, 0.0), abs=1e-6), (p, term)
    # the synthetic labels are one of two disjoint paths, so a single neighbour gives three terms
    assert all(sum(v > 0 for v in got[p].values()) == 3 for p in TEST)


def test_precomputed_refuses_to_compute_and_says_how_many_are_missing(tiny_esm, tmp_path):
    with pytest.raises(RecipeError) as e:
        run_recipe(_recipe(tiny_esm, tmp_path / "empty", precomputed=True), tmp_path / "run",
                   cache_root=tmp_path / "cache", log=lambda *a, **k: None)
    assert "declared precomputed" in str(e.value)
    assert "30 of 30 sequences" in str(e.value)   # 30 distinct sequences, none in the store


def test_predictions_from_uses_the_imported_scores_and_never_fits(tiny_esm, tmp_path):
    """A second run with an unusable featurizer reproduces run 1's metrics from its predictions."""
    store = tmp_path / "store"
    first = run_recipe(_recipe(tiny_esm, store), tmp_path / "run1",
                       cache_root=tmp_path / "cache1", log=lambda *a, **k: None)

    # the store is gone and the recipe says `precomputed`, so nothing can be computed or fitted
    shutil.rmtree(store)
    second = run_recipe(_recipe(tiny_esm, store, precomputed=True), tmp_path / "run2",
                        predictions_from=tmp_path / "run1", cache_root=tmp_path / "cache2",
                        log=lambda *a, **k: None)
    assert second.manifest["predictors"]["knn"]["mf"]["fitted_in_this_run"] is False
    assert second.manifest["predictors"]["knn"]["mf"]["imported_from"].endswith("run1")
    assert second.manifest["features"]["embedding:tiny"]["attached"] is False
    assert (second.value("knn", "cafa_eval", "fmax", "mf")
            == pytest.approx(first.value("knn", "cafa_eval", "fmax", "mf")))
    np.testing.assert_allclose(second.predictions[("knn", "mf", "test")].matrix.toarray(),
                               first.predictions[("knn", "mf", "test")].matrix.toarray(), atol=0)


def test_predictions_from_rejects_a_directory_without_predictions(tiny_esm, tmp_path):
    (tmp_path / "nothing").mkdir()
    with pytest.raises(RecipeError, match="no 'predictions' directory"):
        run_recipe(_recipe(tiny_esm, tmp_path / "store"), tmp_path / "run",
                   predictions_from=tmp_path / "nothing", cache_root=tmp_path / "cache",
                   log=lambda *a, **k: None)
