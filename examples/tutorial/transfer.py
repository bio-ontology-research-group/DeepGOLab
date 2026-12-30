"""Rebuild three predictors from training labels and a tiny alignment table."""

import numpy as np
import polars as pl
from deepgolab.hits import HitTable
from deepgolab.registry import build
from deepgolab.types import ProteinSet, ProteinTermMatrix, TermSpace


def tiny_problem():
    train = ProteinSet(["A", "B", "C"])
    terms = TermSpace("toy", ["red", "blue"])
    labels = ProteinTermMatrix.from_triples(
        train.ids, terms, [("A", "red", 1), ("B", "blue", 1), ("C", "blue", 1)], kind="labels"
    )
    hits = HitTable(
        pl.DataFrame(
            {
                "query": ["Q", "Q", "Q"],
                "target": ["A", "B", "C"],
                "pident": [90, 65, 45],
                "bitscore": [60, 30, 10],
                "evalue": [1e-12, 1e-7, 1e-4],
            }
        )
    )
    queries = ProteinSet(["Q", "no_hit"], {"hits:diamond": hits})
    return train, labels, queries


def main():
    train, labels, queries = tiny_problem()
    # The two transfer methods use the same hits. Only the voting rule changes.
    methods = {
        "naive": {"name": "naive"},
        "diamond_blast": {"name": "alignment_transfer", "score": "max_bitscore_norm"},
        "diamond_score": {"name": "alignment_transfer", "score": "bitscore_weighted"},
    }
    expected = {
        "naive": [[1 / 3, 2 / 3], [1 / 3, 2 / 3]],
        "diamond_blast": [[1, 30 / 60], [0, 0]],
        "diamond_score": [[60 / 100, 40 / 100], [0, 0]],
    }
    for name, spec in methods.items():
        model = build("predictor", spec)
        scores = model.fit(train, labels).predict(queries)
        # Check both the arithmetic and the shorthand used in published recipes.
        preset = build("predictor", name).fit(train, labels).predict(queries)
        values = scores.matrix.toarray()
        np.testing.assert_allclose(values, expected[name])
        np.testing.assert_allclose(values, preset.matrix.toarray())
        for query, (red, blue) in zip(scores.proteins, values, strict=True):
            print(f"{name:14} {query:6} red={red:.3f} blue={blue:.3f}")


if __name__ == "__main__":
    main()
