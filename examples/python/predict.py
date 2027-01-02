"""Compare methods on identical partitions of a small synthetic dataset."""

from functools import partial

import numpy as np
from deepgolab import pfp
from deepgolab.types import ProteinSet, ProteinTermMatrix, Split, TermSpace
from scipy.spatial.distance import cdist


def data():
    # Variable numbers of residues. Replace these views with your own stores
    # keyed by protein ID. Row i in xyz and residues must refer to the same residue.
    rng = np.random.default_rng(42)
    ids = [f"p{i}" for i in range(18)]
    family = {p: i // 3 for i, p in enumerate(ids)}
    residues = {p: rng.integers(0, 20, size=5 + i) for i, p in enumerate(ids)}
    xyz = {p: rng.normal(size=(len(tokens), 3)).cumsum(0) * 3 for p, tokens in residues.items()}
    proteins = ProteinSet(ids, dict(family=family, residues=residues, xyz=xyz))
    terms = TermSpace("example-v1", ["A", "B", "C"])
    labels = ProteinTermMatrix(ids, terms, np.eye(3)[np.arange(len(ids)) % 3], "labels")
    return proteins, labels


def by_family(proteins):
    # Keep whole families together. No labels are available to this function.
    roles = {4: "valid", 5: "test"}
    return Split(proteins.ids, [roles.get(f, "train") for f in proteins.view("family")])


def composition(proteins):
    return np.stack([np.bincount(x, minlength=20) / len(x) for x in proteins.view("residues")])


def neighbours(train, valid, *, k):
    reference = composition(train.proteins)

    def score(query):
        distances = cdist(composition(query), reference)
        indices = distances.argsort(axis=1)[:, :k]
        means = [train.labels.matrix[row].mean(axis=0).A1 for row in indices]
        return np.stack(means)

    return score


if __name__ == "__main__":
    from deepgolab.predictors.naive import NaivePredictor

    proteins, labels = data()
    for fit in (pfp.from_predictor(NaivePredictor), partial(neighbours, k=3)):
        result = pfp.run(proteins, labels, split=by_family, fit=fit)
        print(result.report)
