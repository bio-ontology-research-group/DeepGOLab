"""Minimal research plugin. Transfer labels from similar amino acid compositions."""

from deepgolab.predictors_base import Predictor
from deepgolab.registry import register
from deepgolab.types import ProteinTermMatrix
from scipy.sparse import csr_matrix


@register("predictor", "composition_neighbors")
class Neighbors(Predictor):
    required_views = ("composition",)

    def __init__(self, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    def fit(self, train, labels, valid=None, valid_labels=None):
        self.features = train.view("composition")
        self.labels = labels
        return self

    def predict(self, proteins):
        from sklearn.neighbors import NearestNeighbors

        k = min(self.k, len(self.features))
        search = NearestNeighbors(n_neighbors=k, metric="cosine").fit(self.features)
        weights = search.kneighbors_graph(proteins.view("composition")) / k
        return ProteinTermMatrix(
            proteins.ids, self.labels.terms, csr_matrix(weights @ self.labels.matrix), "scores"
        )


@register("metric", "prediction_density")
def density(pred, truth, ontology, threshold=0.5):
    """Average number of predicted terms per query at a chosen cutoff."""
    return (pred.matrix >= threshold).nnz / len(pred.proteins)
