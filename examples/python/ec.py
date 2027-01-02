"""Run a frequency baseline on the published DeepFRI enzyme classification split."""

from deepgolab import pfp
from deepgolab.datasets import SNAPSHOT_DIR, build_dataset
from deepgolab.predictors.naive import NaivePredictor
from deepgolab.snapshot import Snapshot
from deepgolab.types import Split


def evaluate(fit):
    snapshot = Snapshot.load(SNAPSHOT_DIR / "deepfri.yaml")
    dataset = build_dataset("deepfri_ec", snapshot, hits=False)
    labels = dataset.labels["ec"]
    published = dataset.splits["published"]
    annotated = set(labels.proteins)
    # Keep the published assignment. An unannotated chain is not a negative.
    roles = [
        role if p in annotated else "dropped"
        for p, role in zip(published.proteins, published.fold, strict=True)
    ]
    return pfp.run(dataset.proteins, labels, split=Split(published.proteins, roles), fit=fit)


if __name__ == "__main__":
    result = evaluate(pfp.from_predictor(NaivePredictor))
    print(result.split.counts())
    print(result.report)
