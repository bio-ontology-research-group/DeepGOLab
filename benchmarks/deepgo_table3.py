"""Rescore original DeepGO CAFA3 predictions under both upstream threshold conventions."""

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from deepgolab.datasets._unpickle import Unpickler
from deepgolab.pretrained import digest
from sklearn.metrics import matthews_corrcoef, roc_auc_score

ARCHIVE = "0e55ef5695e5b52c4cb336385698568aaa63a0ed98762bf9f8702b5d8583e7c6"
# Kulmanov et al. Bioinformatics 2018, doi:10.1093/bioinformatics/btx624, Table 3.
METRICS = ("fmax", "precision", "recall", "auc", "mcc")
TARGETS = {
    "bp": ("GO:0008150", 580, 932, [0.34, 0.31, 0.37, 0.88, 0.32]),
    "mf": ("GO:0003674", 612, 589, [0.47, 0.61, 0.39, 0.90, 0.37]),
    "cc": ("GO:0005575", 471, 439, [0.52, 0.55, 0.49, 0.95, 0.50]),
}


class LegacyFrame(Unpickler):
    """Adapt old pandas import paths before applying the library's object allowlist."""

    def find_class(self, module, name):
        if (module, name) == ("pandas.indexes.numeric", "Int64Index"):
            module, name = "pandas.core.indexes.base", "Index"
        elif module.startswith("pandas.indexes."):
            module = "pandas.core." + module.removeprefix("pandas.")
        elif module == "__builtin__":
            module = "builtins"
        return super().find_class(module, name)


def scores(x, y, outside, *, rounded):
    # The old scorer rounds only the input to compute_performance. ROC uses raw probabilities.
    threshold_input = np.round(x, decimals=2) if rounded else x
    positives = y.sum(axis=1) + outside
    best = None
    for step in range(1, 100):
        calls = threshold_input > step / 100
        count = calls.sum(axis=1)
        hits = (calls & y).sum(axis=1)
        # Unusual upstream convention: average precision only over rows with at least one hit.
        good = hits > 0
        if not good.any():
            continue
        p = float((hits[good] / count[good]).mean())
        r = float((hits[good] / positives[good]).sum() / np.count_nonzero(positives + count))
        f = 2 * p * r / (p + r)
        if best is None or f > best[0]:
            best = f, p, r, step, calls
    if best is None:
        raise ValueError("No positive hits on the upstream threshold grid")
    f, p, r, step, calls = best
    return dict(
        fmax=f,
        precision=p,
        recall=r,
        threshold=step / 100,
        auc=float(roc_auc_score(y.ravel(), x.ravel())),
        mcc=float(matthews_corrcoef(y.ravel(), calls.ravel())),
    )


def evaluate(archive, aspect=None):
    if digest(archive) != ARCHIVE:
        raise ValueError("Expected the pinned DeepGO evaluation archive")
    result = {}
    with tarfile.open(archive, "r:gz") as tar:

        def read(name):
            with tar.extractfile(f"data/deepgo/{name}.pkl") as raw:
                return LegacyFrame(io.BytesIO(raw.read()), encoding="latin1").load()

        for branch, (root, rows, width, reference) in TARGETS.items():
            if aspect is not None and branch != aspect:
                continue
            frame = read(f"model_preds_filtered_{branch}")
            terms = read(branch).functions.to_numpy()
            x = np.stack(frame.predictions)
            y = np.stack(frame.labels)
            if (
                x.shape != (rows, width)
                or y.shape != x.shape
                or len(set(frame.targets)) != rows
                or len(terms) != width
                or len(set(terms)) != width
                or not np.isin(y, [0, 1]).all()
                or not np.isfinite(x).all()
                or x.min() < 0
                or x.max() > 1
            ):
                raise ValueError("Invalid DeepGO predictions, labels or roster")
            y = y.astype(bool)
            vocab = set(terms)
            if any(set(terms[row]) != vocab.intersection(gos) for row, gos in zip(y, frame.gos, strict=True)):
                raise ValueError("DeepGO ground truth columns disagree with annotation sets")
            # Stored GO sets are already ancestor-expanded. Non-modeled annotations count as misses.
            outside = np.array([len(set(gos) - vocab - {root}) for gos in frame.gos])
            published = dict(zip(METRICS, reference, strict=True))
            report = dict(proteins=rows, terms=width, published=published)
            for variant in ("rounded", "unrounded"):
                values = scores(x, y, outside, rounded=variant == "rounded")
                values["matches"] = sum(round(values[k], 2) == published[k] for k in METRICS)
                report[variant] = values
            result[branch] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--aspect", choices=tuple(TARGETS))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.aspect), indent=2, allow_nan=False))
