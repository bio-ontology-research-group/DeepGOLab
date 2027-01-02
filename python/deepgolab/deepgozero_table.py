"""Reconstruct the four journal Table 8 columns from DeepGOZero release artifacts."""

import numpy as np

from deepgolab.datasets._convert import frame_columns

COLUMNS = ("held out, test", "held out, all", "trained", "trained MLP")


def curve_auc(curve):
    """Compute the trapezoidal area from the archived ROC breakpoints, including ties."""
    x, y = (np.asarray(curve[name], dtype=float) for name in ("fpr", "tpr"))
    if x.ndim != 1 or y.shape != x.shape or x.size < 2:
        raise ValueError("Expected paired ROC coordinates")
    for v in (x, y):
        if not np.isfinite(v).all() or v[0] != 0 or v[-1] != 1 or np.any(np.diff(v) < 0):
            raise ValueError("Invalid ROC curve")
    return float(np.diff(x) @ ((y[1:] + y[:-1]) / 2))


def score(root, aspect, targets, *, columns=COLUMNS, verify_curve=True):
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Specify distinct Table 8 columns")
    indices = [COLUMNS.index(col) for col in columns]
    from sklearn.metrics import roc_auc_score

    folder = root / aspect
    terms = frame_columns(folder / "terms.pkl")["gos"]
    kept = frame_columns(folder / "terms_zero.pkl")["gos"]
    if (
        len(set(terms)) != len(terms)
        or len(set(kept)) != len(kept)
        or set(kept) != set(terms) - set(targets)
        or not set(targets) <= set(terms)
    ):
        raise ValueError("Journal and archived held-out classes disagree")
    result = {}
    roster = None
    for model in ("deepgozero", "mlp"):
        data = frame_columns(
            folder / f"predictions_{model}.pkl", columns=["proteins", "prop_annotations", "preds"]
        )
        ids = data["proteins"]
        if len(ids) != len(set(ids)) or (roster is not None and roster != ids):
            raise ValueError("Mismatched test proteins")
        roster = ids
        x = np.stack(data["preds"])
        if x.shape != (len(ids), len(terms)) or not np.isfinite(x).all():
            raise ValueError("Unexpected score matrix")
        for term, refs in targets.items():
            y = np.array([term in labels for labels in data["prop_annotations"]])
            value = float(roc_auc_score(y, x[:, terms.index(term)]))
            if model == "deepgozero":
                curves = [
                    curve_auc(frame_columns(folder / f"zero_{term}_auc{suffix}.pkl"))
                    for suffix in ("", "_all", "_train")
                ]
                if verify_curve and abs(value - curves[2]) > 1e-9:
                    raise ValueError("Archived trained ROC disagrees with predictions")
                result[term] = dict(
                    published=refs,
                    obtained=[*curves[:2], value],
                    trained_curve=curves[2],
                    positives=int(y.sum()),
                )
                result[term]["positive_ids"] = [p for p, flag in zip(ids, y, strict=True) if flag]
            else:
                if result[term].pop("positive_ids") != [p for p, flag in zip(ids, y, strict=True) if flag]:
                    raise ValueError("Mismatched test labels")
                result[term]["obtained"].append(value)
        del x, data
    for row in result.values():
        for key in ("published", "obtained"):
            row[key] = [row[key][i] for i in indices]
    return dict(test_proteins=len(roster), columns=columns, terms=result)
