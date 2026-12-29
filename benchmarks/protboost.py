"""Audit fold assignments and base-learner membership before stacking ProtBoost predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from deepgolab.replay import check_out_of_fold


def grouped_folds(features):
    """Match protlib/scripts/create_gkf.py, including sum dtype and the legacy RNG."""
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Expected a finite feature matrix")
    keys = np.array(list(map(hash, features.sum(axis=1))))
    groups = np.unique(keys)
    if len(groups) < 5:
        raise ValueError("Need at least five unique feature groups")
    np.random.RandomState(42).shuffle(groups)
    result = np.empty(len(keys), dtype=np.int32)
    for i, chunk in enumerate(np.array_split(groups, 5)):
        result[np.isin(keys, chunk)] = i
    return result


def audit(ids, features, assigned, learners):
    """Require each learner's recorded fit/holdout sets to match the grouping."""
    if len(ids) != len(features) or not learners:
        raise ValueError("Expected aligned features and at least one base learner")
    np.testing.assert_array_equal(grouped_folds(features), assigned)
    for learner, records in learners.items():
        if len(records) != 5:
            raise ValueError("Expected five folds for " + learner)
        check_out_of_fold(ids, [(r["train"], r["held"]) for r in records])
        for i, record in enumerate(records):
            if set(record["held"]) != set(ids[assigned == i]):
                raise ValueError(f"Different holdout for {learner} fold {i}")
    return {
        "proteins": len(ids),
        "base_learners": len(learners),
        "fold_sizes": np.bincount(assigned).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", type=Path, help="One protein identifier per line, in feature order")
    p.add_argument("features", type=Path)
    p.add_argument("folds", type=Path)
    p.add_argument(
        "membership", type=Path, help="JSON mapping each learner to five train/held identifier lists"
    )
    args = p.parse_args()
    print(
        json.dumps(
            audit(
                np.asarray(args.ids.read_text().splitlines()),
                np.load(args.features, mmap_mode="r"),
                np.load(args.folds),
                json.loads(args.membership.read_text()),
            ),
            indent=2,
        )
    )
