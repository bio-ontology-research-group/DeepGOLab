# Evidence script, not a test.  The authors' data archive ships their trained model and its test predictions
# (data/<aspect>/deepgozero.th, predictions_deepgozero.pkl).  This evaluates THEIR predictions with our whole
# recipe pipeline (term space, DiamondScore combination, propagation, metrics), and checks that our model code
# computes the same scores from THEIR weights.  Nothing is trained.  Run from the worktree root:
#     PROTFUNC_NO_TRAIN=1 .venv/bin/python -I tests/deepgozero/probe_shipped_predictions.py mf work/extract2/data
# Output quoted in reports/deepgozero.md.
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, "python")
from deepgolab.nn.predictor import NeuralPredictor  # noqa: E402
from deepgolab.recipe import Recipe  # noqa: E402
from deepgolab.run import run_recipe  # noqa: E402
from deepgolab.types import ProteinTermMatrix  # noqa: E402

aspect, root = sys.argv[1], Path(sys.argv[2])
preds_df = pd.read_pickle(root / aspect / "predictions_deepgozero.pkl")
print("shipped predictions:", preds_df.shape, "columns", preds_df.columns.tolist())
P = np.vstack(preds_df["preds"].values).astype(np.float32)
by_id = dict(zip(preds_df["proteins"].tolist(), range(len(preds_df))))
terms_pkl = pd.read_pickle(Path(sys.argv[3]) / aspect / "terms.pkl")["gos"].values.flatten().tolist()
col = {t: i for i, t in enumerate(terms_pkl)}
state = {}


def fit(self, train, labels, valid=None, valid_labels=None):  # the "training" of this probe: remember the term space
    state["terms"] = labels.terms
    self.term_space = labels.terms
    return self


def predict(self, proteins):
    ts = state["terms"]
    cols = np.asarray([col[t] for t in ts.terms.tolist()])
    # only the test fold was shipped; the validation fold (not used by any metric here) gets empty rows
    rows = np.asarray([by_id.get(p, -1) for p in proteins.ids])
    dense = np.where(rows[:, None] >= 0, P[np.ix_(np.maximum(rows, 0), cols)], 0.0).astype(np.float32)
    dense = dense * (dense >= self.floor)
    return ProteinTermMatrix(np.asarray(proteins.ids, dtype=object), ts, sp.csr_matrix(dense), kind="scores",
                             meta={"predictor": "shipped"})


NeuralPredictor.fit, NeuralPredictor.predict = fit, predict
recipe = Recipe.load("recipes/deepgozero_swissprot.yaml")
recipe = recipe.model_copy(update={"aspects": [aspect], "targets": [t for t in recipe.targets if t.aspect == aspect]})
run_dir = Path("work") / f"shipped_run_{aspect}"   # kept, for probe_aupr.py (work/ is git-ignored)
with tempfile.TemporaryDirectory(dir=sys.argv[4] if len(sys.argv) > 4 else None) as tmp:
    report = run_recipe(recipe, run_dir, cache_root=Path(tmp) / "cache", log=lambda *a, **k: None)
for t in report.targets:
    if t.aspect == aspect and t.metric == "deepgo_eval" and t.predictor in ("deepgozero", "deepgozero_diamond"):
        print(f"{t.predictor:20s} {t.column:5s} published {t.published:7.3f} obtained {t.obtained:7.3f} "
              f"diff {t.difference:.3f} {'ok' if t.passed else 'MISS'}")
