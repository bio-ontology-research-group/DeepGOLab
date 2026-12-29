# Evidence script, not a test (pytest collects only test_*.py).  Run from the worktree root, with the dataset
# cache entry and a prediction file (see docs/reproductions/deepgose.md):
#     .venv/bin/python tests/integration/probe_aupr_deepgose.py DATASET_DIR PRED.npz mf
"""Does the DeepGO-SE MLP AUPR miss for the same reason as the DeepGOZero one (docs/reproductions.md, "Why the AUPR
values are too low")?  evaluate.py scores a DENSE vector over terms.pkl, so threshold 0.0 predicts every term of
terms.pkl for every protein; our sparse score matrix holds only scores >= floor.  This script rebuilds that one point
and substitutes it into the curve of our sparse prediction."""
import sys

import numpy as np

sys.path.insert(0, "python")
from deepgolab.datasets.base import Dataset
from deepgolab.metrics import deepgo_eval
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import ProteinTermMatrix

ds_dir, pred_file, aspect = sys.argv[1:4]
ds = Dataset.load(ds_dir)
go = Ontology.load(ds.ontology_path, relations=DEEPGO_RELATIONS)
pred = ProteinTermMatrix.load(pred_file)
split = ds.splits[f"nohit_{aspect}"]
test_ids = split.proteins[split.fold.astype(str) == "test"].tolist()
truth = ds.labels_propagated[aspect].select_proteins(test_ids)

root = go.namespaces()[{"mf": "molecular_function", "bp": "biological_process", "cc": "cellular_component"}[aspect]]
cols = truth.terms.terms.tolist()
keep = np.array([t != root and go.namespace(t) is not None for t in cols])
T = truth.matrix.tocsc()[:, keep].tocsr()
n_t = np.diff(T.indptr)
kept = n_t > 0
paper = set(ds.term_space[aspect].terms.tolist())
P = np.array([t in paper for t in cols])[keep]
nP = int(P.sum())
inter = np.asarray(T[kept][:, P].sum(axis=1)).ravel()
pr0, rc0 = float((inter / nP).mean()), float((inter / n_t[kept]).mean())
print(f"{aspect}: dense t=0 point: precision {pr0:.6f}, recall {rc0:.6f} over {nP} terms of terms.pkl")

prs, rcs = [], []
for t in range(101):
    r = deepgo_eval(pred, truth, go, ia=None, thresholds=np.array([t / 100.0]), propagate_pred=False,
                    propagate_truth=False).row(0, named=True)
    prs.append(r["precision"])
    rcs.append(r["recall"])
prs, rcs = np.array(prs), np.array(rcs)


def aupr(p, r):
    o = np.argsort(r)
    return float(np.trapezoid(p[o], r[o]))


print(f"our sparse t=0 point: precision {prs[0]:.6f}, recall {rcs[0]:.6f}")
print(f"AUPR as computed       : {aupr(prs, rcs):.4f}")
prs[0], rcs[0] = pr0, rc0
print(f"AUPR with the dense t=0: {aupr(prs, rcs):.4f}")
