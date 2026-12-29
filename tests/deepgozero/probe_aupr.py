# Evidence script, not a test (pytest collects only test_*.py).  Run from the worktree root:
#     .venv/bin/python tests/deepgozero/probe_aupr.py RUN_DIR PREDICTOR ASPECT
#     e.g.  ... runs/deepgozero_swissprot deepgozero mf
# Copy of tests/integration/probe_aupr_deepgozero.py for any run directory and predictor; its output is quoted in
# reports/deepgozero.md.
"""Why is the DeepGOZero AUPR of our reproduction too low?  evaluate.py scores a DENSE prediction
vector over terms.pkl, so at threshold 0.0 every term of terms.pkl is predicted for every protein
(0.0 >= 0.0).  Our sparse score matrix predicts only the terms that actually got a score.  That one
point of the curve is the whole difference: it adds a trapezoid up to recall ~1."""
import sys

import numpy as np

sys.path.insert(0, "python")
from deepgolab.datasets import build_dataset
from deepgolab.metrics import deepgo_eval
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import ProteinTermMatrix

run_dir, predictor, aspect = sys.argv[1:4]
ds = build_dataset('deepgozero_swissprot')
go = Ontology.load(ds.ontology_path, relations=DEEPGO_RELATIONS)
pred = ProteinTermMatrix.load(f'{run_dir}/predictions/{predictor}__{aspect}__test.npz')
split = ds.splits[f'identity50_{aspect}']
test_ids = [p for p in split.proteins[split.fold.astype(str) == 'test'].tolist()]
truth = ds.labels_propagated[aspect].select_proteins(test_ids)

root = go.namespaces()[{'mf': 'molecular_function', 'bp': 'biological_process',
                        'cc': 'cellular_component'}[aspect]]
cols = truth.terms.terms.tolist()
keep = np.array([t != root and go.namespace(t) is not None for t in cols])
T = truth.matrix.tocsc()[:, keep].tocsr()          # ground truth restricted to go_set
n_t = np.diff(T.indptr)
kept = n_t > 0                                      # evaluate_annotations skips empty truths
print(f"{aspect}: {kept.sum()} of {len(n_t)} test proteins have a non-empty truth")

# the predicted set at threshold 0.0 in evaluate.py: every term of terms.pkl that is in go_set
paper = set(ds.term_space[aspect].terms.tolist())
P = np.array([t in paper for t in cols])[keep]
nP = int(P.sum())
inter = np.asarray(T[kept][:, P].sum(axis=1)).ravel()
pr0 = float((inter / nP).mean())
rc0 = float((inter / n_t[kept]).mean())
print(f"dense t=0 point: precision {pr0:.6f}, recall {rc0:.6f} over {nP} terms of terms.pkl")

prs, rcs = [], []
for t in range(101):
    df = deepgo_eval(pred, truth, go, ia=None, thresholds=np.array([t / 100.0]),
                     propagate_pred=False, propagate_truth=False)
    r = df.row(0, named=True)
    prs.append(r["precision"])
    rcs.append(r["recall"])
prs, rcs = np.array(prs), np.array(rcs)
def aupr(p, r):
    o = np.argsort(r)
    return float(np.trapezoid(p[o], r[o]))
print(f"our sparse t=0 point: precision {prs[0]:.6f}, recall {rcs[0]:.6f}")
print(f"AUPR as computed       : {aupr(prs, rcs):.4f}")
prs2, rcs2 = prs.copy(), rcs.copy()
prs2[0], rcs2[0] = pr0, rc0
print(f"AUPR with the dense t=0: {aupr(prs2, rcs2):.4f}")
