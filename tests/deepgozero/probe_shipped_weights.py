# Evidence script, not a test.  Loads the authors' trained DeepGOZero weights (data/<aspect>/deepgozero.th of their
# archive) into OUR network (mlp encoder + el_embedding scorer) and compares the scores with the predictions they
# shipped (predictions_deepgozero.pkl, max-propagated).  Nothing is trained.  Run from the worktree root:
#     .venv/bin/python -I tests/deepgozero/probe_shipped_weights.py mf work/extract2/data
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, "python")
from deepgolab.datasets import Dataset  # noqa: E402
from deepgolab.nn.encoders import MLPEncoder  # noqa: E402
from deepgolab.nn.el import ELEmbeddingScorer  # noqa: E402
from deepgolab.postprocess import Propagate  # noqa: E402
from deepgolab.recipe import DEEPGO_RELATIONS  # noqa: E402
from deepgolab.types import ProteinTermMatrix, TermSpace  # noqa: E402

aspect, root = sys.argv[1], Path(sys.argv[2])
D = "/mnt/data2/leechuck/protfunc-data/cache/dataset/ec/ec6433c105ff80aec043ada74ef07c7ef7530f27ae7681a893472e46add853b6"
ds = Dataset.load(D)
ts = ds.term_space[aspect]                                    # terms.pkl order, alternative ids included
go_norm = "/mnt/data2/leechuck/protfunc-data/axioms/deepgozero_2021-11-16/go.norm"
enc = MLPEncoder((26406,), hidden=1024, residual=True, norm="layer", dropout=0.1)
sc = ELEmbeddingScorer(1024, ts, axioms=go_norm)
net = nn.ModuleDict({"encoder": enc, "scorer": sc})
state = torch.load(root / aspect / "deepgozero.th", map_location="cpu")
mapped = {}
for k, v in state.items():
    k2 = k.replace("net.", "encoder.net.", 1) if k.startswith("net.") else "scorer." + k
    mapped[k2.replace("layer_norm", "norm")] = v
missing, unexpected = net.load_state_dict(mapped, strict=False)
print("missing:", missing, "unexpected:", unexpected)
net.eval()
shipped = pd.read_pickle(root / aspect / "predictions_deepgozero.pkl")
ids = shipped["proteins"].tolist()
P = np.vstack(shipped["preds"].values).astype(np.float32)
view = ds.proteins.views["domains"]
out = []
with torch.no_grad():
    for lo in range(0, len(ids), 256):
        x = torch.from_numpy(view.get(ids[lo:lo + 256]).toarray().astype(np.float32))
        out.append(torch.sigmoid(sc(enc(x))).numpy())
raw = np.vstack(out)
print("raw scores (no propagation): shape", raw.shape)
import scipy.sparse as sp  # noqa: E402

ontology = ds.ontology(relations=DEEPGO_RELATIONS)
prim = [i for i, t in enumerate(ts.terms.tolist()) if ontology.resolve(t) == t]   # the runner's term space
sub = TermSpace(ts.ontology, ts.terms[prim])
m = ProteinTermMatrix(np.asarray(ids, dtype=object), sub, sp.csr_matrix(raw[:, prim]), kind="scores")
prop = Propagate(ontology, "max")(m).matrix.toarray()
diff = np.abs(prop - P[:, prim])
print(f"after our max-propagation vs their propagated scores: max |diff| {diff.max():.2e}, "
      f"entries with |diff| > 1e-4: {(diff > 1e-4).sum()} of {diff.size}")
rows, cols = np.nonzero(diff > 1e-4)
names = sorted({sub.terms[c] for c in cols})
alt = [t for t in ts.terms.tolist() if ontology.resolve(t) != t]
print("differing terms:", names)
print("primary targets of the dropped alternative ids:", sorted({ontology.resolve(t) for t in alt if ontology.resolve(t)}))

# validation BCE of the shipped model (what the authors' training kept the best epoch by), batch size 37 as in deepgozero.py
split = ds.splits[f"identity50_{aspect}"]
vids = split.proteins[split.fold.astype(str) == "valid"].tolist()
Y = ds.labels_propagated[aspect].select_terms(ts).select_proteins(vids).matrix.toarray().astype(np.float32)
losses = []
with torch.no_grad():
    for lo in range(0, len(vids), 37):
        x = torch.from_numpy(view.get(vids[lo:lo + 37]).toarray().astype(np.float32))
        p = torch.sigmoid(sc(enc(x)))
        losses.append(float(nn.functional.binary_cross_entropy(p, torch.from_numpy(Y[lo:lo + 37]))))
print(f"validation BCE of the shipped model: {np.mean(losses):.5f} over {len(vids)} validation proteins")
