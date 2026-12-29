# Evidence script, not a test.  Table 8 from the authors' shipped zero-shot model: data/<aspect>/deepgozero_zero.th was
# trained without the held-out classes (terms_zero.pkl).  Load it into our network and score the held-out classes from
# their embeddings with ELEmbeddingScorer.score_classes (their predict_zero); class-centric AUROC on the test
# proteins ("AUC (test)") and on all proteins ("AUC (all)").  Nothing is trained.
#     .venv/bin/python -I tests/deepgozero/probe_shipped_zeroshot.py mf work/extract2/data work/extract/data
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

sys.path.insert(0, "python")
from deepgolab.datasets import Dataset  # noqa: E402
from deepgolab.nn.el import ELEmbeddingScorer  # noqa: E402
from deepgolab.nn.encoders import MLPEncoder  # noqa: E402
from deepgolab.types import TermSpace  # noqa: E402

aspect, root, zroot = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
D = "/mnt/data2/leechuck/protfunc-data/cache/dataset/ec/ec6433c105ff80aec043ada74ef07c7ef7530f27ae7681a893472e46add853b6"
ds = Dataset.load(D)
full = ds.term_space[aspect]
zero_terms = pd.read_pickle(zroot / aspect / "terms_zero.pkl")["gos"].values.flatten().tolist()
held = [t for t in full.terms.tolist() if t not in set(zero_terms)]
ts = TermSpace(full.ontology, np.asarray(zero_terms, dtype=object))
enc = MLPEncoder((26406,), hidden=1024, residual=True, norm="layer", dropout=0.1)
sc = ELEmbeddingScorer(1024, ts, axioms="/mnt/data2/leechuck/protfunc-data/axioms/deepgozero_2021-11-16/go.norm")
net = nn.ModuleDict({"encoder": enc, "scorer": sc})
state = torch.load(root / aspect / "deepgozero_zero.th", map_location="cpu")
mapped = {(k.replace("net.", "encoder.net.", 1) if k.startswith("net.") else "scorer." + k).replace("layer_norm", "norm"): v
          for k, v in state.items()}
print(net.load_state_dict(mapped, strict=False))
net.eval()
cidx = sc.axioms.class_index()
held_ids = torch.as_tensor([cidx[t] for t in held])
split = ds.splits[f"identity50_{aspect}"]
ids = split.proteins.tolist()
fold = split.fold.astype(str)
Y = ds.labels_propagated[aspect].select_proteins(ids).select_terms(full)
Yd = Y.matrix.toarray()[:, [full.index()[t] for t in held]]
view = ds.proteins.views["domains"]
scores = []
with torch.no_grad():
    for lo in range(0, len(ids), 512):
        x = torch.from_numpy(view.get(ids[lo:lo + 512]).toarray().astype(np.float32))
        scores.append(torch.sigmoid(sc.score_classes(enc(x), held_ids)).numpy())
S = np.vstack(scores)
print("class        n_test_pos  AUC(test)  AUC(all)")
for j, t in enumerate(held):
    te = fold == "test"
    a_t = roc_auc_score(Yd[te, j], S[te, j]) if 0 < Yd[te, j].sum() < te.sum() else float("nan")
    a_a = roc_auc_score(Yd[:, j], S[:, j])
    print(f"{t}  {int(Yd[te, j].sum()):6d}      {a_t:.3f}      {a_a:.3f}")
