# Evidence script, not a test (pytest collects only test_*.py).  Run from the worktree root:
#     .venv/bin/python tests/integration/probe_ic_deepgozero.py mf
# Its output is quoted in reports/recipes.md and docs/reproductions.md.
"""Why is the MF Smin of the DeepGOZero reproduction too large? Count the IC exactly as
evaluate.py does, from the raw per-aspect pickle (all three aspects' terms in one set)."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, "python")
from deepgolab.datasets import build_dataset
from deepgolab.datasets._convert import frame_columns
from deepgolab.metrics import deepgo_eval
from deepgolab.ontology import Ontology
from deepgolab.recipe import DEEPGO_RELATIONS
from deepgolab.types import ProteinTermMatrix

RESOURCES = Path('/mnt/data2/leechuck/protfunc-data/resources/1b')
R = RESOURCES / ('1ba1b70547b3ed5f620a001145f3bbe3cc5a9117935216a678'
                 'a8dc78baecf9eb') / 'unpacked' / 'data'
aspect = sys.argv[1] if len(sys.argv) > 1 else 'mf'
ds = build_dataset('deepgozero_swissprot')
go = Ontology.load(ds.ontology_path, relations=DEEPGO_RELATIONS)
pred = ProteinTermMatrix.load(f'runs/deepgozero_diamond/predictions/diamond_score__{aspect}__test.npz')
split = ds.splits[f'identity50_{aspect}']
test_ids = [p for p in split.proteins[split.fold.astype(str) == 'test'].tolist()]
truth = ds.labels_propagated[aspect].select_proteins(test_ids)

# exact DeepGO counts: Counter over the raw prop_annotations of train+valid+test of this aspect
cnt = Counter()
for f in ('train', 'valid', 'test'):
    for s in frame_columns(R / aspect / f'{f}_data.pkl')['prop_annotations']:
        cnt.update(set(s))
ic = {}
for t, n in cnt.items():
    parents = [p for rel, p in go.parents(t)] if go.has(t) else []
    pc = [cnt[p] for p in parents]
    mn = min(pc) if pc else n
    ic[t] = float(np.log2(mn / n)) if mn > 0 and n > 0 else 0.0
vec = np.array([ic.get(t, 0.0) for t in truth.terms.terms.tolist()])
df = deepgo_eval(pred, truth, go, ia=vec, ia_terms=truth.terms,
                 thresholds=np.arange(0, 1.005, 0.01), propagate_pred=False, propagate_truth=False)
print(aspect, "exact-IC:", df.select(['fmax', 'smin', 'aupr']).to_dicts())
