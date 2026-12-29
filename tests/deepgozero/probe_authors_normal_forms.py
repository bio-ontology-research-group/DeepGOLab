# Evidence script, not a test (pytest collects only test_*.py).  Run from the worktree root with the authors' repository
# cloned to work/deepgozero and go.norm extracted to work/extract/data/ (see reports/deepgozero.md):
#     .venv/bin/python -I tests/deepgozero/probe_authors_normal_forms.py
# Output quoted in reports/deepgozero.md: our reader returns arrays identical to the authors' load_normal_forms.
# run the authors' load_normal_forms (source copied out of work/deepgozero/deepgozero.py) against ours
import re
import sys

import numpy as np
import pandas as pd

src=open("work/deepgozero/deepgozero.py").read()
m=re.search(r"def load_normal_forms.*?return nf1, nf2, nf3, nf4, relations, zclasses\n", src, re.S)
ns = {}
exec(m.group(0), ns)
U="/mnt/data2/leechuck/protfunc-data/resources/1b/1ba1b70547b3ed5f620a001145f3bbe3cc5a9117935216a678a8dc78baecf9eb/unpacked/data"
sys.path.insert(0,"python")
from deepgolab.axioms import read_axioms  # noqa: E402
from deepgolab.types import TermSpace  # noqa: E402

for a in ("mf","bp","cc"):
    t=list(pd.read_pickle(f"{U}/{a}/terms.pkl")["gos"].values.flatten())
    nf1,nf2,nf3,nf4,rels,z=ns["load_normal_forms"]("work/extract/data/go.norm",{v:i for i,v in enumerate(t)})
    ax=read_axioms("work/extract/data/go.norm",TermSpace("x",np.asarray(t,dtype=object)))
    same=(np.array_equal(ax.nf1,np.array(nf1).reshape(-1,2)) and np.array_equal(ax.nf2,np.array(nf2).reshape(-1,3))
          and np.array_equal(ax.nf3,np.array(nf3).reshape(-1,3)) and np.array_equal(ax.nf4,np.array(nf4).reshape(-1,3)))
    print(a,len(nf1),len(nf2),len(nf3),len(nf4),len(rels),len(z),"| ours",len(ax.nf1),len(ax.nf2),len(ax.nf3),len(ax.nf4),ax.n_relations,ax.n_extra,"| identical arrays:",same, "rel order same:", list(rels)==ax.relations)
