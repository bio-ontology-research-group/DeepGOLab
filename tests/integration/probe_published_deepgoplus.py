# Evidence script, not a test (pytest collects only test_*.py).  Run from the worktree root:
#     .venv/bin/python tests/integration/probe_published_deepgoplus.py
# Its output is quoted in reports/deepgoplus.md and docs/reproductions.md.
"""Score the authors' OWN published CAFA3 predictions (`predictions.pkl` of data-cafa.tar.gz) with
`deepgolab.metrics.deepgo_eval`, and combine them with a DiamondScore computed here from
`test_diamond.res`, exactly as `evaluate_cafa3.py` does (alphas 0.63 / 0.68 / 0.48).

This separates "is our evaluation right?" from "is our training right?": nothing of our dataset
builder, our predictors or our training code takes part except the ontology reader and the metric.
Everything else is read from the published archive and reimplemented in the few lines below that
`evaluate_cafa3.py` itself uses.
"""
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "python")
from deepgolab.datasets._convert import frame_columns  # noqa: E402
from deepgolab.metrics import deepgo_eval  # noqa: E402
from deepgolab.ontology import Ontology  # noqa: E402
from deepgolab.recipe import DEEPGO_RELATIONS  # noqa: E402
from deepgolab.snapshot import Snapshot  # noqa: E402
from deepgolab.types import ProteinTermMatrix, TermSpace  # noqa: E402

SNAP = Snapshot.load(Path(__file__).resolve().parents[2] / "snapshots" / "cafa3_deepgoplus.yaml")
SNAP.fetch(["data_cafa"])          # re-extracts predictions.pkl if another checkout dropped it
R = SNAP.path("data_cafa")
NAMESPACE = {"mf": "molecular_function", "bp": "biological_process", "cc": "cellular_component"}
ROOT = {"mf": "GO:0003674", "bp": "GO:0008150", "cc": "GO:0005575"}
ALPHA = {"mf": 0.63, "bp": 0.68, "cc": 0.48}   # evaluate_cafa3.py, line 108
PUBLISHED = {  # Table 2, lines 349-350 of txt/kulmanov2020_deepgoplus.txt (preprint)
    "DeepGOCNN": {"fmax": (0.420, 0.378, 0.607), "smin": (9.711, 24.234, 8.153),
                  "aupr": (0.355, 0.323, 0.616)},
    "DeepGOPlus": {"fmax": (0.547, 0.470, 0.625), "smin": (8.660, 22.514, 7.804),
                   "aupr": (0.489, 0.405, 0.631)},
}


def diamond_score(test_prots, diamond_file, train_prots, train_annots):
    """`evaluate_cafa3.py` lines 67-98: sum of bitscores of the hits carrying f / sum of all bitscores."""
    index = {p: i for i, p in enumerate(train_prots)}
    hits: dict[str, dict[str, float]] = {}
    for line in open(diamond_file):
        it = line.strip().split()
        hits.setdefault(it[0], {})[it[1]] = float(it[2])
    out = []
    for p in test_prots:
        annots: dict[str, float] = {}
        if p in hits:
            sim = hits[p]
            total = sum(sim.values())
            for q, score in sim.items():
                for go_id in train_annots[index[q]]:
                    annots[go_id] = annots.get(go_id, 0.0) + score
            annots = {g: s / total for g, s in annots.items()}
        out.append(annots)
    return out


def matrix(rows: list[dict[str, float]], proteins, space: TermSpace, kind="scores"):
    idx = space.index()
    indptr, indices, data = [0], [], []
    for r in rows:
        for g, s in r.items():
            j = idx.get(g)
            if j is not None:
                indices.append(j)
                data.append(s)
        indptr.append(len(indices))
    m = sp.csr_matrix((np.asarray(data, np.float32), np.asarray(indices, np.int32),
                       np.asarray(indptr, np.int64)), shape=(len(rows), len(space)))
    m.sum_duplicates()
    return ProteinTermMatrix(np.asarray(proteins, dtype=object), space, m, kind=kind)


def evaluate() -> dict:
    """Return ``{(method, aspect): {"fmax":…, "smin":…, "aupr":…, "n":…}}`` for the authors' own
    published predictions.  `test_real_recipes.py` asserts on this; `main` prints it."""
    go = Ontology.load(R / "go.obo", relations=DEEPGO_RELATIONS)
    terms = list(frame_columns(R / "terms.pkl")["terms"])
    test = frame_columns(R / "predictions.pkl")
    train = frame_columns(R / "train_data.pkl")
    test_prots = list(test["proteins"])
    test_annots = [set(a) for a in test["annotations"]]
    train_annots = [set(a) for a in train["annotations"]]

    # go_rels.calculate_ic(annotations + test_annotations)  (evaluate_cafa3.py line 56)
    cnt: Counter = Counter()
    for a in train_annots + test_annots:
        cnt.update(a)
    ic = {}
    for go_id, n in cnt.items():
        parents = [p for _rel, p in go.parents(go_id)] if go.has(go_id) else []
        min_n = min([cnt[p] for p in parents]) if parents else n
        ic[go_id] = math.log(min_n / n, 2) if min_n > 0 and n > 0 else 0.0

    cnn_rows = [dict(zip(terms, row.tolist())) for row in test["preds"]]
    blast_rows = diamond_score(test_prots, R / "test_diamond.res", list(train["proteins"]), train_annots)
    plus_rows = []
    for i in range(len(test_prots)):
        d = dict(blast_rows[i])
        for g in d:
            d[g] *= ALPHA.get(_aspect(go, g), 0.0)
        for g, s in cnn_rows[i].items():
            a = ALPHA.get(_aspect(go, g))
            if a is None:
                continue
            d[g] = d.get(g, 0.0) + s * (1 - a)
        plus_rows.append(d)

    # One term space for all three aspects: `get_anchestors` walks every relationship of the file and
    # therefore crosses namespaces (a BP term can be the ancestor of an MF term through `part_of` /
    # `regulates` / `occurs_in`).  Propagating inside one aspect's terms alone loses those ancestors,
    # which costs BP about 0.003 Fmax and 0.016 AUPR.  deepgo_eval splits the aspects afterwards.
    space = go.term_space()
    w = np.array([ic.get(t, 0.0) for t in space.terms.tolist()])
    truth = matrix([{t: 1.0 for t in a} for a in test_annots], test_prots, space, "labels")
    out: dict = {}
    for name, rows in (("DeepGOCNN", cnn_rows), ("DeepGOPlus", plus_rows)):
        pred = matrix(rows, test_prots, space)
        # propagate_pred="max" == their `new_annots |= get_anchestors(go_id)` inside the
        # threshold loop; the truth column of the pickle is already propagated
        df = deepgo_eval(pred, truth, go, ia=w, ia_terms=space, thresholds=np.arange(0, 1.005, 0.01),
                         propagate_pred="max", propagate_truth=False)
        rowsd = {r["aspect"]: r for r in df.to_dicts()}
        for aspect in ("mf", "bp", "cc"):
            d = rowsd[NAMESPACE[aspect]]
            out[(name, aspect)] = {"fmax": d["fmax"], "smin": d["smin"], "aupr": d["aupr"],
                                   "fmax_threshold": d["fmax_threshold"], "n": int(d["n_proteins"])}
    return out


def main():
    got = evaluate()
    print(f"{'method':11s} {'aspect':6s} {'n':>5s}  {'fmax':>6s} {'smin':>7s} {'aupr':>6s} {'thr':>5s}   published")
    for name in ("DeepGOCNN", "DeepGOPlus"):
        for k, aspect in enumerate(("mf", "bp", "cc")):
            d, pub = got[(name, aspect)], PUBLISHED[name]
            print(f"{name:11s} {aspect:6s} {d['n']:5d}  {d['fmax']:6.3f} {d['smin']:7.3f} "
                  f"{d['aupr']:6.3f} {d['fmax_threshold']:5.2f}   "
                  f"{pub['fmax'][k]:.3f} {pub['smin'][k]:.3f} {pub['aupr'][k]:.3f}")


_NS: dict = {}


def _aspect(go, term):
    if term not in _NS:
        ns = go.namespace(term) if go.has(term) else None
        _NS[term] = {v: k for k, v in NAMESPACE.items()}.get(ns)
    return _NS[term]


if __name__ == "__main__":
    main()
