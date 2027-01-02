"""SeqVec k=1 evaluation against the CAFA3 benchmark, with exact ties."""

import argparse
import io
import json
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from deepgolab.pretrained import digest

HASHES = {
    "gop.zip": "bef11a5f0059b6e0e3d5dbf499ae021bb3e637b9b882be83dc802da22cfe7133",
    "seqvec_goa_2017.100.h5": "0a73eaf7b7caa13475c5d59cf7ae49099ff08d5846804e4e9ac70c7049872798",
    "benchmark20171115.tar": "d41dd38436461f4aa8072fca0e3c7476f36475e68cf1dc2555e78ccbdb15d70c",
}


def vectors(h):
    ids = []
    x = np.empty((len(h), 1024), dtype=np.float32)
    for i in range(len(h)):
        v = h[str(i)]
        ids.append(v.attrs["original_id"])
        x[i] = v[()]
    if not np.isfinite(x).all() or len(set(ids)) != len(ids):
        raise ValueError("Invalid SeqVec inputs")
    return np.array(ids), x


def prepare(root):
    for name, sha in HASHES.items():
        if digest(root / name) != sha:
            raise ValueError(name)
    with (
        zipfile.ZipFile(root / "gop.zip") as z,
        h5py.File(io.BytesIO(z.read("goPredSim-master/data/target_embeddings/seqvec_cafa3_targets.h5"))) as f,
    ):
        ids, x = vectors(f)
    with h5py.File(root / "seqvec_goa_2017.100.h5") as h:
        train, bank = vectors(h)
    # A nearest-neighbour search needs no annotations. Retain every reference
    # tied for first in at least one query to avoid a dense 304k by GO matrix.
    minimum = np.full(len(ids), np.inf)
    winners = [[] for _ in ids]
    q = x.astype(float)
    for start in range(0, len(bank), 4096):
        block = bank[start : start + 4096].astype(float)
        d = np.sum(q * q, axis=1)[:, None] + np.sum(block * block, axis=1) - 2 * (q @ block.T)
        for i in np.flatnonzero(d.min(1) <= minimum):
            value = d[i].min()
            if value < minimum[i]:
                winners[i] = []
                minimum[i] = value
            winners[i].extend(start + np.flatnonzero(d[i] == value))
    near = sorted({idx for w in winners for idx in w})
    np.savez(
        root / "neighbors.npz",
        train_ids=train[near],
        train_x=bank[near],
        test_ids=ids,
        test_x=x,
        reference=len(train),
        squared_distance=minimum,
    )


PUBLISHED = {
    "mf": ("molecular_function", "GO:0003674", 0.50, 0.03),
    "bp": ("biological_process", "GO:0008150", 0.37, 0.02),
    "cc": ("cellular_component", "GO:0005575", 0.57, 0.02),
}


def evaluate(root, recipe=None):
    from tempfile import TemporaryDirectory

    from deepgolab.gopredsim import GoPredSimPredictor
    from deepgolab.ontology import Ontology
    from deepgolab.paper_profiles import parameters

    cfg = parameters("gopredsim", recipe)
    if (
        cfg["k"] != 1
        or cfg["mode"] != "num"
        or cfg["metric"] != "euclidean"
        or cfg["filter_unannotated_train"]
    ):
        raise ValueError("This reduced search supports only the CAFA3 one-neighbor configuration")

    for name in ("gop.zip", "benchmark20171115.tar"):
        if digest(root / name) != HASHES[name]:
            raise ValueError(name)
    with np.load(root / "neighbors.npz") as data:
        train, x, queries, q, d2, reference = (
            data[k] for k in ("train_ids", "train_x", "test_ids", "test_x", "squared_distance", "reference")
        )
    if int(reference) != 303975 or len(queries) != 3328 or len(train) != 2876:
        raise ValueError("Wrong search cache, regenerate with --prepare")
    ann = {}
    keep = set(train)
    with zipfile.ZipFile(root / "gop.zip") as z, TemporaryDirectory() as tmp:
        path = Path(tmp) / "go.obo"
        path.write_bytes(z.read("goPredSim-master/data/GO/go_cafa3.obo"))
        ont = Ontology.load(path)
        for line in (
            z.read("goPredSim-master/data/goa_annotations/goa_annotations_2017.txt").decode().splitlines()
        ):
            p, terms = line.split("\t")
            if p in keep:
                ann[p] = terms.split(",")
    if keep - set(ann):
        raise ValueError(f"{len(keep - set(ann))} missing references")

    def propagate(terms):
        labels = set()
        for term in terms:
            t = ont.resolve(term)
            if t:
                labels.update(ont.ancestors(t))
        return labels

    labels = [propagate(ann[p]) for p in train]
    result = dict(reference=int(reference), queries=len(q), neighbors=len(train), scores={})
    lookup = {p: i for i, p in enumerate(queries)}
    with tarfile.open(root / "benchmark20171115.tar") as tar:

        def read(name):
            return tar.extractfile("benchmark20171115/" + name + ".txt").read().decode().splitlines()

        for a, (ns, r, paper, margin) in PUBLISHED.items():
            targets = read(f"lists/{a}o_all_type1")
            truth = defaultdict(set)
            for line in read(f"groundtruth/leafonly_{a.upper()}O"):
                p, t = line.split()
                truth[p].add(t)
            vocab = {t for t in set.union(*labels) if t != r and ont.namespace(t) == ns}
            terms = {t: i for i, t in enumerate(sorted(vocab))}
            y = np.zeros((len(x), len(terms)), dtype=np.uint8)
            for i, b in enumerate(labels):
                for t in b.intersection(vocab):
                    y[i, terms[t]] = 1
            model = GoPredSimPredictor(
                **{k: v for k, v in cfg.items() if k not in {"k_candidates", "evaluate_only"}}
            )
            model.fit(train, x, y)
            pred = model.predict(q, queries)
            np.testing.assert_allclose(pred.nearest_distances**2, d2, atol=1e-6)
            thresholds = np.arange(1, 101) / 100
            precision, called, recall = np.zeros((3, len(thresholds)))
            skipped = 0
            for p in targets:
                true = {t for t in propagate(truth[p]) if t != r and ont.namespace(t) == ns}
                if not true:
                    skipped += 1
                    continue
                scores = pred.scores[lookup[p]].astype(float).round(2)
                n = np.searchsorted(np.sort(scores), thresholds, side="left")
                count = len(scores) - n
                hits = scores[[terms[t] for t in true.intersection(vocab)]]
                tp = len(hits) - np.searchsorted(np.sort(hits), thresholds, side="left")
                called += count > 0
                precision += tp / np.maximum(count, 1)
                recall += tp / len(true)
            precision /= np.maximum(called, 1)
            recall /= len(targets) - skipped
            f = 2 * precision * recall / np.maximum(precision + recall, 1e-20)
            best = f.argmax()
            result["scores"][a] = dict(
                rows=len(targets) - skipped,
                no_resolved_truth=skipped,
                covered=int(called[0]),
                threshold=thresholds[best],
                precision=precision[best],
                recall=recall[best],
                fmax=f[best],
                published=paper,
                interval_half_width=margin,
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--recipe", type=Path)
    args = p.parse_args()
    if args.prepare:
        prepare(args.root)
    print(json.dumps(evaluate(args.root, args.recipe), indent=2, allow_nan=False))
