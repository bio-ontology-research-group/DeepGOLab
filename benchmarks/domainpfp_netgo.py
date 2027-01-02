"""Domain-PFP Table 1 on the authors' version of NetGO, not the NetGO 2019 split."""

import argparse
import io
import json
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from deepgolab.datasets._unpickle import Unpickler
from deepgolab.pretrained import digest

ARCHIVE = "dc1167fb3d728f430908145bf7fe7f0fd098b280aacb95c892e28ea91a716295"
PAPER = {
    "domain": [0.675, 0.410, 0.675, 0.676, 0.344, 0.697, 5.259, 25.838, 9.709],
    "domain_blast": [0.674, 0.434, 0.681, 0.693, 0.367, 0.717, 5.188, 25.110, 9.239],
    "domain_ppi": [0.666, 0.435, 0.673, 0.689, 0.379, 0.675, 5.404, 25.002, 9.350],
    "domain_blast_ppi": [0.685, 0.452, 0.686, 0.718, 0.393, 0.687, 5.146, 24.292, 9.084],
}
ASPECTS = {
    "mf": ("molecular_function", "GO:0003674"),
    "bp": ("biological_process", "GO:0008150"),
    "cc": ("cellular_component", "GO:0005575"),
}


def graph(data):
    # The upstream evaluator treats all relationship types as parent links.
    parents = {}
    ns = {}
    for block in data.decode().split("[Term]\n")[1:]:
        fields = block.split("\n\n")[0].splitlines()
        if "is_obsolete: true" in fields:
            continue
        name = fields[0].split()[1]
        links = [x.split()[1] for x in fields if x.startswith("is_a: ")]
        links.extend(x.split()[2] for x in fields if x.startswith("relationship: "))
        for t in [name] + [x.split()[1] for x in fields if x.startswith("alt_id: ")]:
            ns[t] = next(x.split()[1] for x in fields if x.startswith("namespace: "))
            parents[t] = links
    return parents, ns


def measure(rows, terms, valid, ic):
    # Accumulate each protein's curve at 101 cutoffs, including the zero-score bin.
    t = np.arange(101) / 100
    bins = np.zeros((5, 101))
    index = {term: i for i, term in enumerate(terms) if term in valid}
    cols = np.array(list(index.values()))
    weights = np.array([ic.get(term, 0) for term in index])
    n = 0

    def cumul(k, w=None):
        return np.cumsum(np.bincount(k, weights=w, minlength=101)[::-1])[::-1]

    for labels, scores in rows:
        y = valid.intersection(labels)
        if not y:
            continue
        if len(scores) != len(terms) or not np.isfinite(scores).all():
            raise ValueError("Invalid scores")
        k = np.searchsorted(t, np.asarray(scores)[cols], side="right") - 1
        hit = np.array([s in y for s in index])
        count = cumul(k)
        tp = cumul(k[hit])
        correct_ic = cumul(k[hit], weights[hit])
        bins[0] += tp / np.maximum(1, count)
        bins[1] += count > 0
        bins[2] += tp / len(y)
        bins[3] += sum(ic.get(s, 0) for s in y) - correct_ic
        bins[4] += cumul(k, weights) - correct_ic
        n += 1
    if n == 0:
        raise ValueError("No benchmark rows")
    p = bins[0] / np.maximum(bins[1], 1)
    r = bins[2] / n
    f = 2 * p * r / np.maximum(p + r, 1e-20)
    order = np.argsort(r)
    area = np.sum(np.diff(r[order]) * (p[order][1:] + p[order][:-1]) / 2)
    return n, [float(f.max()), float(area), float(np.hypot(*bins[3:]).min() / n)]


WEIGHTS = {
    "mf": "6ae366d8c93a44ace87dea4251d2e8bdb503d65efacda3e272f937899d9e06f1",
    "bp": "c0b42e8f61266121238e98ecb20db084cdd21ccb13449a81c6e75aa5fa4b8738",
    "cc": "7b516aa0813476794f7275896602b8f9afc3460ded4ffe432178f888a219a733",
}


def export_hits(directory, aspect, train, test):
    """Convert the two source splits to a label-free file accepted by the recipe."""
    from deepgolab.domainpfp import load_domain_hits

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"domainpfp-netgo-{aspect}-interpro.npz"
    if train.keys() & test.keys():
        raise ValueError("Train/test overlap")
    hits = {p: sorted(ds) for p, ds in (train | test).items()}
    proteins, domains = zip(*((p, d) for p in sorted(hits) for d in hits[p] or ["-"]))
    np.savez_compressed(path, proteins=proteins, domains=domains)
    restored = load_domain_hits(path)
    if restored != hits:
        raise ValueError("InterPro round trip failed")
    meta = dict(
        schema="deepgolab.domainpfp.hits.v1",
        file=path.name,
        sha256=digest(path),
        bytes=path.stat().st_size,
        source="https://kiharalab.org/domainpfp/data.zip",
        source_sha256=ARCHIVE,
        aspect=aspect,
        proteins=len(hits),
        memberships=sum(map(len, hits.values())),
        empty=sum(not v for v in hits.values()),
    )
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return {p: restored[p] for p in train}, {p: restored[p] for p in test}


def predict(z, root, a, terms, queries, export, recipe=None):
    from deepgolab.paper_profiles import parameters

    params = parameters("domainpfp",recipe)
    import scipy.sparse as sp
    import torch
    from deepgolab.domainpfp import (
        DomainEmbeddingTable,
        WeightedDomainKNN,
        compute_protein_embeddings_from_domains,
    )

    path = root / f"netgo_{a}"
    if digest(path) != WEIGHTS[a]:
        raise ValueError("Wrong weights")
    w = torch.load(path, map_location="cpu", weights_only=True)["embedding_domain.weight"].numpy()

    def load(name):
        return Unpickler(io.BytesIO(z.read("data/processed/" + name + ".p"))).load()

    mapper = load("domain_mapper_netgo_" + a)
    if sorted(mapper.values()) != list(range(len(w))):
        raise ValueError("Invalid domain order")
    table = DomainEmbeddingTable.create(sorted(mapper, key=mapper.get), w.astype(float))
    train = load(f"all_protein_domains_netgo_{a}_train")
    test = load(f"all_protein_domains_netgo_{a}_test")
    if export:
        train, test = export_hits(export, a, train, test)
    labels = load(f"all_protein_go_netgo_{a}_train")
    ids = sorted(p for p in train if train[p] and p in labels)
    if set(ids).intersection(queries) or set(queries) != set(test):
        raise ValueError("Unexpected test split")

    def embed(ids, hits):
        return compute_protein_embeddings_from_domains(ids, {p: sorted(d) for p, d in hits.items()}, table,deduplicate_domains=params["deduplicate_domains"],rounding_decimals=params["rounding_decimals"])[0]

    col = {t: i for i, t in enumerate(terms)}
    indices = [(i, col[t]) for i, p in enumerate(ids) for t in set(labels[p]) if t in col]
    y = sp.csr_matrix((np.ones(len(indices)), tuple(zip(*indices))), shape=(len(ids), len(terms)))
    # Upstream indexes distance[k] in a zero-based sorted array, retaining ties.
    k = params["k_neighbors"] or params["k_neighbors_by_aspect"][a]
    model = WeightedDomainKNN(
        k_neighbors=k,
        tie_policy=params["tie_policy"],
        batch_size=params["batch_size"],
        weighting=params["knn_weighting"],
        zero_distance_weight=params["zero_distance_weight"],
    )
    model.fit(ids, embed(ids, train), y, terms)
    return np.round(model.predict_scores(embed(queries, test)).astype(float), 6)


def report(data, weights=None, export=None, recipe=None):
    if digest(data) != ARCHIVE:
        raise ValueError("Unexpected Domain-PFP data.zip")
    result = {}
    with ZipFile(data) as z:
        parents, ns = graph(z.read("data/netgo_benchmark/go.obo"))
        for i, (a, (namespace, root)) in enumerate(ASPECTS.items()):

            def read(name):
                return Unpickler(io.BytesIO(z.read(f"data/netgo_benchmark/{a}/{name}.pkl"))).load()

            vocab = {t for t in ns if ns[t] == namespace} - {root}
            terms = list(read("terms").gos)
            counts = Counter()
            for split in ("train", "valid"):
                for y in read(split + "_data").prop_annotations:
                    counts.update(set(y))
            for model, values in PAPER.items():
                if weights and model != "domain":
                    continue
                df = read("test_data" if weights else "predictions_" + model)
                freq = counts.copy()
                for y in df.prop_annotations:
                    freq.update(set(y))
                ic = {
                    t: math.log2(min((freq[p] for p in parents.get(t, ()) if p in ns), default=c) / c)
                    for t, c in freq.items()
                }
                scores = predict(z, weights, a, terms, list(df.proteins), export,recipe) if weights else df.preds
                n, obtained = measure(zip(df.prop_annotations, scores, strict=True), terms, vocab, ic)
                target = values[i::3]
                result[f"{model}_{a}"] = dict(
                    rows=n,
                    metrics={
                        m: dict(published=v, value=x, match=round(x, 3) == v)
                        for m, x, v in zip(("fmax", "aupr", "smin"), obtained, target, strict=True)
                    },
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--from-weights", type=Path)
    parser.add_argument("--export-features", type=Path)
    parser.add_argument("--recipe",type=Path)
    args = parser.parse_args()
    if args.export_features and not args.from_weights:
        parser.error("Export requires --from-weights")
    print(
        json.dumps(report(args.archive, args.from_weights, args.export_features, args.recipe), indent=2, allow_nan=False)
    )
