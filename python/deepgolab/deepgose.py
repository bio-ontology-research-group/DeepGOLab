"""Run the six DeepGO-SE networks released for each Swiss-Prot test branch."""

import hashlib
from pathlib import Path

import numpy as np

from deepgolab.datasets._convert import frame_columns
from deepgolab.types import ProteinTermMatrix, TermSpace

# Published inference script at 58bb521, not selected on this benchmark.
MEMBERS = {"mf": [0, 1, 2, 5, 6, 8], "bp": [2, 5, 6, 7, 8, 9], "cc": [1, 3, 4, 5, 6, 7]}
TEST_SIZE = {"mf": 2845, "bp": 3275, "cc": 4221}


def inference_weights(state, n_terms):
    """Retain the supervised terms and the final hasFunction relation."""
    weights = dict(state)
    for key in ("go_embed.weight", "go_rad.weight"):
        weights[key] = weights[key][:n_terms]
    weights["rel_embed.weight"] = weights["rel_embed.weight"][-1:]
    return weights


def fingerprint(state, n_terms):
    """Identify the inference tensors, independently of serialization and unused GO rows."""
    digest = hashlib.sha256()
    for key, tensor in sorted(inference_weights(state, n_terms).items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(f"{key} {array.shape} {array.dtype}\n".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_network(state, terms, dim=2560):
    """Import supervised columns and the final (hasFunction) relation for inference."""
    from deepgolab.nn.el import ELEmbeddingScorer
    from deepgolab.nn.encoders import MLPEncoder

    encoder = MLPEncoder([dim], hidden=dim)
    encoder.load_state_dict(
        {k.replace(".layer_norm.", ".norm."): v for k, v in state.items() if k.startswith("net.")}
    )
    head = ELEmbeddingScorer(dim, terms)
    weights = inference_weights(state, len(terms))
    head.load_state_dict({k: v for k, v in weights.items() if not k.startswith("net.")})
    return encoder.eval(), head.eval()


def propagate(scores, edges):
    """Max propagation within the training vocabulary, preserving low scores for AUC."""
    result = scores.copy()
    for child, parents in edges:
        result[:, parents] = np.maximum(result[:, parents], scores[:, child, None])
    return result


def evaluate(pred, truth, go, parts):
    from scipy.stats import rankdata

    from deepgolab._recipe.weights import deepgo_information_content
    from deepgolab.metrics import deepgo_eval

    # Rank scores before sparsification. Average over terms with both classes.
    y = truth.select_terms(pred.terms, missing="empty").matrix.tocsc()
    x = pred.matrix.tocsc()
    aucs = []
    n = x.shape[0]
    for j, count in enumerate(np.diff(y.indptr)):
        if 0 < count < n:
            ranks = rankdata(x[:, j].toarray().ravel())
            hits = y.indices[y.indptr[j] : y.indptr[j + 1]]
            aucs.append((ranks[hits].sum() - count * (count + 1) / 2) / (count * (n - count)))
    space = TermSpace(go.release_id, sorted({t for m in parts for t in m.terms.terms}))
    ic, _ = deepgo_information_content(go, parts, space)
    pred.matrix.data[pred.matrix.data < 0.01] = 0
    pred.matrix.eliminate_zeros()
    metrics = deepgo_eval(
        pred,
        truth,
        go,
        ia=ic,
        ia_terms=space.terms,
        propagate_pred=False,
        propagate_truth=False,
        dense_zero=True,
    ).row(0, named=True)
    return {k: metrics[k] for k in ("fmax", "smin", "aupr")} | {"auc": float(np.mean(aucs))}


def replay(root: Path, aspect, members, targets, fingerprints):
    import torch

    from deepgolab.datasets import Dataset
    from deepgolab.datasets.deepgozero import ESM2_VIEW
    from deepgolab.recipe import DEEPGO_RELATIONS

    if members != MEMBERS[aspect]:
        raise ValueError("Expected the six published DeepGO-SE members in release order")
    ds = Dataset.load(root / "dataset")
    go = ds.ontology(DEEPGO_RELATIONS)
    folder = root / "data" / aspect
    terms = ds.term_space[aspect]
    if ds.name != "deepgo_se" or terms.terms.tolist() != frame_columns(folder / "terms.pkl")["gos"]:
        raise ValueError("Wrong dataset or GO column order")
    split = ds.splits["nohit_" + aspect]
    test = split.ids("test")
    if len(test) != TEST_SIZE[aspect] or len(set(test)) != len(test):
        raise ValueError("Expected the Swiss-Prot test roster")
    features = torch.from_numpy(ds.proteins.views[ESM2_VIEW].get(test))
    if features.shape != (len(test), 2560) or not torch.isfinite(features).all():
        raise ValueError("Unexpected ESM2 inputs")
    indices = terms.index()
    edges = []
    for term, i in indices.items():
        ancestors = [indices[t] for t in go.ancestors(term) if t in indices and t != term]
        if ancestors:
            edges.append((i, ancestors))
    combined = np.zeros((len(test), len(terms)), np.float32)
    with torch.inference_mode():
        for member in members:
            path = folder / f"deepgozero_esm_plus_{member}.th"
            state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            if fingerprint(state, len(terms)) != fingerprints[str(member)]:
                hint = " Use the corrected deepgo2-cc-models.tar.gz." if aspect == "cc" else ""
                raise ValueError(f"Unexpected DeepGO-SE weights for {aspect} member {member}.{hint}")
            encoder, head = load_network(state, terms)
            probs = torch.cat([head(encoder(batch)).sigmoid() for batch in features.split(32)]).numpy()
            if not np.isfinite(probs).all():
                raise ValueError("Nonfinite model predictions")
            combined += propagate(probs, edges)
            print(aspect, member, "evaluated", len(test), flush=True)
            del encoder, head, state, probs
    combined /= len(members)
    ids = set(split.proteins)
    parts = [m.select_proteins(sorted(ids.intersection(m.proteins))) for m in ds.labels_propagated.values()]
    truth = ds.labels_propagated[aspect].select_proteins(test)
    scores = evaluate(ProteinTermMatrix(test, terms, combined), truth, go, parts)
    return dict(members=members, proteins=len(test), terms=len(terms), scores=scores, published=targets)
