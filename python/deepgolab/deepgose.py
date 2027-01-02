"""DeepGO-SE training, validation selection, ensemble inference and journal evaluation."""

import hashlib
import json

import numpy as np
import yaml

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


def load_network(state, terms, dim=2560, *, model=None):
    """Import supervised columns and the final (hasFunction) relation for inference."""
    from deepgolab.nn.el import ELEmbeddingScorer
    from deepgolab.nn.encoders import MLPEncoder

    if model is None:
        encoder, head = MLPEncoder([dim], hidden=dim), ELEmbeddingScorer(dim, terms)
    else:
        net = model._build_net(terms)
        encoder, head = net.encoder, net.scorer
    encoder.load_state_dict(
        {k.replace(".layer_norm.", ".norm."): v for k, v in state.items() if k.startswith("net.")}
    )
    weights = inference_weights(state, len(terms))
    head.load_state_dict({k: v for k, v in weights.items() if not k.startswith("net.")})
    return encoder.eval(), head.eval()


def propagate(scores, edges):
    """Max propagation within the training vocabulary, preserving low scores for AUC."""
    result = scores.copy()
    for child, parents in edges:
        result[:, parents] = np.maximum(result[:, parents], scores[:, child, None])
    return result


def evaluate(pred, truth, go, parts, floor=0.01):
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
    pred.matrix.data[pred.matrix.data < floor] = 0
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


def load_data(root, aspect, cfg, released=False):
    from deepgolab.datasets import Dataset

    folder = root / "dataset"
    if (folder / "manifest.json").exists():
        from .bench.builder import verify

        manifest = verify(folder)
        if manifest["kind"] != "published" or manifest["report"]["splits"].get(aspect) != cfg.split.format(
            aspect=aspect
        ):
            raise ValueError("Expected the frozen DeepGO-SE dataset and split")
        folder = folder / "start"
    ds = Dataset.load(folder)
    terms = ds.term_space[aspect]
    if ds.name != cfg.name or terms.ontology != cfg.ontology:
        raise ValueError("Wrong dataset or ontology version")
    split = ds.splits[cfg.split.format(aspect=aspect)]
    folds = [list(split.ids(k)) for k in (cfg.train, cfg.validation, cfg.test)]
    ids = [str(x) for fold in folds for x in fold]
    if not all(folds) or len(set(ids)) != len(ids):
        raise ValueError("Empty, duplicate or overlapping train/validation/test proteins")
    if released:
        if terms.terms.tolist() != frame_columns(root / "data" / aspect / "terms.pkl")["gos"]:
            raise ValueError("Wrong GO column order")
        if len(folds[-1]) != TEST_SIZE[aspect]:
            raise ValueError("Expected the Swiss-Prot test roster")
    return ds, terms, folds


def execute(spec, action, root, dest, aspect, source, *, released=False, member=None):
    import torch

    from deepgolab.nn import ensemble
    from deepgolab.nn.predictor import Net

    data, cfg, scoring = spec.dataset, spec.ensemble, spec.evaluation
    ds, terms, (train, valid, test) = load_data(root, aspect, data, released)
    labels = ds.labels_propagated if data.labels == "propagated" else ds.labels
    seeds = dict(enumerate(cfg.seeds, 1))
    common = dict(
        data=data.model_dump(),
        network=spec.network.model_dump(),
        aspect=aspect,
        train=train,
        valid=valid,
        terms=terms.terms.tolist(),
    )
    for filename in ("manifest.json", "dataset.json"):
        path = root / "dataset" / filename
        if path.is_file():
            common["dataset_sha256"] = ensemble.checksum(path)
            break
    identity = {i: ensemble.digest(dict(common, seed=s)) for i, s in seeds.items()}
    run_id = ensemble.digest(dict(identity=identity, ensemble=cfg.model_dump(), test=test))
    folders = {i: dest / f"member-{i}" for i in seeds}

    def model(i):
        return ensemble.predictor(spec.network, root, seeds[i], inference_only=released)

    if action == "prepare":
        from deepgolab.registry import build

        example = model(1)
        net = example._build_net(terms).eval()
        build("loss", example.loss_spec)
        with torch.inference_mode():
            sample = torch.as_tensor(example._view(ds.proteins).get(train[:2]), dtype=torch.float32)
            y = net(sample)
            if y.shape != (len(sample), len(terms)) or not torch.isfinite(y).all():
                raise ValueError("Invalid training feature or output shape")
        ax = getattr(net.scorer, "axioms", None)
        return dict(
            train=len(train),
            validation=len(valid),
            test=len(test),
            terms=len(terms),
            parameters=sum(w.numel() for w in net.parameters()),
            axioms=ax.counts() if ax else None,
        )
    if action == "train":

        def fold(ids):
            return ds.proteins.subset(ids), labels[aspect].select_proteins(ids).select_terms(
                terms, missing="empty"
            )

        inputs = (*fold(train), *fold(valid))
        return {
            i: ensemble.train_member(model(i), folders[i], identity[i], *inputs)
            for i in ([member] if member is not None else seeds)
        }

    go = ds.ontology(tuple(data.relations))
    path = dest / "predictions.npz"
    if released or action == "predict":
        if released:
            chosen = spec.members[aspect]
            fingerprints = json.loads((source / "benchmarks/deepgose-weights.json").read_text())[aspect]
            if spec.network.scorer["name"] != "el_embedding" or spec.network.encoder["name"] != "mlp":
                raise ValueError("Released weights need the original MLP and EL scorer")
        else:
            fits = {i: ensemble.read_fit(folders[i], key) for i, key in identity.items()}
            chosen = ensemble.select(fits, cfg.keep)
        indices = terms.index()
        edges = []
        for term, i in indices.items():
            ancestors = [indices[t] for t in go.ancestors(term) if t in indices and t != term]
            if ancestors:
                edges.append((i, ancestors))
        features = torch.as_tensor(model(1)._view(ds.proteins).get(test), dtype=torch.float32)
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite input features")

        def predictions():
            for i in chosen:
                if released:
                    weight = root / "data" / aspect / f"deepgozero_esm_plus_{i}.th"
                    state = torch.load(weight, weights_only=True, map_location="cpu", mmap=True)
                    if fingerprint(state, len(terms)) != fingerprints[str(i)]:
                        hint = " Use the corrected deepgo2-cc-models.tar.gz." if aspect == "cc" else ""
                        raise ValueError(f"Unexpected DeepGO-SE weights for {aspect} member {i}.{hint}")
                    net = Net(*load_network(state, terms, model=model(1))).eval()
                    del state
                else:
                    net = ensemble.restore(model(i), terms, folders[i])
                probs = ensemble.probabilities(net, features, scoring.batch_size)
                del net
                yield propagate(probs, edges) if cfg.propagation == "max_per_member" else probs

        combined = ensemble.combine(predictions(), cfg.combine)
        if cfg.propagation == "max_after_combination":
            combined = propagate(combined, edges)
        if not released:
            pending = dest / "predictions.partial.npz"
            np.savez(
                pending,
                proteins=np.asarray(test, dtype=str),
                terms=terms.terms.astype(str),
                scores=combined,
                run_id=run_id,
                members=chosen,
                weights=[fits[i]["weights"] for i in chosen],
            )
            pending.replace(path)
            return dict(members=chosen, validation_loss={i: fits[i]["validation_loss"] for i in seeds})
    else:
        with np.load(path) as z:
            if (
                str(z["run_id"]) != run_id
                or z["proteins"].tolist() != test
                or z["terms"].tolist() != terms.terms.tolist()
            ):
                raise ValueError("Wrong prediction recipe, test roster or GO columns")
            chosen = z["members"].tolist()
            combined = z["scores"]
            for i, sha in zip(chosen, z["weights"], strict=True):
                if (folders[i] / "fit.json").exists() and ensemble.read_fit(folders[i], identity[i])[
                    "weights"
                ] != sha:
                    raise ValueError("Prediction weights changed")
    if combined.shape != (len(test), len(terms)) or not np.isfinite(combined).all():
        raise ValueError("Invalid ensemble predictions")
    ids = set(train + valid + test)
    parts = [m.select_proteins(sorted(ids.intersection(m.proteins))) for m in labels.values()]
    truth = labels[aspect].select_proteins(test)
    metrics = evaluate(ProteinTermMatrix(test, terms, combined), truth, go, parts, scoring.score_floor)
    targets = yaml.safe_load((source / "benchmarks/deepgose-journal.yaml").read_text())[aspect]
    return dict(
        members=chosen,
        proteins=len(test),
        terms=len(terms),
        scores={k: metrics[k] for k in scoring.metrics},
        published=targets,
    )
