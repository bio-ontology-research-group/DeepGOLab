"""Prepare the pinned TALE release or novel TALE variants for training. Exclude test labels from GPU inputs."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import yaml
from check import HERE, QUEUE, LabelsOnly, pinned
from deepgolab.pugo_config import validate_tale_config

RECIPE = HERE.parent / "recipes/tale/ours.yaml"
ALPHABET = "ARNDCEQGHILKMFPSTWYVBOUXZ"


def prepare(root, dest, aspect, *, locked_files=False, recipe=None, verify_hparams=True):
    cfg = validate_tale_config(yaml.safe_load((recipe or RECIPE).read_text()))
    setting = cfg["aspects"][aspect]
    spec = QUEUE["tale"]
    ntrain, ntest, width = spec["counts"][aspect]
    files = {}

    def read(path, array=False):
        raw = (root / path).read_bytes() if locked_files else pinned(root, "tale", path)
        files[path] = hashlib.sha256(raw).hexdigest()
        return np.load(io.BytesIO(raw), allow_pickle=False) if array else LabelsOnly(io.BytesIO(raw)).load()

    if verify_hparams:
        for i, lam in enumerate(setting["regular_lambda"][:3], 1):
            params = read(f"trained_model/Our_model{i}_{aspect.upper()}O.hparam")
            expected = {
                k: cfg[k]
                for k in (
                    "epochs",
                    "hidden_size",
                    "num_hidden_layers",
                    "num_heads",
                    "filter_size",
                    "joint_similarity_kernel_size",
                    "joint_similarity_filter_size",
                )
            }
            expected.update(
                nb_classes=width,
                batch_size=setting["batch_size"],
                regular_lambda=lam,
                MAXLEN=cfg["length"],
                lr=cfg["learning_rate"],
                attention_dropout=cfg.get("attention_dropout", cfg["dropout"]),
                layer_postprocess_dropout=cfg.get("layer_postprocess_dropout", cfg["dropout"]),
                relu_dropout=cfg.get("relu_dropout", cfg["dropout"]),
                label_embed=cfg.get("label_embed", True),
                allow_ffn_pad=cfg.get("allow_ffn_pad", True),
                vocab_size=cfg.get("vocab_size", len(ALPHABET) + 1),
            )
            for k, v in expected.items():
                if params[k] != v:
                    raise ValueError(f"Upstream model {i} {aspect} {k}: {params[k]} vs {v}")

    base = "data/ours/"
    graph = read(base + aspect + "_go_1.pickle")
    ancestors = read(base + aspect + "_label_matrix_1_sparse.npy", True)
    edges = read(base + aspect + "_label_regular_1.npy", True)
    if sorted(g["ind"] for g in graph.values()) != list(range(width)):
        raise ValueError("Invalid TALE output label indices")
    # Match sate.py's gathered rows in file order. GO output columns use the explicit indices.
    if any(set(g["label"]) != set(row) - {width} for g, row in zip(graph.values(), ancestors, strict=True)):
        raise ValueError("Inconsistent ancestor matrix")
    terms = sorted(graph, key=lambda t: graph[t]["ind"])
    dest.mkdir(parents=True, exist_ok=True)
    inputs = dict(ancestors=ancestors, edges=edges)
    ids, sequences = {}, {}
    vocab_limit = cfg.get("vocab_size", len(ALPHABET) + 1) - 1
    active_alphabet = ALPHABET[:vocab_limit]
    lut = np.zeros(256, dtype=np.uint8)
    lut[np.frombuffer(active_alphabet.encode(), dtype=np.uint8)] = np.arange(1, len(active_alphabet) + 1)
    for fold, count in (("train", ntrain), ("test", ntest)):
        data = read(base + fold + "_seq_" + aspect)
        labels = read(base + fold + "_label_" + aspect)
        if (
            len(data) != count
            or len(labels) != count
            or any(set(d["label"]) != set(y) for d, y in zip(data, labels))
        ):
            raise ValueError("TALE sequence and label rows disagree")
        ids[fold] = [d["ac"] for d in data]
        seq = [d["seq"] for d in data]
        sequences[fold] = set(seq)
        lengths = np.array(list(map(len, seq)), dtype=np.int64)
        offsets = np.r_[0, lengths.cumsum()]
        tokens = lut[np.frombuffer("".join(seq).encode(), dtype=np.uint8)]
        if not tokens.all() or lengths.min() < 1:
            raise ValueError("Unsupported residue or empty sequence")
        inputs[fold + "_tokens"] = np.pad(tokens, (0, cfg["length"]))
        inputs[fold + "_offsets"] = offsets
        inds = np.full((count, max(map(len, labels))), width, dtype=np.int32)
        for i, y in enumerate(labels):
            inds[i, : len(y)] = y
        if fold == "train":
            inputs["labels"] = inds
        else:
            np.savez(dest / f"{aspect}-truth.npz", terms=terms, labels=inds, ids=ids[fold])
        with (dest / f"{aspect}-{fold}.fa").open("w") as f:
            for i, s in enumerate(seq):
                f.write(f">{i}\n{s}\n")
    overlap = len(sequences["train"] & sequences["test"])
    if overlap:
        raise ValueError("Identical sequences found across partitions")
    from tale_filter import eligible

    rows = eligible(inputs["train_tokens"], inputs["train_offsets"], cfg["length"])
    np.save(dest / f"{aspect}-eligible.npy", rows)
    np.savez(dest / f"{aspect}.npz", **inputs)
    info = dict(
        commit=spec["commit"],
        inputs=files,
        counts=spec["counts"][aspect],
        shared_accessions=len(set(ids["train"]) & set(ids["test"])),
        shared_sequences=overlap,
        sha256=hashlib.sha256((dest / f"{aspect}.npz").read_bytes()).hexdigest(),
    )
    (dest / f"{aspect}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(aspect, info["counts"], info["shared_accessions"], info["shared_sequences"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--aspect", choices=("mf", "cc", "bp"))
    parser.add_argument("--recipe", type=Path, help="Method or TALE recipe YAML")
    parser.add_argument(
        "--no-verify-hparams", action="store_true", help="Allow novel hyperparameter variants"
    )
    parser.add_argument("--locked-files", action="store_true", help="Use the verified extracted release")
    args = parser.parse_args()
    if args.locked_files:
        from deepgolab.bench.native import _paths, check_inputs
        from deepgolab.bench.published import definition
        from deepgolab.pretrained import digest

        spec = definition("tale-ours")
        paths = _paths(args.repo, spec["files"])
        check_inputs(spec, {str(x.relative_to(args.repo)): digest(x) for x in paths})
    for aspect in [args.aspect] if args.aspect else ("mf", "cc", "bp"):
        prepare(
            args.repo,
            args.dest,
            aspect,
            locked_files=args.locked_files,
            recipe=args.recipe,
            verify_hparams=not args.no_verify_hparams,
        )
