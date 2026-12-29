"""Build inference-only SafeTensors from the DeepGO Lab retraining runs, then verify reloaded scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from check import LabelsOnly
from deepgolab.datasets import Dataset
from deepgolab.pretrained import ALPHABET, ASPECTS, _encode, _load, digest
from deepgolab.recipe import DEEPGO_RELATIONS
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parents[1]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def tale(args, branch):
    cfg = yaml.safe_load((HERE / "recipes/tale/ours.yaml").read_text())
    data = args.tale_data / f"{branch}.npz"
    info = json.loads(data.with_suffix(".json").read_text())
    check(digest(data) == info["sha256"], "TALE data hash mismatch")
    graph_path = f"data/ours/{branch}_go_1.pickle"
    graph = args.tale_repo / graph_path
    check(digest(graph) == info["inputs"][graph_path], "TALE ontology hash mismatch")
    with graph.open("rb") as f:
        labels = LabelsOnly(f).load()
    terms = sorted(labels, key=lambda t: labels[t]["ind"])
    train, count, width = info["counts"]
    check(len(terms) == width, "TALE term count mismatch")
    tokens, refs, tensors = [], [], {}
    with np.load(data) as arrays:
        positions = arrays["test_offsets"]
        encoded = arrays["test_tokens"]
        indices = np.linspace(0, count - 1, 8, dtype=int)
        for i in indices:
            row = encoded[positions[i] : positions[i + 1]]
            check(row.min() > 0, "Unexpected padding in sequence")
            tokens.append((str(i), "".join(ALPHABET[x - 1] for x in row)))
    for member in (1, 2, 3):
        run = args.tale_runs / f"{branch}-{member}"
        saved = torch.load(run / "latest.pt", weights_only=True, map_location="cpu")
        expected = dict(recipe=cfg, data=info, seed=cfg["seed"] + member - 1, member=member, aspect=branch)
        check(saved["provenance"] == expected == json.loads((run / "run.json").read_text()), "Wrong TALE run")
        steps = train // cfg["aspects"][branch]["batch_size"]
        check(saved["next_step"] == steps * cfg["epochs"], "Incomplete TALE fit")
        tensors.update({f"{member}.{key}": t for key, t in saved["model"].items()})
        refs.append(np.load(run / "test.npy", mmap_mode="r")[indices])
    metrics = json.loads((HERE / "reports/retrained-equation-606236.json").read_text())[branch]["TALE"]
    scores = {m.split(".")[1]: [v["published"], v["obtained"]] for m, v in metrics.items()}
    return dict(terms=terms, config=cfg), tensors, tokens, refs, scores


def deepgozero(args, branch):
    run = args.zero_runs / f"zero-{branch}"
    data = args.zero_data / f"zero-{branch}.npz"
    saved = torch.load(run / "progress.pt", weights_only=True, mmap=True, map_location="cpu")
    result = json.loads((run / "result.json").read_text())
    check(saved["digest"] == result["digest"] == digest(data), "DeepGOZero data hash mismatch")
    best = saved["best"]["batch"]
    report = json.loads((HERE / f"reports/zero-{branch}.json").read_text())["batch"]
    check(
        best["epoch"] == report["epoch"] == result["best"]["batch"]["epoch"]
        and best["loss"] == result["best"]["batch"]["loss"],
        "Wrong validation checkpoint",
    )
    with np.load(data) as arrays:
        meta = json.loads(str(arrays["meta"]))
        terms = arrays["terms"].tolist()
        check(meta["aspect"] == branch and meta["predictor"] == "deepgozero", "Wrong DeepGOZero run")
        check(args.dataset.name == meta["dataset"], "Expected the original cached dataset")
        ds = Dataset.load(args.dataset)
        go = ds.ontology(DEEPGO_RELATIONS)
        check(
            terms == [t for t in ds.term_space[branch].terms if go.resolve(t) == t], "Inconsistent GO columns"
        )
        view = ds.proteins.views["domains"]
        domains = view.vocab.tolist()
        ids = arrays["test"]
        rows = view.get(ids)
        check(len(domains) == 26406 and len(set(domains)) == len(domains), "Invalid domain vocabulary")
        r, c = arrays["test_x_r"], arrays["test_x_c"]
        check(rows.nnz == len(r) and (rows[r, c] == 1).all(), "Inconsistent input columns")
        indices = np.flatnonzero(rows.getnnz(axis=1))
        indices = indices[np.linspace(0, len(indices) - 1, 32, dtype=int)]
        inputs = [(ids[i], set(view.vocab[rows[i].indices])) for i in indices]
    state = best["state"]
    for key in ("scorer.go_embed.weight", "scorer.go_rad.weight"):
        state[key] = state[key][: len(terms)]
    state["scorer.rel_embed.weight"] = state["scorer.rel_embed.weight"][-1:]
    refs = [np.load(run / f"test-{best['epoch']}.npy", mmap_mode="r")[indices]]
    # The original BP report used preprint targets. The current recipe pins journal Table 8.
    targets = yaml.safe_load((HERE / "recipes/deepgozero_swissprot.yaml").read_text())["targets"]
    expected = {
        t["column"]: t["value"] for t in targets if t["aspect"] == branch and t["predictor"] == "deepgozero"
    }
    check(expected.keys() == report["scores"].keys(), "Missing DeepGOZero scores")
    scores = {k: [expected[k], v["value"]] for k, v in report["scores"].items()}
    return (
        dict(terms=terms, ontology=meta["ontology"], domains=domains, epoch=best["epoch"]),
        state,
        inputs,
        refs,
        scores,
    )


@torch.inference_mode()
def export(args, name, branch):
    meta, state, records, refs, scores = {"tale": tale, "deepgozero": deepgozero}[name](args, branch)
    meta.update(model=name, aspect=branch, format=1)
    path = args.out / f"{name}-{branch}.safetensors"
    partial = path.with_suffix(".partial")
    tensors = {k: v.contiguous() for k, v in state.items()}
    save_file(
        tensors, partial, metadata={"deepgolab": json.dumps(meta, sort_keys=True, separators=(",", ":"))}
    )
    loaded, nets = _load(partial, name, branch)
    x = _encode(loaded, records)
    errors = []
    for net, ref in zip(nets, refs, strict=True):
        got = torch.cat([net(batch).sigmoid() for batch in x.split(2)]).numpy()
        check(np.isfinite(got).all() and np.isfinite(ref).all(), "Nonfinite scores")
        errors.append(float(np.max(np.abs(got - ref))))
    check(max(errors) < 1e-4, f"{name} {branch} discrepancy {errors}")
    row = dict(
        sha256=digest(partial),
        bytes=partial.stat().st_size,
        terms=len(meta["terms"]),
        scores=scores,
        checked_proteins=len(records),
        max_errors=errors,
    )
    partial.replace(path)
    print(name, branch, row["bytes"], errors, flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("tale_data", "tale_runs", "tale_repo", "zero_data", "zero_runs", "dataset", "out"):
        p.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = {}
    for name, title, inputs, study in (
        ("tale", "TALE", "FASTA", "TALE data/ours, journal Table 3"),
        ("deepgozero", "DeepGOZero", "InterPro TSV", "Swiss-Prot, journal Tables 3–5 and 8"),
    ):
        branches = {a: export(args, name, a) for a in ASPECTS}
        catalog[name] = dict(
            title=title, inputs=inputs, benchmark=study, release="models-v1", branches=branches
        )
    (args.out / "model_catalog.json").write_text(json.dumps(catalog, indent=2) + "\n")
