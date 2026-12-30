"""One partition of labelled, historical proteins, shared by every rotation."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .. import splits
from ..registry import resolve
from ..types import Split
from .partition import IdentitySpec, StructureSpec, _partition_identity, _partition_structure


def partition(source, labels, cfg, base, work, out):
    seq = {p: s for p, s in source["sequences"].items() if labels.get(p)}
    ids = list(seq)
    k = cfg.get("folds")
    held = cfg.get("holdout", 0)
    if len(ids) < (k or 2) + bool(held):
        raise ValueError("Too few labelled proteins for the requested folds")
    names = ["train", "test"] + [f"group{i}" for i in range(3, (k or 2) + 1)]
    val = cfg["valid"] or (1 - cfg["train"] if cfg["train"] else 0.1)
    fractions = {
        n: (1 - held) * w for n, w in zip(names, ([1 / k] * k if k else [1 - val, val]), strict=True)
    }
    if held:
        fractions["independent"] = held
    seed = cfg["seed"]
    params = dict(cfg["params"])
    method = cfg["method"]
    report = {}
    work.mkdir(exist_ok=True, parents=True)
    if method in ("sequence_identity", "structure"):
        if set(params) & {"name", "seed", "method", "fractions", "min_identity", "min_coverage", "tool"}:
            raise ValueError("Repeated or reserved split parameter")
        if method == "sequence_identity":
            config = IdentitySpec(
                name="identity",
                min_identity=100 * cfg["threshold"],
                min_coverage=100 * cfg["min_coverage"],
                tool=cfg["tool"],
                seed=seed,
                **params,
            )
            # The ordinary two-way split parser accepts train/valid/test only. The graph
            # partitioner and its independent leakage audit handle any number of groups.
            sp, report = _partition_identity(
                ids, seq, config.model_copy(update={"fractions": fractions}), base, work
            )
        else:
            config = StructureSpec(name="structure", seed=seed, **params)
            sp, report = _partition_structure(
                ids, config.model_copy(update={"fractions": fractions}), base, work
            )
    elif method in ("taxon", "random"):
        if params:
            raise ValueError(f"Unexpected parameters for {method}")
        if method == "taxon":
            if any(not source["taxa"].get(p) for p in ids):
                raise ValueError("Taxon split needs a known taxon per protein")
            sp = splits.group_split(ids, [source["taxa"][p] for p in ids], fractions, seed)
        else:
            sp = splits.random_split(ids, fractions, seed)
    else:
        sp = resolve("folds", method)(
            ids,
            seq,
            {p: source["taxa"].get(p) for p in ids},
            fractions=fractions.copy(),
            seed=seed,
            base=base,
            **params,
        )
    if not isinstance(sp, Split) or set(sp.proteins) != set(ids) or len(sp.proteins) != len(ids):
        raise ValueError("Partition must cover every labelled historical protein exactly once")
    if set(sp.fold) != set(fractions) or len(sp.fold) != len(ids):
        raise ValueError(f"Missing or unexpected folds {sp.counts()}. Use fewer groups or change the split.")
    parts = [sp.ids(n).tolist() for n in names]
    independent = sp.ids("independent").tolist()
    (out / "folds.json").write_text(json.dumps(dict(folds=parts, independent=independent), indent=1))
    reserved = set(independent)
    all_ids = list(source["sequences"])
    assignment = Split(
        all_ids, ["test" if p in reserved else "train" if p in seq else "unlabelled" for p in all_ids]
    )
    return assignment, dict(
        method=method, fold_sizes=list(map(len, parts)), independent=len(independent), **report
    )


def read_point(spec, base):
    from .sources import read_release

    spec = dict(spec)
    reader = spec.pop("reader", None)
    hook = spec.pop("filter", None)
    data = resolve("source", reader)(spec, base) if reader else read_release(spec, base)
    if hook:
        from .study import component

        op = component(hook)
        data["annotations"] = resolve("annotation_filter", op["name"])(data["annotations"], **op["params"])
    if data["release"] != spec["release"] or set(data["annotations"]) - data["sequences"].keys():
        raise ValueError("Source has inconsistent release or protein identifiers")
    return data


def feature_views(features, seq, base, cache):
    from .views import _digest_view, build_views

    custom = [item for item in features if item.get("kind") == "plugin"]
    views, meta = build_views([item for item in features if item.get("kind") != "plugin"], seq, base, cache)
    for item in custom:
        name = item["name"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", name) or name in views or name in ("taxon", "sequence"):
            raise ValueError("Unsafe or duplicate plugin view")
        view = resolve("view", item["plugin"])(
            seq.copy(), base=base, cache=Path(cache), **item.get("params", {})
        )
        views[name] = view
        meta["views"][name] = {
            "kind": "plugin",
            "view_type": type(view).__name__,
            "digest": _digest_view(view, sorted(seq)),
        }
    return views, meta
