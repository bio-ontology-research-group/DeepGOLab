"""Native 80/20 nested validation on yeast MIPS. Retain split indices and trial-level scores."""

from __future__ import annotations

import argparse
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
from deepgolab.mashup import fit_predict_ovr_svm, kernel_gram, minmax_scale_columns, upstream_real_aupr
from joblib import Parallel, delayed
from sklearn.model_selection import KFold, ShuffleSplit


def deepnf_aupr(y, s):
    order = np.argsort(s.ravel())[::-1]
    return upstream_real_aupr(y.ravel()[order], -np.arange(order.size))


def metrics(y, s, *, deepnf=False):
    area = deepnf_aupr if deepnf else upstream_real_aupr
    top = np.argsort(-s, axis=1, kind="stable")[:, :3]
    if deepnf:
        top = np.argsort(s, axis=1)[:, -3:][:, ::-1]
    hits = np.take_along_axis(y, top, axis=1)
    return dict(
        accuracy_top1=float(hits[:, 0].mean()),
        f1_top3=float(2 * hits.sum() / (hits.size + y.sum())),
        micro_aupr=area(y, s),
        macro_aupr=float(np.mean([area(v, w) for v, w in zip(y.T, s.T, strict=True) if v.any()])),
    )


def platt(train_scores, truth, test_scores):
    """Fit smoothed sigmoid targets using only predictions on held-out training rows."""
    from scipy.optimize import minimize
    from scipy.special import expit

    result = np.empty_like(test_scores, dtype=float)
    for j in range(truth.shape[1]):
        y = truth[:, j]
        n = int(y.sum())
        if n == 0 or n == len(y):
            result[:, j] = (n + 1) / (len(y) + 2)
            continue
        target = np.where(y > 0, (n + 1) / (n + 2), 1 / (len(y) - n + 2))
        x = train_scores[:, j]

        def loss(ab):
            z = ab[0] * x + ab[1]
            d = expit(z) - target
            return (np.logaddexp(0, z) - target * z).mean(), np.array([(d * x).mean(), d.mean()])

        fit = minimize(
            loss,
            [0, np.log((n + 1) / (len(y) - n + 1))],
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-9, "ftol": 1e-13},
        )
        if not fit.success:
            raise ArithmeticError(fit.message)
        result[:, j] = expit(fit.x[0] * test_scores[:, j] + fit.x[1])
    return result


def study(root, method, level, trial, jobs, *, output=None, params=None):
    params = params or {}
    out = (output or root) / f"results/{method}-{level}-{trial}"
    out.mkdir(parents=True, exist_ok=True)
    labels = np.load(root / f"mashup/level{level}.npz")
    ids = np.flatnonzero(labels["labels"].any(1))
    y = labels["labels"][ids]
    rng = np.random.RandomState(4900 + trial)
    if method == "mashup":
        test = np.sort(rng.permutation(len(y))[: len(y) // 5])
        train = np.setdiff1d(np.arange(len(y)), test)
        valid = [rng.permutation(train)[: len(train) // 5] for _ in range(5)]
        nested = [(np.setdiff1d(train, v), np.sort(v)) for v in valid]
    else:
        train, test = next(ShuffleSplit(n_splits=1, test_size=0.2, random_state=rng).split(y))
        nested = [(train[t], train[v]) for t, v in KFold(5, shuffle=True, random_state=rng).split(train)]
    np.savez(
        out / "split.npz",
        train=ids[train],
        test=ids[test],
        **{f"valid{i}": ids[v] for i, (_, v) in enumerate(nested)},
    )
    if method.startswith("genemania"):
        from deepgolab.genemania import GeneMANIA
        from scipy import sparse

        names = labels["genes"]
        nets = [sparse.load_npz(root / f"net{i}.npz") for i in range(6)]
        model = GeneMANIA(**params).fit(names, nets, names[ids[train]], y[train], labels["terms"])
        if not model.converged_.all():
            raise ArithmeticError("CG did not converge")
        s = model.predict(names[ids[test]])
        info = {"mode": model.effective_weighting_}
        if method == "genemania_platt":
            oof = np.full(y.shape, np.nan)
            for t, v in nested:
                inner = GeneMANIA(**params).fit(names, nets, names[ids[t]], y[t], labels["terms"])
                if not inner.converged_.all():
                    raise ArithmeticError("CG did not converge")
                oof[v] = inner.predict_discriminants(names[ids[v]])
            s = platt(oof[train], y[train], model.predict_discriminants(names[ids[test]]))
            info["accuracy_subset"] = float(((s >= 0.5) == y[test]).all(1).mean())
    else:
        x = minmax_scale_columns(np.load(root / method / (method + ".npy")))[ids]
        kernels = {g: kernel_gram(x, gamma=g) for g in params.get("svm_gamma_grid", (0.001, 0.01, 0.1, 1.0))}
        cs = params.get("svm_c_grid", (0.1, 1.0, 10.0, 100.0))
        grid = (
            list(product(kernels, cs if params else (0.01, *cs)))
            if method == "mashup"
            else [(g, c) for c, g in product(cs, kernels)]
        )

        def fit(pair, t, v):
            g, c = pair
            k = kernels[g]
            return fit_predict_ovr_svm(k[np.ix_(t, t)], y[t], k[np.ix_(v, t)], c=c, seed=123)

        def cv(pair, t, v):
            z = fit(pair, t, v)[0]
            if method == "mashup":
                return upstream_real_aupr(y[v].T, z.T)
            return deepnf_aupr(y[v], z)

        vals = Parallel(n_jobs=jobs, prefer="threads", verbose=10)(
            delayed(cv)(p, t, v) for p in grid for t, v in nested
        )
        selection = np.median(np.reshape(vals, (-1, 5)), axis=1)
        best = grid[np.argmax(selection)]
        info = dict(gamma=best[0], c=best[1], grid=grid, median_aupr=selection.tolist())
        s, preds, _ = fit(best, train, test)
        if method.startswith("deepnf"):
            info["accuracy_subset"] = float((preds == y[test]).all(1).mean())
    np.savez(
        out / "predictions.npz",
        scores=s,
        truth=y[test],
        genes=labels["genes"][ids[test]],
        terms=labels["terms"],
    )
    summary = dict(
        method=method,
        level=level,
        trial=trial,
        test=len(test),
        train=len(train),
        **metrics(y[test], s, deepnf=method.startswith("deepnf")),
        **info,
    )
    if method == "mashup":
        summary["micro_aupr"] = upstream_real_aupr(y[test].T, s.T)
    print(summary, flush=True)
    (out / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("mashup", "deepnf", "deepnf_s4", "genemania", "genemania_platt"))
    parser.add_argument("level", type=int, choices=(1, 2, 3))
    parser.add_argument("trial", type=int)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    params = {}
    if args.recipe:
        from deepgolab.methods import load_method

        spec = load_method(args.recipe)
        if spec.method != args.method.split("_")[0]:
            parser.error("Wrong method for this study")
        from deepgolab.paper_profiles import check_archive

        params = check_archive(spec)
    study(
        args.root,
        args.method,
        args.level,
        args.trial,
        int(os.getenv("SLURM_CPUS_PER_TASK", 1)),
        output=args.out,
        params=params,
    )
