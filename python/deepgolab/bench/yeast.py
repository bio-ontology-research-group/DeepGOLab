"""Adapt a frozen six-network yeast release to each reference predictor's native inputs."""

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

LEVELS = ("level1", "level2", "level3")
CHANNELS = ("neighborhood", "fusion", "cooccurence", "coexpression", "experimental", "database")


class YeastPartition(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    seed: int = Field(ge=0, le=2**32 - 1)
    test_fraction: float = Field(gt=0, lt=1)


def export(root: Path, dest: Path, level: str, method: str, cfg: YeastPartition):
    """Split annotated genes only. Unannotated genes still participate in the graph."""
    from scipy import sparse
    from sklearn.model_selection import ShuffleSplit

    if level not in LEVELS or method not in ("genemania", "deepnf", "mashup"):
        raise ValueError("Expected a MIPS level and a yeast network method")
    with np.load(root / "labels" / f"{level}.npz", allow_pickle=False) as z:
        labels, genes, terms = z["labels"], z["genes"].astype(str), z["terms"].astype(str)
    if (
        labels.shape != (len(genes), len(terms))
        or len(set(genes)) != len(genes)
        or len(set(terms)) != len(terms)
    ):
        raise ValueError("MIPS labels and node order disagree")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary MIPS labels")
    eligible = np.flatnonzero(labels.any(1))
    train, test = next(
        ShuffleSplit(n_splits=1, test_size=cfg.test_fraction, random_state=cfg.seed).split(eligible)
    )
    train, test = eligible[train], eligible[test]
    arrays = {"network_names": np.array(CHANNELS)}
    nets = []
    for i in range(len(CHANNELS)):
        mat = sparse.load_npz(root / f"net{i}.npz").tocsr()
        if mat.shape != (len(genes), len(genes)) or not np.isfinite(mat.data).all() or (mat.data < 0).any():
            raise ValueError("Unexpected network shape or weights")
        if method == "genemania":
            nets.append(mat.tocoo())
        else:
            for key in ("indices", "indptr", "data"):
                arrays[f"net_{i}_{key}"] = getattr(mat, key)
    dest.mkdir(exist_ok=True, parents=True)
    if method == "genemania":
        np.savez(
            dest / f"{level}.npz",
            nodes=genes,
            terms=terms,
            train_ids=genes[train],
            test_ids=genes[test],
            train_labels=labels[train],
            test_labels=labels[test],
            **arrays,
            row=np.concatenate([m.row for m in nets]),
            col=np.concatenate([m.col for m in nets]),
            weight=np.concatenate([m.data for m in nets]),
            net_idx=np.repeat(np.arange(len(nets)), [m.nnz for m in nets]),
        )
    else:
        np.savez(dest / "networks.npz", proteins=genes, **arrays)
        np.savez(
            dest / f"{level}_labels.npz",
            proteins=genes,
            terms=terms,
            labels=labels,
            train_idx=train,
            test_idx=test,
        )
    return dest
