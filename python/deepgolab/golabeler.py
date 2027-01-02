"""GOLabeler sequence-based Gene Ontology function prediction via learning to rank.

Reference:
    Ronghui You, Zihan Zhang, Yi Xiong, Fengzhu Sun, Hiroshi Mamitsuka, and Shanfeng Zhu (2018).
    "GOLabeler: improving sequence-based large-scale protein function prediction by learning to rank."
    Bioinformatics, 34(14), 2465-2473. https://doi.org/10.1093/bioinformatics/bty130
    (bioRxiv preprint: https://doi.org/10.1101/145763)

Pipeline implemented from the primary paper:
    1. Temporal / four-way disjoint data partitioning (Section 4.1):
       - ``train`` (D): base component fitting only.
       - ``ltr1`` (+ optional ``ltr2``): disjoint held-out partition for fitting the learning-to-rank
         (LTR) model on out-of-sample base component predictions so homolog/regression components do
         not receive in-sample training inflation relative to ``Naive``.
       - ``test``: disjoint evaluation / inference target proteins.
    2. True-path ancestor closure on training and LTR annotations (Section 3.1).
    3. Five sequence-derived base components producing scores in [0, 1] (Section 3.3):
       - ``naive``: empirical GO term frequency N_{G_i} / N_D.
       - ``blast_knn``: bit-score weighted kNN over training BLAST/DIAMOND hits (E-value <= 0.001).
       - ``lr_3mer``: per-term L2 logistic regression on 20^3 = 8,000 amino-acid trigram frequencies.
       - ``lr_interpro``: per-term L2 logistic regression on binary InterPro domain/family signatures.
       - ``lr_profet``: per-term L2 logistic regression on ProFET features (or built-in biophysical
         sequence descriptors when external ProFET matrices are unavailable, recorded in limitations).
    4. Three-step GOLabeler learning-to-rank integration (Section 3.4 & Section 4.3.1):
       - Step 1: union of top-k (default k = 30) positive-scoring GO terms from each component.
       - Step 2: M-dimensional component score feature vector for every (protein, candidate term) pair,
         retaining all components' scores even when a term fell outside one component's top-k.
       - Step 3: MART / pairwise MART tree ranker (depth 4) grouped by protein query, mapped via a
         strictly monotone score transform into [0, 1], followed by optional true-path propagation
         and top-N retention (default 100, Section 4.2).
"""

from __future__ import annotations

import inspect
import json
import os
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from .types import ProteinTermMatrix, TermSpace

VALID_ASPECTS: dict[str, str] = {
    "mf": "molecular_function",
    "bp": "biological_process",
    "cc": "cellular_component",
}

GOLABELER_COMPONENTS: tuple[str, ...] = (
    "naive",
    "blast_knn",
    "lr_3mer",
    "lr_interpro",
    "lr_profet",
)

STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {aa: idx for idx, aa in enumerate(STANDARD_AAS)}

# Dubchak / CTD physicochemical amino-acid groups and classic residue property scales used for
# deterministic sequence biophysical features when external legacy ProFET matrices are absent.
_CTD_GROUPS: tuple[str, ...] = ("AGV", "FILP", "YMTS", "HNQW", "RK", "DE", "C")
_AA_TO_GROUP: dict[str, int] = {aa: g for g, group in enumerate(_CTD_GROUPS) for aa in group}
_PAIR_INDEX: dict[tuple[int, int], int] = {}
for _g1 in range(len(_CTD_GROUPS)):
    for _g2 in range(_g1 + 1, len(_CTD_GROUPS)):
        _PAIR_INDEX[(_g1, _g2)] = len(_PAIR_INDEX)

# Scales ordered by STANDARD_AAS ("ACDEFGHIKLMNPQRSTVWY"):
# 1. Kyte-Doolittle hydropathy, 2. Hopp-Woods hydrophilicity, 3. Zimmerman bulkiness,
# 4. Grantham polarity, 5. Net side-chain charge at pH 7.0, 6. Residue molecular mass (Da).
_AA_SCALES = np.asarray(
    [
        # A      C      D      E      F      G      H      I      K      L
        # M      N      P      Q      R      S      T      V      W      Y
        [
            1.8,
            2.5,
            -3.5,
            -3.5,
            2.8,
            -0.4,
            -3.2,
            4.5,
            -3.9,
            3.8,
            1.9,
            -3.5,
            -1.6,
            -3.5,
            -4.5,
            -0.8,
            -0.7,
            4.2,
            -0.9,
            -1.3,
        ],
        [
            -0.5,
            -1.0,
            3.0,
            3.0,
            -2.5,
            0.0,
            -0.5,
            -1.8,
            3.0,
            -1.8,
            -1.3,
            0.2,
            0.0,
            0.2,
            3.0,
            0.3,
            -0.4,
            -1.5,
            -3.4,
            -2.3,
        ],
        [
            11.5,
            13.46,
            11.68,
            13.57,
            19.8,
            3.4,
            13.69,
            21.4,
            15.71,
            21.4,
            16.25,
            12.82,
            17.43,
            14.45,
            14.28,
            9.47,
            15.77,
            21.57,
            21.67,
            18.03,
        ],
        [
            8.1,
            5.5,
            13.0,
            12.3,
            5.2,
            9.0,
            10.4,
            5.2,
            11.3,
            4.9,
            5.7,
            11.6,
            8.0,
            10.5,
            10.5,
            9.2,
            8.6,
            5.9,
            5.4,
            6.2,
        ],
        [
            0.0,
            0.0,
            -1.0,
            -1.0,
            0.0,
            0.0,
            0.1,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
        [
            71.08,
            103.14,
            115.09,
            129.12,
            147.18,
            57.05,
            137.14,
            113.16,
            128.17,
            113.16,
            131.20,
            114.10,
            97.12,
            128.13,
            156.19,
            87.08,
            101.11,
            99.13,
            186.21,
            163.18,
        ],
    ],
    dtype=np.float32,
)

LTR_OBJECTIVES: tuple[str, ...] = ("rank:pairwise", "rank:ndcg", "rank:map", "binary:logistic")

DEFAULT_PARAMS: dict[str, Any] = {
    "components": list(GOLABELER_COMPONENTS),
    "use_ltr2": True,
    "blast_max_evalue": 0.001,
    "kmer_size": 3,
    "logistic_c": 1.0,
    "logistic_max_iter": 1000,
    "logistic_min_positive": 2,
    "biophysical_fallback": True,
    "candidate_top_k": 30,
    "ltr_objective": "rank:pairwise",
    "ltr_max_depth": 4,
    "ltr_n_estimators": 100,
    "ltr_learning_rate": 0.1,
    "ltr_subsample": 1.0,
    "ltr_colsample_bytree": 1.0,
    "ltr_reg_lambda": 1.0,
    "score_transform": "sigmoid",
    "propagate_labels": True,
    "propagate_predictions": True,
    "top_k_predictions": 100,
    "min_term_count": 1,
    "seed": 42,
    "pretrained_dir": None,
    "evaluate_only": False,
}

_LOGISTIC_HAS_ALPHA: bool | None = None


def check_training_allowed() -> None:
    """Enforce PROTFUNC_NO_TRAIN before fitting any base classifier or ranker."""
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("PROTFUNC_NO_TRAIN is set: training is disabled in this environment")


def normalize_aspect(aspect: str) -> str:
    """Validate and normalize GO aspect identifier ('mf', 'bp', or 'cc')."""
    key = str(aspect).strip().lower()
    if key not in VALID_ASPECTS:
        raise ValueError(f"Unsupported GO aspect {aspect!r}; expected one of {sorted(VALID_ASPECTS)}")
    return key


def resolve_config(
    config: Mapping[str, Any] | None,
    defaults: Mapping[str, Any] = DEFAULT_PARAMS,
    allowed_components: Sequence[str] = GOLABELER_COMPONENTS,
) -> dict[str, Any]:
    """Merge user config onto defaults while rejecting unknown keys, bad types, and no-op settings."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    unknown = sorted(set(raw) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown configuration parameters: {unknown}")
    cfg = {**defaults, **raw}

    for bool_key in (
        "use_ltr2",
        "biophysical_fallback",
        "propagate_labels",
        "propagate_predictions",
        "evaluate_only",
    ):
        if not isinstance(cfg[bool_key], bool):
            raise ValueError(f"{bool_key} must be a boolean, got {cfg[bool_key]!r}")

    if isinstance(cfg["components"], (str, bytes)) or not isinstance(cfg["components"], Sequence):
        raise ValueError("components must be a non-empty list of component names")
    comps = list(cfg["components"])
    if not comps:
        raise ValueError("components must contain at least one base component")
    if len(set(comps)) != len(comps):
        raise ValueError(f"Duplicate component names in {comps}")
    bad_comps = [c for c in comps if c not in allowed_components]
    if bad_comps:
        raise ValueError(f"Invalid components {bad_comps}; allowed: {list(allowed_components)}")
    cfg["components"] = comps

    for pos_int_key in (
        "candidate_top_k",
        "kmer_size",
        "logistic_max_iter",
        "logistic_min_positive",
        "ltr_max_depth",
        "ltr_n_estimators",
        "min_term_count",
    ):
        v = cfg[pos_int_key]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{pos_int_key} must be a positive integer, got {v!r}")
    if cfg["kmer_size"] > 4:
        raise ValueError("kmer_size must be between 1 and 4")
    if isinstance(cfg["seed"], bool) or not isinstance(cfg["seed"], int):
        raise ValueError(f"seed must be an integer, got {cfg['seed']!r}")

    for float_key in (
        "blast_max_evalue",
        "logistic_c",
        "ltr_learning_rate",
        "ltr_subsample",
        "ltr_colsample_bytree",
        "ltr_reg_lambda",
    ):
        fv = cfg[float_key]
        if isinstance(fv, bool) or not isinstance(fv, (int, float)) or not np.isfinite(float(fv)):
            raise ValueError(f"{float_key} must be a finite number, got {fv!r}")
        cfg[float_key] = float(fv)

    if cfg["blast_max_evalue"] < 0.0:
        raise ValueError("blast_max_evalue must be >= 0")
    if cfg["logistic_c"] <= 0.0:
        raise ValueError("logistic_c must be > 0")
    if cfg["ltr_learning_rate"] <= 0.0:
        raise ValueError("ltr_learning_rate must be > 0")
    if not (0.0 < cfg["ltr_subsample"] <= 1.0):
        raise ValueError("ltr_subsample must lie in (0, 1]")
    if not (0.0 < cfg["ltr_colsample_bytree"] <= 1.0):
        raise ValueError("ltr_colsample_bytree must lie in (0, 1]")
    if cfg["ltr_reg_lambda"] < 0.0:
        raise ValueError("ltr_reg_lambda must be >= 0")

    if cfg["ltr_objective"] not in LTR_OBJECTIVES:
        raise ValueError(f"ltr_objective must be one of {LTR_OBJECTIVES}, got {cfg['ltr_objective']!r}")
    if cfg["score_transform"] not in ("sigmoid", "platt", "minmax"):
        raise ValueError("score_transform must be 'sigmoid', 'platt', or 'minmax'")
    if cfg["top_k_predictions"] is not None:
        tk = cfg["top_k_predictions"]
        if isinstance(tk, bool) or not isinstance(tk, int) or tk < 1:
            raise ValueError("top_k_predictions must be >= 1 or None")
    if cfg["pretrained_dir"] is not None:
        if not isinstance(cfg["pretrained_dir"], str) or not cfg["pretrained_dir"].strip():
            raise ValueError("pretrained_dir must be a non-empty directory path string or None")

    if cfg["evaluate_only"] and cfg["pretrained_dir"] is not None:
        raise ValueError("Cannot set both evaluate_only=True and pretrained_dir")
    if (
        "blast_knn" not in comps
        and "blast_max_evalue" in raw
        and cfg["blast_max_evalue"] != defaults["blast_max_evalue"]
    ):
        raise ValueError("blast_max_evalue has no effect when 'blast_knn' is not in components")
    if (
        "lr_3mer" not in comps
        and "kmer_size" in raw
        and cfg["kmer_size"] != defaults["kmer_size"]
    ):
        raise ValueError("kmer_size has no effect when 'lr_3mer' is not in components")
    if (
        "lr_profet" not in comps
        and "biophysical_fallback" in raw
        and cfg["biophysical_fallback"] != defaults["biophysical_fallback"]
    ):
        raise ValueError("biophysical_fallback has no effect when 'lr_profet' is not in components")
    if not any(c in comps for c in ("lr_3mer", "lr_interpro", "lr_profet")):
        for lkey in ("logistic_c", "logistic_max_iter", "logistic_min_positive"):
            if lkey in raw and cfg[lkey] != defaults[lkey]:
                raise ValueError(f"{lkey} has no effect when no lr_* component is in components")

    if cfg["evaluate_only"]:
        allowed_eval = {"evaluate_only", "propagate_labels"}
        ignored = sorted(k for k in raw if k not in allowed_eval and cfg[k] != defaults[k])
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )
    return cfg


def validate_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    return resolve_config(config, DEFAULT_PARAMS, GOLABELER_COMPONENTS)


def verify_pretrained_meta(
    meta: Mapping[str, Any],
    cfg: Mapping[str, Any],
    raw: Mapping[str, Any],
    *,
    method_name: str,
    aspect: str,
    pretrained_dir: Path,
) -> None:
    """Reject component or training hyperparameter mismatches when loading a saved ranker."""
    if meta.get("method") != method_name or meta.get("aspect") != aspect:
        raise ValueError(f"Saved model at {pretrained_dir} does not match {method_name}/{aspect}")
    saved_comps = [str(c) for c in meta.get("components", ())]
    if list(cfg["components"]) != saved_comps:
        raise ValueError(
            f"Configured components {cfg['components']} do not match saved ranker components {saved_comps}"
        )
    if "score_transform" in raw and cfg["score_transform"] != meta.get("score_transform"):
        raise ValueError(
            f"Configured score_transform={cfg['score_transform']!r} does not match saved "
            f"score_transform={meta.get('score_transform')!r}"
        )
    saved_cfg = meta.get("config")
    if isinstance(saved_cfg, Mapping):
        frozen_train_keys = (
            "use_ltr2",
            "kmer_size",
            "logistic_c",
            "logistic_max_iter",
            "logistic_min_positive",
            "ltr_objective",
            "ltr_max_depth",
            "ltr_n_estimators",
            "ltr_learning_rate",
            "ltr_subsample",
            "ltr_colsample_bytree",
            "ltr_reg_lambda",
            "min_term_count",
        )
        for tkey in frozen_train_keys:
            if tkey in raw and tkey in saved_cfg and cfg[tkey] != saved_cfg[tkey]:
                raise ValueError(
                    f"pretrained_dir cannot apply modified training parameter {tkey}={cfg[tkey]!r} "
                    f"(saved model was trained with {tkey}={saved_cfg[tkey]!r}); train a new model instead"
                )


# ---------------------------------------------------------------------------
# Pickle-free NPZ serialization helpers
# ---------------------------------------------------------------------------


def csr_to_npz_dict(matrix: sp.spmatrix | np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    """Encode a 2D dense or sparse matrix as CSR arrays suitable for allow_pickle=False NPZ."""
    csr = sp.csr_matrix(matrix, dtype=np.float32)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    return {
        f"{prefix}_data": csr.data.astype(np.float32),
        f"{prefix}_indices": csr.indices.astype(np.int32),
        f"{prefix}_indptr": csr.indptr.astype(np.int64),
        f"{prefix}_shape": np.asarray(csr.shape, dtype=np.int64),
    }


def load_matrix_from_npz(npz: Mapping[str, np.ndarray], prefix: str) -> sp.csr_matrix | None:
    """Load either a dense 2D array ``prefix`` or CSR arrays ``{prefix}_{data,indices,indptr,shape}``."""
    if prefix in npz:
        arr = np.asarray(npz[prefix], dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix for {prefix!r}, got shape {arr.shape}")
        csr = sp.csr_matrix(arr, dtype=np.float32)
        csr.eliminate_zeros()
        return csr
    keys = (f"{prefix}_data", f"{prefix}_indices", f"{prefix}_indptr", f"{prefix}_shape")
    if all(k in npz for k in keys):
        shape = tuple(int(x) for x in npz[f"{prefix}_shape"].tolist())
        csr = sp.csr_matrix(
            (
                np.asarray(npz[f"{prefix}_data"], dtype=np.float32),
                np.asarray(npz[f"{prefix}_indices"], dtype=np.int32),
                np.asarray(npz[f"{prefix}_indptr"], dtype=np.int64),
            ),
            shape=shape,
            dtype=np.float32,
        )
        csr.sum_duplicates()
        csr.eliminate_zeros()
        csr.sort_indices()
        return csr
    return None


def save_dataset_npz(
    path: str | Path,
    *,
    train_ids: Sequence[str],
    train_labels: sp.spmatrix | np.ndarray,
    ltr1_ids: Sequence[str],
    ltr1_labels: sp.spmatrix | np.ndarray,
    test_ids: Sequence[str],
    terms: Sequence[str],
    ltr2_ids: Sequence[str] | None = None,
    ltr2_labels: sp.spmatrix | np.ndarray | None = None,
    test_labels: sp.spmatrix | np.ndarray | None = None,
    train_timestamps: Sequence[str | int | float] | None = None,
    ltr1_timestamps: Sequence[str | int | float] | None = None,
    ltr2_timestamps: Sequence[str | int | float] | None = None,
    test_timestamps: Sequence[str | int | float] | None = None,
) -> Path:
    """Write a pickle-free GOLabeler/NetGO split and annotation archive."""
    dest = Path(path)
    payload: dict[str, np.ndarray] = {
        "train_ids": np.asarray(list(train_ids), dtype=str),
        "ltr1_ids": np.asarray(list(ltr1_ids), dtype=str),
        "test_ids": np.asarray(list(test_ids), dtype=str),
        "terms": np.asarray(list(terms), dtype=str),
        **csr_to_npz_dict(train_labels, "train_labels"),
        **csr_to_npz_dict(ltr1_labels, "ltr1_labels"),
    }
    if ltr2_ids is not None:
        if ltr2_labels is None:
            raise ValueError("ltr2_labels is required when ltr2_ids is provided")
        payload["ltr2_ids"] = np.asarray(list(ltr2_ids), dtype=str)
        payload.update(csr_to_npz_dict(ltr2_labels, "ltr2_labels"))
    if test_labels is not None:
        payload.update(csr_to_npz_dict(test_labels, "test_labels"))
    for name, values in (
        ("train_timestamps", train_timestamps),
        ("ltr1_timestamps", ltr1_timestamps),
        ("ltr2_timestamps", ltr2_timestamps),
        ("test_timestamps", test_timestamps),
    ):
        if values is not None:
            arr = np.asarray(list(values))
            payload[name] = arr.astype(str) if arr.dtype.kind in ("U", "S", "O") else arr.astype(np.float64)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **payload)
    return dest


# ---------------------------------------------------------------------------
# Temporal split & disjointness validation
# ---------------------------------------------------------------------------


@dataclass
class SplitData:
    """Validated four-way temporal split for GOLabeler and NetGO."""

    train_ids: list[str]
    train_labels: sp.csr_matrix
    ltr_ids: list[str]
    ltr_labels: sp.csr_matrix
    ltr1_count: int
    ltr2_count: int
    test_ids: list[str]
    test_labels: sp.csr_matrix | None
    terms: list[str]
    timestamps_checked: bool


def _validate_partition(name: str, ids: list[str], labels: sp.csr_matrix | None, n_terms: int) -> None:
    if not ids:
        raise ValueError(f"Partition {name!r} must not be empty")
    if any(not str(pid).strip() for pid in ids):
        raise ValueError(f"Partition {name!r} contains empty protein identifiers")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Partition {name!r} contains duplicate protein identifiers")
    if labels is not None:
        if labels.shape != (len(ids), n_terms):
            raise ValueError(f"Partition {name!r} label shape {labels.shape} != ({len(ids)}, {n_terms})")
        if labels.nnz and (np.any(~np.isfinite(labels.data)) or np.any(labels.data < 0)):
            raise ValueError(f"Partition {name!r} contains invalid negative or non-finite labels")


def _binarize_labels(matrix: sp.csr_matrix) -> sp.csr_matrix:
    out = matrix.copy().tocsr()
    out.sum_duplicates()
    if out.nnz:
        out.data = (out.data > 0).astype(np.float32)
        out.eliminate_zeros()
    out.sort_indices()
    return out


def _ts_bounds(ts: np.ndarray) -> tuple[Any, Any]:
    vals = ts.tolist() if ts.dtype.kind in ("U", "S", "O") else ts.astype(np.float64).tolist()
    return min(vals), max(vals)


def _check_timestamp_ordering(
    train_ts: np.ndarray | None,
    ltr_ts: np.ndarray | None,
    test_ts: np.ndarray | None,
) -> bool:
    present = [x is not None for x in (train_ts, ltr_ts, test_ts)]
    if not any(present):
        return False
    if train_ts is not None and ltr_ts is not None:
        _, tr_max = _ts_bounds(train_ts)
        ltr_min, _ = _ts_bounds(ltr_ts)
        if tr_max >= ltr_min:
            raise ValueError(
                f"Temporal split leakage: max train timestamp ({tr_max}) >= min LTR timestamp ({ltr_min})"
            )
    if ltr_ts is not None and test_ts is not None:
        _, ltr_max = _ts_bounds(ltr_ts)
        te_min, _ = _ts_bounds(test_ts)
        if ltr_max >= te_min:
            raise ValueError(
                f"Temporal split leakage: max LTR timestamp ({ltr_max}) >= min test timestamp ({te_min})"
            )
    if train_ts is not None and test_ts is not None:
        _, tr_max = _ts_bounds(train_ts)
        te_min, _ = _ts_bounds(test_ts)
        if tr_max >= te_min:
            raise ValueError(
                f"Temporal split leakage: max train timestamp ({tr_max}) >= min test timestamp ({te_min})"
            )
    return True


def validate_temporal_split(
    *,
    train_ids: Sequence[str],
    train_labels: sp.spmatrix | np.ndarray,
    ltr1_ids: Sequence[str],
    ltr1_labels: sp.spmatrix | np.ndarray,
    test_ids: Sequence[str],
    terms: Sequence[str],
    ltr2_ids: Sequence[str] | None = None,
    ltr2_labels: sp.spmatrix | np.ndarray | None = None,
    test_labels: sp.spmatrix | np.ndarray | None = None,
    use_ltr2: bool = True,
    train_timestamps: np.ndarray | None = None,
    ltr1_timestamps: np.ndarray | None = None,
    ltr2_timestamps: np.ndarray | None = None,
    test_timestamps: np.ndarray | None = None,
) -> SplitData:
    """Validate strict partition disjointness, label alignment, and temporal ordering."""
    term_list = [str(t) for t in terms]
    if not term_list or len(set(term_list)) != len(term_list):
        raise ValueError("GO term vocabulary must be non-empty and free of duplicates")
    n_terms = len(term_list)

    tr_ids = [str(x) for x in train_ids]
    l1_ids = [str(x) for x in ltr1_ids]
    l2_ids = [str(x) for x in ltr2_ids] if ltr2_ids is not None and len(ltr2_ids) > 0 else []
    te_ids = [str(x) for x in test_ids]

    tr_mat = _binarize_labels(sp.csr_matrix(train_labels, dtype=np.float32))
    l1_mat = _binarize_labels(sp.csr_matrix(ltr1_labels, dtype=np.float32))
    l2_mat = (
        _binarize_labels(sp.csr_matrix(ltr2_labels, dtype=np.float32))
        if l2_ids and ltr2_labels is not None
        else None
    )
    if l2_ids and l2_mat is None:
        raise ValueError("ltr2_labels must be supplied when ltr2_ids is non-empty")
    te_mat = (
        _binarize_labels(sp.csr_matrix(test_labels, dtype=np.float32)) if test_labels is not None else None
    )

    _validate_partition("train", tr_ids, tr_mat, n_terms)
    _validate_partition("ltr1", l1_ids, l1_mat, n_terms)
    if l2_ids:
        _validate_partition("ltr2", l2_ids, l2_mat, n_terms)
    _validate_partition("test", te_ids, te_mat, n_terms)

    named_sets: list[tuple[str, set[str]]] = [
        ("train", set(tr_ids)),
        ("ltr1", set(l1_ids)),
        ("test", set(te_ids)),
    ]
    if l2_ids:
        named_sets.insert(2, ("ltr2", set(l2_ids)))
    for i in range(len(named_sets)):
        for j in range(i + 1, len(named_sets)):
            n_a, s_a = named_sets[i]
            n_b, s_b = named_sets[j]
            overlap = sorted(s_a & s_b)
            if overlap:
                raise ValueError(
                    f"Data leakage detected: partitions {n_a!r} and {n_b!r} share "
                    f"{len(overlap)} protein(s), e.g. {overlap[:3]}"
                )

    for name, ids_part, ts in (
        ("train", tr_ids, train_timestamps),
        ("ltr1", l1_ids, ltr1_timestamps),
        ("ltr2", l2_ids, ltr2_timestamps),
        ("test", te_ids, test_timestamps),
    ):
        if ts is not None and len(ts) != len(ids_part):
            raise ValueError(f"{name}_timestamps length {len(ts)} != {len(ids_part)}")

    ltr_ts = ltr1_timestamps
    if use_ltr2 and l2_ids and ltr1_timestamps is not None and ltr2_timestamps is not None:
        ltr_ts = np.concatenate([ltr1_timestamps, ltr2_timestamps])
    ts_checked = _check_timestamp_ordering(train_timestamps, ltr_ts, test_timestamps)

    if use_ltr2 and l2_ids and l2_mat is not None:
        ltr_ids = l1_ids + l2_ids
        ltr_mat = sp.vstack([l1_mat, l2_mat], format="csr", dtype=np.float32)
        ltr2_used = len(l2_ids)
    else:
        ltr_ids = l1_ids
        ltr_mat = l1_mat
        ltr2_used = 0

    return SplitData(
        train_ids=tr_ids,
        train_labels=tr_mat,
        ltr_ids=ltr_ids,
        ltr_labels=ltr_mat,
        ltr1_count=len(l1_ids),
        ltr2_count=ltr2_used,
        test_ids=te_ids,
        test_labels=te_mat,
        terms=term_list,
        timestamps_checked=ts_checked,
    )


# ---------------------------------------------------------------------------
# GO DAG true-path closure & top-k consistent post-processing
# ---------------------------------------------------------------------------


class TermDAG:
    """Directed acyclic GO term hierarchy supporting true-path max propagation."""

    def __init__(self, terms: Sequence[str], edges: Sequence[tuple[str, str]]):
        """Build DAG over ``terms`` from ``(child_term, parent_term)`` pairs."""
        self.terms = [str(t) for t in terms]
        self.index = {t: i for i, t in enumerate(self.terms)}
        n = len(self.terms)
        parents: list[set[int]] = [set() for _ in range(n)]
        children: list[set[int]] = [set() for _ in range(n)]
        for child, parent in edges:
            ci = self.index.get(str(child))
            pi = self.index.get(str(parent))
            if ci is None or pi is None or ci == pi:
                continue
            parents[ci].add(pi)
            children[pi].add(ci)

        # Kahn's algorithm from roots (parentless nodes) down to leaves to check acyclicity & depth
        in_deg = [len(p) for p in parents]
        queue = deque(i for i, d in enumerate(in_deg) if d == 0)
        topo_roots_first: list[int] = []
        depth = np.zeros(n, dtype=np.int32)
        while queue:
            u = queue.popleft()
            topo_roots_first.append(u)
            for v in sorted(children[u]):
                depth[v] = max(depth[v], depth[u] + 1)
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)
        if len(topo_roots_first) != n:
            raise ValueError("Cycle detected in GO term hierarchy")

        self.parents = [sorted(p) for p in parents]
        self.depth = depth
        self.children_before_parents = list(reversed(topo_roots_first))

        # Precompute reflexive ancestor closure matrix C where C[i, a] = 1 iff a is an ancestor of i
        anc: list[set[int]] = [{i} for i in range(n)]
        for u in topo_roots_first:
            for p in self.parents[u]:
                anc[u].update(anc[p])
        rows, cols = [], []
        for i, a_set in enumerate(anc):
            for a in sorted(a_set):
                rows.append(i)
                cols.append(a)
        self.closure = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n, n),
        )
        self.edge_count = sum(len(p) for p in self.parents)

    @classmethod
    def from_obo(cls, obo_path: Path, terms: Sequence[str], aspect: str) -> TermDAG:
        """Extract intra-aspect ``is_a`` and ``part_of`` edges from an OBO ontology file."""
        from .ontology import Ontology

        ont = Ontology.load(obo_path, relations=("is_a", "part_of"))
        ns_expected = VALID_ASPECTS[aspect]
        term_set = set(str(t) for t in terms)
        edges: list[tuple[str, str]] = []
        for term in terms:
            resolved = ont.resolve(term)
            if resolved is None:
                continue
            for rel, parent in ont.parents(resolved):
                if rel not in ("is_a", "part_of"):
                    continue
                p_res = ont.resolve(parent)
                if p_res is None or p_res not in term_set:
                    continue
                if ont.namespace(p_res) == ns_expected:
                    edges.append((str(term), p_res))
        return cls(terms, edges)

    def propagate_max(self, matrix: sp.spmatrix | np.ndarray, *, binary: bool = False) -> sp.csr_matrix:
        """Ensure score(parent) >= max_{child} score(child) along all DAG edges."""
        csr = sp.csr_matrix(matrix, dtype=np.float32)
        if csr.shape[1] != len(self.terms):
            raise ValueError(f"Matrix columns {csr.shape[1]} != DAG terms {len(self.terms)}")
        if csr.nnz == 0 or self.edge_count == 0:
            return _binarize_labels(csr) if binary else csr
        if binary:
            propagated = (_binarize_labels(csr) @ self.closure).tocsr()
            return _binarize_labels(propagated)
        dense = csr.toarray()
        for child_idx in self.children_before_parents:
            p_list = self.parents[child_idx]
            if not p_list:
                continue
            col = dense[:, child_idx]
            for p_idx in p_list:
                np.maximum(dense[:, p_idx], col, out=dense[:, p_idx])
        out = sp.csr_matrix(dense, dtype=np.float32)
        out.eliminate_zeros()
        return out


def top_k_predictions_per_protein(
    matrix: sp.csr_matrix,
    k: int | None,
    term_depths: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Retain at most ``k`` highest-scoring GO terms per protein.

    When ``term_depths`` is given, ties in score prefer shallower (ancestor) terms before deeper
    descendants, preserving true-path ancestor closure after top-k truncation.
    """
    csr = sp.csr_matrix(matrix, dtype=np.float32)
    csr.eliminate_zeros()
    if k is None or csr.nnz == 0:
        return csr
    n_rows = csr.shape[0]
    rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(csr.indptr))
    if term_depths is not None:
        depths = np.asarray(term_depths, dtype=np.int32)[csr.indices]
        order = np.lexsort((csr.indices, depths, -csr.data, rows))
    else:
        order = np.lexsort((csr.indices, -csr.data, rows))
    rank = np.arange(csr.nnz, dtype=np.int64) - csr.indptr[rows[order]]
    keep = np.zeros(csr.nnz, dtype=bool)
    keep[order[rank < int(k)]] = True
    counts = np.bincount(rows[keep], minlength=n_rows)
    indptr = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    return sp.csr_matrix((csr.data[keep], csr.indices[keep], indptr), shape=csr.shape, dtype=np.float32)


# ---------------------------------------------------------------------------
# Sequence feature construction (3-mer trigrams and biophysical descriptors)
# ---------------------------------------------------------------------------


def extract_kmer_frequencies(sequences: Sequence[str], k: int = 3) -> sp.csr_matrix:
    """Compute normalized amino-acid k-mer frequency vectors (20^k = 8,000 features for k=3).

    Follows You et al. (2018) Section 3.3.3: contiguous amino-acid trigrams over the 20 standard
    amino acids normalized by total valid k-mer windows in each sequence.
    """
    k = int(k)
    base = len(STANDARD_AAS)
    dim = base**k
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for row_idx, raw_seq in enumerate(sequences):
        seq = str(raw_seq).strip().upper()
        counts: dict[int, int] = {}
        total = 0
        for pos in range(len(seq) - k + 1):
            code = 0
            valid = True
            for ch in seq[pos : pos + k]:
                aa_i = _AA_INDEX.get(ch)
                if aa_i is None:
                    valid = False
                    break
                code = code * base + aa_i
            if valid:
                counts[code] = counts.get(code, 0) + 1
                total += 1
        if total > 0:
            inv_total = 1.0 / float(total)
            for col_idx in sorted(counts):
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(counts[col_idx] * inv_total)
    return sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(len(sequences), dim),
        dtype=np.float32,
    )


def extract_biophysical_features(sequences: Sequence[str]) -> np.ndarray:
    """Compute 66 deterministic biophysical sequence descriptors per protein.

    Combines 20 standard amino-acid frequencies, 7 CTD physicochemical group frequencies,
    21 pairwise CTD group transition frequencies, mean/std/lag-1 autocorrelation across 5 classic
    physicochemical scales (hydropathy, hydrophilicity, bulkiness, polarity, pH-7 charge) plus mean
    residue mass (16 features), log10 sequence length, and standard-residue fraction.
    """
    n = len(sequences)
    out = np.zeros((n, 66), dtype=np.float32)
    for i, raw_seq in enumerate(sequences):
        seq = str(raw_seq).strip().upper()
        raw_len = len(seq)
        aa_indices = [_AA_INDEX[ch] for ch in seq if ch in _AA_INDEX]
        m = len(aa_indices)
        out[i, 64] = np.log10(float(max(raw_len, 1)))
        out[i, 65] = float(m / raw_len) if raw_len > 0 else 0.0
        if m == 0:
            continue
        idx_arr = np.asarray(aa_indices, dtype=np.int32)
        # 0..19: AA composition
        aa_counts = np.bincount(idx_arr, minlength=20).astype(np.float32)
        out[i, :20] = aa_counts / float(m)
        # 20..26: 7 CTD physicochemical group frequencies
        groups = [_AA_TO_GROUP[STANDARD_AAS[a]] for a in aa_indices]
        g_arr = np.asarray(groups, dtype=np.int32)
        out[i, 20:27] = np.bincount(g_arr, minlength=7).astype(np.float32) / float(m)
        # 27..47: 21 unordered CTD adjacent group transitions
        if m > 1:
            trans = np.zeros(21, dtype=np.float32)
            for a_g, b_g in zip(groups[:-1], groups[1:]):
                if a_g != b_g:
                    pair = (a_g, b_g) if a_g < b_g else (b_g, a_g)
                    trans[_PAIR_INDEX[pair]] += 1.0
            out[i, 27:48] = trans / float(m - 1)
        # 48..62: 5 physicochemical scales x (mean, std, lag-1 autocorrelation) = 15 features
        for s_idx in range(5):
            vals = _AA_SCALES[s_idx, idx_arr]
            mean_v = float(vals.mean())
            centered = vals - mean_v
            var_v = float(np.mean(centered * centered))
            std_v = float(np.sqrt(var_v))
            if m > 1 and var_v > 1e-12:
                autocorr = float(np.mean(centered[:-1] * centered[1:]) / var_v)
            else:
                autocorr = 0.0
            base_col = 48 + 3 * s_idx
            out[i, base_col] = mean_v
            out[i, base_col + 1] = std_v
            out[i, base_col + 2] = autocorr
        # 63: mean residue molecular mass (scaled to hundreds of Daltons)
        out[i, 63] = float(_AA_SCALES[5, idx_arr].mean() / 100.0)
    return out


# ---------------------------------------------------------------------------
# Base Components (Naive, BLAST-KNN, Per-Term Logistic Regression)
# ---------------------------------------------------------------------------


class NaiveComponent:
    """Empirical GO term frequency S(G_i, P_j) = N_{G_i} / N_D (You 2018, Section 3.3.1)."""

    def __init__(self, freq: np.ndarray | None = None, n_train: int = 0):
        self.freq = None if freq is None else np.asarray(freq, dtype=np.float32)
        self.n_train = int(n_train)

    def fit(self, train_labels: sp.csr_matrix) -> NaiveComponent:
        y = _binarize_labels(train_labels).tocsc()
        n_train = y.shape[0]
        if n_train < 1:
            raise ValueError("NaiveComponent requires at least one training protein")
        counts = np.diff(y.indptr).astype(np.float64)
        self.freq = (counts / float(n_train)).astype(np.float32)
        self.n_train = n_train
        return self

    def predict(self, n_queries: int) -> sp.csr_matrix:
        if self.freq is None:
            raise RuntimeError("NaiveComponent is not fitted")
        cols = np.flatnonzero(self.freq > 0).astype(np.int32)
        k = len(cols)
        if k == 0 or n_queries == 0:
            return sp.csr_matrix((n_queries, len(self.freq)), dtype=np.float32)
        indptr = np.arange(n_queries + 1, dtype=np.int64) * k
        return sp.csr_matrix(
            (np.tile(self.freq[cols], n_queries), np.tile(cols, n_queries), indptr),
            shape=(n_queries, len(self.freq)),
            dtype=np.float32,
        )


@dataclass
class AlignmentHits:
    """Alignment hit table for BLAST-KNN and Net-KNN homology fallback."""

    query: np.ndarray
    target: np.ndarray
    bitscore: np.ndarray
    evalue: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.query = np.asarray(self.query, dtype=str)
        self.target = np.asarray(self.target, dtype=str)
        self.bitscore = np.asarray(self.bitscore, dtype=np.float64)
        if not (len(self.query) == len(self.target) == len(self.bitscore)):
            raise ValueError("Alignment hit columns must have identical lengths")
        if np.any(~np.isfinite(self.bitscore)) or np.any(self.bitscore < 0):
            raise ValueError("Alignment bitscores must be finite and non-negative")
        if self.evalue is not None:
            self.evalue = np.asarray(self.evalue, dtype=np.float64)
            if len(self.evalue) != len(self.query) or np.any(~np.isfinite(self.evalue)):
                raise ValueError("Alignment evalues must match hit count and be finite")


class BlastKNNComponent:
    """BLAST-KNN bit-score weighted kNN component (You 2018, Section 3.3.2)."""

    def __init__(self, max_evalue: float = 0.001):
        self.max_evalue = float(max_evalue)
        self.train_ids: list[str] = []
        self.train_index: dict[str, int] = {}
        self.train_labels: sp.csr_matrix | None = None

    def fit(self, train_ids: Sequence[str], train_labels: sp.csr_matrix) -> BlastKNNComponent:
        self.train_ids = [str(x) for x in train_ids]
        self.train_index = {pid: idx for idx, pid in enumerate(self.train_ids)}
        self.train_labels = _binarize_labels(train_labels)
        return self

    def predict(
        self,
        query_ids: Sequence[str],
        hits: AlignmentHits | None,
    ) -> tuple[sp.csr_matrix, dict[str, int]]:
        if self.train_labels is None:
            raise RuntimeError("BlastKNNComponent is not fitted")
        q_list = [str(x) for x in query_ids]
        n_q = len(q_list)
        n_terms = self.train_labels.shape[1]
        stats = {
            "total_hits": 0 if hits is None else int(len(hits.query)),
            "dropped_evalue": 0,
            "dropped_self": 0,
            "ignored_non_training_target": 0,
            "queries_with_hits": 0,
            "queries_without_hits": n_q,
        }
        if hits is None or len(hits.query) == 0 or n_q == 0:
            return sp.csr_matrix((n_q, n_terms), dtype=np.float32), stats

        q_index = {pid: idx for idx, pid in enumerate(q_list)}
        best_pair: dict[tuple[int, int], float] = {}
        for idx in range(len(hits.query)):
            q_id = str(hits.query[idx])
            qi = q_index.get(q_id)
            if qi is None:
                continue
            t_id = str(hits.target[idx])
            if q_id == t_id:
                stats["dropped_self"] += 1
                continue
            if hits.evalue is not None and float(hits.evalue[idx]) > self.max_evalue:
                stats["dropped_evalue"] += 1
                continue
            ti = self.train_index.get(t_id)
            if ti is None:
                stats["ignored_non_training_target"] += 1
                continue
            b_val = float(hits.bitscore[idx])
            if b_val <= 0.0:
                continue
            pair = (qi, ti)
            if pair not in best_pair or b_val > best_pair[pair]:
                best_pair[pair] = b_val

        if not best_pair:
            return sp.csr_matrix((n_q, n_terms), dtype=np.float32), stats

        rows = np.fromiter((p[0] for p in best_pair), dtype=np.int32, count=len(best_pair))
        cols = np.fromiter((p[1] for p in best_pair), dtype=np.int32, count=len(best_pair))
        weights = np.fromiter(best_pair.values(), dtype=np.float64, count=len(best_pair))
        w_mat = sp.csr_matrix((weights, (rows, cols)), shape=(n_q, len(self.train_ids)), dtype=np.float64)
        denom = np.asarray(w_mat.sum(axis=1)).ravel()
        inv_denom = np.divide(1.0, denom, out=np.zeros_like(denom), where=denom > 0)
        scores = (sp.diags(inv_denom) @ w_mat @ self.train_labels.astype(np.float64)).tocsr()
        scores = scores.astype(np.float32)
        np.clip(scores.data, 0.0, 1.0, out=scores.data)
        scores.eliminate_zeros()
        with_hits = int((denom > 0).sum())
        stats["queries_with_hits"] = with_hits
        stats["queries_without_hits"] = n_q - with_hits
        return scores, stats


class LogisticComponent:
    """One L2-regularized binary logistic regression per GO term (LR-3mer, LR-InterPro, LR-ProFET)."""

    def __init__(
        self,
        *,
        c: float = 1.0,
        max_iter: int = 1000,
        min_positive: int = 2,
        standardize: bool = False,
        seed: int = 42,
    ):
        self.c = float(c)
        self.max_iter = int(max_iter)
        self.min_positive = int(min_positive)
        self.standardize = bool(standardize)
        self.seed = int(seed)
        self.coef: np.ndarray | None = None
        self.intercept: np.ndarray | None = None
        self.prior: np.ndarray | None = None
        self.fitted: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def _transform_features(self, x: sp.spmatrix | np.ndarray, *, fit: bool = False):
        if not self.standardize:
            return sp.csr_matrix(x, dtype=np.float32) if sp.issparse(x) else np.asarray(x, dtype=np.float32)
        arr = np.asarray(x.toarray() if sp.issparse(x) else x, dtype=np.float32)
        if fit:
            self.mean = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
            std = arr.std(axis=0, dtype=np.float64).astype(np.float32)
            self.scale = np.where(std > 1e-8, std, 1.0).astype(np.float32)
        if self.mean is None or self.scale is None:
            raise RuntimeError("Standardizer parameters missing")
        return ((arr - self.mean[None, :]) / self.scale[None, :]).astype(np.float32)

    def fit(self, features: sp.spmatrix | np.ndarray, train_labels: sp.csr_matrix) -> LogisticComponent:
        check_training_allowed()
        from sklearn.linear_model import LogisticRegression

        global _LOGISTIC_HAS_ALPHA
        if _LOGISTIC_HAS_ALPHA is None:
            _LOGISTIC_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters

        x = self._transform_features(features, fit=True)
        y = _binarize_labels(train_labels).tocsc()
        n_samples, n_features = x.shape
        n_terms = y.shape[1]
        if n_samples != y.shape[0]:
            raise ValueError(f"Feature row count {n_samples} != label row count {y.shape[0]}")

        self.coef = np.zeros((n_terms, n_features), dtype=np.float32)
        self.intercept = np.zeros(n_terms, dtype=np.float32)
        self.fitted = np.zeros(n_terms, dtype=bool)
        counts = np.diff(y.indptr).astype(np.float64)
        self.prior = (counts / float(max(n_samples, 1))).astype(np.float32)

        reg_kw = {"alpha": 1.0 / self.c} if _LOGISTIC_HAS_ALPHA else {"C": self.c}
        for t_idx in range(n_terms):
            pos_rows = y.indices[y.indptr[t_idx] : y.indptr[t_idx + 1]]
            if len(pos_rows) < self.min_positive or len(pos_rows) >= n_samples:
                continue
            target = np.zeros(n_samples, dtype=np.int8)
            target[pos_rows] = 1
            clf = LogisticRegression(
                max_iter=self.max_iter,
                random_state=self.seed,
                solver="lbfgs",
                **reg_kw,
            )
            clf.fit(x, target)
            self.coef[t_idx] = np.asarray(clf.coef_, dtype=np.float32).ravel()
            self.intercept[t_idx] = float(np.asarray(clf.intercept_).ravel()[0])
            self.fitted[t_idx] = True
        return self

    def predict(self, features: sp.spmatrix | np.ndarray) -> sp.csr_matrix:
        if self.coef is None or self.intercept is None or self.prior is None or self.fitted is None:
            raise RuntimeError("LogisticComponent is not fitted")
        x = self._transform_features(features, fit=False)
        logits = np.asarray(x @ self.coef.T, dtype=np.float64) + self.intercept[None, :].astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        if not np.all(self.fitted):
            probs[:, ~self.fitted] = self.prior[None, ~self.fitted]
        csr = sp.csr_matrix(probs.astype(np.float32))
        csr.eliminate_zeros()
        return csr


# ---------------------------------------------------------------------------
# Candidate GO Term Generation & pairwise MART Learning-to-Rank (Section 3.4)
# ---------------------------------------------------------------------------


@dataclass
class CandidatePairs:
    """Candidate (protein, GO term) pairs and multi-component score features for LTR."""

    query_indices: np.ndarray  # int32 [n_pairs]
    term_indices: np.ndarray  # int32 [n_pairs]
    features: np.ndarray  # float32 [n_pairs, n_components]
    group_sizes: np.ndarray  # int32 [n_queries]
    component_names: tuple[str, ...]


def generate_candidates(
    component_scores: Sequence[sp.spmatrix | np.ndarray],
    component_names: Sequence[str],
    top_k: int = 30,
) -> CandidatePairs:
    """Implement Step 1 & Step 2 of GOLabeler (You 2018, Sections 3.4.1-3.4.2).

    Step 1: For each protein, select up to ``top_k`` highest positive-scoring GO terms from each
    component (ties broken deterministically by smaller term index) and take their union.
    Step 2: Build an M-dimensional feature vector per (protein, candidate GO term) pair containing
    the score assigned by every component (not zeroed if outside a single component's top-k).
    """
    if not component_scores or len(component_scores) != len(component_names):
        raise ValueError("component_scores and component_names must be non-empty and aligned")
    top_k = int(top_k)
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    csrs = [sp.csr_matrix(m, dtype=np.float32) for m in component_scores]
    n_queries, n_terms = csrs[0].shape
    for idx, mat in enumerate(csrs):
        if mat.shape != (n_queries, n_terms):
            raise ValueError(
                f"Component {component_names[idx]!r} shape {mat.shape} != {(n_queries, n_terms)}"
            )
        if mat.nnz and (
            np.any(~np.isfinite(mat.data)) or np.any(mat.data < -1e-6) or np.any(mat.data > 1.0 + 1e-6)
        ):
            raise ValueError(f"Component {component_names[idx]!r} produced scores outside [0, 1]")

    m_comp = len(csrs)
    q_rows: list[np.ndarray] = []
    t_cols: list[np.ndarray] = []
    feat_blocks: list[np.ndarray] = []
    groups = np.zeros(n_queries, dtype=np.int32)

    for q in range(n_queries):
        cand_union: set[int] = set()
        row_slices: list[tuple[np.ndarray, np.ndarray]] = []
        for mat in csrs:
            lo, hi = mat.indptr[q], mat.indptr[q + 1]
            cols = mat.indices[lo:hi]
            vals = mat.data[lo:hi]
            pos_mask = vals > 0.0
            p_cols = cols[pos_mask]
            p_vals = vals[pos_mask]
            row_slices.append((p_cols, p_vals))
            if len(p_cols) == 0:
                continue
            if len(p_cols) <= top_k:
                cand_union.update(p_cols.tolist())
            else:
                order = np.lexsort((p_cols, -p_vals))[:top_k]
                cand_union.update(p_cols[order].tolist())

        if not cand_union:
            continue
        sorted_cands = np.asarray(sorted(cand_union), dtype=np.int32)
        g_size = len(sorted_cands)
        groups[q] = g_size
        block = np.zeros((g_size, m_comp), dtype=np.float32)
        for c_idx, (p_cols, p_vals) in enumerate(row_slices):
            if len(p_cols) == 0:
                continue
            # p_cols is sorted in canonical CSR; intersect via searchsorted
            pos = np.searchsorted(sorted_cands, p_cols)
            in_bounds = pos < g_size
            valid_idx = np.flatnonzero(in_bounds)
            matched = valid_idx[sorted_cands[pos[valid_idx]] == p_cols[valid_idx]]
            if len(matched):
                block[pos[matched], c_idx] = np.clip(p_vals[matched], 0.0, 1.0)
        q_rows.append(np.full(g_size, q, dtype=np.int32))
        t_cols.append(sorted_cands)
        feat_blocks.append(block)

    if q_rows:
        query_indices = np.concatenate(q_rows)
        term_indices = np.concatenate(t_cols)
        features = np.vstack(feat_blocks)
    else:
        query_indices = np.zeros(0, dtype=np.int32)
        term_indices = np.zeros(0, dtype=np.int32)
        features = np.zeros((0, m_comp), dtype=np.float32)

    return CandidatePairs(
        query_indices=query_indices,
        term_indices=term_indices,
        features=features,
        group_sizes=groups,
        component_names=tuple(str(c) for c in component_names),
    )


def extract_pair_labels(
    labels: sp.csr_matrix,
    query_indices: np.ndarray,
    term_indices: np.ndarray,
) -> np.ndarray:
    """Lookup binary ground-truth labels for candidate (query, term) pairs."""
    if len(query_indices) == 0:
        return np.zeros(0, dtype=np.int32)
    y = _binarize_labels(labels)
    n_cols = y.shape[1]
    pair_keys = query_indices.astype(np.int64) * n_cols + term_indices.astype(np.int64)
    if y.nnz == 0:
        return np.zeros(len(pair_keys), dtype=np.int32)
    true_rows = np.repeat(np.arange(y.shape[0], dtype=np.int64), np.diff(y.indptr))
    true_keys = true_rows * n_cols + y.indices.astype(np.int64)
    pos = np.minimum(np.searchsorted(true_keys, pair_keys), len(true_keys) - 1)
    return (true_keys[pos] == pair_keys).astype(np.int32)


class PairwiseRanker:
    """Step 3 of GOLabeler / NetGO: MART learning-to-rank model over candidate GO terms."""

    def __init__(
        self,
        *,
        max_depth: int = 4,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        objective: str = "rank:pairwise",
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        reg_lambda: float = 1.0,
        score_transform: str = "sigmoid",
        seed: int = 42,
    ):
        if objective not in LTR_OBJECTIVES:
            raise ValueError(f"Unsupported LTR objective {objective!r}; expected one of {LTR_OBJECTIVES}")
        self.max_depth = int(max_depth)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.objective = str(objective)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.reg_lambda = float(reg_lambda)
        self.score_transform = str(score_transform)
        self.seed = int(seed)
        self.model_str: str | None = None
        self.transform_params: dict[str, float] = {}
        self.feature_importances: list[float] = []

    def fit(self, candidates: CandidatePairs, ltr_labels: sp.csr_matrix) -> PairwiseRanker:
        check_training_allowed()
        import xgboost as xgb

        active_groups = candidates.group_sizes[candidates.group_sizes > 0]
        if len(candidates.features) == 0 or len(active_groups) == 0:
            raise ValueError("No candidate GO terms generated on LTR partition; cannot fit ranker")
        y = extract_pair_labels(ltr_labels, candidates.query_indices, candidates.term_indices)
        n_pos = int(y.sum())
        if n_pos == 0:
            raise ValueError("LTR candidate pairs contain zero positive ground-truth annotations")
        if n_pos == len(y):
            raise ValueError("LTR candidate pairs contain no negative examples for ranking")

        if self.objective == "binary:logistic":
            training = xgb.DMatrix(candidates.features, label=y, nthread=1)
        else:
            training = xgb.DMatrix(candidates.features, label=y, group=active_groups, nthread=1)
        booster = xgb.train(
            {
                "objective": self.objective,
                "max_depth": self.max_depth,
                "eta": self.learning_rate,
                "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree,
                "lambda": self.reg_lambda,
                "seed": self.seed,
                "nthread": 1,
                "tree_method": "hist",
            },
            training,
            num_boost_round=self.n_estimators,
        )
        self.model_str = booster.save_raw(raw_format="json").decode("utf-8")
        importance = booster.get_score(importance_type="total_gain")
        gains = np.array([importance.get(f"f{i}", 0.0) for i in range(candidates.features.shape[1])])
        total_gain = float(gains.sum())
        self.feature_importances = (gains / total_gain).tolist() if total_gain > 0 else [0.0] * len(gains)

        raw = np.asarray(booster.inplace_predict(candidates.features), dtype=np.float64)
        if self.score_transform == "sigmoid":
            self.transform_params = {"scale": 1.0, "bias": 0.0}
        elif self.score_transform == "platt":
            from sklearn.linear_model import LogisticRegression

            global _LOGISTIC_HAS_ALPHA
            if _LOGISTIC_HAS_ALPHA is None:
                _LOGISTIC_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters
            reg_kw = {"alpha": 1.0} if _LOGISTIC_HAS_ALPHA else {"C": 1.0}
            cal = LogisticRegression(max_iter=500, random_state=self.seed, **reg_kw)
            cal.fit(raw[:, None], y)
            slope = float(np.asarray(cal.coef_).ravel()[0])
            bias = float(np.asarray(cal.intercept_).ravel()[0])
            if slope > 1e-8:
                self.transform_params = {"scale": slope, "bias": bias}
            else:
                self.transform_params = {"scale": 1.0, "bias": 0.0}
        elif self.score_transform == "minmax":
            lo, hi = float(raw.min()), float(raw.max())
            self.transform_params = {"min": lo, "max": hi if hi > lo else lo + 1.0}
        return self

    def predict_pairs(self, candidates: CandidatePairs) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(raw_margins, calibrated_scores_in_0_1)`` for candidate pairs."""
        if self.model_str is None:
            raise RuntimeError("PairwiseRanker is not fitted")
        import xgboost as xgb

        if len(candidates.features) == 0:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty
        booster = xgb.Booster()
        booster.load_model(bytearray(self.model_str, "utf-8"))
        booster.set_param({"nthread": 1})
        raw = np.asarray(booster.inplace_predict(candidates.features), dtype=np.float64)
        if self.score_transform in ("sigmoid", "platt"):
            scale = float(self.transform_params.get("scale", 1.0))
            bias = float(self.transform_params.get("bias", 0.0))
            scores = 1.0 / (1.0 + np.exp(-np.clip(scale * raw + bias, -60.0, 60.0)))
        else:
            lo = float(self.transform_params["min"])
            hi = float(self.transform_params["max"])
            norm = (raw - lo) / max(hi - lo, 1e-12)
            scores = np.clip(0.01 + 0.98 * norm, 1e-6, 1.0)
        return raw.astype(np.float32), scores.astype(np.float32)

    def predict_matrix(
        self,
        candidates: CandidatePairs,
        n_queries: int,
        n_terms: int,
    ) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
        raw, scores = self.predict_pairs(candidates)
        mat = sp.csr_matrix(
            (scores, (candidates.query_indices, candidates.term_indices)),
            shape=(n_queries, n_terms),
            dtype=np.float32,
        )
        mat.eliminate_zeros()
        return mat, raw, scores


# ---------------------------------------------------------------------------
# Reference Ensemble Baselines from You 2018 Sec. 3.5 & You 2019 Sec. 3.6
# ---------------------------------------------------------------------------


def combine_one_vote(scores: Sequence[sp.spmatrix | np.ndarray]) -> sp.csr_matrix:
    """One-vote baseline: S(G_i, P_j) = max_k S_k(G_i, P_j) (You 2018, Section 3.5.1)."""
    if not scores:
        raise ValueError("Expected at least one component score matrix")
    out = sp.csr_matrix(scores[0], dtype=np.float32)
    for mat in scores[1:]:
        out = out.maximum(sp.csr_matrix(mat, dtype=np.float32))
    return out.tocsr()


def combine_weighted_voting(
    scores: Sequence[sp.spmatrix | np.ndarray],
    weights: Sequence[float] | None = None,
) -> sp.csr_matrix:
    """Weighted voting baseline: sum_k w_k S_k / sum_k w_k (You 2018, Section 3.5.2)."""
    if not scores:
        raise ValueError("Expected at least one component score matrix")
    w = np.ones(len(scores), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(w) != len(scores) or np.any(w < 0) or float(w.sum()) <= 0:
        raise ValueError("Component weights must be non-negative with positive sum")
    w = w / float(w.sum())
    acc = sp.csr_matrix(scores[0].shape, dtype=np.float32)
    for weight, mat in zip(w.tolist(), scores):
        if weight > 0:
            acc = acc + float(weight) * sp.csr_matrix(mat, dtype=np.float32)
    out = acc.tocsr().astype(np.float32)
    np.clip(out.data, 0.0, 1.0, out=out.data)
    out.eliminate_zeros()
    return out


def combine_consensus(scores: Sequence[sp.spmatrix | np.ndarray], alpha: float = 1.0) -> sp.csr_matrix:
    """Consensus baseline: 1 - prod_k (1 - alpha * S_k) (You 2018 Eq. 1; You 2019 Eq. 2)."""
    if not scores:
        raise ValueError("Expected at least one component score matrix")
    alpha_f = float(alpha)
    if not 0.0 <= alpha_f <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    csrs = [sp.csr_matrix(m, dtype=np.float32) for m in scores]
    n, t = csrs[0].shape
    keys = np.unique(
        np.concatenate(
            [
                np.repeat(np.arange(n, dtype=np.int64), np.diff(m.indptr)) * t + m.indices.astype(np.int64)
                for m in csrs
                if m.nnz > 0
            ]
            or [np.zeros(0, dtype=np.int64)]
        )
    )
    if len(keys) == 0:
        return sp.csr_matrix((n, t), dtype=np.float32)
    complement = np.ones(len(keys), dtype=np.float64)
    for m in csrs:
        if m.nnz == 0:
            continue
        mk = np.repeat(np.arange(n, dtype=np.int64), np.diff(m.indptr)) * t + m.indices.astype(np.int64)
        pos = np.searchsorted(keys, mk)
        complement[pos] *= 1.0 - alpha_f * np.clip(m.data.astype(np.float64), 0.0, 1.0)
    vals = np.clip(1.0 - complement, 0.0, 1.0).astype(np.float32)
    out = sp.csr_matrix((vals, (keys // t, keys % t)), shape=(n, t), dtype=np.float32)
    out.eliminate_zeros()
    return out


# ---------------------------------------------------------------------------
# Evaluation helpers (CAFA protein-centric Fmax and pair-sorted AUPR)
# ---------------------------------------------------------------------------


def protein_centric_fmax(pred: sp.spmatrix | np.ndarray, truth: sp.spmatrix | np.ndarray) -> dict[str, float]:
    """Compute CAFA protein-centric Fmax and optimal threshold (You 2018 Sec. 4.2; You 2019 Sec. 4.2)."""
    p_mat = sp.csr_matrix(pred, dtype=np.float32).toarray()
    y_mat = sp.csr_matrix(truth, dtype=np.float32).toarray() > 0
    true_counts = y_mat.sum(axis=1)
    valid = true_counts > 0
    if not np.any(valid):
        return {"fmax": 0.0, "threshold": 1.0, "evaluated_proteins": 0}
    p_mat = p_mat[valid]
    y_mat = y_mat[valid]
    true_counts = true_counts[valid].astype(np.float64)
    n_t = float(len(true_counts))

    distinct = np.unique(p_mat[p_mat > 0.0])
    grid = np.arange(0.01, 1.00, 0.01, dtype=np.float32)
    thresholds = np.unique(np.concatenate([grid, distinct]))
    if len(thresholds) == 0:
        return {"fmax": 0.0, "threshold": 1.0, "evaluated_proteins": int(n_t)}
    if len(thresholds) > 512:
        q_grid = np.quantile(distinct, np.linspace(0.0, 1.0, 256)).astype(np.float32)
        thresholds = np.unique(np.concatenate([grid, q_grid]))

    best_f = 0.0
    best_tau = float(thresholds[0])
    for tau in thresholds.tolist():
        calls = p_mat >= tau
        pred_counts = calls.sum(axis=1)
        active = pred_counts > 0
        if not np.any(active):
            continue
        tp = (calls & y_mat).sum(axis=1).astype(np.float64)
        pr = float((tp[active] / pred_counts[active]).mean())
        rc = float((tp / true_counts).sum() / n_t)
        if pr + rc > 0.0:
            f1 = 2.0 * pr * rc / (pr + rc)
            if f1 > best_f:
                best_f = f1
                best_tau = float(tau)
    return {"fmax": float(best_f), "threshold": best_tau, "evaluated_proteins": int(n_t)}


def pair_sorted_aupr(pred: sp.spmatrix | np.ndarray, truth: sp.spmatrix | np.ndarray) -> float:
    """Compute micro pair-sorted precision-recall AUC (NetGO You 2019 Section 4.2)."""
    from sklearn.metrics import average_precision_score

    p_flat = sp.csr_matrix(pred, dtype=np.float32).toarray().ravel()
    y_flat = (sp.csr_matrix(truth, dtype=np.float32).toarray().ravel() > 0).astype(np.int8)
    if y_flat.sum() == 0:
        return 0.0
    return float(average_precision_score(y_flat, p_flat))


# ---------------------------------------------------------------------------
# Input discovery & loading from ``root`` (preferring allow_pickle=False NPZ)
# ---------------------------------------------------------------------------


def find_input_file(root: Path, aspect: str, candidates: Sequence[str]) -> Path | None:
    """Locate an input file under ``root/<aspect>/``, ``root/<aspect>_<name>``, or ``root/<name>``."""
    for name in candidates:
        for path in (root / aspect / name, root / f"{aspect}_{name}", root / name):
            if path.is_file():
                return path
    return None


def load_sequences_input(root: Path, aspect: str) -> dict[str, str] | None:
    """Load protein sequences from ``sequences.npz`` (allow_pickle=False) or ``sequences.fasta``."""
    npz_path = find_input_file(root, aspect, ("sequences.npz",))
    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as z:
            ids = [str(x) for x in z["ids"].tolist()]
            seqs = [str(x) for x in z["sequences"].tolist()]
        if len(ids) != len(seqs) or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid sequences archive {npz_path}")
        return dict(zip(ids, seqs))

    fa_path = find_input_file(root, aspect, ("sequences.fasta", "sequences.fa"))
    if fa_path is not None:
        records: dict[str, list[str]] = {}
        current: str | None = None
        for raw_line in fa_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                pid = line[1:].split()[0]
                if pid in records:
                    raise ValueError(f"Duplicate FASTA sequence ID {pid!r} in {fa_path}")
                records[pid] = []
                current = pid
            else:
                if current is None:
                    raise ValueError(f"Malformed FASTA {fa_path}: sequence line before header")
                records[current].append(line)
        return {pid: "".join(chunks) for pid, chunks in records.items()}
    return None


def load_alignment_hits_input(
    root: Path,
    aspect: str,
    names_npz: Sequence[str] = ("blast_hits.npz", "hits.npz"),
    names_tsv: Sequence[str] = ("blast_hits.tsv", "hits.tsv"),
) -> AlignmentHits | None:
    """Load BLAST/DIAMOND alignment hits from NPZ (allow_pickle=False) or TSV."""
    npz_path = find_input_file(root, aspect, names_npz)
    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as z:
            ev = z["evalue"] if "evalue" in z else None
            return AlignmentHits(z["query"], z["target"], z["bitscore"], ev)

    tsv_path = find_input_file(root, aspect, names_tsv)
    if tsv_path is not None:
        q_list, t_list, b_list, e_list = [], [], [], []
        has_ev = False
        for raw in tsv_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if parts[0] == "query" and parts[1] == "target":
                continue
            if len(parts) < 3:
                raise ValueError(f"Expected >= 3 columns (query, target, bitscore[, evalue]) in {tsv_path}")
            q_list.append(parts[0])
            t_list.append(parts[1])
            b_list.append(float(parts[2]))
            if len(parts) >= 4:
                has_ev = True
                e_list.append(float(parts[3]))
        if has_ev and len(e_list) != len(q_list):
            raise ValueError(f"Inconsistent evalue column presence in {tsv_path}")
        return AlignmentHits(q_list, t_list, b_list, e_list if has_ev else None)
    return None


def load_feature_table_input(
    root: Path,
    aspect: str,
    stem: str,
    train_ids: Sequence[str],
    all_ids: Sequence[str],
) -> tuple[dict[str, int], sp.csr_matrix] | None:
    """Load protein feature matrix from ``<stem>.npz`` or ``<stem>.tsv`` aligned to ``all_ids``."""
    npz_path = find_input_file(root, aspect, (f"{stem}.npz",))
    if npz_path is not None:
        with np.load(npz_path, allow_pickle=False) as z:
            ids = [str(x) for x in z["ids"].tolist()]
            mat = load_matrix_from_npz(z, "features")
            if mat is None:
                raise ValueError(
                    f"{npz_path} must contain 'features' or 'features_{{data,indices,indptr,shape}}'"
                )
        if len(ids) != mat.shape[0] or len(set(ids)) != len(ids):
            raise ValueError(f"Feature row IDs in {npz_path} do not match matrix rows")
        id_map = {pid: idx for idx, pid in enumerate(ids)}
        missing = [pid for pid in all_ids if pid not in id_map]
        if missing:
            raise ValueError(
                f"Feature matrix {npz_path} missing {len(missing)} protein(s), e.g. {missing[:3]}"
            )
        ordered = mat[[id_map[pid] for pid in all_ids]].tocsr()
        return {pid: i for i, pid in enumerate(all_ids)}, ordered

    tsv_path = find_input_file(root, aspect, (f"{stem}.tsv",))
    if tsv_path is not None:
        # Build binary vocabulary strictly from training proteins to avoid test signature leakage
        train_set = set(train_ids)
        pairs: list[tuple[str, str]] = []
        train_sigs: set[str] = set()
        for raw in tsv_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) < 2 or (parts[0] == "protein" and parts[1] in ("signature", "domain", "interpro")):
                continue
            pid, sig = parts[0], parts[1]
            pairs.append((pid, sig))
            if pid in train_set:
                train_sigs.add(sig)
        vocab = {sig: j for j, sig in enumerate(sorted(train_sigs))}
        row_map = {pid: i for i, pid in enumerate(all_ids)}
        rows, cols = [], []
        for pid, sig in pairs:
            r = row_map.get(pid)
            c = vocab.get(sig)
            if r is not None and c is not None:
                rows.append(r)
                cols.append(c)
        mat = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(len(all_ids), max(len(vocab), 1)),
            dtype=np.float32,
        )
        mat = _binarize_labels(mat)
        return row_map, mat
    return None


def load_precomputed_components(
    root: Path,
    aspect: str,
    component_names: Sequence[str],
    ltr_ids: Sequence[str],
    test_ids: Sequence[str],
    terms: Sequence[str],
) -> dict[str, tuple[sp.csr_matrix, sp.csr_matrix]]:
    """Load any precomputed base component score matrices for ``ltr`` and ``test``."""
    loaded: dict[str, tuple[sp.csr_matrix, sp.csr_matrix]] = {}
    bundle_path = find_input_file(root, aspect, ("components.npz",))
    bundle = np.load(bundle_path, allow_pickle=False) if bundle_path is not None else None
    try:
        term_list = list(terms)
        for comp in component_names:
            comp_file = find_input_file(root, aspect, (f"component_{comp}.npz",))
            if comp_file is not None:
                with np.load(comp_file, allow_pickle=False) as z:
                    loaded[comp] = _extract_precomputed_pair(z, "", ltr_ids, test_ids, term_list, comp_file)
            elif bundle is not None:
                has_ltr = load_matrix_from_npz(bundle, f"{comp}_ltr") is not None
                has_test = load_matrix_from_npz(bundle, f"{comp}_test") is not None
                if has_ltr and has_test:
                    loaded[comp] = _extract_precomputed_pair(
                        bundle, f"{comp}_", ltr_ids, test_ids, term_list, bundle_path
                    )
    finally:
        if bundle is not None:
            bundle.close()
    return loaded


def _align_score_matrix(
    mat: sp.csr_matrix,
    src_ids: list[str],
    src_terms: list[str],
    target_ids: Sequence[str],
    target_terms: Sequence[str],
    source_label: Any,
) -> sp.csr_matrix:
    id_map = {p: i for i, p in enumerate(src_ids)}
    miss = [p for p in target_ids if p not in id_map]
    if miss:
        raise ValueError(f"Precomputed scores in {source_label} missing proteins, e.g. {miss[:3]}")
    row_sel = mat[[id_map[p] for p in target_ids]].tocsc()
    term_map = {t: j for j, t in enumerate(src_terms)}
    col_indices = [term_map.get(t, -1) for t in target_terms]
    if all(c >= 0 for c in col_indices):
        return row_sel[:, col_indices].tocsr()
    ext = sp.hstack([row_sel, sp.csc_matrix((row_sel.shape[0], 1), dtype=np.float32)], format="csc")
    mapped = [c if c >= 0 else row_sel.shape[1] for c in col_indices]
    return ext[:, mapped].tocsr()


def _extract_precomputed_pair(
    z: Mapping[str, np.ndarray],
    prefix: str,
    ltr_ids: Sequence[str],
    test_ids: Sequence[str],
    terms: list[str],
    source_label: Any,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    src_terms = [str(x) for x in z["terms"].tolist()] if "terms" in z else terms
    ltr_mat = load_matrix_from_npz(z, f"{prefix}ltr")
    test_mat = load_matrix_from_npz(z, f"{prefix}test")
    if ltr_mat is None or test_mat is None:
        raise ValueError(
            f"Missing precomputed ltr/test matrices for {prefix or 'component'} in {source_label}"
        )
    src_ltr_ids = [str(x) for x in z["ltr_ids"].tolist()] if "ltr_ids" in z else list(ltr_ids)
    src_test_ids = [str(x) for x in z["test_ids"].tolist()] if "test_ids" in z else list(test_ids)
    if ltr_mat.shape != (len(src_ltr_ids), len(src_terms)):
        raise ValueError(f"Precomputed LTR matrix shape mismatch in {source_label}")
    if test_mat.shape != (len(src_test_ids), len(src_terms)):
        raise ValueError(f"Precomputed test matrix shape mismatch in {source_label}")
    return (
        _align_score_matrix(ltr_mat, src_ltr_ids, src_terms, ltr_ids, terms, source_label),
        _align_score_matrix(test_mat, src_test_ids, src_terms, test_ids, terms, source_label),
    )


def load_dataset_and_dag(
    root: Path,
    aspect: str,
    *,
    use_ltr2: bool = True,
    propagate_labels: bool = True,
    min_term_count: int = 1,
) -> tuple[SplitData, TermDAG | None, str, list[str]]:
    """Load split archive and optional GO hierarchy from ``root``, returning validated split & DAG."""
    ds_path = find_input_file(root, aspect, ("dataset.npz",))
    if ds_path is None:
        raise FileNotFoundError(
            f"No dataset.npz found under {root} (checked {root / aspect / 'dataset.npz'}, "
            f"{root / f'{aspect}_dataset.npz'}, and {root / 'dataset.npz'})"
        )

    with np.load(ds_path, allow_pickle=False) as z:
        train_ids = z["train_ids"].tolist()
        ltr_key = "ltr1_ids" if "ltr1_ids" in z else ("ltr_ids" if "ltr_ids" in z else "valid_ids")
        ltr_lbl_key = (
            "ltr1_labels"
            if load_matrix_from_npz(z, "ltr1_labels") is not None
            else ("ltr_labels" if load_matrix_from_npz(z, "ltr_labels") is not None else "valid_labels")
        )
        if ltr_key not in z:
            raise ValueError(f"{ds_path} must provide 'ltr1_ids' (or 'ltr_ids' / 'valid_ids')")
        ltr1_ids = z[ltr_key].tolist()
        test_ids = z["test_ids"].tolist()
        terms = z["terms"].tolist()

        train_labels = load_matrix_from_npz(z, "train_labels")
        ltr1_labels = load_matrix_from_npz(z, ltr_lbl_key)
        if train_labels is None or ltr1_labels is None:
            raise ValueError(f"{ds_path} must provide train_labels and {ltr_lbl_key}")
        ltr2_ids = z["ltr2_ids"].tolist() if "ltr2_ids" in z else None
        ltr2_labels = load_matrix_from_npz(z, "ltr2_labels")
        test_labels = load_matrix_from_npz(z, "test_labels")

        tr_ts = z["train_timestamps"] if "train_timestamps" in z else None
        l1_ts_key = "ltr1_timestamps" if "ltr1_timestamps" in z else "ltr_timestamps"
        l1_ts = z[l1_ts_key] if l1_ts_key in z else None
        l2_ts = z["ltr2_timestamps"] if "ltr2_timestamps" in z else None
        te_ts = z["test_timestamps"] if "test_timestamps" in z else None

    split = validate_temporal_split(
        train_ids=train_ids,
        train_labels=train_labels,
        ltr1_ids=ltr1_ids,
        ltr1_labels=ltr1_labels,
        ltr2_ids=ltr2_ids,
        ltr2_labels=ltr2_labels,
        test_ids=test_ids,
        test_labels=test_labels,
        terms=terms,
        use_ltr2=use_ltr2,
        train_timestamps=tr_ts,
        ltr1_timestamps=l1_ts,
        ltr2_timestamps=l2_ts,
        test_timestamps=te_ts,
    )

    limitations: list[str] = []
    obo_path = find_input_file(root, aspect, ("ontology.obo", "go.obo", "go-basic.obo"))
    edges_npz = find_input_file(root, aspect, ("ontology_edges.npz",))
    edges_tsv = find_input_file(root, aspect, ("ontology_edges.tsv",))
    dag: TermDAG | None = None
    ontology_id = f"go:{aspect}:custom"

    if obo_path is not None:
        from .ontology import Ontology

        ont = Ontology.load(obo_path, relations=("is_a", "part_of"))
        ontology_id = ont.release_id
        dag = TermDAG.from_obo(obo_path, split.terms, aspect)
    elif edges_npz is not None:
        with np.load(edges_npz, allow_pickle=False) as ez:
            edges = list(zip(ez["child_terms"].tolist(), ez["parent_terms"].tolist()))
            if "ontology_id" in ez:
                ontology_id = str(ez["ontology_id"])
        dag = TermDAG(split.terms, edges)
    elif edges_tsv is not None:
        parsed_edges: list[tuple[str, str]] = []
        for raw in edges_tsv.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) >= 2 and not (parts[0] == "child" and parts[1] == "parent"):
                parsed_edges.append((parts[0], parts[1]))
        dag = TermDAG(split.terms, parsed_edges)
    else:
        limitations.append(
            "No ontology OBO or DAG edge file provided; labels and predictions were not true-path propagated"
        )

    if dag is not None and propagate_labels:
        split.train_labels = dag.propagate_max(split.train_labels, binary=True)
        split.ltr_labels = dag.propagate_max(split.ltr_labels, binary=True)
        if split.test_labels is not None:
            split.test_labels = dag.propagate_max(split.test_labels, binary=True)

    # Filter active training GO vocabulary to terms appearing >= min_term_count times in train (D)
    train_csc = split.train_labels.tocsc()
    term_counts = np.diff(train_csc.indptr)
    keep_cols = np.flatnonzero(term_counts >= int(min_term_count))
    if len(keep_cols) == 0:
        raise ValueError(f"No GO terms in training partition meet min_term_count={min_term_count}")
    if len(keep_cols) < len(split.terms):
        kept_terms = [split.terms[i] for i in keep_cols.tolist()]
        split.train_labels = split.train_labels.tocsc()[:, keep_cols].tocsr()
        split.ltr_labels = split.ltr_labels.tocsc()[:, keep_cols].tocsr()
        if split.test_labels is not None:
            split.test_labels = split.test_labels.tocsc()[:, keep_cols].tocsr()
        split.terms = kept_terms
        if dag is not None:
            kept_set = set(kept_terms)
            sub_edges = [
                (dag.terms[c], dag.terms[p])
                for c in range(len(dag.terms))
                for p in dag.parents[c]
                if dag.terms[c] in kept_set and dag.terms[p] in kept_set
            ]
            dag = TermDAG(kept_terms, sub_edges)

    return split, dag, ontology_id, limitations


# ---------------------------------------------------------------------------
# Sequence component builder & model persistence
# ---------------------------------------------------------------------------


def build_sequence_components(
    root: Path,
    aspect: str,
    split: SplitData,
    cfg: Mapping[str, Any],
    precomputed: Mapping[str, tuple[sp.csr_matrix, sp.csr_matrix]],
    component_names: Sequence[str],
) -> tuple[
    dict[str, tuple[sp.csr_matrix, sp.csr_matrix]],
    dict[str, dict[str, Any]],
    dict[str, np.ndarray],
    list[str],
]:
    """Fit or load the requested GOLabeler sequence components on ``train`` and score ``ltr``/``test``."""
    scores: dict[str, tuple[sp.csr_matrix, sp.csr_matrix]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    state_arrays: dict[str, np.ndarray] = {}
    limitations: list[str] = []

    all_ids = split.train_ids + split.ltr_ids + split.test_ids
    n_train = len(split.train_ids)
    n_ltr = len(split.ltr_ids)
    seq_map: dict[str, str] | None = None

    def require_sequences() -> dict[str, str]:
        nonlocal seq_map
        if seq_map is None:
            seq_map = load_sequences_input(root, aspect)
        if seq_map is None:
            raise FileNotFoundError(
                f"Protein sequences (sequences.npz or sequences.fasta) required under {root}"
            )
        missing = [pid for pid in all_ids if pid not in seq_map]
        if missing:
            raise ValueError(f"Sequences missing {len(missing)} protein(s), e.g. {missing[:3]}")
        return seq_map

    for comp in component_names:
        if comp in precomputed:
            ltr_s, test_s = precomputed[comp]
            scores[comp] = (ltr_s, test_s)
            diagnostics[comp] = {
                "source": "precomputed_scores",
                "ltr_nnz": int(ltr_s.nnz),
                "test_nnz": int(test_s.nnz),
            }
            continue

        if comp == "naive":
            naive = NaiveComponent().fit(split.train_labels)
            ltr_s = naive.predict(n_ltr)
            test_s = naive.predict(len(split.test_ids))
            scores[comp] = (ltr_s, test_s)
            assert naive.freq is not None
            state_arrays["naive_freq"] = naive.freq
            state_arrays["naive_n_train"] = np.asarray(naive.n_train, dtype=np.int64)
            diagnostics[comp] = {
                "source": "fitted_from_train_labels",
                "nonzero_terms": int((naive.freq > 0).sum()),
            }

        elif comp == "blast_knn":
            hits = load_alignment_hits_input(root, aspect)
            if hits is None:
                raise FileNotFoundError(f"blast_knn requires blast_hits.npz or blast_hits.tsv under {root}")
            bknn = BlastKNNComponent(max_evalue=cfg["blast_max_evalue"]).fit(
                split.train_ids, split.train_labels
            )
            ltr_s, ltr_st = bknn.predict(split.ltr_ids, hits)
            test_s, test_st = bknn.predict(split.test_ids, hits)
            scores[comp] = (ltr_s, test_s)
            state_arrays["train_ids"] = np.asarray(split.train_ids, dtype=str)
            state_arrays.update(csr_to_npz_dict(split.train_labels, "train_labels"))
            diagnostics[comp] = {
                "source": "fitted_from_alignment_hits",
                "max_evalue": float(cfg["blast_max_evalue"]),
                "ltr": ltr_st,
                "test": test_st,
            }

        elif comp == "lr_3mer":
            seqs = require_sequences()
            x_tr = extract_kmer_frequencies([seqs[p] for p in split.train_ids], k=cfg["kmer_size"])
            x_ltr = extract_kmer_frequencies([seqs[p] for p in split.ltr_ids], k=cfg["kmer_size"])
            x_te = extract_kmer_frequencies([seqs[p] for p in split.test_ids], k=cfg["kmer_size"])
            lr = LogisticComponent(
                c=cfg["logistic_c"],
                max_iter=cfg["logistic_max_iter"],
                min_positive=cfg["logistic_min_positive"],
                standardize=False,
                seed=cfg["seed"],
            ).fit(x_tr, split.train_labels)
            scores[comp] = (lr.predict(x_ltr), lr.predict(x_te))
            _store_lr_arrays(state_arrays, comp, lr)
            assert lr.fitted is not None
            diagnostics[comp] = {
                "source": "fitted_from_sequences",
                "n_features": int(x_tr.shape[1]),
                "terms_fitted": int(lr.fitted.sum()),
                "terms_prior_fallback": int((~lr.fitted).sum()),
            }

        elif comp == "lr_interpro":
            loaded_ipr = load_feature_table_input(root, aspect, "interpro", split.train_ids, all_ids)
            if loaded_ipr is None:
                raise FileNotFoundError(f"lr_interpro requires interpro.npz or interpro.tsv under {root}")
            _, x_all = loaded_ipr
            x_tr = x_all[:n_train]
            x_ltr = x_all[n_train : n_train + n_ltr]
            x_te = x_all[n_train + n_ltr :]
            lr = LogisticComponent(
                c=cfg["logistic_c"],
                max_iter=cfg["logistic_max_iter"],
                min_positive=cfg["logistic_min_positive"],
                standardize=False,
                seed=cfg["seed"],
            ).fit(x_tr, split.train_labels)
            scores[comp] = (lr.predict(x_ltr), lr.predict(x_te))
            _store_lr_arrays(state_arrays, comp, lr)
            assert lr.fitted is not None
            diagnostics[comp] = {
                "source": "fitted_from_interpro_features",
                "n_features": int(x_tr.shape[1]),
                "terms_fitted": int(lr.fitted.sum()),
                "terms_prior_fallback": int((~lr.fitted).sum()),
            }

        elif comp == "lr_profet":
            loaded_pf = load_feature_table_input(root, aspect, "profet", split.train_ids, all_ids)
            if loaded_pf is not None:
                _, x_all = loaded_pf
                x_tr = x_all[:n_train]
                x_ltr = x_all[n_train : n_train + n_ltr]
                x_te = x_all[n_train + n_ltr :]
                feat_source = "fitted_from_profet_features"
                standardize = True
            elif cfg["biophysical_fallback"]:
                seqs = require_sequences()
                x_tr = extract_biophysical_features([seqs[p] for p in split.train_ids])
                x_ltr = extract_biophysical_features([seqs[p] for p in split.ltr_ids])
                x_te = extract_biophysical_features([seqs[p] for p in split.test_ids])
                feat_source = "fitted_from_builtin_biophysical_features"
                standardize = True
                limitations.append(
                    "lr_profet used built-in 66-feature biophysical sequence descriptors because "
                    "precomputed external ProFET (1,170 features) was not supplied in profet.npz"
                )
            else:
                raise FileNotFoundError(
                    f"lr_profet requires profet.npz under {root} when biophysical_fallback=False"
                )
            lr = LogisticComponent(
                c=cfg["logistic_c"],
                max_iter=cfg["logistic_max_iter"],
                min_positive=cfg["logistic_min_positive"],
                standardize=standardize,
                seed=cfg["seed"],
            ).fit(x_tr, split.train_labels)
            scores[comp] = (lr.predict(x_ltr), lr.predict(x_te))
            _store_lr_arrays(state_arrays, comp, lr)
            assert lr.fitted is not None
            diagnostics[comp] = {
                "source": feat_source,
                "n_features": int(x_tr.shape[1]),
                "terms_fitted": int(lr.fitted.sum()),
                "terms_prior_fallback": int((~lr.fitted).sum()),
            }
        else:
            raise ValueError(f"Unsupported sequence component {comp!r}")

    return scores, diagnostics, state_arrays, limitations


def _store_lr_arrays(state: dict[str, np.ndarray], name: str, lr: LogisticComponent) -> None:
    assert lr.coef is not None and lr.intercept is not None and lr.prior is not None and lr.fitted is not None
    state[f"{name}_coef"] = lr.coef
    state[f"{name}_intercept"] = lr.intercept
    state[f"{name}_prior"] = lr.prior
    state[f"{name}_fitted"] = lr.fitted
    if lr.mean is not None and lr.scale is not None:
        state[f"{name}_mean"] = lr.mean
        state[f"{name}_scale"] = lr.scale


def _load_lr_from_state(z: Mapping[str, np.ndarray], name: str, cfg: Mapping[str, Any]) -> LogisticComponent:
    has_std = f"{name}_mean" in z and f"{name}_scale" in z
    lr = LogisticComponent(
        c=cfg["logistic_c"],
        max_iter=cfg["logistic_max_iter"],
        min_positive=cfg["logistic_min_positive"],
        standardize=has_std,
        seed=cfg["seed"],
    )
    lr.coef = np.asarray(z[f"{name}_coef"], dtype=np.float32)
    lr.intercept = np.asarray(z[f"{name}_intercept"], dtype=np.float32)
    lr.prior = np.asarray(z[f"{name}_prior"], dtype=np.float32)
    lr.fitted = np.asarray(z[f"{name}_fitted"], dtype=bool)
    if has_std:
        lr.mean = np.asarray(z[f"{name}_mean"], dtype=np.float32)
        lr.scale = np.asarray(z[f"{name}_scale"], dtype=np.float32)
    return lr


def score_sequence_components_from_saved(
    root: Path,
    aspect: str,
    test_ids: Sequence[str],
    terms: Sequence[str],
    cfg: Mapping[str, Any],
    state_npz: Mapping[str, np.ndarray],
    component_names: Sequence[str],
) -> tuple[dict[str, sp.csr_matrix], dict[str, dict[str, Any]]]:
    """Run inference-only component scoring from saved ``components_state.npz`` (no fitting)."""
    test_list = [str(x) for x in test_ids]
    train_ids = [str(x) for x in state_npz["train_ids"].tolist()] if "train_ids" in state_npz else []
    seq_map: dict[str, str] | None = None

    def require_test_sequences() -> list[str]:
        nonlocal seq_map
        if seq_map is None:
            seq_map = load_sequences_input(root, aspect)
        if seq_map is None:
            raise FileNotFoundError(f"Protein sequences required under {root} for saved model inference")
        miss = [p for p in test_list if p not in seq_map]
        if miss:
            raise ValueError(f"Sequences missing test proteins, e.g. {miss[:3]}")
        return [seq_map[p] for p in test_list]

    bundle_path = find_input_file(root, aspect, ("components.npz",))
    bundle = np.load(bundle_path, allow_pickle=False) if bundle_path is not None else None
    scores: dict[str, sp.csr_matrix] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    try:
        for comp in component_names:
            comp_file = find_input_file(root, aspect, (f"component_{comp}.npz",))
            if comp_file is not None:
                with np.load(comp_file, allow_pickle=False) as z:
                    t_mat = load_matrix_from_npz(z, "test")
                    if t_mat is None:
                        raise ValueError(f"Missing 'test' matrix in {comp_file}")
                    s_ids = [str(x) for x in z["test_ids"].tolist()] if "test_ids" in z else test_list
                    s_terms = [str(x) for x in z["terms"].tolist()] if "terms" in z else list(terms)
                    scores[comp] = _align_score_matrix(t_mat, s_ids, s_terms, test_list, terms, comp_file)
                    diagnostics[comp] = {"source": "precomputed_scores"}
                    continue
            if bundle is not None and load_matrix_from_npz(bundle, f"{comp}_test") is not None:
                t_mat = load_matrix_from_npz(bundle, f"{comp}_test")
                assert t_mat is not None
                s_ids = [str(x) for x in bundle["test_ids"].tolist()] if "test_ids" in bundle else test_list
                s_terms = [str(x) for x in bundle["terms"].tolist()] if "terms" in bundle else list(terms)
                scores[comp] = _align_score_matrix(t_mat, s_ids, s_terms, test_list, terms, bundle_path)
                diagnostics[comp] = {"source": "precomputed_scores"}
                continue

            if comp == "naive":
                naive = NaiveComponent(freq=state_npz["naive_freq"], n_train=int(state_npz["naive_n_train"]))
                scores[comp] = naive.predict(len(test_list))
                diagnostics[comp] = {"source": "saved_naive_state"}
            elif comp == "blast_knn":
                tr_labels = load_matrix_from_npz(state_npz, "train_labels")
                if tr_labels is None:
                    raise ValueError("Saved state missing train_labels for blast_knn")
                hits = load_alignment_hits_input(root, aspect)
                bknn = BlastKNNComponent(max_evalue=cfg["blast_max_evalue"]).fit(train_ids, tr_labels)
                s_mat, st = bknn.predict(test_list, hits)
                scores[comp] = s_mat
                diagnostics[comp] = {"source": "saved_blast_knn_state", "test": st}
            elif comp == "lr_3mer":
                lr = _load_lr_from_state(state_npz, comp, cfg)
                x_te = extract_kmer_frequencies(require_test_sequences(), k=cfg["kmer_size"])
                scores[comp] = lr.predict(x_te)
                diagnostics[comp] = {"source": "saved_lr_3mer_state"}
            elif comp == "lr_interpro":
                lr = _load_lr_from_state(state_npz, comp, cfg)
                loaded_ipr = load_feature_table_input(root, aspect, "interpro", train_ids, test_list)
                if loaded_ipr is None:
                    raise FileNotFoundError(f"interpro features required under {root}")
                scores[comp] = lr.predict(loaded_ipr[1])
                diagnostics[comp] = {"source": "saved_lr_interpro_state"}
            elif comp == "lr_profet":
                lr = _load_lr_from_state(state_npz, comp, cfg)
                loaded_pf = load_feature_table_input(root, aspect, "profet", train_ids, test_list)
                if loaded_pf is not None:
                    x_te = loaded_pf[1]
                else:
                    x_te = extract_biophysical_features(require_test_sequences())
                scores[comp] = lr.predict(x_te)
                diagnostics[comp] = {"source": "saved_lr_profet_state"}
            else:
                raise ValueError(f"Unsupported sequence component {comp!r}")
    finally:
        if bundle is not None:
            bundle.close()
    return scores, diagnostics


def write_pipeline_outputs(
    out: Path,
    *,
    method_name: str,
    aspect: str,
    ontology_id: str,
    test_ids: Sequence[str],
    terms: Sequence[str],
    pred_matrix: sp.csr_matrix,
    test_candidates: CandidatePairs,
    raw_pair_scores: np.ndarray,
    cal_pair_scores: np.ndarray,
    ranker: PairwiseRanker,
    state_arrays: Mapping[str, np.ndarray] | None,
    cfg: Mapping[str, Any],
    summary: dict[str, Any],
) -> None:
    """Persist predictions, candidate ranking table, model files, and JSON summary to ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    ptm = ProteinTermMatrix(
        proteins=list(test_ids),
        terms=TermSpace(ontology_id, list(terms)),
        matrix=pred_matrix,
        kind="scores",
        meta={"method": method_name, "aspect": aspect, "components": list(cfg["components"])},
    )
    ptm.save(out / "predictions")

    np.savez_compressed(
        out / "candidates.npz",
        query_indices=test_candidates.query_indices.astype(np.int32),
        term_indices=test_candidates.term_indices.astype(np.int32),
        group_sizes=test_candidates.group_sizes.astype(np.int32),
        component_names=np.asarray(test_candidates.component_names, dtype=str),
        component_scores=test_candidates.features.astype(np.float32),
        raw_ltr_scores=raw_pair_scores.astype(np.float32),
        ltr_scores=cal_pair_scores.astype(np.float32),
        proteins=np.asarray(list(test_ids), dtype=str),
        terms=np.asarray(list(terms), dtype=str),
    )

    if state_arrays is not None and ranker.model_str is not None:
        (out / "ranker_model.json").write_text(ranker.model_str, encoding="utf-8")
        np.savez_compressed(out / "components_state.npz", **state_arrays)
        meta_doc = {
            "method": method_name,
            "aspect": aspect,
            "ontology": ontology_id,
            "terms": list(terms),
            "components": list(cfg["components"]),
            "score_transform": ranker.score_transform,
            "transform_params": ranker.transform_params,
            "feature_importances": dict(zip(cfg["components"], ranker.feature_importances)),
            "config": {k: v for k, v in cfg.items() if k != "pretrained_dir"},
        }
        (out / "model_meta.json").write_text(
            json.dumps(meta_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_if_labelled(
    pred_matrix: sp.csr_matrix,
    test_labels: sp.csr_matrix | None,
    test_ids: Sequence[str],
    terms: Sequence[str],
    ontology_id: str,
    root: Path,
    aspect: str,
    train_labels: sp.csr_matrix | None = None,
) -> dict[str, Any] | None:
    """Compute test evaluation metrics when test_labels are supplied (never used during fitting)."""
    if test_labels is None or test_labels.nnz == 0:
        return None
    fmax_res = protein_centric_fmax(pred_matrix, test_labels)
    aupr_val = pair_sorted_aupr(pred_matrix, test_labels)
    result: dict[str, Any] = {
        "fmax": round(float(fmax_res["fmax"]), 6),
        "fmax_threshold": round(float(fmax_res["threshold"]), 6),
        "evaluated_proteins": int(fmax_res["evaluated_proteins"]),
        "pair_aupr": round(float(aupr_val), 6),
    }
    obo_path = find_input_file(root, aspect, ("ontology.obo", "go.obo", "go-basic.obo"))
    if obo_path is not None:
        from .metrics import cafa_eval
        from .ontology import Ontology

        ont = Ontology.load(obo_path, relations=("is_a", "part_of"))
        if ont.release_id == ontology_id:
            space = TermSpace(ontology_id, list(terms))
            pred_ptm = ProteinTermMatrix(list(test_ids), space, pred_matrix, kind="scores")
            truth_ptm = ProteinTermMatrix(list(test_ids), space, test_labels, kind="labels")
            ia = None
            if train_labels is not None and train_labels.shape[0] > 0:
                train_ptm = ProteinTermMatrix(
                    [f"tr_{i}" for i in range(train_labels.shape[0])],
                    space,
                    train_labels,
                    kind="labels",
                )
                ia = ont.information_accretion(train_ptm)
            cafa_df = cafa_eval(pred_ptm, truth_ptm, ont, ia=ia, ia_terms=space if ia is not None else None)
            by_aspect = {row["aspect"]: row for row in cafa_df.to_dicts()}
            ns_name = VALID_ASPECTS[aspect]
            if ns_name in by_aspect:
                ns_metrics = by_aspect[ns_name]
                result["cafa_fmax"] = round(float(ns_metrics["fmax"]), 6)
                result["cafa_coverage"] = round(float(ns_metrics["coverage"]), 6)
                smin_val = ns_metrics.get("smin")
                if smin_val is not None and np.isfinite(smin_val):
                    result["cafa_smin"] = round(float(smin_val), 6)
                wfmax_val = ns_metrics.get("wfmax")
                if wfmax_val is not None and np.isfinite(wfmax_val):
                    result["cafa_wfmax"] = round(float(wfmax_val), 6)
    return result


# ---------------------------------------------------------------------------
# Entry point: run(root: Path, out: Path, aspect: str, config: dict) -> dict
# ---------------------------------------------------------------------------


def run_ltr_evaluate_only(
    root: Path,
    out: Path,
    asp: str,
    cfg: Mapping[str, Any],
    *,
    method_name: str,
    started: float,
) -> dict[str, Any]:
    """Replay scoring on saved ``predictions.npz`` without fitting components or XGBoost."""
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.npz"
    if not pred_path.is_file():
        alt = root / f"{asp}_predictions.npz"
        if alt.is_file():
            pred_path = alt
        else:
            raise FileNotFoundError(
                f"evaluate_only=True requires {pred_path} or {alt}"
            )
    ptm = ProteinTermMatrix.load(pred_path)
    test_ids = list(ptm.proteins)
    terms = [str(t) for t in ptm.terms.terms.tolist()]
    ontology_id = str(ptm.terms.ontology)
    pred_mat = sp.csr_matrix(ptm.matrix, dtype=np.float32)

    ds_path = find_input_file(root, asp, ("dataset.npz",))
    test_labels: sp.csr_matrix | None = None
    if ds_path is not None:
        with np.load(ds_path, allow_pickle=False) as dz:
            raw_test_labels = load_matrix_from_npz(dz, "test_labels")
            src_ids = [str(x) for x in dz["test_ids"].tolist()] if "test_ids" in dz else test_ids
            src_terms = [str(x) for x in dz["terms"].tolist()] if "terms" in dz else terms
        if raw_test_labels is not None:
            test_labels = _align_score_matrix(raw_test_labels, src_ids, src_terms, test_ids, terms, ds_path)
            obo_path = find_input_file(root, asp, ("ontology.obo", "go.obo", "go-basic.obo"))
            edges_npz = find_input_file(root, asp, ("ontology_edges.npz",))
            dag: TermDAG | None = None
            if obo_path is not None:
                dag = TermDAG.from_obo(obo_path, terms, asp)
            elif edges_npz is not None:
                with np.load(edges_npz, allow_pickle=False) as ez:
                    dag = TermDAG(terms, list(zip(ez["child_terms"].tolist(), ez["parent_terms"].tolist())))
            if dag is not None and bool(cfg["propagate_labels"]):
                test_labels = dag.propagate_max(test_labels, binary=True)

    eval_summary = evaluate_if_labelled(pred_mat, test_labels, test_ids, terms, ontology_id, root, asp)
    summary_rep: dict[str, Any] = {
        "method": method_name,
        "protocol": "reference",
        "mode": "evaluate_only",
        "aspect": asp,
        "ontology": ontology_id,
        "counts": {
            "test_proteins": len(test_ids),
            "active_terms": len(terms),
            "predicted_nonzero_pairs": int(pred_mat.nnz),
        },
        "evaluation": eval_summary,
        "limitations": [
            "Replay mode (evaluate_only=True): rescored pre-existing predictions.npz without fitting components or ranker."
        ],
        "outputs": ["summary.json"],
        "elapsed_seconds": round(time.time() - started, 4),
    }
    (out / "summary.json").write_text(
        json.dumps(summary_rep, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary_rep


def run(root: Path, out: Path, aspect: str, config: dict) -> dict[str, Any]:
    """Execute the GOLabeler learning-to-rank pipeline for ``aspect`` and write outputs to ``out``."""
    started = time.time()
    root = Path(root)
    out = Path(out)
    asp = normalize_aspect(aspect)
    raw_cfg = dict(config or {})
    cfg = resolve_config(raw_cfg, DEFAULT_PARAMS, GOLABELER_COMPONENTS)

    if bool(cfg["evaluate_only"]):
        return run_ltr_evaluate_only(root, out, asp, cfg, method_name="golabeler", started=started)

    pretrained_dir = Path(cfg["pretrained_dir"]) if cfg.get("pretrained_dir") else None
    if pretrained_dir is None:
        check_training_allowed()

    limitations: list[str] = []

    if pretrained_dir is not None:
        meta = json.loads((pretrained_dir / "model_meta.json").read_text(encoding="utf-8"))
        verify_pretrained_meta(
            meta, cfg, raw_cfg, method_name="golabeler", aspect=asp, pretrained_dir=pretrained_dir
        )
        terms = [str(t) for t in meta["terms"]]
        ontology_id = str(meta["ontology"])
        ds_path = find_input_file(root, asp, ("dataset.npz",))
        if ds_path is None:
            raise FileNotFoundError(f"dataset.npz required under {root} for test_ids")
        with np.load(ds_path, allow_pickle=False) as dz:
            test_ids = [str(x) for x in dz["test_ids"].tolist()]
            raw_test_labels = load_matrix_from_npz(dz, "test_labels")
            src_terms = [str(x) for x in dz["terms"].tolist()] if "terms" in dz else terms
        test_labels = (
            _align_score_matrix(raw_test_labels, test_ids, src_terms, test_ids, terms, ds_path)
            if raw_test_labels is not None
            else None
        )
        obo_path = find_input_file(root, asp, ("ontology.obo", "go.obo", "go-basic.obo"))
        edges_npz = find_input_file(root, asp, ("ontology_edges.npz",))
        dag: TermDAG | None = None
        if obo_path is not None:
            dag = TermDAG.from_obo(obo_path, terms, asp)
        elif edges_npz is not None:
            with np.load(edges_npz, allow_pickle=False) as ez:
                dag = TermDAG(terms, list(zip(ez["child_terms"].tolist(), ez["parent_terms"].tolist())))
        if dag is not None and test_labels is not None and cfg["propagate_labels"]:
            test_labels = dag.propagate_max(test_labels, binary=True)

        with np.load(pretrained_dir / "components_state.npz", allow_pickle=False) as state_z:
            test_comp_map, comp_diag = score_sequence_components_from_saved(
                root, asp, test_ids, terms, cfg, state_z, cfg["components"]
            )
        ranker = PairwiseRanker(
            max_depth=cfg["ltr_max_depth"],
            n_estimators=cfg["ltr_n_estimators"],
            learning_rate=cfg["ltr_learning_rate"],
            objective=cfg["ltr_objective"],
            subsample=cfg["ltr_subsample"],
            colsample_bytree=cfg["ltr_colsample_bytree"],
            reg_lambda=cfg["ltr_reg_lambda"],
            score_transform=meta["score_transform"],
            seed=cfg["seed"],
        )
        ranker.model_str = (pretrained_dir / "ranker_model.json").read_text(encoding="utf-8")
        ranker.transform_params = {k: float(v) for k, v in meta["transform_params"].items()}
        test_cands = generate_candidates(
            [test_comp_map[c] for c in cfg["components"]],
            cfg["components"],
            top_k=cfg["candidate_top_k"],
        )
        pred_mat, raw_scores, cal_scores = ranker.predict_matrix(test_cands, len(test_ids), len(terms))
        if dag is not None and cfg["propagate_predictions"]:
            pred_mat = dag.propagate_max(pred_mat, binary=False)
        pred_mat = top_k_predictions_per_protein(
            pred_mat, cfg["top_k_predictions"], dag.depth if dag is not None else None
        )
        eval_summary = evaluate_if_labelled(pred_mat, test_labels, test_ids, terms, ontology_id, root, asp)
        summary: dict[str, Any] = {
            "method": "golabeler",
            "protocol": "reference",
            "mode": "inference_from_saved",
            "aspect": asp,
            "ontology": ontology_id,
            "counts": {
                "test_proteins": len(test_ids),
                "active_terms": len(terms),
                "test_candidate_pairs": int(len(test_cands.query_indices)),
                "predicted_nonzero_pairs": int(pred_mat.nnz),
            },
            "components": comp_diag,
            "evaluation": eval_summary,
            "limitations": limitations,
            "outputs": ["predictions.npz", "candidates.npz", "summary.json"],
            "elapsed_seconds": round(time.time() - started, 4),
        }
        write_pipeline_outputs(
            out,
            method_name="golabeler",
            aspect=asp,
            ontology_id=ontology_id,
            test_ids=test_ids,
            terms=terms,
            pred_matrix=pred_mat,
            test_candidates=test_cands,
            raw_pair_scores=raw_scores,
            cal_pair_scores=cal_scores,
            ranker=ranker,
            state_arrays=None,
            cfg=cfg,
            summary=summary,
        )
        return summary

    # Full training + inference pipeline
    split, dag, ontology_id, dag_limits = load_dataset_and_dag(
        root,
        asp,
        use_ltr2=bool(cfg["use_ltr2"]),
        propagate_labels=bool(cfg["propagate_labels"]),
        min_term_count=int(cfg["min_term_count"]),
    )
    limitations.extend(dag_limits)

    precomputed = load_precomputed_components(
        root, asp, cfg["components"], split.ltr_ids, split.test_ids, split.terms
    )
    comp_scores, comp_diag, state_arrays, comp_limits = build_sequence_components(
        root, asp, split, cfg, precomputed, cfg["components"]
    )
    limitations.extend(comp_limits)
    if tuple(cfg["components"]) != GOLABELER_COMPONENTS:
        missing_std = [c for c in GOLABELER_COMPONENTS if c not in cfg["components"]]
        if missing_std:
            limitations.append(
                f"Configured component subset omitted published GOLabeler component(s): {missing_std}"
            )

    ltr_cands = generate_candidates(
        [comp_scores[c][0] for c in cfg["components"]],
        cfg["components"],
        top_k=cfg["candidate_top_k"],
    )
    ranker = PairwiseRanker(
        max_depth=cfg["ltr_max_depth"],
        n_estimators=cfg["ltr_n_estimators"],
        learning_rate=cfg["ltr_learning_rate"],
        objective=cfg["ltr_objective"],
        subsample=cfg["ltr_subsample"],
        colsample_bytree=cfg["ltr_colsample_bytree"],
        reg_lambda=cfg["ltr_reg_lambda"],
        score_transform=cfg["score_transform"],
        seed=cfg["seed"],
    ).fit(ltr_cands, split.ltr_labels)

    test_cands = generate_candidates(
        [comp_scores[c][1] for c in cfg["components"]],
        cfg["components"],
        top_k=cfg["candidate_top_k"],
    )
    pred_mat, raw_scores, cal_scores = ranker.predict_matrix(
        test_cands, len(split.test_ids), len(split.terms)
    )
    if dag is not None and cfg["propagate_predictions"]:
        pred_mat = dag.propagate_max(pred_mat, binary=False)
    pred_mat = top_k_predictions_per_protein(
        pred_mat, cfg["top_k_predictions"], dag.depth if dag is not None else None
    )

    ltr_y = extract_pair_labels(split.ltr_labels, ltr_cands.query_indices, ltr_cands.term_indices)
    eval_summary = evaluate_if_labelled(
        pred_mat,
        split.test_labels,
        split.test_ids,
        split.terms,
        ontology_id,
        root,
        asp,
        train_labels=split.train_labels,
    )

    summary = {
        "method": "golabeler",
        "protocol": "reference",
        "mode": "train_and_predict",
        "aspect": asp,
        "ontology": ontology_id,
        "counts": {
            "train_proteins": len(split.train_ids),
            "ltr_proteins": len(split.ltr_ids),
            "ltr1_proteins": split.ltr1_count,
            "ltr2_proteins": split.ltr2_count,
            "test_proteins": len(split.test_ids),
            "active_terms": len(split.terms),
            "dag_edges": 0 if dag is None else int(dag.edge_count),
            "ltr_candidate_pairs": int(len(ltr_cands.query_indices)),
            "ltr_positive_pairs": int(ltr_y.sum()),
            "test_candidate_pairs": int(len(test_cands.query_indices)),
            "predicted_nonzero_pairs": int(pred_mat.nnz),
        },
        "split_checks": {
            "disjoint_partitions": True,
            "timestamps_verified": split.timestamps_checked,
            "use_ltr2": bool(cfg["use_ltr2"]),
        },
        "ltr": {
            "objective": ranker.objective,
            "candidate_top_k": int(cfg["candidate_top_k"]),
            "max_depth": int(cfg["ltr_max_depth"]),
            "n_estimators": int(cfg["ltr_n_estimators"]),
            "learning_rate": float(cfg["ltr_learning_rate"]),
            "subsample": float(cfg["ltr_subsample"]),
            "colsample_bytree": float(cfg["ltr_colsample_bytree"]),
            "reg_lambda": float(cfg["ltr_reg_lambda"]),
            "score_transform": ranker.score_transform,
            "feature_importances": {
                comp: round(float(imp), 6) for comp, imp in zip(cfg["components"], ranker.feature_importances)
            },
        },
        "components": comp_diag,
        "evaluation": eval_summary,
        "limitations": limitations,
        "outputs": [
            "predictions.npz",
            "candidates.npz",
            "ranker_model.json",
            "components_state.npz",
            "model_meta.json",
            "summary.json",
        ],
        "elapsed_seconds": round(time.time() - started, 4),
    }

    write_pipeline_outputs(
        out,
        method_name="golabeler",
        aspect=asp,
        ontology_id=ontology_id,
        test_ids=split.test_ids,
        terms=split.terms,
        pred_matrix=pred_mat,
        test_candidates=test_cands,
        raw_pair_scores=raw_scores,
        cal_pair_scores=cal_scores,
        ranker=ranker,
        state_arrays=state_arrays,
        cfg=cfg,
        summary=summary,
    )
    return summary
