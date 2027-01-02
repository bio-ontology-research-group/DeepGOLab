"""goPredSim embedding-proximity Gene Ontology annotation transfer (Littmann et al. 2021).

Implements the published goPredSim nearest-neighbor and distance-threshold GO transfer rules over
precomputed fixed-length protein embeddings:

* Pairwise embedding distance (Eqn. 4; default Euclidean, optional cosine distance):
  ``d(q, n_i) = sqrt(sum_j (q_j - n_{i,j})^2)``.
* Neighbor selection in ``mode="num"`` (``k`` closest lookup proteins, retaining all lookup
  proteins tied at the ``k``-th smallest distance) or ``mode="dist"`` (all lookup proteins with
  ``d(q, n_i) <= distance_cutoff``).
* Per-term Reliability Index (Eqn. 5):
  ``RI(q, t) = (1 / |H(q)|) * sum_{i in H(q), Y_{i,t}=1} s(q, n_i)``,
  where ``s(q, n_i) = 0.5 / (0.5 + d(q, n_i))`` for Euclidean distance and
  ``s(q, n_i) = max(0, 1 - d_cos(q, n_i))`` for cosine distance.

Primary references
------------------
* Littmann, M., Heinzinger, M., Dallago, C., Olenyi, T. & Rost, B. (2021).
  "Embeddings from deep learning transfer GO annotations beyond homology."
  *Scientific Reports*, 11, 1160. https://doi.org/10.1038/s41598-020-80786-0
  (bioRxiv preprint: https://doi.org/10.1101/2020.09.04.282814)
* Upstream reference repository: https://github.com/Rostlab/goPredSim
* Precomputed GOA/CAFA3 embeddings archive: https://doi.org/10.5281/zenodo.14260590
"""

from __future__ import annotations

import json
import os
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist

__all__ = [
    "ASPECT_NAMESPACES",
    "CAFA_EVAL_THRESHOLDS",
    "DEFAULT_PARAMS",
    "LIMITATIONS",
    "METRICS",
    "MODES",
    "VALID_ASPECTS",
    "GoPredSimDataset",
    "GoPredSimPrediction",
    "GoPredSimPredictor",
    "distance_to_similarity",
    "evaluate_predictions",
    "load_aspect_inputs",
    "pairwise_embedding_distances",
    "run",
    "validate_params",
]

VALID_ASPECTS: tuple[str, ...] = ("mf", "bp", "cc")
ASPECT_NAMESPACES: dict[str, str] = {
    "mf": "molecular_function",
    "bp": "biological_process",
    "cc": "cellular_component",
}
MODES: tuple[str, ...] = ("num", "dist")
METRICS: tuple[str, ...] = ("euclidean", "cosine")
CAFA_EVAL_THRESHOLDS: np.ndarray = np.linspace(0.01, 1.00, 100)

TIE_POLICIES: tuple[str, ...] = ("include_ties", "exact_k")
AGGREGATIONS: tuple[str, ...] = ("hit_count", "similarity_sum", "max")

DEFAULT_PARAMS: dict[str, Any] = {
    "mode": "num",
    "k": 1,
    "k_candidates": [],
    "distance_cutoff": 0.0,
    "metric": "euclidean",
    "euclidean_scale": 0.5,
    "tie_policy": "include_ties",
    "aggregation": "hit_count",
    "filter_unannotated_train": True,
    "exclude_self": False,
    "round_decimals": None,
    "batch_size": 256,
    "evaluate_only": False,
}

LIMITATIONS: tuple[str, ...] = (
    "Requires precomputed fixed-length pooled protein embeddings (train_x, test_x, e.g. length-"
    "averaged 1,024-d SeqVec, ProtBert-BFD, or ProtT5 vectors); language-model inference is "
    "performed by an external feature builder.",
    "Operates directly on the supplied term matrix without loading a .obo ontology graph: "
    "train_y (and optional test_y) must already reflect true-path ancestor closure and root-only "
    "protein filtering. Unlike upstream function_prediction.py's leaf-only CAFA text export, "
    "predictions.npz retains full Eqn. 5 scores across all supplied terms.",
    "Global mean pooling collapses residue-level embeddings into one protein vector and transfers "
    "all annotations of selected neighbor(s) uniformly, which can dilute domain-specific signals "
    "in multi-domain proteins.",
    "Reliability indices (Eqn. 5) are normalized by the active hit count |H(q)|, so score "
    "magnitudes are not calibrated probabilities and are not comparable across different k values.",
    "Does not perform sequence-alignment redundancy reduction (such as GOA2017-100 / PIDE cutoffs "
    "in Littmann et al. 2021); homology filtering between train and test splits must be enforced "
    "upstream during dataset preparation (exclude_self=True masks only exact ID matches).",
)


@dataclass(frozen=True)
class GoPredSimDataset:
    """Validated per-aspect embedding and multi-label GO annotation dataset."""

    aspect: str
    layout: str
    train_ids: np.ndarray
    train_x: np.ndarray
    test_ids: np.ndarray
    test_x: np.ndarray
    terms: np.ndarray
    train_y: np.ndarray
    test_y: np.ndarray | None

    @property
    def embedding_dim(self) -> int:
        return int(self.train_x.shape[1])


@dataclass(frozen=True)
class GoPredSimPrediction:
    """Per-query Reliability Index matrix and neighbor-selection diagnostics."""

    scores: np.ndarray
    hit_counts: np.ndarray
    nearest_distances: np.ndarray
    queries_with_hits: int
    queries_without_hits: int
    queries_with_ties: int


def _check_no_train() -> None:
    """Abort lookup fitting / k-tuning when PROTFUNC_NO_TRAIN is enabled."""
    if os.environ.get("PROTFUNC_NO_TRAIN") not in (None, "", "0"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_params(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge ``config`` onto :data:`DEFAULT_PARAMS` with strict key and domain validation."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    raw = dict(config or {})
    unknown = sorted(set(raw) - set(DEFAULT_PARAMS))
    if unknown:
        raise ValueError(f"Unknown gopredsim parameter(s): {', '.join(unknown)}")

    params = dict(DEFAULT_PARAMS)
    params.update(raw)

    if params["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {params['mode']!r}")

    if not _is_strict_int(params["k"]) or params["k"] < 1:
        raise ValueError(f"k must be an integer >= 1, got {params['k']!r}")
    params["k"] = int(params["k"])

    raw_candidates = params["k_candidates"]
    if not isinstance(raw_candidates, (list, tuple)):
        raise ValueError("k_candidates must be a list of positive integers")
    cleaned_candidates: list[int] = []
    seen_k: set[int] = set()
    for item in raw_candidates:
        if not _is_strict_int(item) or item < 1:
            raise ValueError(f"k_candidates entries must be integers >= 1, got {item!r}")
        val = int(item)
        if val not in seen_k:
            seen_k.add(val)
            cleaned_candidates.append(val)
    if cleaned_candidates and params["mode"] != "num":
        raise ValueError("k_candidates tuning is only valid when mode='num'")
    params["k_candidates"] = cleaned_candidates

    if not _is_real_number(params["distance_cutoff"]):
        raise ValueError(
            f"distance_cutoff must be a finite non-negative float, got {params['distance_cutoff']!r}"
        )
    cutoff = float(params["distance_cutoff"])
    if not np.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError(f"distance_cutoff must be finite and >= 0.0, got {params['distance_cutoff']!r}")
    params["distance_cutoff"] = cutoff

    if params["metric"] not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {params['metric']!r}")

    if not _is_real_number(params["euclidean_scale"]):
        raise ValueError("euclidean_scale must be a finite positive float")
    escale = float(params["euclidean_scale"])
    if not np.isfinite(escale) or escale <= 0.0:
        raise ValueError("euclidean_scale must be finite and > 0.0")
    params["euclidean_scale"] = escale

    if params["tie_policy"] not in TIE_POLICIES:
        raise ValueError(f"tie_policy must be one of {TIE_POLICIES}, got {params['tie_policy']!r}")
    if params["aggregation"] not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}, got {params['aggregation']!r}")

    for flag in ("filter_unannotated_train", "exclude_self", "evaluate_only"):
        if not isinstance(params[flag], bool):
            raise ValueError(f"{flag} must be a boolean, got {params[flag]!r}")

    round_dec = params["round_decimals"]
    if round_dec is not None:
        if not _is_strict_int(round_dec) or not (0 <= round_dec <= 12):
            raise ValueError(f"round_decimals must be None or an integer in [0, 12], got {round_dec!r}")
        params["round_decimals"] = int(round_dec)

    if not _is_strict_int(params["batch_size"]) or params["batch_size"] < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {params['batch_size']!r}")
    params["batch_size"] = int(params["batch_size"])

    if params["mode"] == "num" and "distance_cutoff" in raw and params["distance_cutoff"] != DEFAULT_PARAMS["distance_cutoff"]:
        raise ValueError("distance_cutoff has no effect when mode='num' (set mode='dist' to use distance_cutoff)")
    if params["mode"] == "dist":
        if "k" in raw and params["k"] != DEFAULT_PARAMS["k"]:
            raise ValueError("k has no effect when mode='dist' (set mode='num' to use k)")
        if "tie_policy" in raw and params["tie_policy"] != DEFAULT_PARAMS["tie_policy"]:
            raise ValueError("tie_policy only applies when mode='num'")
    if params["metric"] != "euclidean" and "euclidean_scale" in raw and params["euclidean_scale"] != DEFAULT_PARAMS["euclidean_scale"]:
        raise ValueError("euclidean_scale only applies when metric='euclidean'")
    if params["evaluate_only"]:
        ignored = sorted(
            k for k in raw if k != "evaluate_only" and params[k] != DEFAULT_PARAMS[k]
        )
        if ignored:
            raise ValueError(
                f"evaluate_only=True replays saved predictions and cannot apply {ignored}"
            )

    return params


def _load_pickle_free_npz(path: Path) -> dict[str, np.ndarray]:
    """Read all entries of an ``.npz`` archive with ``allow_pickle=False``."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing required NPZ archive: {path}")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if not hasattr(archive, "files"):
                raise ValueError(f"{path} is not a named .npz archive")
            out: dict[str, np.ndarray] = {}
            for key in archive.files:
                arr = archive[key]
                if arr.dtype.kind == "O" or arr.dtype.hasobject:
                    raise ValueError(f"{path}: object/pickled array {key!r} is not allowed")
                out[key] = arr
            return out
    except ValueError as exc:
        msg = str(exc)
        if "Object arrays cannot be loaded" in msg or "allow_pickle" in msg:
            raise ValueError(f"{path}: pickled/object arrays are not allowed ({msg})") from exc
        raise


def _validate_id_array(arr: np.ndarray, name: str, source: Path) -> np.ndarray:
    """Validate a 1-D non-empty unique string array of protein or GO term identifiers."""
    if not isinstance(arr, np.ndarray) or arr.ndim != 1:
        raise ValueError(
            f"{source}: {name!r} must be a 1-D string array, got shape {getattr(arr, 'shape', None)}"
        )
    if arr.dtype.kind == "U":
        decoded = arr.astype(str)
    elif arr.dtype.kind == "S":
        try:
            decoded = np.char.decode(arr, "utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{source}: {name!r} byte strings are not valid UTF-8") from exc
    else:
        raise ValueError(f"{source}: {name!r} must have string dtype, got {arr.dtype}")

    if decoded.size == 0:
        raise ValueError(f"{source}: {name!r} must be non-empty")
    items = decoded.tolist()
    if any(not s or not s.strip() for s in items):
        raise ValueError(f"{source}: {name!r} contains empty or whitespace-only identifier(s)")
    if any(s != s.strip() for s in items):
        raise ValueError(f"{source}: {name!r} contains identifier(s) with leading/trailing whitespace")
    if len(set(items)) != len(items):
        raise ValueError(f"{source}: {name!r} must contain unique identifiers")
    return decoded


def _validate_feature_matrix(
    arr: np.ndarray,
    name: str,
    expected_rows: int,
    source: Path,
) -> np.ndarray:
    """Validate a 2-D finite real numeric feature matrix of shape ``(expected_rows, D)``."""
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(
            f"{source}: {name!r} must be a 2-D numeric array, got shape {getattr(arr, 'shape', None)}"
        )
    if arr.dtype.kind not in ("f", "i", "u") or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{source}: {name!r} must have real numeric dtype, got {arr.dtype}")
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"{source}: {name!r} row count {arr.shape[0]} does not match ID count {expected_rows}"
        )
    if arr.shape[1] < 1:
        raise ValueError(f"{source}: {name!r} embedding dimension must be >= 1")
    mat = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{source}: {name!r} contains NaN or infinite values")
    return mat


def _validate_binary_labels(
    arr: np.ndarray,
    name: str,
    expected_shape: tuple[int, int],
    source: Path,
) -> np.ndarray:
    """Validate a 2-D strictly binary ``{0, 1}`` multi-label annotation matrix."""
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(
            f"{source}: {name!r} must be a 2-D binary array, got shape {getattr(arr, 'shape', None)}"
        )
    if arr.dtype.kind not in ("b", "i", "u", "f"):
        raise ValueError(f"{source}: {name!r} must have binary/numeric dtype, got {arr.dtype}")
    if arr.shape != expected_shape:
        raise ValueError(f"{source}: {name!r} must have shape {expected_shape}, got {arr.shape}")
    if arr.dtype.kind == "b":
        return np.ascontiguousarray(arr, dtype=np.uint8)
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError(f"{source}: {name!r} contains NaN or infinite values")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{source}: {name!r} must contain only binary values in {{0, 1}}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def load_aspect_inputs(
    root: Path,
    aspect: str,
    *,
    exclude_self: bool = False,
) -> GoPredSimDataset:
    """Load and validate ``{aspect}_inputs.npz`` or ``{aspect}_labels.npz`` + ``{aspect}_features.npz``."""
    if not isinstance(aspect, str) or aspect not in VALID_ASPECTS:
        raise ValueError(f"aspect must be one of {VALID_ASPECTS}, got {aspect!r}")
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Input root directory does not exist: {root_path}")

    inputs_path = root_path / f"{aspect}_inputs.npz"
    labels_path = root_path / f"{aspect}_labels.npz"
    features_path = root_path / f"{aspect}_features.npz"

    has_inputs = inputs_path.exists()
    has_labels = labels_path.exists()
    has_features = features_path.exists()

    if has_inputs and (has_labels or has_features):
        raise ValueError(
            f"Ambiguous inputs under {root_path}: provide either {inputs_path.name} or "
            f"{labels_path.name} + {features_path.name}, not both"
        )

    if has_inputs:
        layout = "inputs_npz"
        data = _load_pickle_free_npz(inputs_path)
        required = {"train_ids", "train_x", "test_ids", "test_x", "terms", "train_y"}
        missing = sorted(required - set(data))
        if missing:
            raise ValueError(f"{inputs_path}: missing required key(s): {', '.join(missing)}")

        train_ids = _validate_id_array(data["train_ids"], "train_ids", inputs_path)
        test_ids = _validate_id_array(data["test_ids"], "test_ids", inputs_path)
        terms = _validate_id_array(data["terms"], "terms", inputs_path)
        train_x = _validate_feature_matrix(data["train_x"], "train_x", train_ids.size, inputs_path)
        test_x = _validate_feature_matrix(data["test_x"], "test_x", test_ids.size, inputs_path)
        if train_x.shape[1] != test_x.shape[1]:
            raise ValueError(
                f"{inputs_path}: train_x dim ({train_x.shape[1]}) != test_x dim ({test_x.shape[1]})"
            )
        train_y = _validate_binary_labels(
            data["train_y"], "train_y", (train_ids.size, terms.size), inputs_path
        )
        test_y = (
            _validate_binary_labels(data["test_y"], "test_y", (test_ids.size, terms.size), inputs_path)
            if "test_y" in data
            else None
        )
    elif has_labels or has_features:
        if not has_labels:
            raise FileNotFoundError(
                f"Found {features_path.name} without companion {labels_path.name} under {root_path}"
            )
        if not has_features:
            raise FileNotFoundError(
                f"Found {labels_path.name} without companion {features_path.name} under {root_path}"
            )
        layout = "labels_and_features_npz"
        lbl_data = _load_pickle_free_npz(labels_path)
        feat_data = _load_pickle_free_npz(features_path)

        lbl_required = {"train_ids", "test_ids", "terms", "train_y"}
        lbl_missing = sorted(lbl_required - set(lbl_data))
        if lbl_missing:
            raise ValueError(f"{labels_path}: missing required key(s): {', '.join(lbl_missing)}")
        forbidden_in_labels = sorted({"train_x", "test_x"} & set(lbl_data))
        if forbidden_in_labels:
            raise ValueError(
                f"{labels_path}: unexpected feature key(s) {', '.join(forbidden_in_labels)} in labels NPZ"
            )

        feat_required = {"train_ids", "train_x", "test_ids", "test_x"}
        feat_missing = sorted(feat_required - set(feat_data))
        if feat_missing:
            raise ValueError(f"{features_path}: missing required key(s): {', '.join(feat_missing)}")

        train_ids = _validate_id_array(lbl_data["train_ids"], "train_ids", labels_path)
        test_ids = _validate_id_array(lbl_data["test_ids"], "test_ids", labels_path)
        terms = _validate_id_array(lbl_data["terms"], "terms", labels_path)

        feat_train_ids = _validate_id_array(feat_data["train_ids"], "train_ids", features_path)
        feat_test_ids = _validate_id_array(feat_data["test_ids"], "test_ids", features_path)

        if train_ids.shape != feat_train_ids.shape or not np.array_equal(train_ids, feat_train_ids):
            raise ValueError(
                f"train_ids in {labels_path.name} and {features_path.name} must match in exact order"
            )
        if test_ids.shape != feat_test_ids.shape or not np.array_equal(test_ids, feat_test_ids):
            raise ValueError(
                f"test_ids in {labels_path.name} and {features_path.name} must match in exact order"
            )

        train_x = _validate_feature_matrix(feat_data["train_x"], "train_x", train_ids.size, features_path)
        test_x = _validate_feature_matrix(feat_data["test_x"], "test_x", test_ids.size, features_path)
        if train_x.shape[1] != test_x.shape[1]:
            raise ValueError(
                f"{features_path}: train_x dim ({train_x.shape[1]}) != test_x dim ({test_x.shape[1]})"
            )
        train_y = _validate_binary_labels(
            lbl_data["train_y"], "train_y", (train_ids.size, terms.size), labels_path
        )
        test_y = (
            _validate_binary_labels(lbl_data["test_y"], "test_y", (test_ids.size, terms.size), labels_path)
            if "test_y" in lbl_data
            else None
        )
    else:
        raise FileNotFoundError(
            f"No input archives for aspect {aspect!r} under {root_path}: expected "
            f"{inputs_path.name} or ({labels_path.name} + {features_path.name})"
        )

    if int(train_y.sum()) == 0:
        raise ValueError(f"train_y for aspect {aspect!r} has zero positive GO annotations")

    if not exclude_self and (set(train_ids.tolist()) & set(test_ids.tolist())):
        raise ValueError(
            "train_ids and test_ids share protein ID(s); supply disjoint splits or set exclude_self=True"
        )

    return GoPredSimDataset(
        aspect=aspect,
        layout=layout,
        train_ids=train_ids,
        train_x=train_x,
        test_ids=test_ids,
        test_x=test_x,
        terms=terms,
        train_y=train_y,
        test_y=test_y,
    )


def _l2_normalize_rows(mat: np.ndarray, name: str) -> np.ndarray:
    """Return row-wise L2-normalized copy of ``mat`` or raise if any row has zero norm."""
    norms = np.linalg.norm(mat, axis=1)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError(f"{name} contains zero-norm vector(s), invalid for metric='cosine'")
    return mat / norms[:, None]


def pairwise_embedding_distances(
    queries: np.ndarray,
    lookup: np.ndarray,
    metric: str = "euclidean",
) -> np.ndarray:
    """Compute exact pairwise distances between ``queries`` ``(Q, D)`` and ``lookup`` ``(M, D)``.

    * ``metric="euclidean"`` (Littmann et al. 2021, Eqn. 4): exact ``sqrt(sum_j (q_j - n_{i,j})^2)``
      via ``scipy.spatial.distance.cdist`` so identical vectors yield ``0.0`` without dot-product
      cancellation error.
    * ``metric="cosine"``: ``1 - (q . n_i) / (||q||_2 ||n_i||_2)`` evaluated as
      ``0.5 * ||q/||q||_2 - n_i/||n_i||_2||_2^2`` in ``[0, 2]``, likewise preserving exact ``0.0``
      for identical/collinear embeddings.
    """
    q = np.ascontiguousarray(queries, dtype=np.float64)
    lk = np.ascontiguousarray(lookup, dtype=np.float64)
    if q.ndim != 2 or lk.ndim != 2 or q.shape[1] != lk.shape[1] or q.shape[1] < 1:
        raise ValueError(f"Expected 2-D arrays with matching D >= 1, got {q.shape} and {lk.shape}")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(lk)):
        raise ValueError("Embedding matrices must contain only finite values")

    if metric == "euclidean":
        return cdist(q, lk, metric="euclidean")
    if metric == "cosine":
        q_unit = _l2_normalize_rows(q, "queries")
        lk_unit = _l2_normalize_rows(lk, "lookup")
        return np.clip(0.5 * cdist(q_unit, lk_unit, metric="sqeuclidean"), 0.0, 2.0)
    raise ValueError(f"Unsupported metric {metric!r}; expected one of {METRICS}")


def distance_to_similarity(
    distances: np.ndarray | float,
    metric: str = "euclidean",
    *,
    euclidean_scale: float = 0.5,
) -> np.ndarray:
    """Convert embedding distance(s) into goPredSim per-neighbor reliability weights in ``[0, 1]``.

    * ``metric="euclidean"`` (Littmann et al. 2021, Eqn. 5): ``s / (s + d)`` with ``s = euclidean_scale`` (default ``0.5``).
    * ``metric="cosine"`` (upstream ``FunctionPrediction``): ``max(0, 1 - d)``.
    """
    d = np.asarray(distances, dtype=np.float64)
    if np.any(d < 0.0):
        raise ValueError("Distances must be non-negative")
    if metric == "euclidean":
        s = float(euclidean_scale)
        return np.where(np.isinf(d), 0.0, s / (s + d))
    if metric == "cosine":
        return np.where(np.isinf(d), 0.0, np.clip(1.0 - d, 0.0, 1.0))
    raise ValueError(f"Unsupported metric {metric!r}; expected one of {METRICS}")


def _transfer_from_distance_block(
    dists: np.ndarray,
    lookup_y: sp.csr_matrix,
    *,
    mode: str,
    k: int,
    distance_cutoff: float,
    metric: str,
    euclidean_scale: float = 0.5,
    tie_policy: str = "include_ties",
    aggregation: str = "hit_count",
    round_decimals: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute goPredSim scores for a block of precomputed query-to-lookup distances."""
    n_queries, n_lookup = dists.shape
    n_terms = lookup_y.shape[1]
    scores = np.zeros((n_queries, n_terms), dtype=np.float64)
    hit_counts = np.zeros(n_queries, dtype=np.int64)
    nearest = np.full(n_queries, np.inf, dtype=np.float64)
    tie_queries = 0

    for row_idx in range(n_queries):
        d_row = dists[row_idx]
        finite_mask = np.isfinite(d_row)
        n_avail = int(np.count_nonzero(finite_mask))
        if n_avail == 0:
            continue

        nearest[row_idx] = float(np.min(d_row[finite_mask]))

        if mode == "num":
            k_eff = min(k, n_avail)
            kth_dist = float(np.partition(d_row, k_eff - 1)[k_eff - 1])
            tied_idx = np.flatnonzero(d_row <= kth_dist)
            if tied_idx.size > k_eff:
                tie_queries += 1
            if tie_policy == "exact_k":
                hit_idx = np.argsort(d_row, kind="stable")[:k_eff]
            else:
                hit_idx = tied_idx
        elif mode == "dist":
            hit_idx = np.flatnonzero(d_row <= distance_cutoff)
        else:
            raise ValueError(f"Unsupported mode {mode!r}")

        m = int(hit_idx.size)
        hit_counts[row_idx] = m
        if m == 0:
            continue

        sims = distance_to_similarity(d_row[hit_idx], metric=metric, euclidean_scale=euclidean_scale)
        if aggregation == "hit_count":
            weights = sims / float(m)
            row_scores = np.asarray(weights @ lookup_y[hit_idx]).ravel()
        elif aggregation == "similarity_sum":
            sim_sum = float(np.sum(sims))
            if sim_sum > 0.0:
                weights = sims / sim_sum
                row_scores = np.asarray(weights @ lookup_y[hit_idx]).ravel()
            else:
                row_scores = np.zeros(n_terms, dtype=np.float64)
        elif aggregation == "max":
            sub_y = lookup_y[hit_idx].toarray()
            row_scores = np.max(sims[:, None] * sub_y, axis=0)
        else:
            raise ValueError(f"Unsupported aggregation {aggregation!r}")
        row_scores = np.clip(row_scores, 0.0, 1.0)
        if round_decimals is not None:
            row_scores = np.round(row_scores, round_decimals)
        scores[row_idx] = row_scores

    return scores, hit_counts, nearest, tie_queries


class GoPredSimPredictor:
    """Embedding-similarity GO transfer model implementing Littmann et al. (2021)."""

    def __init__(
        self,
        *,
        mode: str = "num",
        k: int = 1,
        distance_cutoff: float = 0.0,
        metric: str = "euclidean",
        euclidean_scale: float = 0.5,
        tie_policy: str = "include_ties",
        aggregation: str = "hit_count",
        filter_unannotated_train: bool = True,
        exclude_self: bool = False,
        round_decimals: int | None = None,
        batch_size: int = 256,
    ) -> None:
        init_dict: dict[str, Any] = {
            "mode": mode,
            "metric": metric,
            "euclidean_scale": euclidean_scale,
            "aggregation": aggregation,
            "filter_unannotated_train": filter_unannotated_train,
            "exclude_self": exclude_self,
            "round_decimals": round_decimals,
            "batch_size": batch_size,
        }
        if mode == "num":
            init_dict["k"] = k
            init_dict["tie_policy"] = tie_policy
            if distance_cutoff != 0.0:
                init_dict["distance_cutoff"] = distance_cutoff
        else:
            init_dict["distance_cutoff"] = distance_cutoff
            if k != 1:
                init_dict["k"] = k
            if tie_policy != "include_ties":
                init_dict["tie_policy"] = tie_policy
        if metric != "euclidean" and euclidean_scale == 0.5:
            init_dict.pop("euclidean_scale", None)
        cfg = validate_params(init_dict)
        self.mode: str = cfg["mode"]
        self.k: int = cfg["k"]
        self.distance_cutoff: float = cfg["distance_cutoff"]
        self.metric: str = cfg["metric"]
        self.euclidean_scale: float = cfg["euclidean_scale"]
        self.tie_policy: str = cfg["tie_policy"]
        self.aggregation: str = cfg["aggregation"]
        self.filter_unannotated_train: bool = cfg["filter_unannotated_train"]
        self.exclude_self: bool = cfg["exclude_self"]
        self.round_decimals: int | None = cfg["round_decimals"]
        self.batch_size: int = cfg["batch_size"]

        self.lookup_ids_: np.ndarray | None = None
        self.lookup_x_: np.ndarray | None = None
        self.lookup_unit_x_: np.ndarray | None = None
        self.lookup_y_: sp.csr_matrix | None = None
        self.lookup_id_to_index_: dict[str, int] | None = None

    def fit(
        self,
        train_ids: np.ndarray,
        train_x: np.ndarray,
        train_y: np.ndarray,
    ) -> GoPredSimPredictor:
        """Index the annotated training lookup embeddings and binary GO term annotations."""
        _check_no_train()
        ids = np.asarray(train_ids, dtype=str)
        x = np.ascontiguousarray(train_x, dtype=np.float64)
        y = np.ascontiguousarray(train_y, dtype=np.uint8)
        if ids.ndim != 1 or x.ndim != 2 or y.ndim != 2:
            raise ValueError("Invalid dimensions for train_ids, train_x, or train_y")
        if x.shape[0] != ids.size or y.shape[0] != ids.size:
            raise ValueError("Mismatched row counts among train_ids, train_x, and train_y")
        if not np.all(np.isfinite(x)):
            raise ValueError("train_x contains non-finite values")
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("train_y must be strictly binary in {0, 1}")

        if self.filter_unannotated_train:
            keep = y.sum(axis=1) > 0
            if not np.any(keep):
                raise ValueError("No training proteins remain after filtering unannotated rows")
            ids = ids[keep]
            x = np.ascontiguousarray(x[keep], dtype=np.float64)
            y = np.ascontiguousarray(y[keep], dtype=np.uint8)

        if self.metric == "cosine":
            self.lookup_unit_x_ = _l2_normalize_rows(x, "train_x")
        else:
            self.lookup_unit_x_ = None

        self.lookup_ids_ = ids
        self.lookup_x_ = x
        self.lookup_y_ = sp.csr_matrix(y, dtype=np.float64)
        self.lookup_y_.eliminate_zeros()
        self.lookup_id_to_index_ = {pid: idx for idx, pid in enumerate(ids.tolist())}
        return self

    def tune_k_leave_one_out(self, k_candidates: Sequence[int]) -> tuple[int, dict[str, float]]:
        """Select ``k`` maximizing protein-centric CAFA Fmax via leave-one-out on the lookup set."""
        _check_no_train()
        if self.lookup_x_ is None or self.lookup_y_ is None:
            raise RuntimeError("Call fit() before tune_k_leave_one_out()")
        n_lookup = int(self.lookup_x_.shape[0])
        if n_lookup < 2:
            raise ValueError("Leave-one-out k tuning requires at least 2 annotated training proteins")

        if self.metric == "cosine":
            assert self.lookup_unit_x_ is not None
            dists = np.clip(
                0.5 * cdist(self.lookup_unit_x_, self.lookup_unit_x_, metric="sqeuclidean"),
                0.0,
                2.0,
            )
        else:
            dists = cdist(self.lookup_x_, self.lookup_x_, metric="euclidean")
        np.fill_diagonal(dists, np.inf)

        truth_dense = self.lookup_y_.toarray().astype(np.uint8)
        best_k = int(k_candidates[0])
        best_fmax = -1.0
        report: dict[str, float] = {}

        for cand in k_candidates:
            k_val = int(cand)
            loo_scores, _, _, _ = _transfer_from_distance_block(
                dists,
                self.lookup_y_,
                mode="num",
                k=k_val,
                distance_cutoff=self.distance_cutoff,
                metric=self.metric,
                euclidean_scale=self.euclidean_scale,
                tie_policy=self.tie_policy,
                aggregation=self.aggregation,
                round_decimals=self.round_decimals,
            )
            fmax = float(evaluate_predictions(truth_dense, loo_scores)["fmax"])
            report[str(k_val)] = fmax
            if fmax > best_fmax + 1e-12 or (abs(fmax - best_fmax) <= 1e-12 and k_val < best_k):
                best_fmax = fmax
                best_k = k_val

        self.k = best_k
        return best_k, report

    def predict(
        self,
        test_x: np.ndarray,
        test_ids: Sequence[str] | np.ndarray | None = None,
    ) -> GoPredSimPrediction:
        """Predict GO term Reliability Indices for ``test_x`` against the indexed lookup set."""
        if self.lookup_x_ is None or self.lookup_y_ is None or self.lookup_id_to_index_ is None:
            raise RuntimeError("GoPredSimPredictor must be fitted before predict()")

        q = np.ascontiguousarray(test_x, dtype=np.float64)
        if q.ndim != 2 or q.shape[0] < 1 or q.shape[1] != self.lookup_x_.shape[1]:
            raise ValueError(f"test_x must have shape (N >= 1, {self.lookup_x_.shape[1]}), got {q.shape}")
        if not np.all(np.isfinite(q)):
            raise ValueError("test_x contains NaN or infinite values")

        q_ids: list[str] | None = None
        if test_ids is not None:
            q_ids = [
                str(pid) for pid in (test_ids.tolist() if isinstance(test_ids, np.ndarray) else test_ids)
            ]
            if len(q_ids) != q.shape[0]:
                raise ValueError("test_ids length must match test_x row count")

        q_unit = _l2_normalize_rows(q, "test_x") if self.metric == "cosine" else None

        n_queries = q.shape[0]
        n_terms = self.lookup_y_.shape[1]
        all_scores = np.zeros((n_queries, n_terms), dtype=np.float64)
        all_hit_counts = np.zeros(n_queries, dtype=np.int64)
        all_nearest = np.full(n_queries, np.inf, dtype=np.float64)
        total_ties = 0

        for start in range(0, n_queries, self.batch_size):
            end = min(start + self.batch_size, n_queries)
            if self.metric == "cosine":
                assert q_unit is not None and self.lookup_unit_x_ is not None
                block_dists = np.clip(
                    0.5 * cdist(q_unit[start:end], self.lookup_unit_x_, metric="sqeuclidean"),
                    0.0,
                    2.0,
                )
            else:
                block_dists = cdist(q[start:end], self.lookup_x_, metric="euclidean")

            if self.exclude_self and q_ids is not None:
                for local_i, qid in enumerate(q_ids[start:end]):
                    hit_col = self.lookup_id_to_index_.get(qid)
                    if hit_col is not None:
                        block_dists[local_i, hit_col] = np.inf

            b_scores, b_counts, b_nearest, b_ties = _transfer_from_distance_block(
                block_dists,
                self.lookup_y_,
                mode=self.mode,
                k=self.k,
                distance_cutoff=self.distance_cutoff,
                metric=self.metric,
                euclidean_scale=self.euclidean_scale,
                tie_policy=self.tie_policy,
                aggregation=self.aggregation,
                round_decimals=self.round_decimals,
            )
            all_scores[start:end] = b_scores
            all_hit_counts[start:end] = b_counts
            all_nearest[start:end] = b_nearest
            total_ties += b_ties

        with_hits = int(np.count_nonzero(all_hit_counts > 0))
        return GoPredSimPrediction(
            scores=all_scores,
            hit_counts=all_hit_counts,
            nearest_distances=all_nearest,
            queries_with_hits=with_hits,
            queries_without_hits=int(n_queries - with_hits),
            queries_with_ties=int(total_ties),
        )


def _micro_average_precision(truth: np.ndarray, scores: np.ndarray) -> float:
    """Exact micro-averaged precision-recall AUC over flattened ``(protein, term)`` pairs."""
    y_flat = (truth.ravel() > 0).astype(np.int64)
    total_pos = int(y_flat.sum())
    if total_pos == 0:
        return 0.0
    s_flat = scores.ravel().astype(np.float64)
    pos_mask = s_flat > 0.0
    if not np.any(pos_mask):
        return 0.0

    # Group identical score levels so tied scores receive unbiased step-wise precision-recall.
    order = np.argsort(-s_flat, kind="mergesort")
    y_sorted = y_flat[order]
    s_sorted = s_flat[order]
    distinct_ends = np.r_[np.flatnonzero(np.diff(s_sorted) != 0.0), y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct_ends].astype(np.float64)
    fps = (distinct_ends + 1).astype(np.float64) - tps
    precisions = tps / (tps + fps)
    recalls = tps / float(total_pos)
    recall_diffs = np.diff(np.r_[0.0, recalls])
    return float(np.sum(recall_diffs * precisions))


def evaluate_predictions(
    truth: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """Protein-centric CAFA full-mode Fmax (Littmann et al. 2021 Eqns. 1-3) and micro-AUPR."""
    y = _validate_binary_labels(np.asarray(truth), "truth", np.asarray(truth).shape, Path("<memory>"))
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != y.shape:
        raise ValueError(f"scores shape {s.shape} does not match truth shape {y.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores contain NaN or infinite values")

    true_counts = y.sum(axis=1).astype(np.float64)
    eval_mask = true_counts > 0.0
    n_eval = int(np.count_nonzero(eval_mask))
    if n_eval == 0:
        return {
            "evaluated_proteins": 0,
            "fmax": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "best_threshold": 1.0,
            "coverage": 0.0,
            "micro_aupr": 0.0,
        }

    y_eval = y[eval_mask].astype(bool)
    s_eval = s[eval_mask]
    t_counts = true_counts[eval_mask]
    grid = CAFA_EVAL_THRESHOLDS if thresholds is None else np.asarray(thresholds, dtype=np.float64)

    best_f1 = -1.0
    best_pr = 0.0
    best_rc = 0.0
    best_tau = float(grid[0])
    best_cov = 0.0

    for tau in grid:
        pred_mask = s_eval >= float(tau)
        pred_counts = pred_mask.sum(axis=1).astype(np.float64)
        tp_counts = np.logical_and(pred_mask, y_eval).sum(axis=1).astype(np.float64)

        rc = float(np.sum(tp_counts / t_counts) / float(n_eval))
        covered = pred_counts > 0.0
        m_cov = int(np.count_nonzero(covered))
        pr = float(np.sum(tp_counts[covered] / pred_counts[covered]) / float(m_cov)) if m_cov > 0 else 0.0
        f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0

        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_pr = pr
            best_rc = rc
            best_tau = round(float(tau), 6)
            best_cov = float(m_cov) / float(n_eval)

    return {
        "evaluated_proteins": n_eval,
        "fmax": float(max(best_f1, 0.0)),
        "precision": float(best_pr),
        "recall": float(best_rc),
        "best_threshold": float(best_tau),
        "coverage": float(best_cov),
        "micro_aupr": _micro_average_precision(y[eval_mask], s_eval),
    }


def _run_evaluate_only(
    root: Path,
    out: Path,
    aspect: str,
    params: dict[str, Any],
    started: float,
) -> dict[str, Any]:
    """Score an existing ``predictions.npz`` archive without fitting (safe under PROTFUNC_NO_TRAIN)."""
    pred_path = out / "predictions.npz"
    if not pred_path.is_file():
        alt = root / f"{aspect}_predictions.npz"
        if alt.is_file():
            pred_path = alt
        else:
            raise FileNotFoundError(f"evaluate_only=True requires {out / 'predictions.npz'} or {alt}")

    pred_data = _load_pickle_free_npz(pred_path)
    missing = sorted({"ids", "terms", "scores"} - set(pred_data))
    if missing:
        raise ValueError(f"{pred_path}: missing required key(s): {', '.join(missing)}")

    ids = _validate_id_array(pred_data["ids"], "ids", pred_path)
    terms = _validate_id_array(pred_data["terms"], "terms", pred_path)
    scores = _validate_feature_matrix(pred_data["scores"], "scores", ids.size, pred_path)
    if scores.shape[1] != terms.size:
        raise ValueError(f"{pred_path}: scores column count {scores.shape[1]} != terms count {terms.size}")
    if np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError(f"{pred_path}: goPredSim scores must lie in [0, 1]")

    truth: np.ndarray | None = None
    if "truth" in pred_data:
        truth = _validate_binary_labels(pred_data["truth"], "truth", (ids.size, terms.size), pred_path)
    else:
        for candidate in (root / f"{aspect}_inputs.npz", root / f"{aspect}_labels.npz"):
            if candidate.is_file():
                ref = _load_pickle_free_npz(candidate)
                if "test_y" in ref and "test_ids" in ref and "terms" in ref:
                    ref_ids = _validate_id_array(ref["test_ids"], "test_ids", candidate)
                    ref_terms = _validate_id_array(ref["terms"], "terms", candidate)
                    if not np.array_equal(ids, ref_ids) or not np.array_equal(terms, ref_terms):
                        raise ValueError(
                            f"{pred_path} ids/terms do not match {candidate.name} in exact order"
                        )
                    truth = _validate_binary_labels(
                        ref["test_y"], "test_y", (ids.size, terms.size), candidate
                    )
                break

    if truth is None:
        raise ValueError(f"evaluate_only=True requires 'truth' in {pred_path.name} or 'test_y' in {root}")

    metrics = evaluate_predictions(truth, scores)
    elapsed = time.perf_counter() - started
    summary: dict[str, Any] = {
        "method": "gopredsim",
        "protocol": "reference",
        "aspect": aspect,
        "mode": "evaluate_only",
        "namespace": ASPECT_NAMESPACES[aspect],
        "input_layout": "evaluate_only",
        "params": dict(params),
        "selected_k": int(params["k"]) if params["mode"] == "num" else None,
        "k_tuning": None,
        "counts": {
            "terms": int(terms.size),
            "test_proteins": int(ids.size),
            "nonzero_predicted_pairs": int(np.count_nonzero(scores > 0.0)),
        },
        "metrics": metrics,
        "hardware": {
            "device": "cpu",
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "timing_seconds": float(elapsed),
        "outputs": ["summary.json"],
        "limitations": list(LIMITATIONS),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def run(root: Path, out: Path, aspect: str, config: dict[str, Any]) -> dict[str, Any]:
    """Run goPredSim embedding-similarity GO transfer for ``aspect`` and write ``predictions.npz``."""
    started = time.perf_counter()
    if not isinstance(aspect, str) or aspect not in VALID_ASPECTS:
        raise ValueError(f"aspect must be one of {VALID_ASPECTS}, got {aspect!r}")

    root_path = Path(root)
    out_path = Path(out)
    if out_path.exists() and not out_path.is_dir():
        raise NotADirectoryError(f"Output path exists and is not a directory: {out_path}")
    params = validate_params(config)

    if params["evaluate_only"]:
        out_path.mkdir(parents=True, exist_ok=True)
        return _run_evaluate_only(root_path, out_path, aspect, params, started)

    _check_no_train()
    dataset = load_aspect_inputs(root_path, aspect, exclude_self=params["exclude_self"])
    out_path.mkdir(parents=True, exist_ok=True)

    predictor = GoPredSimPredictor(
        mode=params["mode"],
        k=params["k"],
        distance_cutoff=params["distance_cutoff"],
        metric=params["metric"],
        euclidean_scale=params["euclidean_scale"],
        tie_policy=params["tie_policy"],
        aggregation=params["aggregation"],
        filter_unannotated_train=params["filter_unannotated_train"],
        exclude_self=params["exclude_self"],
        round_decimals=params["round_decimals"],
        batch_size=params["batch_size"],
    ).fit(dataset.train_ids, dataset.train_x, dataset.train_y)

    k_tuning: dict[str, float] | None = None
    if params["k_candidates"]:
        _, k_tuning = predictor.tune_k_leave_one_out(params["k_candidates"])

    prediction = predictor.predict(dataset.test_x, dataset.test_ids)
    scores_f32 = prediction.scores.astype(np.float32)

    payload: dict[str, np.ndarray] = {
        "ids": np.asarray(dataset.test_ids, dtype=str),
        "terms": np.asarray(dataset.terms, dtype=str),
        "scores": scores_f32,
    }
    if dataset.test_y is not None:
        payload["truth"] = dataset.test_y.astype(np.uint8)
    np.savez_compressed(out_path / "predictions.npz", **payload)

    metrics = evaluate_predictions(dataset.test_y, prediction.scores) if dataset.test_y is not None else None

    assert predictor.lookup_ids_ is not None and predictor.lookup_y_ is not None
    finite_nearest = prediction.nearest_distances[np.isfinite(prediction.nearest_distances)]
    elapsed = time.perf_counter() - started

    summary: dict[str, Any] = {
        "method": "gopredsim",
        "protocol": "reference",
        "aspect": aspect,
        "mode": "knn_transfer",
        "namespace": ASPECT_NAMESPACES[aspect],
        "input_layout": dataset.layout,
        "params": dict(params),
        "selected_k": int(predictor.k) if params["mode"] == "num" else None,
        "k_tuning": k_tuning,
        "counts": {
            "embedding_dim": dataset.embedding_dim,
            "terms": int(dataset.terms.size),
            "terms_with_train_positives": int(np.count_nonzero(dataset.train_y.sum(axis=0) > 0)),
            "train_proteins_total": int(dataset.train_ids.size),
            "train_proteins_lookup": int(predictor.lookup_ids_.size),
            "train_proteins_unannotated_filtered": int(dataset.train_ids.size - predictor.lookup_ids_.size),
            "train_positive_annotations": int(predictor.lookup_y_.nnz),
            "test_proteins": int(dataset.test_ids.size),
            "test_queries_with_hits": int(prediction.queries_with_hits),
            "test_queries_without_hits": int(prediction.queries_without_hits),
            "test_queries_with_distance_ties": int(prediction.queries_with_ties),
            "mean_hits_per_query": float(prediction.hit_counts.mean()),
            "max_hits_per_query": int(prediction.hit_counts.max()),
            "min_nearest_distance": (float(finite_nearest.min()) if finite_nearest.size > 0 else None),
            "max_nearest_distance": (float(finite_nearest.max()) if finite_nearest.size > 0 else None),
            "nonzero_predicted_pairs": int(np.count_nonzero(scores_f32 > 0.0)),
        },
        "metrics": metrics,
        "hardware": {
            "device": "cpu",
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "timing_seconds": float(elapsed),
        "outputs": ["predictions.npz", "summary.json"],
        "limitations": list(LIMITATIONS),
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
