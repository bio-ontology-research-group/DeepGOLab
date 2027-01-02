"""ProtNote frozen-logit replay and multimodal fitting/evaluation components."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

SEEDS = (12, 22, 32, 42, 52)
DEFAULT_PATTERN = "test_1_{kind}_TEST_DATA_PATH_seed_replicates_v9_{seed}_sum_last_epoch.h5"

DEFAULT_REPLAY_INPUTS = {
    "logits_pattern": DEFAULT_PATTERN,
    "labels_seed": 12,
    "reference_file": "supervised_metrics_df.parquet",
    "reference_model": "ProtNote",
    "reference_test_name": "GO 2019 Supervised",
    "strict_shape": True,
}
DEFAULT_FIT_INPUTS = {
    "sequence_features": "proteinfer",
    "max_len": 2048,
    "sequence_embeddings_file": "sequence_embeddings.npz",
    "label_embeddings_file": "label_embeddings.npz",
    "train_fasta": "train.fasta",
    "valid_fasta": "valid.fasta",
    "test_fasta": "test.fasta",
    "descriptions_per_label": 1,
}
DEFAULT_FIT_MODEL = {
    "sequence_encoder": "proteinfer",
    "filters": 411,
    "kernel_size": 7,
    "num_layers": 5,
    "dilation_rate": 5,
    "first_dilated_layer": 1,
    "bottleneck": 0.88152,
    "denominator_power": 0.88,
    "latent_dim": 256,
    "projection_layers": 1,
    "projection_scale": 1,
    "fusion": "concatenation",
    "output_mlp_layers": 2,
    "output_mlp_scale": 1.0,
    "batch_norm": True,
    "dropout": 0.0,
    "sequence_embedding_dropout": 0.0,
    "label_embedding_dropout": 0.0,
    "label_noising_alpha": 0.0,
    "temperature": 0.07,
    "train_sequence_encoder": True,
}
DEFAULT_FIT_TRAINING = {
    "loss": "bce",
    "pos_weight": 1.0,
    "focal_gamma": 2.0,
    "optimizer": "adamw",
    "learning_rate": 1e-3,
    "weight_decay": 1e-2,
    "grad_clip": 1.0,
    "epochs": 5,
    "batch_size": 16,
    "selection": "val_macro_map",
    "seeds": [12],
    "device": "auto",
}
DEFAULT_POSTPROCESS = {
    "temperature": 1.0,
    "min_probability": 0.0,
    "top_k": None,
    "propagate_obo": None,
    "decision_threshold": 0.5,
}
DEFAULT_EVALUATION = {
    "aggregation": "metric_mean",
    "precision": "float16_lut",
    "tile_cols": 256,
    "workers": 1,
}


def _safe_relpath(name: str) -> str:
    if not isinstance(name, str) or not name or os.path.isabs(name) or ".." in name.split("/"):
        raise ValueError(f"Expected relative path inside root, got {name!r}")
    return name


def filename(kind, seed, pattern: str = DEFAULT_PATTERN):
    return pattern.format(kind=kind, seed=seed)


def resolve_config(cfg: Mapping[str, object]) -> dict[str, object]:
    """Normalize legacy replay ProtNoteRecipe dicts and structured replay/fit configs."""
    raw = dict(cfg)
    mode = str(raw.get("mode", "replay"))
    if mode not in ("replay", "fit"):
        raise ValueError(f"Unsupported ProtNote mode {mode!r}; expected 'replay' or 'fit'")
    protocol = str(raw.get("protocol", "go_rand_test" if mode == "replay" else "multimodal_fit"))
    if mode == "replay" and protocol != "go_rand_test":
        raise ValueError(f"Replay mode requires protocol='go_rand_test', got {protocol!r}")
    if mode == "fit" and protocol not in ("multimodal_fit", "go_rand_test"):
        raise ValueError(f"Unsupported ProtNote protocol {protocol!r}")

    post = dict(DEFAULT_POSTPROCESS)
    if isinstance(raw.get("postprocess"), Mapping):
        post.update(raw["postprocess"])
    ev = dict(DEFAULT_EVALUATION)
    if mode == "fit":
        ev["precision"] = "exact"
    if isinstance(raw.get("evaluation"), Mapping):
        ev.update(raw["evaluation"])
    if "workers" in raw and raw["workers"] is not None and not isinstance(raw.get("evaluation"), Mapping):
        ev["workers"] = int(raw["workers"])

    if float(post["temperature"]) <= 0 or not np.isfinite(float(post["temperature"])):
        raise ValueError("postprocess.temperature must be finite and positive")
    if not (0.0 <= float(post["min_probability"]) < 1.0) or not np.isfinite(float(post["min_probability"])):
        raise ValueError("postprocess.min_probability must be in [0, 1)")
    if post["top_k"] is not None and int(post["top_k"]) < 1:
        raise ValueError("postprocess.top_k must be >= 1 when set")
    if post["propagate_obo"] is not None:
        post["propagate_obo"] = _safe_relpath(str(post["propagate_obo"]))
    if not (0.0 < float(post["decision_threshold"]) < 1.0):
        raise ValueError("postprocess.decision_threshold must be in (0, 1)")

    if ev["aggregation"] not in ("metric_mean", "logit_mean", "probability_mean"):
        raise ValueError(f"Unsupported evaluation.aggregation {ev['aggregation']!r}")
    if ev["precision"] not in ("float16_lut", "exact"):
        raise ValueError(f"Unsupported evaluation.precision {ev['precision']!r}")
    if int(ev["tile_cols"]) < 1:
        raise ValueError("evaluation.tile_cols must be >= 1")
    if not (1 <= int(ev["workers"]) <= 16):
        raise ValueError("evaluation.workers must be between 1 and 16")

    if mode == "replay":
        inp = dict(DEFAULT_REPLAY_INPUTS)
        if isinstance(raw.get("inputs"), Mapping):
            inp.update(raw["inputs"])
        inp["logits_pattern"] = _safe_relpath(str(inp["logits_pattern"]))
        if inp["reference_file"] is not None:
            inp["reference_file"] = _safe_relpath(str(inp["reference_file"]))
        seeds = [int(s) for s in raw.get("seeds", list(SEEDS))]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Replay seeds must be non-empty and distinct")
        return {
            "benchmark": raw.get("benchmark"),
            "method": "protnote",
            "mode": "replay",
            "protocol": protocol,
            "seeds": seeds,
            "inputs": inp,
            "postprocess": post,
            "evaluation": ev,
        }

    inp = dict(DEFAULT_FIT_INPUTS)
    if isinstance(raw.get("inputs"), Mapping):
        inp.update(raw["inputs"])
    for key in (
        "sequence_embeddings_file",
        "label_embeddings_file",
        "train_fasta",
        "valid_fasta",
        "test_fasta",
    ):
        inp[key] = _safe_relpath(str(inp[key]))
    if inp["sequence_features"] not in ("proteinfer", "precomputed"):
        raise ValueError(f"Unsupported sequence_features {inp['sequence_features']!r}")
    if int(inp["max_len"]) <= 0 or int(inp["descriptions_per_label"]) < 1:
        raise ValueError("max_len and descriptions_per_label must be positive")

    mdl = dict(DEFAULT_FIT_MODEL)
    if isinstance(raw.get("model"), Mapping):
        mdl.update(raw["model"])
    if mdl["sequence_encoder"] not in ("proteinfer", "precomputed"):
        raise ValueError(f"Unsupported sequence_encoder {mdl['sequence_encoder']!r}")
    if (inp["sequence_features"] == "precomputed") != (mdl["sequence_encoder"] == "precomputed"):
        raise ValueError("sequence_features='precomputed' must pair with sequence_encoder='precomputed'")
    if mdl["fusion"] not in ("concatenation", "concatenation_diff", "concatenation_prod", "similarity"):
        raise ValueError(f"Unsupported ProtNote fusion {mdl['fusion']!r}")
    if int(mdl["latent_dim"]) <= 0 or int(mdl["projection_layers"]) < 1 or int(mdl["projection_scale"]) < 1:
        raise ValueError("latent_dim, projection_layers and projection_scale must be positive")
    if int(mdl["output_mlp_layers"]) < 1 or float(mdl["output_mlp_scale"]) <= 0:
        raise ValueError("output_mlp_layers and output_mlp_scale must be positive")
    for dkey in ("dropout", "sequence_embedding_dropout", "label_embedding_dropout"):
        if not (0.0 <= float(mdl[dkey]) < 1.0):
            raise ValueError(f"{dkey} must be in [0, 1)")
    if float(mdl["label_noising_alpha"]) < 0 or float(mdl["temperature"]) <= 0:
        raise ValueError("label_noising_alpha must be >= 0 and temperature > 0")

    trn = dict(DEFAULT_FIT_TRAINING)
    if isinstance(raw.get("training"), Mapping):
        trn.update(raw["training"])
    if "seeds" in raw and raw["seeds"] is not None and not isinstance(raw.get("training"), Mapping):
        trn["seeds"] = raw["seeds"]
    seeds = [int(s) for s in trn["seeds"]]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be non-empty and distinct")
    trn["seeds"] = seeds
    if trn["loss"] not in ("bce", "weighted_bce", "focal"):
        raise ValueError(f"Unsupported loss {trn['loss']!r}")
    if trn["optimizer"] not in ("adamw", "adam", "sgd"):
        raise ValueError(f"Unsupported optimizer {trn['optimizer']!r}")
    if float(trn["learning_rate"]) <= 0 or float(trn["weight_decay"]) < 0:
        raise ValueError("learning_rate must be > 0 and weight_decay >= 0")
    if trn["grad_clip"] is not None and float(trn["grad_clip"]) <= 0:
        raise ValueError("grad_clip must be positive when set")
    if int(trn["epochs"]) <= 0 or int(trn["batch_size"]) <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if trn["selection"] not in ("val_macro_map", "val_micro_map", "val_loss", "last"):
        raise ValueError(f"Unsupported selection criterion {trn['selection']!r}")
    if trn["device"] not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unsupported device {trn['device']!r}")

    return {
        "benchmark": raw.get("benchmark"),
        "method": "protnote",
        "mode": "fit",
        "protocol": protocol,
        "seeds": seeds,
        "inputs": inp,
        "model": mdl,
        "training": trn,
        "postprocess": post,
        "evaluation": ev,
    }


def ap(count, positive):
    """Average precision in descending score bins, with all ties admitted together."""
    present = np.flatnonzero(positive)
    if not len(present):
        return 0.0
    hits = positive[present]
    precision = np.cumsum(hits) / np.cumsum(count)[present]
    return float(np.dot(precision, hits) / hits.sum())


def _exact_ap_column(scores_col: np.ndarray, labels_col: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    if not np.isfinite(scores_col).all():
        raise ValueError("Nonfinite probabilities")
    if ((labels_col != 0) & (labels_col != 1)).any():
        raise ValueError("Invalid labels")
    unique_neg, inv = np.unique(-scores_col, return_inverse=True)
    counts = np.bincount(inv, minlength=len(unique_neg))
    hits = np.bincount(inv[labels_col.astype(bool)], minlength=len(unique_neg))
    return ap(counts, hits), -unique_neg, np.stack([counts, hits], axis=1)


def evaluate_probabilities(
    probs: np.ndarray, truth: np.ndarray, *, decision_threshold: float = 0.5
) -> dict[str, object]:
    """Exact tie-aware macro/micro mAP and thresholded F1 on float32/float64 probability matrices."""
    probs = np.asarray(probs, dtype=np.float64)
    truth = np.asarray(truth)
    if probs.shape != truth.shape or probs.ndim != 2:
        raise ValueError("Expected aligned 2D probability and binary truth matrices")
    if not np.isfinite(probs).all() or (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if ((truth != 0) & (truth != 1)).any():
        raise ValueError("Truth matrix must be binary")

    macro_scores = []
    for j in range(probs.shape[1]):
        col_ap, _, _ = _exact_ap_column(probs[:, j], truth[:, j])
        macro_scores.append(col_ap)

    flat_probs = probs.ravel()
    flat_truth = truth.ravel().astype(bool)
    _, inv = np.unique(-flat_probs, return_inverse=True)
    total = np.bincount(inv)
    positives = np.bincount(inv[flat_truth], minlength=len(total))

    calls = probs >= decision_threshold
    y_bool = truth.astype(bool)
    tp = (calls & y_bool).sum(axis=0).astype(np.float64)
    fp = (calls & ~y_bool).sum(axis=0).astype(np.float64)
    fn = (~calls & y_bool).sum(axis=0).astype(np.float64)
    f1_per_term = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
    tp_sum, fp_sum, fn_sum = float(tp.sum()), float(fp.sum()), float(fn.sum())
    micro_f1 = (
        float(2 * tp_sum / (2 * tp_sum + fp_sum + fn_sum)) if (2 * tp_sum + fp_sum + fn_sum) > 0 else 0.0
    )

    return dict(
        macro_map=float(np.mean(macro_scores)),
        micro_map=ap(total, positives),
        macro_f1=float(np.mean(f1_per_term)),
        micro_f1=micro_f1,
        annotations=int(positives.sum()),
    )


def _apply_probability_postprocess(
    probs: np.ndarray,
    terms: Sequence[str] | None,
    post_cfg: Mapping[str, object],
    *,
    root: Path | None = None,
) -> np.ndarray:
    out = np.asarray(probs, dtype=np.float32).copy()
    if post_cfg.get("propagate_obo") is not None:
        if root is None or terms is None:
            raise ValueError("Ontology propagation requires root path and term identifiers")
        from .ontology import Ontology
        from .types import ProteinTermMatrix, TermSpace

        obo_path = root / str(post_cfg["propagate_obo"])
        go = Ontology.load(obo_path)
        term_list = [str(t) for t in terms]
        known = set(go.terms)
        present_cols = [i for i, t in enumerate(term_list) if t in known]
        if present_cols:
            sub_terms = [term_list[i] for i in present_cols]
            pids = [f"P{i}" for i in range(out.shape[0])]
            mat = ProteinTermMatrix(pids, TermSpace(go.release_id, sub_terms), out[:, present_cols])
            prop = go.propagate(mat, mode="max")
            out[:, present_cols] = prop.select_terms(sub_terms).matrix.toarray()

    min_p = float(post_cfg.get("min_probability", 0.0))
    if min_p > 0.0:
        out[out < min_p] = 0.0

    top_k = post_cfg.get("top_k")
    if top_k is not None:
        k = int(top_k)
        if k < out.shape[1]:
            # Tie-breaking: smaller column index first (consistent with postprocess.TopK)
            cols = np.broadcast_to(np.arange(out.shape[1]), out.shape)
            order = np.lexsort((cols, -out), axis=1)
            masked = np.zeros_like(out)
            rows = np.arange(out.shape[0])[:, None]
            keep = order[:, :k]
            masked[rows, keep] = out[rows, keep]
            out = masked
    return out


def _is_default_postprocess(post_cfg: Mapping[str, object] | None) -> bool:
    if not post_cfg:
        return True
    return (
        float(post_cfg.get("temperature", 1.0)) == 1.0
        and float(post_cfg.get("min_probability", 0.0)) == 0.0
        and post_cfg.get("top_k") is None
        and post_cfg.get("propagate_obo") is None
    )


def evaluate(
    logits,
    truth,
    *,
    temperature: float = 1.0,
    min_probability: float = 0.0,
    top_k: int | None = None,
    precision: str = "float16_lut",
    tile_cols: int = 256,
    decision_threshold: float = 0.5,
    terms: Sequence[str] | None = None,
    propagate_obo: str | None = None,
    root: Path | None = None,
):
    """Evaluate logits against binary truth.

    When logits are float16 and precision='float16_lut' with no row-wise top_k or ontology propagation,
    uses the fast 65536-entry LUT grouping exact float32 sigmoid ties in bounded memory.
    Otherwise converts logits -> probabilities, applies configured postprocessing, and evaluates exactly.
    """
    import torch

    if logits.shape != truth.shape or logits.ndim != 2:
        raise ValueError("Expected aligned 2D logits and a binary truth matrix")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")

    can_use_lut = (
        precision == "float16_lut" and logits.dtype == np.float16 and top_k is None and propagate_obo is None
    )
    if not can_use_lut:
        if (
            precision == "float16_lut"
            and logits.dtype != np.float16
            and top_k is None
            and propagate_obo is None
        ):
            raise ValueError("Expected aligned half-precision logits and a binary truth matrix")
        arr_logits = np.asarray(logits[:], dtype=np.float32)
        arr_truth = np.asarray(truth[:])
        if not np.isfinite(arr_logits).all():
            raise ValueError("Invalid logits or labels")
        scaled = arr_logits / float(temperature)
        probs = torch.from_numpy(scaled).sigmoid().numpy()
        probs = _apply_probability_postprocess(
            probs,
            terms,
            {
                "temperature": temperature,
                "min_probability": min_probability,
                "top_k": top_k,
                "propagate_obo": propagate_obo,
            },
            root=root,
        )
        res = evaluate_probabilities(probs, arr_truth, decision_threshold=decision_threshold)
        return {k: res[k] for k in ("macro_map", "micro_map", "annotations")}

    values = np.arange(65536, dtype=np.uint16).view(np.float16)
    # Include just the finite half values and collapse equal probabilities.
    finite = np.isfinite(values)
    bins = np.full(65536, -1, dtype=np.int32)
    scaled_vals = values[finite].astype("f") / np.float32(temperature)
    probs = torch.from_numpy(scaled_vals).sigmoid().numpy()
    if min_probability > 0.0:
        probs = np.where(probs < np.float32(min_probability), np.float32(0.0), probs)
    unique, bins[finite] = np.unique(-probs, return_inverse=True)
    total = np.zeros(len(unique), dtype=np.int64)
    positives = np.zeros_like(total)
    scores = []
    # HDF5 stores contiguous rows. Transpose one tile at a time for column reduction.
    step = max(1, int(tile_cols))
    for start in range(0, logits.shape[1], step):
        x = bins[logits[:, start : start + step].view(np.uint16).T.copy()]
        y = truth[:, start : start + step].T.copy()
        if (x < 0).any() or ((y != 0) & (y != 1)).any():
            raise ValueError("Invalid logits or labels")
        for ids, labels in zip(x, y, strict=True):
            counts = np.bincount(ids, minlength=len(total))
            hits = np.bincount(ids[labels.astype(bool)], minlength=len(total))
            scores.append(ap(counts, hits))
            total += counts
            positives += hits
    return dict(
        macro_map=float(np.mean(scores)), micro_map=ap(total, positives), annotations=int(positives.sum())
    )


def _matrix(dataset):
    # The release uses contiguous fixed-width HDF5 datasets. Mapping those regions
    # avoids millions of short reads when accumulating by term. Compressed copies
    # must use HDF5's normal decoder.
    offset = dataset.id.get_offset()
    if offset is None or dataset.chunks is not None or dataset.dtype.hasobject:
        return dataset
    return np.memmap(dataset.file.filename, mode="r", dtype=dataset.dtype, offset=offset, shape=dataset.shape)


def _decode_terms(raw_axis) -> list[str]:
    return [t.decode("utf-8") if isinstance(t, (bytes, np.bytes_)) else str(t) for t in raw_axis]


def member(
    root,
    seed,
    *,
    allowed_seeds: Sequence[int] | None = SEEDS,
    labels_seed: int = 12,
    logits_pattern: str = DEFAULT_PATTERN,
    strict_shape: bool = True,
    postprocess: Mapping[str, object] | None = None,
    evaluation: Mapping[str, object] | None = None,
):
    import h5py

    if allowed_seeds is not None and seed not in allowed_seeds:
        raise ValueError("Unknown seed")
    post = dict(DEFAULT_POSTPROCESS, **(postprocess or {}))
    ev = dict(DEFAULT_EVALUATION, **(evaluation or {}))
    # calculate_supervised_metrics.py uses the seed 12 truth for every model by default.
    labels_path = root / filename("labels", labels_seed, logits_pattern)
    logits_path = root / filename("logits", seed, logits_pattern)
    with h5py.File(labels_path) as yf, h5py.File(logits_path) as xf:
        y = yf["labels_df"]
        x = xf["logits_df"]
        for key in ("axis0", "axis1", "block0_items"):
            if not np.array_equal(y[key][:], x[key][:]):
                raise ValueError("Mismatched ProtNote axes")
        if not np.array_equal(y["axis0"][:], y["block0_items"][:]):
            raise ValueError("Unexpected label order")
        proteins, terms = len(y["axis1"]), len(y["axis0"])
        if strict_shape and (proteins, terms) != (43575, 21898):
            raise ValueError("Wrong GO 2019 benchmark")
        if y["block0_values"].shape != (proteins, terms) or x["block0_values"].shape != (proteins, terms):
            raise ValueError("Mismatched ProtNote matrix dimensions")
        term_names = _decode_terms(y["axis0"][:]) if post.get("propagate_obo") else None
        return dict(
            seed=seed,
            proteins=proteins,
            terms=terms,
            **evaluate(
                _matrix(x["block0_values"]),
                _matrix(y["block0_values"]),
                temperature=float(post["temperature"]),
                min_probability=float(post["min_probability"]),
                top_k=post["top_k"],
                precision=str(ev["precision"]),
                tile_cols=int(ev["tile_cols"]),
                decision_threshold=float(post["decision_threshold"]),
                terms=term_names,
                propagate_obo=post["propagate_obo"],
                root=root,
            ),
        )


def _member_worker(args):
    root, seed, kwargs = args
    return member(root, seed, **kwargs)


def _ensemble_replay(
    root: Path,
    seeds: Sequence[int],
    inp: Mapping[str, object],
    post: Mapping[str, object],
    ev: Mapping[str, object],
) -> dict[str, object]:
    """Evaluate averaged logits or averaged probabilities across seeds."""
    import h5py
    import torch

    labels_path = root / filename("labels", int(inp["labels_seed"]), str(inp["logits_pattern"]))
    with h5py.File(labels_path) as yf:
        y = yf["labels_df"]
        if not np.array_equal(y["axis0"][:], y["block0_items"][:]):
            raise ValueError("Unexpected label order")
        axis0 = y["axis0"][:]
        axis1 = y["axis1"][:]
        proteins, terms = len(axis1), len(axis0)
        if inp["strict_shape"] and (proteins, terms) != (43575, 21898):
            raise ValueError("Wrong GO 2019 benchmark")
        truth = np.asarray(y["block0_values"][:])
        term_names = _decode_terms(axis0) if post.get("propagate_obo") else None

    temp = float(post["temperature"])
    agg = str(ev["aggregation"])
    accum = np.zeros((proteins, terms), dtype=np.float32)
    for seed in seeds:
        logits_path = root / filename("logits", seed, str(inp["logits_pattern"]))
        with h5py.File(logits_path) as xf:
            x = xf["logits_df"]
            if (
                not np.array_equal(axis0, x["axis0"][:])
                or not np.array_equal(axis1, x["axis1"][:])
                or not np.array_equal(axis0, x["block0_items"][:])
            ):
                raise ValueError("Mismatched ProtNote axes")
            mat = np.asarray(x["block0_values"][:], dtype=np.float32)
            if not np.isfinite(mat).all():
                raise ValueError("Invalid logits or labels")
            scaled = mat / temp
            if agg == "logit_mean":
                accum += scaled / len(seeds)
            elif agg == "probability_mean":
                accum += torch.from_numpy(scaled).sigmoid().numpy() / len(seeds)
            else:
                raise ValueError(f"Unexpected ensemble aggregation {agg!r}")

    probs = torch.from_numpy(accum).sigmoid().numpy() if agg == "logit_mean" else accum
    probs = _apply_probability_postprocess(probs, term_names, post, root=root)
    metrics = evaluate_probabilities(probs, truth, decision_threshold=float(post["decision_threshold"]))
    return dict(
        proteins=proteins,
        terms=terms,
        macro_map=metrics["macro_map"],
        micro_map=metrics["micro_map"],
        annotations=metrics["annotations"],
    )


def combine(
    rows,
    targets,
    references=None,
    *,
    expected_seeds: Sequence[int] = SEEDS,
    source: str = "released logits",
    aggregation: str = "metric_mean",
    ensemble_result: Mapping[str, object] | None = None,
):
    expected = list(expected_seeds)
    if [r["seed"] for r in rows] != expected or len({r["annotations"] for r in rows}) != 1:
        raise ValueError(f"Expected {len(expected)} distinct runs in order with shared labels")
    report = dict(source=source, aggregation=aggregation, members=rows, targets=targets)
    for name in ("macro_map", "micro_map"):
        values = np.array([r[name] for r in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Invalid summary")
        if aggregation == "metric_mean" or ensemble_result is None:
            report[name] = float(values.mean())
        else:
            report[name] = float(ensemble_result[name])
            report[name + "_member_mean"] = float(values.mean())
        if references is not None and name in references and references[name] is not None:
            ref = np.asarray(references[name], float)
            if ref.shape != (len(expected),) or not np.isfinite(ref).all():
                raise ValueError("Invalid summary")
            report[name + "_reference"] = ref.tolist()
            report[name + "_max_difference"] = float(abs(values - ref).max())
    return report


def _load_references(
    root: Path, seeds: Sequence[int], inp: Mapping[str, object]
) -> dict[str, list[float]] | None:
    ref_file = inp.get("reference_file")
    if not ref_file:
        return None
    ref_path = root / str(ref_file)
    if not ref_path.is_file():
        if list(seeds) == list(SEEDS) and inp.get("strict_shape", True):
            raise FileNotFoundError(ref_path)
        return None
    import pyarrow.parquet as pq

    table = pq.read_table(ref_path).to_pylist()
    selected = [
        r
        for r in table
        if r["model"] == inp["reference_model"] and r["test_name"] == inp["reference_test_name"]
    ]
    refs = {
        name: [r["All"] for r in selected if r["metric"] == key]
        for name, key in [("macro_map", "mAP Macro"), ("micro_map", "mAP Micro")]
    }
    if list(seeds) == list(SEEDS):
        return refs
    if all(s in SEEDS for s in seeds) and all(len(v) == len(SEEDS) for v in refs.values()):
        idx = [SEEDS.index(s) for s in seeds]
        return {k: [v[i] for i in idx] for k, v in refs.items()}
    return None


def score(root, targets, workers=1, *, cfg: Mapping[str, object] | None = None):
    if cfg is None:
        resolved = resolve_config(
            {"mode": "replay", "protocol": "go_rand_test", "workers": workers, "seeds": list(SEEDS)}
        )
    else:
        resolved = resolve_config(cfg)
    if resolved["mode"] == "fit":
        return score_fitted(root, resolved, targets)

    seeds = resolved["seeds"]
    inp = resolved["inputs"]
    post = resolved["postprocess"]
    ev = resolved["evaluation"]
    n_workers = int(ev["workers"])
    refs = _load_references(root, seeds, inp) if _is_default_postprocess(post) else None
    kwargs = dict(
        allowed_seeds=seeds,
        labels_seed=int(inp["labels_seed"]),
        logits_pattern=str(inp["logits_pattern"]),
        strict_shape=bool(inp["strict_shape"]),
        postprocess=post,
        evaluation=ev,
    )
    if n_workers == 1:
        results = [member(root, seed, **kwargs) for seed in seeds]
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        tasks = [(root, seed, kwargs) for seed in seeds]
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(_member_worker, tasks))

    ens = None
    if ev["aggregation"] in ("logit_mean", "probability_mean"):
        ens = _ensemble_replay(root, seeds, inp, post, ev)

    return combine(
        results,
        targets,
        refs,
        expected_seeds=seeds,
        source="released logits",
        aggregation=str(ev["aggregation"]),
        ensemble_result=ens,
    )


# ---------------------------------------------------------------------------
# Multimodal ProtNote architecture & fitting path (authentic repository components)
# ---------------------------------------------------------------------------


def _read_annotated_fasta(path: Path) -> tuple[list[str], list[str], list[list[str]]]:
    """Read ProtNote FASTA format (`>SEQ_ID TERM1 TERM2 ...` followed by sequence lines)."""
    ids: list[str] = []
    seqs: list[str] = []
    annots: list[list[str]] = []
    cur_id: str | None = None
    cur_terms: list[str] = []
    cur_seq: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                if not cur_seq:
                    raise ValueError(f"Empty sequence for {cur_id}")
                ids.append(cur_id)
                seqs.append("".join(cur_seq))
                annots.append(cur_terms)
            parts = line[1:].split()
            if not parts:
                raise ValueError("Malformed FASTA header")
            cur_id = parts[0]
            cur_terms = parts[1:]
            cur_seq = []
        else:
            if cur_id is None:
                raise ValueError("FASTA sequence line before header")
            cur_seq.append(line)
    if cur_id is not None:
        if not cur_seq:
            raise ValueError(f"Empty sequence for {cur_id}")
        ids.append(cur_id)
        seqs.append("".join(cur_seq))
        annots.append(cur_terms)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"Expected non-empty unique sequence identifiers in {path}")
    return ids, seqs, annots


def _load_label_embeddings(
    path: Path, descriptions_per_label: int
) -> tuple[list[str], np.ndarray, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as f:
        terms = [str(t) for t in f["terms"].tolist()]
        emb = np.asarray(f["embeddings"], dtype=np.float32)
        token_counts = np.asarray(f["token_counts"], dtype=np.float32) if "token_counts" in f else None
    if not terms or len(set(terms)) != len(terms):
        raise ValueError("Expected non-empty unique terms in label_embeddings")
    if emb.ndim == 3:
        if emb.shape[0] != len(terms) or emb.shape[1] != descriptions_per_label:
            raise ValueError("3D label embeddings must have shape [n_terms, descriptions_per_label, dim]")
        emb = emb.reshape(len(terms) * descriptions_per_label, emb.shape[2])
    elif emb.ndim == 2:
        if emb.shape[0] != len(terms) * descriptions_per_label:
            raise ValueError("2D label embeddings must have n_terms * descriptions_per_label rows")
    else:
        raise ValueError("label embeddings must be 2D or 3D")
    if not np.isfinite(emb).all():
        raise ValueError("Nonfinite label embeddings")
    return terms, emb, token_counts


def build_multimodal_network(
    protein_dim: int, label_dim: int, mdl_cfg: Mapping[str, object], seq_encoder=None
):
    """Construct ProtNote's dual-projection + joint fusion network in pure PyTorch."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    latent = int(mdl_cfg["latent_dim"])
    proj_layers = int(mdl_cfg["projection_layers"])
    proj_scale = int(mdl_cfg["projection_scale"])
    fusion = str(mdl_cfg["fusion"])
    out_layers = int(mdl_cfg["output_mlp_layers"])
    out_scale = float(mdl_cfg["output_mlp_scale"])
    use_bn = bool(mdl_cfg["batch_norm"])
    dropout = float(mdl_cfg["dropout"])
    seq_drop = float(mdl_cfg["sequence_embedding_dropout"])
    lbl_drop = float(mdl_cfg["label_embedding_dropout"])
    noise_alpha = float(mdl_cfg["label_noising_alpha"])
    temperature = float(mdl_cfg["temperature"])
    train_seq = bool(mdl_cfg["train_sequence_encoder"])

    def _projection_mlp(in_dim: int, pre_dropout: float) -> nn.Module:
        dims = [in_dim] + [latent * proj_scale] * (proj_layers - 1) + [latent]
        blocks: list[nn.Module] = []
        if pre_dropout > 0.0:
            blocks.append(nn.Dropout(pre_dropout))
        for idx in range(len(dims) - 1):
            a, b = dims[idx], dims[idx + 1]
            blocks.append(nn.Linear(a, b, bias=False))
            blocks.append(nn.BatchNorm1d(b))
            if idx < len(dims) - 2:
                blocks.append(nn.ReLU())
                if dropout > 0.0:
                    blocks.append(nn.Dropout(dropout))
        return nn.Sequential(*blocks)

    def _output_mlp(in_dim: int) -> nn.Module:
        hidden = max(1, int(round(out_scale * latent)))
        layers: list[nn.Module] = []
        use_bias = not use_bn
        for idx in range(out_layers):
            layers.append(nn.Linear(in_dim if idx == 0 else hidden, hidden, bias=use_bias))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            if idx < out_layers - 1 and dropout > 0.0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, 1))
        return nn.Sequential(*layers)

    class ProtNoteNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.sequence_encoder = seq_encoder
            self.train_sequence_encoder = train_seq
            if self.sequence_encoder is not None and not self.train_sequence_encoder:
                for p in self.sequence_encoder.parameters():
                    p.requires_grad = False
            self.W_p = _projection_mlp(protein_dim, seq_drop)
            self.W_l = _projection_mlp(label_dim, lbl_drop)
            self.fusion = fusion
            self.temperature = temperature
            self.noise_alpha = noise_alpha
            if fusion.startswith("concatenation"):
                mult = 2 if fusion == "concatenation" else 3
                self.output_layer = _output_mlp(latent * mult)
            else:
                self.output_layer = None

        def forward(
            self, seq_inputs: torch.Tensor, label_embeddings: torch.Tensor, descriptions_per_label: int = 1
        ):
            if self.sequence_encoder is not None:
                if self.training and self.train_sequence_encoder:
                    p_feat = self.sequence_encoder(seq_inputs)
                else:
                    with torch.no_grad():
                        p_feat = self.sequence_encoder(seq_inputs)
            else:
                p_feat = seq_inputs

            l_feat = label_embeddings
            if self.training and self.noise_alpha > 0.0:
                scale = self.noise_alpha / math.sqrt(l_feat.shape[1])
                l_feat = l_feat + (2.0 * torch.rand_like(l_feat) - 1.0) * scale

            p_lat = self.W_p(p_feat)
            l_lat = self.W_l(l_feat)
            n_seq, n_lbl = p_lat.shape[0], l_lat.shape[0]

            if self.fusion == "similarity":
                p_norm = F.normalize(p_lat, dim=-1, p=2)
                l_norm = F.normalize(l_lat, dim=-1, p=2)
                logits = torch.mm(p_norm, l_norm.t()) / self.temperature
            else:
                p_exp = p_lat[:, None, :].expand(n_seq, n_lbl, latent)
                l_exp = l_lat[None, :, :].expand(n_seq, n_lbl, latent)
                parts = [p_exp, l_exp]
                if self.fusion == "concatenation_diff":
                    parts.append(p_exp - l_exp)
                elif self.fusion == "concatenation_prod":
                    parts.append(p_exp * l_exp)
                joint = torch.cat(parts, dim=-1).reshape(n_seq * n_lbl, -1)
                logits = self.output_layer(joint).reshape(n_seq, n_lbl)

            if not self.training and descriptions_per_label > 1:
                probs = (
                    torch.sigmoid(logits)
                    .reshape(n_seq, n_lbl // descriptions_per_label, descriptions_per_label)
                    .mean(dim=-1)
                )
                logits = torch.special.logit(probs, eps=1e-7)
            return logits

    return ProtNoteNet()


def prepare(root: Path, out: Path, cfg: Mapping[str, object]) -> dict[str, object]:
    """Prepare sequence features, label embeddings and multi-hot targets for ProtNote fitting."""
    resolved = resolve_config(cfg)
    if resolved["mode"] != "fit":
        raise ValueError("ProtNote prepare requires mode='fit'")
    inp = resolved["inputs"]
    terms, label_emb, token_counts = _load_label_embeddings(
        root / str(inp["label_embeddings_file"]), int(inp["descriptions_per_label"])
    )
    term_idx = {t: i for i, t in enumerate(terms)}

    precomputed_map: dict[str, np.ndarray] | None = None
    if inp["sequence_features"] == "precomputed":
        with np.load(root / str(inp["sequence_embeddings_file"]), allow_pickle=False) as f:
            emb_ids = [str(x) for x in f["ids"].tolist()]
            emb_mat = np.asarray(f["embeddings"], dtype=np.float32)
        if emb_mat.ndim != 2 or emb_mat.shape[0] != len(emb_ids) or not np.isfinite(emb_mat).all():
            raise ValueError("Invalid precomputed sequence embeddings")
        precomputed_map = dict(zip(emb_ids, emb_mat, strict=True))

    splits_meta = {}
    seen_ids: set[str] = set()
    for fold, key in (("train", "train_fasta"), ("valid", "valid_fasta"), ("test", "test_fasta")):
        ids, seqs, annots = _read_annotated_fasta(root / str(inp[key]))
        if seen_ids.intersection(ids):
            raise ValueError(f"Overlapping sequence identifiers across splits in {fold}")
        seen_ids.update(ids)
        y = np.zeros((len(ids), len(terms)), dtype=np.float32)
        for row_i, row_terms in enumerate(annots):
            for t in row_terms:
                if t in term_idx:
                    y[row_i, term_idx[t]] = 1.0
        if fold in ("train", "valid") and y.sum() == 0:
            raise ValueError(f"No in-vocabulary annotations found in {fold}")

        payload: dict[str, object] = {"ids": np.asarray(ids), "labels": y}
        if precomputed_map is not None:
            missing = [pid for pid in ids if pid not in precomputed_map]
            if missing:
                raise ValueError(f"Missing sequence embeddings for {missing[:3]}")
            payload["embeddings"] = np.stack([precomputed_map[pid] for pid in ids], axis=0)
        else:
            from .features.onehot import ProteInferResidues

            max_obs = max(len(s) for s in seqs)
            if max_obs > int(inp["max_len"]):
                raise ValueError(f"Sequence length {max_obs} exceeds inputs.max_len={inp['max_len']}")
            # Validate residues eagerly while storing compact sequences
            ProteInferResidues(max_len=int(inp["max_len"])).encode(seqs[:1])
            for s in seqs:
                ProteInferResidues(max_len=max(len(s), 1)).encode([s])
            payload["sequences"] = np.asarray(seqs)
        np.savez(out / f"{fold}.npz", **payload)
        splits_meta[fold] = {"proteins": len(ids), "annotations": int(y.sum())}

    np.savez(
        out / "labels_meta.npz",
        terms=np.asarray(terms),
        label_embeddings=label_emb,
        descriptions_per_label=int(inp["descriptions_per_label"]),
        inputs_config=json.dumps(inp, sort_keys=True),
        **(dict(token_counts=token_counts) if token_counts is not None else {}),
    )
    return {"terms": len(terms), "splits": splits_meta}


def _make_loss(trn_cfg: Mapping[str, object]):
    import torch
    import torch.nn.functional as F

    kind = str(trn_cfg["loss"])
    if kind == "bce":
        return F.binary_cross_entropy_with_logits
    if kind == "weighted_bce":
        pw = float(trn_cfg["pos_weight"])
        return lambda logits, target: F.binary_cross_entropy_with_logits(
            logits, target, pos_weight=torch.tensor(pw, dtype=logits.dtype, device=logits.device)
        )
    if kind == "focal":
        gamma = float(trn_cfg["focal_gamma"])

        def focal(logits, target):
            ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            p = torch.sigmoid(logits)
            pt = p * target + (1.0 - p) * (1.0 - target)
            return (ce * (1.0 - pt) ** gamma).mean()

        return focal
    raise ValueError(f"Unsupported loss {kind!r}")


def _make_optimizer(params, trn_cfg: Mapping[str, object]):
    import torch

    trainable = [p for p in params if p.requires_grad]
    if not trainable:
        raise ValueError("ProtNote model has no trainable parameters")
    opt = str(trn_cfg["optimizer"])
    lr = float(trn_cfg["learning_rate"])
    wd = float(trn_cfg["weight_decay"])
    if opt == "adamw":
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    if opt == "adam":
        return torch.optim.Adam(trainable, lr=lr, weight_decay=wd)
    if opt == "sgd":
        return torch.optim.SGD(trainable, lr=lr, weight_decay=wd, momentum=0.9)
    raise ValueError(f"Unsupported optimizer {opt!r}")


def _encode_batch(fold_data: Mapping[str, np.ndarray], rows: np.ndarray, featurizer, device: str):
    import torch

    if "embeddings" in fold_data:
        return torch.as_tensor(fold_data["embeddings"][rows], dtype=torch.float32, device=device)
    seqs = [str(fold_data["sequences"][i]) for i in rows]
    max_batch_len = max(len(s) for s in seqs)
    arr = featurizer.encode(seqs)[:, :, :max_batch_len]
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def train(
    out: Path, cfg: Mapping[str, object], member_idx: int = 1, *, check: bool = False, pilot: bool = False
):
    """Train one ProtNote multimodal seed and save checkpoint + test logits."""
    import torch

    resolved = resolve_config(cfg)
    if resolved["mode"] != "fit":
        raise ValueError("ProtNote train requires mode='fit'")
    inp = resolved["inputs"]
    mdl = resolved["model"]
    trn = resolved["training"]
    seeds = resolved["seeds"]
    if not (1 <= member_idx <= len(seeds)):
        raise ValueError(f"Member {member_idx} outside configured seeds (1..{len(seeds)})")

    meta = dict(np.load(out / "labels_meta.npz"))
    if json.loads(str(meta["inputs_config"])) != inp:
        raise ValueError("Prepared ProtNote inputs differ from the recipe")
    train_data = dict(np.load(out / "train.npz"))
    valid_data = dict(np.load(out / "valid.npz"))
    test_data = dict(np.load(out / "test.npz"))

    if check or trn["device"] == "cpu":
        device = "cpu"
    elif trn["device"] == "cuda":
        device = "cuda"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    seed = int(seeds[member_idx - 1])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    label_emb_np = meta["label_embeddings"].astype(np.float32)
    desc_per_label = int(meta["descriptions_per_label"])
    n_terms = len(meta["terms"])
    if desc_per_label > 1:
        # During training, repeat targets per description or average descriptions into per-term embeddings
        train_label_emb_np = label_emb_np.reshape(n_terms, desc_per_label, -1).mean(axis=1)
    else:
        train_label_emb_np = label_emb_np

    featurizer = None
    seq_encoder = None
    if inp["sequence_features"] == "proteinfer":
        from .features.onehot import ProteInferResidues
        from .nn.residues import ProteInfer

        featurizer = ProteInferResidues(max_len=int(inp["max_len"]))
        seq_encoder = ProteInfer(
            featurizer.output_shape,
            filters=int(mdl["filters"]),
            kernel_size=int(mdl["kernel_size"]),
            num_layers=int(mdl["num_layers"]),
            dilation_rate=int(mdl["dilation_rate"]),
            first_dilated_layer=int(mdl["first_dilated_layer"]),
            bottleneck=float(mdl["bottleneck"]),
            denominator_power=float(mdl["denominator_power"]),
        )
        protein_dim = seq_encoder.out_dim
    else:
        protein_dim = int(train_data["embeddings"].shape[1])

    net = build_multimodal_network(protein_dim, label_emb_np.shape[1], mdl, seq_encoder=seq_encoder).to(
        device
    )
    opt = _make_optimizer(net.parameters(), trn)
    loss_fn = _make_loss(trn)
    batch_size = int(trn["batch_size"])

    train_label_emb = torch.as_tensor(train_label_emb_np, dtype=torch.float32, device=device)
    infer_label_emb = torch.as_tensor(label_emb_np, dtype=torch.float32, device=device)

    @torch.no_grad()
    def predict_logits(fold_data: Mapping[str, np.ndarray]) -> np.ndarray:
        net.eval()
        n = len(fold_data["ids"])
        chunks = []
        for start in range(0, n, batch_size):
            rows = np.arange(start, min(start + batch_size, n))
            x = _encode_batch(fold_data, rows, featurizer, device)
            logits = net(x, infer_label_emb, descriptions_per_label=desc_per_label)
            chunks.append(logits.cpu().numpy().astype(np.float32))
        return np.vstack(chunks)

    if check:
        sample_rows = np.arange(min(batch_size, len(valid_data["ids"])))
        net.eval()
        with torch.no_grad():
            x = _encode_batch(valid_data, sample_rows, featurizer, device)
            sample_logits = net(x, infer_label_emb, descriptions_per_label=desc_per_label).cpu().numpy()
        if not np.isfinite(sample_logits).all():
            raise ValueError("Nonfinite ProtNote check logits")
        print("checked", sample_logits.shape)
        return {"checked_shape": list(sample_logits.shape), "seed": seed}

    dest = out / f"model-{member_idx}.pt"
    if not pilot and dest.exists():
        raise FileExistsError(dest)

    selection = str(trn["selection"])
    best = -float("inf")
    grad_clip = trn["grad_clip"]
    n_train = len(train_data["ids"])
    valid_truth = valid_data["labels"]

    for epoch in range(int(trn["epochs"])):
        net.train()
        order = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            rows = order[start : start + batch_size]
            if len(rows) == 1 and bool(mdl["batch_norm"]) and n_train > 1:
                # BatchNorm1d in training mode requires batch >= 2; borrow first element outside rows
                extra = order[0] if order[0] != rows[0] else order[1]
                rows = np.array([rows[0], extra])
            opt.zero_grad(set_to_none=True)
            x = _encode_batch(train_data, rows, featurizer, device)
            y = torch.as_tensor(train_data["labels"][rows], dtype=torch.float32, device=device)
            logits = net(x, train_label_emb, descriptions_per_label=1)
            loss = loss_fn(logits, y)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=float(grad_clip))
            opt.step()
        if pilot and epoch >= 1:
            return {"pilot_Completed": True, "seed": seed}

        val_logits = predict_logits(valid_data)
        val_probs = torch.from_numpy(val_logits).sigmoid().numpy()
        val_metrics = evaluate_probabilities(val_probs, valid_truth)
        val_loss = float(
            loss_fn(
                torch.as_tensor(val_logits, dtype=torch.float32),
                torch.as_tensor(valid_truth, dtype=torch.float32),
            ).item()
        )
        if selection == "val_macro_map":
            criterion = val_metrics["macro_map"]
        elif selection == "val_micro_map":
            criterion = val_metrics["micro_map"]
        elif selection == "val_loss":
            criterion = -val_loss
        else:
            criterion = float(epoch)
        if selection == "last" or criterion > best:
            best = criterion
            torch.save(net.state_dict(), dest.with_suffix(".partial"))
            os.replace(dest.with_suffix(".partial"), dest)

    if pilot:
        return {"pilot_completed": True, "seed": seed}

    net.load_state_dict(torch.load(dest, weights_only=True, map_location=device))
    test_logits = predict_logits(test_data)
    fit_cfg_sig = {k: resolved[k] for k in ("inputs", "model", "training")}
    np.savez(
        out / f"member-{member_idx}.npz",
        ids=test_data["ids"],
        terms=meta["terms"],
        logits=test_logits,
        seed=seed,
        validation=float(-best if selection == "val_loss" else best),
        selection=selection,
        fit_config=json.dumps(fit_cfg_sig, sort_keys=True),
    )
    return {"seed": seed, "validation": float(-best if selection == "val_loss" else best)}


def predict(out: Path, cfg: Mapping[str, object]) -> dict[str, object]:
    """Re-run or verify test-set predictions from saved fitted ProtNote checkpoints."""
    import torch

    resolved = resolve_config(cfg)
    if resolved["mode"] != "fit":
        raise ValueError("ProtNote predict requires mode='fit'")
    inp = resolved["inputs"]
    mdl = resolved["model"]
    trn = resolved["training"]
    meta = dict(np.load(out / "labels_meta.npz"))
    if json.loads(str(meta["inputs_config"])) != inp:
        raise ValueError("Prepared ProtNote inputs differ from the recipe")
    test_data = dict(np.load(out / "test.npz"))
    device = "cpu" if trn["device"] == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")

    label_emb_np = meta["label_embeddings"].astype(np.float32)
    desc_per_label = int(meta["descriptions_per_label"])
    featurizer = None
    seq_encoder = None
    if inp["sequence_features"] == "proteinfer":
        from .features.onehot import ProteInferResidues
        from .nn.residues import ProteInfer

        featurizer = ProteInferResidues(max_len=int(inp["max_len"]))
        seq_encoder = ProteInfer(
            featurizer.output_shape,
            filters=int(mdl["filters"]),
            kernel_size=int(mdl["kernel_size"]),
            num_layers=int(mdl["num_layers"]),
            dilation_rate=int(mdl["dilation_rate"]),
            first_dilated_layer=int(mdl["first_dilated_layer"]),
            bottleneck=float(mdl["bottleneck"]),
            denominator_power=float(mdl["denominator_power"]),
        )
        protein_dim = seq_encoder.out_dim
    else:
        protein_dim = int(test_data["embeddings"].shape[1])

    infer_label_emb = torch.as_tensor(label_emb_np, dtype=torch.float32, device=device)
    batch_size = int(trn["batch_size"])
    fit_cfg_sig = {k: resolved[k] for k in ("inputs", "model", "training")}

    for member_idx, seed in enumerate(resolved["seeds"], 1):
        ckpt = out / f"model-{member_idx}.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(ckpt)
        net = build_multimodal_network(protein_dim, label_emb_np.shape[1], mdl, seq_encoder=seq_encoder).to(
            device
        )
        net.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
        net.eval()
        chunks = []
        n = len(test_data["ids"])
        with torch.no_grad():
            for start in range(0, n, batch_size):
                rows = np.arange(start, min(start + batch_size, n))
                x = _encode_batch(test_data, rows, featurizer, device)
                chunks.append(
                    net(x, infer_label_emb, descriptions_per_label=desc_per_label)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
        logits = np.vstack(chunks)
        prev_val = 0.0
        member_path = out / f"member-{member_idx}.npz"
        if member_path.is_file():
            with np.load(member_path) as prev:
                if "validation" in prev:
                    prev_val = float(prev["validation"])
        np.savez(
            member_path,
            ids=test_data["ids"],
            terms=meta["terms"],
            logits=logits,
            seed=int(seed),
            validation=prev_val,
            selection=str(trn["selection"]),
            fit_config=json.dumps(fit_cfg_sig, sort_keys=True),
        )
    return {"members": len(resolved["seeds"]), "proteins": len(test_data["ids"])}


def score_fitted(
    root: Path, resolved: Mapping[str, object], targets: Mapping[str, float], *, out: Path | None = None
) -> dict[str, object]:
    """Score fitted ProtNote checkpoints/logits with configurable postprocessing and aggregation."""
    import torch

    work = out if out is not None else root
    meta = dict(np.load(work / "labels_meta.npz"))
    if json.loads(str(meta["inputs_config"])) != resolved["inputs"]:
        raise ValueError("Prepared ProtNote inputs differ from the recipe")
    test_data = dict(np.load(work / "test.npz"))
    truth = test_data["labels"]
    terms = [str(t) for t in meta["terms"].tolist()]
    expected_ids = test_data["ids"].tolist()

    post = resolved["postprocess"]
    ev = resolved["evaluation"]
    seeds = resolved["seeds"]
    fit_cfg_sig = {k: resolved[k] for k in ("inputs", "model", "training")}
    temp = float(post["temperature"])

    rows = []
    member_logits = []
    member_probs = []
    for i, seed in enumerate(seeds, 1):
        with np.load(work / f"member-{i}.npz") as res:
            if (
                int(res["seed"]) != int(seed)
                or res["ids"].tolist() != expected_ids
                or res["terms"].tolist() != terms
                or json.loads(str(res["fit_config"])) != fit_cfg_sig
            ):
                raise ValueError("Fitted ProtNote member disagrees on seed, roster or configuration")
            logits = np.asarray(res["logits"], dtype=np.float32)
            if logits.shape != truth.shape or not np.isfinite(logits).all():
                raise ValueError("Invalid fitted logits")
            scaled = logits / temp
            probs = torch.from_numpy(scaled).sigmoid().numpy()
            post_probs = _apply_probability_postprocess(probs, terms, post, root=root)
            m = evaluate_probabilities(
                post_probs, truth, decision_threshold=float(post["decision_threshold"])
            )
            rows.append(
                dict(
                    seed=int(seed),
                    proteins=truth.shape[0],
                    terms=truth.shape[1],
                    macro_map=m["macro_map"],
                    micro_map=m["micro_map"],
                    macro_f1=m["macro_f1"],
                    micro_f1=m["micro_f1"],
                    annotations=m["annotations"],
                )
            )
            member_logits.append(scaled)
            member_probs.append(probs)

    ens_result = None
    agg = str(ev["aggregation"])
    if agg == "logit_mean":
        mean_logits = np.mean(np.stack(member_logits, axis=0), axis=0)
        ens_probs = _apply_probability_postprocess(
            torch.from_numpy(mean_logits).sigmoid().numpy(), terms, post, root=root
        )
        ens_result = evaluate_probabilities(
            ens_probs, truth, decision_threshold=float(post["decision_threshold"])
        )
    elif agg == "probability_mean":
        mean_probs = np.mean(np.stack(member_probs, axis=0), axis=0)
        ens_probs = _apply_probability_postprocess(mean_probs, terms, post, root=root)
        ens_result = evaluate_probabilities(
            ens_probs, truth, decision_threshold=float(post["decision_threshold"])
        )

    return combine(
        rows,
        dict(targets),
        references=None,
        expected_seeds=seeds,
        source="retrained",
        aggregation=agg,
        ensemble_result=ens_result,
    )
