"""Evaluate ProtNote's deposited GO 2019 predictions in bounded memory."""

import numpy as np

SEEDS = (12, 22, 32, 42, 52)


def filename(kind, seed):
    return f"test_1_{kind}_TEST_DATA_PATH_seed_replicates_v9_{seed}_sum_last_epoch.h5"


def ap(count, positive):
    """Average precision in descending score bins, with all ties admitted together."""
    present = np.flatnonzero(positive)
    if not len(present):
        return 0.0
    hits = positive[present]
    precision = np.cumsum(hits) / np.cumsum(count)[present]
    return float(np.dot(precision, hits) / hits.sum())


def evaluate(logits, truth):
    """The release stores float16 logits. Use a lookup to group exact float32 sigmoid ties."""
    import torch

    if logits.shape != truth.shape or logits.ndim != 2 or logits.dtype != np.float16:
        raise ValueError("Expected aligned half-precision logits and a binary truth matrix")
    values = np.arange(65536, dtype=np.uint16).view(np.float16)
    # Include just the finite half values and collapse equal probabilities.
    finite = np.isfinite(values)
    bins = np.full(65536, -1, dtype=np.int32)
    probs = torch.from_numpy(values[finite].astype("f")).sigmoid().numpy()
    unique, bins[finite] = np.unique(-probs, return_inverse=True)
    total = np.zeros(len(unique), dtype=np.int64)
    positives = np.zeros_like(total)
    scores = []
    # HDF5 stores contiguous rows. Transpose one tile at a time for column reduction.
    for start in range(0, logits.shape[1], 256):
        x = bins[logits[:, start : start + 256].view(np.uint16).T.copy()]
        y = truth[:, start : start + 256].T.copy()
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


def member(root, seed):
    import h5py

    if seed not in SEEDS:
        raise ValueError("Unknown seed")
    # calculate_supervised_metrics.py uses the seed 12 truth for every model.
    with h5py.File(root / filename("labels", 12)) as yf, h5py.File(root / filename("logits", seed)) as xf:
        y = yf["labels_df"]
        x = xf["logits_df"]
        for key in ("axis0", "axis1", "block0_items"):
            if not np.array_equal(y[key][:], x[key][:]):
                raise ValueError("Mismatched ProtNote axes")
        if not np.array_equal(y["axis0"][:], y["block0_items"][:]):
            raise ValueError("Unexpected label order")
        proteins, terms = len(y["axis1"]), len(y["axis0"])
        if (proteins, terms) != (43575, 21898) or y["block0_values"].shape != (proteins, terms):
            raise ValueError("Wrong GO 2019 benchmark")
        return dict(
            seed=seed,
            proteins=proteins,
            terms=terms,
            **evaluate(_matrix(x["block0_values"]), _matrix(y["block0_values"])),
        )


def combine(rows, targets, references):
    if [r["seed"] for r in rows] != list(SEEDS) or len({r["annotations"] for r in rows}) != 1:
        raise ValueError("Expected five distinct runs with shared labels")
    report = dict(source="released logits", members=rows, targets=targets)
    for name in ("macro_map", "micro_map"):
        values = np.array([r[name] for r in rows])
        ref = np.asarray(references[name], float)
        if ref.shape != (5,) or not np.isfinite(values).all() or not np.isfinite(ref).all():
            raise ValueError("Invalid summary")
        report[name] = float(values.mean())
        report[name + "_reference"] = ref.tolist()
        report[name + "_max_difference"] = float(abs(values - ref).max())
    return report


def score(root, targets, workers=1):
    import pyarrow.parquet as pq

    table = pq.read_table(root / "supervised_metrics_df.parquet").to_pylist()
    selected = [r for r in table if r["model"] == "ProtNote" and r["test_name"] == "GO 2019 Supervised"]
    refs = {
        name: [r["All"] for r in selected if r["metric"] == key]
        for name, key in [("macro_map", "mAP Macro"), ("micro_map", "mAP Micro")]
    }
    if workers == 1:
        results = [member(root, seed) for seed in SEEDS]
    else:
        from concurrent.futures import ProcessPoolExecutor
        from itertools import repeat
        from multiprocessing import get_context

        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(member, repeat(root), SEEDS))
    return combine(results, targets, refs)
