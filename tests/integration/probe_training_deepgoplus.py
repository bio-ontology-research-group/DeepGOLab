"""Compare the released DeepGOPlus checkpoint, log and validation rows without retraining.

Run with PROTFUNC_DATA set and h5py installed. Only the training and validation partitions
are used, so no setting is selected against the test set.
"""
import csv
import json
import math

import h5py
import numpy as np
import torch
from probe_keras_weights_deepgoplus import SNAP, OneHot, build_model, frame_columns, keras_weights
from deepgolab.datasets._convert import sets_to_matrix


def check():
    weights = keras_weights()
    root = SNAP.path("data_cafa")
    terms = frame_columns(root / "terms.pkl")["terms"]
    train = frame_columns(root / "train_data_train.pkl")
    valid = frame_columns(root / "train_data_valid.pkl")
    full = frame_columns(root / "train_data.pkl")
    order = np.random.RandomState(0).permutation(len(full["proteins"]))
    ids = train["proteins"] + valid["proteins"]
    assert np.array_equal(np.array(full["proteins"])[order], ids)
    source = dict(zip(full["proteins"], map(set, full["annotations"])))
    selected = set(terms)
    seqs = dict(zip(full["proteins"], full["sequences"]))
    differences = {}
    for fold, d in (("train", train), ("valid", valid)):
        diff = [source[p] ^ set(a) for p, a in zip(d["proteins"], d["annotations"])]
        differences[fold] = dict(
            changed_sequences=sum(seqs[p] != s for p, s in zip(d["proteins"], d["sequences"])),
            changed_annotations=sum(bool(x) for x in diff),
            changed_output_rows=sum(bool(x & selected) for x in diff),
            changed_output_labels=sum(len(x & selected) for x in diff),
        )
    partition = {p: set(a) for d in (train, valid) for p, a in zip(d["proteins"], d["annotations"])}
    with h5py.File(weights, "r") as f:
        steps = int(f["optimizer_weights/Adam/iterations:0"][()])
        # First moment of the output bias. For mean BCE, multiplying by the
        # number of classes yields the moving average of predicted minus true labels.
        moment = f["optimizer_weights/training/Adam/Variable_33:0"][:].astype(float) * len(terms)
        beta = json.loads(f.attrs["training_config"])["optimizer_config"]["config"]["beta_1"]
    n = len(train["proteins"])
    y = sets_to_matrix(train["proteins"], partition, terms)
    candidates = {}
    for batch in (16, 32, 64, 128, 256):
        batches = math.ceil(n / batch)
        size = np.diff(np.r_[np.arange(0, n, batch), n])
        idx = np.arange(n) // batch
        # With the original fixed ordering, the previous epoch contributes
        # less than beta**235. Negative mean probabilities are impossible.
        mass = (1 - beta) * beta ** (batches - 1 - idx) / size[idx]
        avg = moment + mass @ y
        candidates[batch] = dict(steps_per_epoch=batches, full_epochs=steps / batches,
                                 negative_means=int((avg < -1e-6).sum()))
    with (root / "training.csv").open() as src:
        best = min(csv.DictReader(src), key=lambda row: float(row["val_loss"]))
    probs = np.stack(valid["preds"])
    enc, sc = build_model(terms)
    sample = np.linspace(0, len(probs) - 1, 16, dtype=int)
    features = OneHot(preset="deepgoplus").encode([valid["sequences"][i] for i in sample])
    with torch.no_grad():
        predicted = torch.sigmoid(sc(enc(torch.from_numpy(features)))).numpy()
    delta = float(np.max(np.abs(predicted - probs[sample])))
    truth = sets_to_matrix(valid["proteins"], partition, terms)
    losses = []
    for i in range(0, len(probs), 256):
        p = np.clip(probs[i:i + 256].astype(float), 1e-7, 1 - 1e-7)
        t = truth[i:i + 256].toarray()
        losses.extend(-np.where(t > 0, np.log(p), np.log1p(-p)).mean(axis=1))
    return dict(differences=differences, train=n, validation=len(losses), terms=len(terms), steps=steps,
                candidates=candidates, validation_sample_max_abs_diff=delta,
                validation_bce=float(np.mean(losses)), best_log_entry=best)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
