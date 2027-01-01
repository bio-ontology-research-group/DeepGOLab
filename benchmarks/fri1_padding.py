"""Measure the effect of padding alone on a fixed, unmasked DeepFRI fit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from deepgolab.fri1 import mask_pooling, shards
from fri1_train import decode
from fri_gearnet import keras, layers_from, tf


def audit(repo, root, fit):
    ref = layers_from(repo)
    params = json.loads((fit / "params.json").read_text())
    if params.get("mask_padding") or params.get("pilot"):
        raise ValueError("Use an unmasked full fit")
    raw = (fit / "architecture.json").read_text().replace("CuDNNLSTM", "LSTM")
    model = keras.models.model_from_json(raw, custom_objects=vars(ref))
    weights = fit / "best.h5"
    model.load_weights(weights)
    masked = mask_pooling(model)
    paired = keras.Model(model.inputs, [model.output, masked.output])

    @tf.function(
        input_signature=[tf.TensorSpec([1, None, None], tf.float32), tf.TensorSpec([1, None, 26], tf.float32)]
    )
    def predict(adj, seq):
        return tf.stack([p[0, :, 0] for p in paired([adj, seq], training=False)])

    files, _ = shards(root, "valid")
    values = {n: [] for n in (0, 250, 650)}
    for row in tf.data.TFRecordDataset(str(files[0])):
        x, _ = decode(row, params["ontology"], len(params["goterms"]))
        if len(x["seq"]) >= 320:
            continue
        for n, rows in values.items():
            seq = tf.pad(x["seq"], [[0, n], [0, 0]])
            adj = tf.pad(x["cmap"], [[0, n], [0, n]])
            rows.append(predict(tf.cast(adj[None], tf.float32), seq[None]).numpy())
        if len(values[0]) == 32:
            break
    baseline = np.stack(values.pop(0))
    if len(baseline) != 32:
        raise ValueError("Insufficient validation proteins")
    np.testing.assert_allclose(baseline[:, 0], baseline[:, 1], rtol=0, atol=1e-6)
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(weights_sha256=digest, aspect=params["ontology"], proteins=len(baseline), padding={})
    for n, rows in values.items():
        padded = np.stack(rows)
        np.testing.assert_allclose(baseline[:, 0], padded[:, 1], rtol=0, atol=1e-5)
        changes = report["padding"][n] = {}
        for i, label in enumerate(("original", "masked")):
            delta = np.abs(padded[:, i] - baseline[:, 0])
            changes[label] = dict(
                max_change=float(delta.max()),
                median_max_change=float(np.median(delta.max(axis=1))),
                top_changed=int(np.sum(baseline[:, 0].argmax(1) != padded[:, i].argmax(1))),
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "root", "fit"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
