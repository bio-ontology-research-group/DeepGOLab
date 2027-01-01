"""Train the pinned DeepFRI network on compacted original TFRecords."""

import argparse
import json
import os
import random
from pathlib import Path

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import tensorflow as tf


def decode(raw, aspect, size):
    keys = ("contacts", "seq", aspect)
    row = tf.io.parse_single_example(raw, {key: tf.io.FixedLenFeature([], tf.string) for key in keys})
    seq = tf.io.decode_raw(row["seq"], tf.uint8)
    n = tf.size(seq)
    bits = tf.io.decode_raw(row["contacts"], tf.uint8)
    shifts = tf.constant([1, 2, 4, 8, 16, 32, 64, 128], tf.uint8)
    flat = tf.reshape(tf.bitwise.bitwise_and(bits[:, None], shifts) != 0, [-1])
    cmap = tf.reshape(tf.cast(flat[: n * n], tf.uint8), [n, n])
    y = tf.cast(tf.reshape(tf.io.decode_raw(row[aspect], tf.uint8), [size]), tf.float32)
    return {"seq": tf.one_hot(tf.cast(seq, tf.int32), 26), "cmap": cmap}, tf.stack([y, 1 - y], axis=-1)


def dataset(root, aspect, size, split, batch, merged=False):
    from deepgolab.fri1 import shards

    files, count = shards(root, split, merged)
    data = tf.data.TFRecordDataset([str(path) for path in files], num_parallel_reads=8)
    data = data.map(lambda row: decode(row, aspect, size), num_parallel_calls=tf.data.AUTOTUNE)
    # Cache decoded binary contacts, and let Keras cast them at the model boundary.
    data = data.cache().shuffle(2000 + 3 * batch).padded_batch(batch).repeat().prefetch(tf.data.AUTOTUNE)
    print(split, count, count // batch, flush=True)
    return data, count // batch


def build(root, aspect, graph_activation="elu"):
    from deepfrier.DeepFRI import DeepFRI

    configs = [json.loads(f.read_text()) for f in root.glob("DeepFRI*params.json")]
    (cfg,) = [c for c in configs if c["ontology"] == aspect]
    if cfg["cmap_type"] != "ca" or cfg["cmap_thresh"] != 10 or cfg["pad_len"] is not None:
        raise ValueError("Contact data mismatch")
    model = DeepFRI(
        output_dim=len(cfg["goterms"]),
        n_channels=26,
        lm_model_name=str(root / "lstm_lm.hdf5"),
        gc_dims=cfg["gc_dims"],
        fc_dims=cfg["fc_dims"],
        lr=cfg["lr"],
        drop=cfg["dropout"],
        l2_reg=cfg["l2_reg"],
        gc_layer=cfg["gc_layer"],
    ).model
    graph = [layer for layer in model.layers if type(layer).__name__ == cfg["gc_layer"]]
    if len(graph) != len(cfg["gc_dims"]) or any(layer.activation.__name__ != "elu" for layer in graph):
        raise ValueError("Unexpected upstream graph layers")
    # Match the activation in the released MultiGraphConv checkpoints for the ReLU control.
    for layer in graph:
        layer.activation = tf.keras.activations.get(graph_activation)
    return cfg, model


class Progress(tf.keras.callbacks.Callback):
    def on_train_batch_end(self, batch, logs=None):
        if batch % 50 == 0:
            print("batch", batch, logs, flush=True)


class SelectBest(tf.keras.callbacks.Callback):
    """Persist best loss and patience before Keras backs up each completed epoch."""

    def __init__(self, out):
        super().__init__()
        self.out = out

    def on_epoch_begin(self, epoch, logs=None):
        if epoch:
            previous = json.loads((self.out / f"selection-{epoch - 1}.json").read_text())
            if epoch - 1 - previous["epoch"] >= 5:
                self.model.stop_training = True

    def on_epoch_end(self, epoch, logs=None):
        from deepgolab.fri1 import selection

        best = selection(self.out, epoch, float(logs["val_loss"]))
        if best["epoch"] == epoch:
            pending = self.out / "pending.h5"
            self.model.save_weights(str(pending))
            pending.replace(self.out / f"weights-{epoch}.h5")
        target = self.out / f"weights-{best['epoch']}.h5"
        if not target.is_file():
            raise FileNotFoundError(target)
        temp = self.out / "selection.partial"
        temp.write_text(json.dumps(best))
        temp.replace(self.out / f"selection-{epoch}.json")
        link = self.out / "next-best"
        link.unlink(missing_ok=True)
        link.symlink_to(target.name)
        link.replace(self.out / "best.h5")
        if epoch - best["epoch"] >= 5:
            self.model.stop_training = True


def train(root, aspect, out, pilot, merged=False, graph_activation="elu", mask_padding=False):
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Cluster GPU required")
    # Avoid the legacy Keras float-bound randint call on Python 3.12.
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)
    cfg, model = build(root, aspect, graph_activation)
    if mask_padding:
        from deepgolab.fri1 import mask_pooling

        upstream = model
        model = mask_pooling(upstream)
        model.compile(optimizer=upstream.optimizer, loss=upstream.loss, metrics=["acc"])
    out.mkdir(exist_ok=True, parents=True)
    split = "PDB-GO+SWISS-MODEL-GO" if merged else "PDB-GO"
    metadata = dict(cfg, split=split, seed=42, pilot=pilot, graph_activation=graph_activation)
    if mask_padding:
        metadata["mask_padding"] = True
    if (out / "params.json").exists() and {
        "graph_activation": "elu",
        **json.loads((out / "params.json").read_text()),
    } != metadata:
        raise ValueError("Use a fresh directory for a different training configuration")
    (out / "architecture.json").write_text(model.to_json())
    (out / "params.json").write_text(json.dumps(metadata))
    size = len(cfg["goterms"])
    fit, steps = dataset(root, aspect, size, "train", cfg["batch_size"], merged)
    valid, vsteps = dataset(root, aspect, size, "valid", cfg["batch_size"], merged)
    callbacks = [
        Progress(),
        tf.keras.callbacks.TerminateOnNaN(),
        SelectBest(out),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv"), append=True),
        tf.keras.callbacks.BackupAndRestore(str(out / "backup"), delete_checkpoint=False),
    ]
    model.fit(
        fit,
        epochs=(1 if merged else 4) if pilot else cfg["epochs"],
        steps_per_epoch=steps,
        validation_data=valid,
        validation_steps=vsteps,
        callbacks=callbacks,
        verbose=2,
    )
    model.save_weights(str(out / "final.h5"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("aspect", choices=["mf", "bp", "cc"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--merged", action="store_true")
    parser.add_argument("--graph-activation", choices=["elu", "relu"], default="elu")
    parser.add_argument("--mask-padding", action="store_true")
    args = parser.parse_args()
    train(args.root, args.aspect, args.out, args.pilot, args.merged, args.graph_activation, args.mask_padding)
