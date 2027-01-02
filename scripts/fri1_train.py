"""Train the DeepFRI graph network from declarative recipe parameters or archived settings."""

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


def _clip_to_pad_len(inputs, target, pad_len):
    return {"seq": inputs["seq"][:pad_len], "cmap": inputs["cmap"][:pad_len, :pad_len]}, target


def dataset(
    root, aspect, size, split, batch, merged=False, *, cmap_type="ca", cmap_thresh=10.0, pad_len=None
):
    from deepgolab.fri1 import shards

    files, count = shards(root, split, merged, cmap_type=cmap_type, cmap_thresh=cmap_thresh)
    data = tf.data.TFRecordDataset([str(path) for path in files], num_parallel_reads=8)
    data = data.map(lambda row: decode(row, aspect, size), num_parallel_calls=tf.data.AUTOTUNE)
    if pad_len is not None:
        limit = int(pad_len)
        data = data.map(lambda x, y: _clip_to_pad_len(x, y, limit), num_parallel_calls=tf.data.AUTOTUNE)
        padded_shapes = ({"seq": [limit, 26], "cmap": [limit, limit]}, [size, 2])
    else:
        padded_shapes = None
    # Cache decoded binary contacts, and let Keras cast them at the model boundary.
    data = (
        data.cache()
        .shuffle(2000 + 3 * batch)
        .padded_batch(batch, padded_shapes=padded_shapes)
        .repeat()
        .prefetch(tf.data.AUTOTUNE)
    )
    print(split, count, count // batch, flush=True)
    return data, count // batch


def _build_generalized_graph(cfg, lm_path: Path | None):
    from deepfrier import layers as ref_layers

    gc_cls = getattr(ref_layers, cfg["gc_layer"])
    input_cmap = tf.keras.layers.Input(shape=(None, None), name="cmap")
    input_seq = tf.keras.layers.Input(shape=(None, 26), name="seq")

    lm_dim = int(cfg["lm_dim"])
    x_aa = tf.keras.layers.Dense(lm_dim, use_bias=False, name="AA_embedding")(input_seq)
    if lm_path is not None:
        lm_base = tf.keras.models.load_model(str(lm_path))
        lm_model = tf.keras.Model(
            inputs=lm_base.input,
            outputs=tf.keras.layers.Concatenate()(
                [lm_base.get_layer("LSTM1").output, lm_base.get_layer("LSTM2").output]
            ),
        )
        lm_model.trainable = False
        x_lm = tf.keras.layers.Dense(lm_dim, use_bias=True, name="LM_embedding")(lm_model(input_seq))
        x_aa = tf.keras.layers.Add(name="Embedding")([x_lm, x_aa])
    x = tf.keras.layers.Activation("relu", name="activation")(x_aa)

    extra_kwargs = {}
    if cfg["gc_layer"] == "ChebConv":
        extra_kwargs["K"] = int(cfg.get("cheb_k", 4))
    elif cfg["gc_layer"] == "GAT":
        extra_kwargs["num_heads"] = int(cfg.get("gat_heads", 4))
        extra_kwargs["reduction"] = str(cfg.get("gat_reduction", "concat"))

    gcnn_concat = []
    for idx, width in enumerate(cfg["gc_dims"]):
        x = gc_cls(
            int(width),
            use_bias=False,
            activation=cfg["graph_activation"],
            kernel_regularizer=tf.keras.regularizers.l2(float(cfg["l2_reg"])),
            name=f"{cfg['gc_layer']}_{idx + 1}",
            **extra_kwargs,
        )([x, input_cmap])
        gcnn_concat.append(x)

    if len(gcnn_concat) > 1:
        x = tf.keras.layers.Concatenate(name="GCNN_concatenate")(gcnn_concat)
    else:
        x = gcnn_concat[-1]

    x = ref_layers.SumPooling(axis=1, name="SumPooling")(x)

    fc_act = cfg.get("fc_activation", "relu")
    drop = float(cfg["dropout"])
    for idx, units in enumerate(cfg["fc_dims"]):
        name = "dense" if idx == 0 else f"dense_{idx}"
        x = tf.keras.layers.Dense(units=int(units), activation=fc_act, name=name)(x)
        x = tf.keras.layers.Dropout((idx + 1) * drop)(x)

    output_layer = ref_layers.FuncPredictor(output_dim=len(cfg["goterms"]), name="labels")(x)
    model = tf.keras.Model(inputs=[input_cmap, input_seq], outputs=output_layer)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=float(cfg["lr"]),
        beta_1=float(cfg.get("beta_1", 0.95)),
        beta_2=float(cfg.get("beta_2", 0.99)),
    )
    model.compile(optimizer=optimizer, loss=tf.keras.losses.CategoricalCrossentropy(), metrics=["acc"])
    return model


def build(root, aspect, graph_activation="elu", *, spec_override=None):
    from deepfrier.DeepFRI import DeepFRI
    from deepgolab.fri1 import resolve_training_config

    cfg = resolve_training_config(
        root,
        aspect,
        spec_override,
        graph_activation=graph_activation,
    )
    use_lm = bool(cfg.get("use_lm", True))
    lm_path = (root / "lstm_lm.hdf5") if use_lm else None
    standard_upstream = (
        int(cfg.get("lm_dim", 1024)) == 1024
        and cfg.get("fc_activation", "relu") == "relu"
        and int(cfg.get("cheb_k", 4)) == 4
        and int(cfg.get("gat_heads", 4)) == 4
        and cfg.get("gat_reduction", "concat") == "concat"
    )
    if standard_upstream:
        model = DeepFRI(
            output_dim=len(cfg["goterms"]),
            n_channels=26,
            lm_model_name=str(lm_path) if lm_path is not None else None,
            gc_dims=cfg["gc_dims"],
            fc_dims=cfg["fc_dims"],
            lr=float(cfg["lr"]),
            drop=float(cfg["dropout"]),
            l2_reg=float(cfg["l2_reg"]),
            gc_layer=cfg["gc_layer"],
        ).model
        graph = [layer for layer in model.layers if type(layer).__name__ == cfg["gc_layer"]]
        if len(graph) != len(cfg["gc_dims"]) or any(layer.activation.__name__ != "elu" for layer in graph):
            raise ValueError("Unexpected upstream graph layers")
        # Match the configured activation on every graph layer.
        for layer in graph:
            layer.activation = tf.keras.activations.get(cfg["graph_activation"])
        beta_1 = float(cfg.get("beta_1", 0.95))
        beta_2 = float(cfg.get("beta_2", 0.99))
        if (beta_1, beta_2) != (0.95, 0.99):
            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=float(cfg["lr"]), beta_1=beta_1, beta_2=beta_2
                ),
                loss=tf.keras.losses.CategoricalCrossentropy(),
                metrics=["acc"],
            )
    else:
        model = _build_generalized_graph(cfg, lm_path)
    return cfg, model


class Progress(tf.keras.callbacks.Callback):
    def on_train_batch_end(self, batch, logs=None):
        if batch % 50 == 0:
            print("batch", batch, logs, flush=True)


class SelectBest(tf.keras.callbacks.Callback):
    """Persist best loss and patience before Keras backs up each completed epoch."""

    def __init__(self, out, patience=5):
        super().__init__()
        self.out = out
        self.patience = int(patience)

    def on_epoch_begin(self, epoch, logs=None):
        if epoch:
            previous = json.loads((self.out / f"selection-{epoch - 1}.json").read_text())
            if epoch - 1 - previous["epoch"] >= self.patience:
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
        if epoch - best["epoch"] >= self.patience:
            self.model.stop_training = True


def train(
    root,
    aspect,
    out,
    pilot,
    merged=False,
    graph_activation="elu",
    mask_padding=False,
    *,
    spec_override=None,
):
    from deepgolab.fri1 import compute_class_weights

    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("Cluster GPU required")
    seed = int((spec_override or {}).get("seed", 42))
    # Avoid the legacy Keras float-bound randint call on Python 3.12.
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    cfg, model = build(root, aspect, graph_activation, spec_override=spec_override)
    effective_mask = bool(cfg.get("mask_padding", mask_padding)) or bool(mask_padding)
    if effective_mask:
        from deepgolab.fri1 import mask_pooling

        upstream = model
        model = mask_pooling(upstream)
        model.compile(optimizer=upstream.optimizer, loss=upstream.loss, metrics=["acc"])
    out.mkdir(exist_ok=True, parents=True)
    split = "PDB-GO+SWISS-MODEL-GO" if merged else "PDB-GO"
    metadata = dict(
        cfg,
        split=split,
        seed=int(cfg.get("seed", seed)),
        pilot=pilot,
        graph_activation=cfg["graph_activation"],
    )
    if effective_mask:
        metadata["mask_padding"] = True
    else:
        metadata.pop("mask_padding", None)
    if (out / "params.json").exists() and {
        "graph_activation": "elu",
        **json.loads((out / "params.json").read_text()),
    } != metadata:
        raise ValueError("Use a fresh directory for a different training configuration")
    (out / "architecture.json").write_text(model.to_json())
    (out / "params.json").write_text(json.dumps(metadata))
    size = len(cfg["goterms"])
    ds_kwargs = dict(
        cmap_type=cfg["cmap_type"],
        cmap_thresh=float(cfg["cmap_thresh"]),
        pad_len=cfg.get("pad_len"),
    )
    fit, steps = dataset(root, aspect, size, "train", int(cfg["batch_size"]), merged, **ds_kwargs)
    valid, vsteps = dataset(root, aspect, size, "valid", int(cfg["batch_size"]), merged, **ds_kwargs)
    class_weight = None
    if cfg.get("class_weights", "none") == "balanced_clipped":
        class_weight = compute_class_weights(root, aspect, cfg["goterms"])
    callbacks = [
        Progress(),
        tf.keras.callbacks.TerminateOnNaN(),
        SelectBest(out, patience=int(cfg.get("patience", 5))),
        tf.keras.callbacks.CSVLogger(str(out / "history.csv"), append=True),
        tf.keras.callbacks.BackupAndRestore(str(out / "backup"), delete_checkpoint=False),
    ]
    pilot_epochs = cfg.get("pilot_epochs") or (1 if merged else 4)
    model.fit(
        fit,
        epochs=int(pilot_epochs) if pilot else int(cfg["epochs"]),
        steps_per_epoch=steps,
        validation_data=valid,
        validation_steps=vsteps,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    model.save_weights(str(out / "final.h5"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("aspect", choices=["mf", "bp", "cc"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--spec", type=json.loads)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--merged", action="store_true")
    parser.add_argument(
        "--graph-activation",
        choices=["elu", "relu", "tanh", "gelu", "selu", "sigmoid", "linear"],
        default="elu",
    )
    parser.add_argument("--mask-padding", action="store_true")
    args = parser.parse_args()
    train(
        args.root,
        args.aspect,
        args.out,
        args.pilot,
        args.merged,
        args.graph_activation,
        args.mask_padding,
        spec_override=args.spec,
    )
