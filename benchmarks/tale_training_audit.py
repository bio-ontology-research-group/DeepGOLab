"""Recover TALE optimizer step counts and compare possible training filters. Uses no test outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def power_steps():
    # TF 1.x initializes beta2_power to beta2, then multiplies after every update.
    beta = np.float32(0.999)
    power = beta
    table = {}
    while power >= np.finfo(np.float32).tiny:
        table[power.tobytes()] = len(table)
        power *= beta
    return table


def audit(root, data):
    steps = power_steps()
    result = {}
    for a, bs in (("mf", 32), ("cc", 32), ("bp", 16)):
        with np.load(data / (a + ".npz")) as d:
            off = d["train_offsets"]
            token = d["train_tokens"][: off[-1]]
            unusual = np.maximum.reduceat(token, off[:-1]) > 20
            long = np.diff(off) > 1000
            n = int(np.count_nonzero(~(long | unusual)))
            report = dict(
                all=len(off) - 1,
                nonstandard=int(unusual.sum()),
                long=int(long.sum()),
                eligible=n,
                steps_per_epoch=n // bs,
                checkpoints={},
            )
        for member in (1, 2, 3):
            checkpoint = root / f"Our_model{member}_{a.upper()}O"
            reader = tf.train.load_checkpoint(str(checkpoint))
            value = reader.get_tensor("beta2_power")
            key = "embedding_shared_weights/embedding_and_softmax/weights/Adam_1"
            v = reader.get_tensor(key)
            unused = np.where((v == 0).all(axis=1))[0].tolist()
            count = steps.get(value.tobytes())
            graph = tf.compat.v1.MetaGraphDef()
            graph.ParseFromString(checkpoint.with_suffix(".meta").read_bytes())
            by_name = {node.name: node for node in graph.graph_def.node}
            clip = by_name["BinaryCrossentropy/clip_by_value"]
            low = by_name[clip.input[1]]
            upper = by_name[by_name[clip.input[0]].input[1]]
            assert clip.op == "Maximum" and by_name[clip.input[0]].op == "Minimum" and upper.op == "Sub"

            def scalar(node):
                return float(tf.make_ndarray(node.attr["value"].tensor))

            clipping = dict(
                epsilon=scalar(low),
                upper=float(np.float32(scalar(by_name[upper.input[0]]) - scalar(by_name[upper.input[1]]))),
            )
            report["checkpoints"][member] = dict(
                beta2_power=float(value),
                updates=count,
                epochs_if_filtered=count / (n // bs) if count is not None else None,
                unused_embedding_rows=unused,
                bce_constants=clipping,
            )
        result[a] = report
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.data), indent=2))
