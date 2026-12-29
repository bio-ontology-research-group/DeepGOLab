"""Read published TALE checkpoints, export parameters and probe the original graph without dropout.

Run in a separate tensorflow-cpu environment. Use only the pinned upstream release.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def export(path, data, out):
    meta = tf.compat.v1.MetaGraphDef()
    meta.ParseFromString(path.with_suffix(".meta").read_bytes())
    nodes = {n.name: n for n in meta.graph_def.node}
    reader = tf.train.load_checkpoint(str(path))
    params = {}
    dropout = 0
    for name, n in nodes.items():
        if n.op in ("VariableV2", "VarHandleOp") and "/Adam" not in name and not name.startswith("beta"):
            params[name] = reader.get_tensor(name)
        if name.endswith("dropout/rate") and n.op == "Const":
            n.attr["value"].tensor.CopyFrom(tf.make_tensor_proto(0.0))
            dropout += 1
    if dropout != 25 or len(params) != 80:
        raise ValueError((dropout, len(params)))
    with np.load(data) as z:
        for name, arr in [
            ("Const", z["ancestors"]),
            ("Const_2", z["edges"][:, 0]),
            ("Const_3", z["edges"][:, 1]),
        ]:
            np.testing.assert_array_equal(tf.make_ndarray(nodes[name].attr["value"].tensor), arr)
        batch, length = nodes["Placeholder"].attr["shape"].shape.dim
        offsets, tokens = z["test_offsets"], z["test_tokens"]
        if np.diff(offsets).max() > length.size:
            raise ValueError("Test windowing required")
        inputs = np.zeros((batch.size, length.size), np.int32)
        for i in range(batch.size):
            seq = tokens[offsets[i] : offsets[i + 1]]
            inputs[i, : len(seq)] = seq

    # Freeze relevant variables and prune the training operations before graph execution.
    definition = tf.compat.v1.graph_util.extract_sub_graph(meta.graph_def, ["dense_out/Sigmoid"])
    for node in definition.node:
        if node.op in ("VariableV2", "ReadVariableOp"):
            key = node.name if node.op == "VariableV2" else node.input[0]
            del node.input[:]
            node.op = "Const"
            node.attr.clear()
            node.attr["value"].tensor.CopyFrom(tf.make_tensor_proto(params[key]))
            node.attr["dtype"].type = tf.float32.as_datatype_enum
        node.device = ""
    with tf.Graph().as_default() as graph:
        tf.import_graph_def(definition, name="")
        with tf.compat.v1.Session(graph=graph) as sess:
            prob = sess.run("dense_out/Sigmoid:0", {"Placeholder:0": inputs})
    np.savez(out, inputs=inputs, probabilities=prob, **params)
    return dict(
        version=meta.meta_info_def.tensorflow_version,
        checked_rows=len(inputs),
        sha256=hashlib.sha256(path.with_suffix(".data-00000-of-00001").read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for aspect in ["cc", "mf", "bp"]:
        for i in (1, 2, 3):
            tag = f"{aspect}-{i}"
            path = args.repo / "trained_model" / f"Our_model{i}_{aspect.upper()}O"
            result[tag] = export(path, args.data / f"{aspect}.npz", args.out / f"{tag}.npz")
            print(tag, result[tag], flush=True)
    (args.out / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
