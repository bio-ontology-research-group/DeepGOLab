"""Stream DeepFRI TFRecords into contact-only shards without changing the split or order."""

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
import tensorflow as tf

DIMS = {"mf": 489, "bp": 1943, "cc": 320}


def pack(record, cmap_type="ca", cmap_thresh=10.0):
    fields = tf.train.Example.FromString(record).features.feature
    n = fields["L"].int64_list.value[0]
    seq = np.asarray(fields["seq_1hot"].float_list.value, dtype=np.float32).reshape(n, 26)
    if not np.array_equal(seq, np.eye(26)[seq.argmax(1)]):
        raise ValueError("Unexpected sequence encoding")
    # Use TensorFlow's native parser for the large float vector.
    matrix_key = f"{cmap_type}_dist_matrix"
    dist = tf.io.parse_single_example(record, {matrix_key: tf.io.FixedLenFeature([n * n], tf.float32)})
    adj = dist[matrix_key].numpy() <= float(cmap_thresh)
    out = tf.train.Example()

    def put(key, value):
        out.features.feature[key].bytes_list.value.append(value)

    put("prot_id", fields["prot_id"].bytes_list.value[0])
    put("seq", seq.argmax(1).astype("u1").tobytes())
    put("contacts", np.packbits(adj, bitorder="little").tobytes())
    for name, size in DIMS.items():
        labels = np.array(fields[name + "_labels"].int64_list.value)
        if labels.shape != (size,) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Invalid labels")
        put(name, labels.astype("u1").tobytes())
    return out.SerializeToString(), n


def convert(archive, dest, *, cmap_type="ca", cmap_thresh=10.0):
    dest.mkdir(parents=True, exist_ok=True)
    stats = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".tfrecords"):
                continue
            name = Path(member.name).name
            temp = dest / (name + ".raw")
            with temp.open("wb") as stream:
                import shutil

                shutil.copyfileobj(tar.extractfile(member), stream, length=2**20)
            lengths = []
            target = dest / name
            with tf.io.TFRecordWriter(str(target) + ".partial") as writer:
                for raw in tf.compat.v1.io.tf_record_iterator(str(temp)):
                    record, n = pack(raw, cmap_type=cmap_type, cmap_thresh=cmap_thresh)
                    writer.write(record)
                    lengths.append(n)
            Path(str(target) + ".partial").replace(target)
            temp.unlink()
            stats[name] = {"count": len(lengths), "max": max(lengths)}
            print(name, stats[name], flush=True)
    (dest / "pack_meta.json").write_text(
        json.dumps({"cmap_type": cmap_type, "cmap_thresh": float(cmap_thresh)}, indent=2)
    )
    (dest / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cmap-type", choices=["ca", "cb"], default="ca")
    parser.add_argument("--cmap-thresh", type=float, default=10.0)
    args = parser.parse_args()
    convert(args.archive, args.dest, cmap_type=args.cmap_type, cmap_thresh=args.cmap_thresh)
