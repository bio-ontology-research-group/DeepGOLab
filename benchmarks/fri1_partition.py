"""Verify all packed PDB-GO examples against the original split lists and label table."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def check(packed, data):
    prefix = "nrPDB-GO_2019.06.18_"
    sets = {
        a: set((data / (prefix + a + ".txt")).read_text().splitlines()) for a in ("train", "valid", "test")
    }
    with (data / (prefix + "annot.tsv")).open() as stream:
        lines = list(csv.reader(stream, delimiter="\t"))
    terms = {k: np.asarray(lines[4 * i + 1]) for i, k in enumerate(("mf", "bp", "cc"))}
    labels = {row[0]: [set(value.split(",")) - {""} for value in row[1:4]] for row in lines[13:]}
    report = {}
    for split in ["train", "valid"]:
        observed = set()
        n = 0
        mismatches = {k: 0 for k in terms}
        for path in sorted(packed.glob(f"*_{split}_*.tfrecords")):
            for record in tf.compat.v1.io.tf_record_iterator(str(path)):
                row = tf.train.Example.FromString(record).features.feature
                pid = row["prot_id"].bytes_list.value[0].decode()
                observed.add(pid)
                n += 1
                for i, (key, vocab) in enumerate(terms.items()):
                    bits = np.frombuffer(row[key].bytes_list.value[0], dtype=np.uint8)
                    if set(vocab[bits > 0]) != labels[pid][i]:
                        mismatches[key] += 1
        report[split] = dict(
            listed=len(sets[split]),
            records=n,
            duplicates=n - len(observed),
            missing=sorted(sets[split] - observed),
            unexpected=sorted(observed - sets[split]),
            test_overlap=len(observed & sets["test"]),
            label_mismatches=mismatches,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    check(args.packed, args.data)
