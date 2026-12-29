"""Measure exact sequence overlap with the original DeepFRI test chains."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf
from Bio import SeqIO
from deepgolab.fri1 import shards

ALPHABET = "-DGULNTKHYWCPVSOIEFXQABZRM"


def audit(root, test):
    tests = {
        r.id: hashlib.sha256(bytes(ALPHABET.index(x) for x in str(r.seq))).digest()
        for r in SeqIO.parse(test, "fasta")
    }
    if len(tests) != 3416:
        raise ValueError("Expected the original chain list")
    groups = {}
    for split in ("train", "valid"):
        files, total = shards(root, split, True)
        count = 0
        for path in files:
            hits = groups.setdefault(path.parent.name + "_" + split, Counter())
            for raw in tf.compat.v1.io.tf_record_iterator(str(path)):
                value = tf.train.Example.FromString(raw).features.feature["seq"].bytes_list.value[0]
                hits[hashlib.sha256(value).digest()] += 1
                count += 1
        if count != total:
            raise ValueError("Bad example count")
    results = {"test_chains": len(tests), "test_sequences": len(set(tests.values()))}
    for key, counts in groups.items():
        results[key] = dict(
            records=sum(counts.values()),
            distinct_sequences=len(counts),
            matching_test_chains=sum(v in counts for v in tests.values()),
        )
    train = groups["packed_train"] | groups["swiss-packed_train"]
    valid = groups["packed_valid"] | groups["swiss-packed_valid"]
    results["intersection_sizes"] = {
        a + "__" + b: len(groups[a].keys() & groups[b].keys()) for a in groups for b in groups if a < b
    }
    results["combined_train_test_matches"] = sum(v in train for v in tests.values())
    results["combined_train_valid_shared_sequences"] = len(train.keys() & valid.keys())
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("test", type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
