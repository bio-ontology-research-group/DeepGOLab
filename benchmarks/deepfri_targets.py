"""Read the two versions' shared test targets and validate the deepFRI2 split and label maps."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from check import QUEUE, LabelsOnly

ROOT = "data/source_data/"
DATASET = "AFDB-subset--20250908_HQ_ESM2"


def audit(path, params):
    expected = QUEUE["deepfri2"]["archive"]
    with path.open("rb") as f:
        if (
            path.stat().st_size != expected["bytes"]
            or hashlib.file_digest(f, "md5").hexdigest() != expected["md5"]
        ):
            raise ValueError("Wrong source archive")
    result = {}
    with zipfile.ZipFile(path) as z:

        def ids(suffix):
            with z.open(ROOT + f"training/sequences/{DATASET}_{suffix}_ca.fasta") as stream:
                return {line[1:].strip().decode() for line in stream if line.startswith(b">")}

        pool = ids("over")
        test = ids("test_AF3")
        for branch in ("MF", "BP", "CC"):
            base = ROOT + f"training/target_matrix/{DATASET}/20250722__{branch}__50/"
            indices = LabelsOnly(io.BytesIO(z.read(base + "target_matrix/go_indices.pkl"))).load()[branch]
            labels = json.loads(next((params / branch).glob("labels_*.json")).read_text())
            if {go: int(i) for i, go in labels.items()} != indices:
                raise ValueError(f"{branch} label order mismatch")

            def fold(name):
                with z.open(base + f"mmseqs_output/{name}.tsv") as f:
                    return {line.split(b"\t", 1)[0].decode() for line in f if line.strip()}

            train, valid = fold("train"), fold("eval")
            if not train or not valid or train & valid:
                raise ValueError(f"{branch} fold overlap or empty partition")
            report = dict(
                labels=len(indices),
                train=len(train),
                validation=len(valid),
                missing_sequences=len((train | valid) - pool),
                test_store_size=len(test),
                test_id_overlap=len(test & (train | valid)),
            )
            for flag, metric in [("False", "test_fmax"), ("True", "test_weighted_fmax")]:
                raw = z.read(ROOT + f"supplementary_tables/suppl_cafa_summary_table_{branch}_{flag}.csv")
                table = {row["method"]: row for row in csv.DictReader(io.StringIO(raw.decode()))}
                report[metric] = {
                    m: float(table[m]["test_fmax"])
                    for m in ("deepFRI", "deepFRI2 (sequence)", "deepFRI2 (structure)", "deepFRI2 (fusion)")
                }
                if flag == "False":
                    report["test_coverage"] = {m: float(table[m]["test_coverage"]) for m in report[metric]}
            result[branch] = report
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zip", type=Path)
    ap.add_argument("params", type=Path)
    args = ap.parse_args()
    print(json.dumps(audit(args.zip, args.params), indent=2))
