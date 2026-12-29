"""Audit the GearNet-Edge label universe and TorchDrug F1 convention."""

import argparse
import ast
import csv
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import torch
from deepgolab.metrics import flat_fmax, gearnet_fmax
from deepgolab.types import ProteinTermMatrix, TermSpace

REV = "6066fbd82360abb5f270cba1eca560af01b8cc90"
ARCHIVE_MD5 = "376be1f088cd1fe720e1eaafb701b5cb"


def reference_metric(repo):
    raw = subprocess.check_output(["git", "-C", str(repo), "show", REV + ":torchdrug/metrics/metric.py"])
    fn = next(x for x in ast.parse(raw).body if isinstance(x, ast.FunctionDef) and x.name == "f1_max")
    fn.decorator_list = []
    ns = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "torchdrug/metrics/metric.py", "exec"), ns)
    return ns["f1_max"]


def check_scores(repo):
    f1_max = reference_metric(repo)
    rng = np.random.default_rng(42)
    result = {}
    for name in ("distinct", "ties"):
        err = []
        differences = []
        undefined = 0
        for _ in range(32):
            y = (rng.random((10, 13)) > 0.8).astype("f4")
            y[0] = 0
            x = rng.random(y.shape, dtype=np.float32)
            if name == "ties":
                x = x.round(1)
            ids = [str(i) for i in range(len(y))]
            space = TermSpace("control", [str(i) for i in range(y.shape[1])])
            pred = ProteinTermMatrix(ids, space, x)
            truth = ProteinTermMatrix(ids, space, y, kind="labels")
            ref = float(f1_max(torch.from_numpy(x), torch.from_numpy(y)))
            obs = gearnet_fmax(pred, truth)["all"]
            if np.isnan(ref) and np.isnan(obs):
                undefined += 1
                continue
            if not np.isfinite(obs) or not np.isfinite(ref) or abs(obs - ref) > 1e-6:
                raise ValueError((obs, ref))
            err.append(abs(obs - ref))
            differences.append(abs(flat_fmax(pred, truth, thresholds=None) - ref))
        result[name] = dict(
            defined=len(err), undefined=undefined, max_error=max(err), max_grouped_gap=max(differences)
        )
    return result


def coverage(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("GeneOntology archive digest differs")
    with zipfile.ZipFile(path) as z:
        flags = z.read("GeneOntology/nrPDB-GO_test.csv")
        mask = {r[0]: r[5] == "1" for r in list(csv.reader(io.StringIO(flags.decode())))[1:]}
        with zipfile.ZipFile(io.BytesIO(z.read("GeneOntology/test.zip"))) as structures:
            chains = [
                Path(k).name.split("_")[0]
                for k in structures.namelist()
                if k.startswith("test/") and k.endswith(".pdb")
            ]
        annots = z.read("GeneOntology/nrPDB-GO_annot.tsv")
        rows = list(csv.reader(io.StringIO(annots.decode()), delimiter="\t"))
        labels = {r[0]: r[1:4] for r in rows[13:]}
        kept = [k for k in chains if mask.get(k, True)]
        if not kept or set(kept) - labels.keys():
            raise ValueError("No matching structural test rows")
        return dict(
            test_files=len(chains),
            unique_chains=len(set(chains)),
            missing_flags=len(set(chains) - mask.keys()),
            missing_structures=len(mask.keys() - set(chains)),
            kept_before_parsing=len(kept),
            empty_labels={a: sum(not labels[k][i] for k in kept) for i, a in enumerate(("mf", "bp", "cc"))},
            annotation_sha256=hashlib.sha256(annots).hexdigest(),
            test_sha256=hashlib.sha256(flags).hexdigest(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("torchdrug", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    result = dict(torchdrug=REV, torch=str(torch.__version__), cpu_scores=check_scores(args.torchdrug))
    if args.archive:
        result["coverage"] = coverage(args.archive)
    print(json.dumps(result, indent=2))
