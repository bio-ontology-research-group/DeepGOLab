"""Original benchmark formats. Large immutable source files are referenced in place."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from ..pretrained import digest
from .published import ROOT

ASPECTS = ("mf", "bp", "cc")
FOLDS = ("train", "valid", "test")


def _paths(root, patterns):
    for pattern in patterns:
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise ValueError("Only relative input patterns are allowed")
        for a in ASPECTS if "{a}" in pattern else ("",):
            for fold in FOLDS if "{fold}" in pattern else ("",):
                key = pattern.format(a=a, fold=fold)
                matches = sorted(p for p in root.glob(key) if p.is_file())
                if not matches:
                    raise FileNotFoundError(root / key)
                yield from matches


def _ppi(root, out):
    result = {}
    for a in ASPECTS:
        groups = {}
        all_ids = set()
        for fold in FOLDS:
            prefix = f"{a}_{fold}"
            ids = (root / f"{prefix}_pid_list.txt").read_text().splitlines()
            seq_ids = [
                s[1:].split()[0]
                for s in (root / f"{prefix}.fasta").read_text().splitlines()
                if s.startswith(">")
            ]
            if set(ids) != set(seq_ids) or len(ids) != len(set(ids)) or set(ids) & all_ids:
                raise ValueError(f"Inconsistent {prefix} identifiers")
            all_ids.update(ids)
            groups[fold] = ids
        np.savez_compressed(out / f"{a}_ids.npz", **groups)
        result[a] = {k: len(v) for k, v in groups.items()}
    return result


def _graph(root, out):
    from scipy import sparse

    archive = root / "mashup.tar.gz"
    if digest(archive) != "57e2e40b0039c67f2d8fb7454a748de4d00410d79dd9b4533a2d01e4c785145c":
        raise ValueError("Unexpected Mashup release")
    # This adapter builds the shared networks and labels. Fitting a fusion model is separate.
    subprocess.run(
        [sys.executable, str(ROOT.parent / "yeast_mips.py"), str(archive), str(out / "labels"), "networks"],
        check=True,
        stdout=sys.stderr,
    )
    return {"nodes": sparse.load_npz(out / "net0.npz").shape[0], "networks": 6, "levels": 3}


def _archive(root, out, adapter):
    archive = root / ("benchmark.zip" if adapter == "netgo" else "data.zip")
    counts = {}
    with ZipFile(archive) as z:
        if adapter == "fri2":
            for name in z.namelist():
                if name.endswith(
                    ("mmseqs_output/train.tsv", "mmseqs_output/eval.tsv", "mmseqs_output/test.tsv")
                ):
                    ids = sorted(
                        {line.split("\t")[0] for line in z.read(name).decode().splitlines() if line.strip()}
                    )
                    counts[name] = len(ids)
                    (out / name.replace("/", "_")).write_text("\n".join(ids) + "\n")
                elif name.endswith("/sequences_test.fasta"):
                    ids = [
                        line[1:].split()[0]
                        for line in z.read(name).decode().splitlines()
                        if line.startswith(">")
                    ]
                    if not ids or len(ids) != len(set(ids)):
                        raise ValueError("Invalid test proteins")
                    counts[name] = len(ids)
                    (out / name.replace("/", "_")).with_suffix(".ids").write_text("\n".join(ids) + "\n")
                elif name.endswith("/graphs/20250722/go.obo"):
                    (out / "go.obo").write_bytes(z.read(name))
            if len(counts) != 9 or not (out / "go.obo").exists():
                raise ValueError("Missing DeepFRI2 partitions or graph")
        elif adapter == "domainpfp":
            from ..datasets._unpickle import Unpickler

            if digest(archive) != "dc1167fb3d728f430908145bf7fe7f0fd098b280aacb95c892e28ea91a716295":
                raise ValueError("Unexpected Domain-PFP archive")
            (out / "go.obo").write_bytes(z.read("data/netgo_benchmark/go.obo"))
            for a in ASPECTS:
                frames = {
                    k: Unpickler(io.BytesIO(z.read(f"data/netgo_benchmark/{a}/{k}_data.pkl"))).load()
                    for k in FOLDS
                }
                ids = {k: np.asarray(v.proteins, dtype=str) for k, v in frames.items()}
                np.savez_compressed(out / f"{a}_ids.npz", **ids)
                counts[a] = {k: len(v) for k, v in ids.items()}
        else:
            if digest(archive) != "6783d787429a9d5eabd4d25750008b5d2eee38edc52b62d2f8bbb7a4adb9a694":
                raise ValueError("Unexpected NetGO archive")
            (out / "go.obo").write_bytes(z.read("benchmark/gene_ontology_edit.obo.2017-11-01"))
            for fold in ("train", "ltr", "test"):
                path = f"benchmark/{fold}.txt"
                rows = z.read(path)
                counts[fold] = len(rows.splitlines())
                (out / f"{fold}.txt").write_bytes(rows)
                if fold == "train":
                    continue
                for a in ASPECTS:
                    filename = f"{fold}_{a}.seq"
                    values = z.read("benchmark/" + filename)
                    counts[filename] = len(values.splitlines())
                    (out / filename).write_bytes(values)
    return counts


def check_inputs(spec, files):
    """Check paths and digests against the release, before reading method-specific formats."""
    locked = json.loads((ROOT / "sources.json").read_text()).get(spec["name"])
    if not locked:
        raise ValueError(f"Unregistered native input set {spec['name']}")
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    if len(files) != locked["files"] or hashlib.sha256(payload).hexdigest() != locked["sha256"]:
        raise ValueError(f"Source files differ from the reference release for {spec['name']}")


def build_native(spec, root, dest, hashes):
    if not root:
        raise ValueError("Native benchmarks require --root with the published input files")
    root = Path(root).resolve()
    out = dest / "inputs"
    out.mkdir()
    for src in _paths(root, spec["files"]):
        link = out / src.relative_to(root)
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(src.resolve())
    inputs = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    if spec.get("kind") == "supplied":
        if spec["adapter"] != "freeze":
            raise ValueError("Supplied inputs can only be frozen, never passed to archive converters")
    else:
        check_inputs(spec, inputs)
    hashes.update({"inputs/" + k: v for k, v in inputs.items()})
    adapter = spec["adapter"]
    counts = {}
    if adapter == "yeast":
        counts = _graph(root, out)
    elif adapter == "tale":
        for a in ASPECTS:
            with TemporaryDirectory(dir=dest) as td:
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT.parent / "prepare_tale.py"),
                        str(root),
                        td,
                        "--aspect",
                        a,
                        "--locked-files",
                    ],
                    stdout=sys.stderr,
                    check=True,
                )
                folder = Path(td)
                original = json.loads((folder / f"{a}.json").read_text())
                ntrain, ntest, nterms = original["counts"]
                eligible = np.load(folder / f"{a}-eligible.npy")
                rows = eligible if spec["name"] == "tale-filtered" else np.arange(ntrain)
                with np.load(folder / f"{a}-truth.npz") as data:
                    np.savez_compressed(
                        out / f"{a}-split.npz", train_rows=rows, test=data["ids"], terms=data["terms"]
                    )
                counts[a] = {
                    "train": len(rows),
                    "test": ntest,
                    "terms": nterms,
                    "shared_accessions": original["shared_accessions"],
                    "shared_sequences": original["shared_sequences"],
                }
    elif adapter == "fastsinksource":
        subprocess.run(
            ["bash", str(ROOT.parent / "fastsinksource_prepare.sh"), str(root / "complete.zip")],
            cwd=out,
            check=True,
            stdout=sys.stderr,
        )
        for p in (out / "core").iterdir():
            p.rename(out / p.name)
        (out / "core").rmdir()
        for name in ("edges", "nodes"):
            with (out / f"{name}.tsv").open() as rows:
                counts[name] = sum(1 for line in rows)
    elif adapter == "ppi":
        counts = _ppi(root, out)
    elif adapter == "clean":
        from ..clean import prepare, read

        prepare(root, out)
        counts = {name: sum(1 for _ in read(root, name + ".csv")) for name in ("new", "split100")}
    elif adapter in ("netgo", "domainpfp", "fri2"):
        counts = _archive(root, out, adapter)
    elif adapter == "transfer":
        ids = (root / "queries.txt").read_text().splitlines()
        if len(set(ids)) != len(ids) or not ids:
            raise ValueError("Invalid query identifiers")
        counts["queries"] = len(ids)
    elif adapter == "interpro":
        from ..features.domains import build

        store = build(root / "swissprot_exp.pkl")
        counts = store.save(out, deepgozero=True)
    elif adapter in ("hifi", "dpfunc"):
        from ..features.bundles import resolve

        name = "hifinn-83-esm2-t33-l32" if adapter == "hifi" else "dpfunc-mf-test1-32"
        with np.load(resolve(name, directory=root), allow_pickle=False) as f:
            counts["proteins"] = len(f["ids"])
            counts["layer"] = int(f["layer"])
    elif adapter == "gopredsim":
        # Reuse the pinned input validation and exact search in the original benchmark.
        subprocess.run(
            [sys.executable, str(ROOT.parent / "gopredsim_cafa3.py"), str(out), "--prepare"],
            check=True,
            stdout=(dest / "scores.json").open("w"),
        )
        counts = {"queries": json.loads((dest / "scores.json").read_text())["queries"]}
    elif adapter == "deepgo":
        subprocess.run(
            [sys.executable, str(ROOT.parent / "deepgo_swiss.py"), str(root), str(out), "prepare"], check=True
        )
    elif adapter != "freeze":
        raise ValueError("Unknown native benchmark adapter")
    return {
        "methods": spec["methods"],
        "protocol": spec["protocol"],
        "scope": spec["scope"],
        "adapter": adapter,
        "ontology": spec["ontology"],
        "counts": counts,
        "source_files": "linked; retain original files",
    }


def stage(bundle, work, method):
    """Keep generated databases and method scratch files out of the benchmark."""
    root = bundle / "inputs"
    prefix = {"tale": "TALE", "pugo": "data", "pfresgo": "Datasets"}.get(method, "")
    work.mkdir(parents=True, exist_ok=True)
    for src in root.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(root)
        target = work / prefix / rel
        if src.name.endswith("-eligible.npy"):
            target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and target.resolve() == src.resolve():
            continue
        if target.exists():
            raise ValueError(f"Benchmark input collision at {target}")
        target.symlink_to(src.resolve())
    return work
