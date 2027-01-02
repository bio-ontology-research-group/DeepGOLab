"""Build a DPFunc MF test1 feature sample and evaluate one released model."""

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from deepgolab.datasets._unpickle import Unpickler
from deepgolab.features.store import seq_key
from deepgolab.pretrained import digest

SOURCE = "https://github.com/CSUBioGroup/DPFunc/tree/c5faf4df4e29b7d264ccb14d88254a136b54f4b2"
FILES = {
    "LargeScaleData.zip": "3fa11fc181b5db435c0ebe1ac6005ed38c1d0073283130b4b5767d163c1d56e2",
    "id_map.pkl": "967c40f9fe4f2f8e660b0d671498c334de3bad2d50bcb65b3b653120502b6eb0",
    "inter_idx.pkl": "d6939890a5f51ee05eedfea77777bbd1c0a3e9b9104729807022896de73e5596",
    "all_protein_interpros.pkl": "659034ec4746836131558ce3541f659f91f5a851e745359e81cace48e603d02e",
    "mf_go.mlb": "557ec291fc013e087dd87f50b76920bfc857710449e7b93a0da95fb18326b553",
}
WEIGHT_SHA = "4c7f6f4fb74a227909296f774d9a435588ff54d3f391319ad8dd98d9cc9d6158"
AMINO = dict(
    zip(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
        "ARNDCQEGHILKMFPSTWYV",
        strict=True,
    )
)


def inputs(root):
    for name, sha in FILES.items():
        if digest(root / name) != sha:
            raise ValueError(name)

    def read(name):
        with (root / name).open("rb") as f:
            return Unpickler(f).load()

    accessions = read("id_map.pkl")
    domains = read("all_protein_interpros.pkl")
    index = read("inter_idx.pkl")
    with zipfile.ZipFile(root / "LargeScaleData.zip") as z:
        text = z.read("LargeScaleData/mf_test1.fasta").decode()
    sequences = {s.splitlines()[0]: "".join(s.splitlines()[1:]) for s in text.split(">")[1:]}
    ids = [
        p
        for p, s in sequences.items()
        if p in accessions and len(s) < 500 and set(domains.get(p, ())) & index.keys()
    ][:32]
    if len(ids) != 32:
        raise ValueError("Sample size")
    return {p: sequences[p] for p in ids}, accessions, domains, index


def prepare(root):
    import requests

    seqs, acc, _, _ = inputs(root)
    for p in seqs:
        path = root / f"AF-{acc[p]}-F1-model_v6.pdb"
        if not path.exists():
            r = requests.get("https://alphafold.ebi.ac.uk/files/" + path.name, timeout=45)
            r.raise_for_status()
            path.write_bytes(r.content)
    (root / "dp32.fasta").write_text("".join(f">{p}\n{s}\n" for p, s in seqs.items()))


def pack(root, features, out):
    seqs, acc, domains, index = inputs(root)
    with np.load(features, allow_pickle=False) as f:
        ids = f["ids"].tolist()
        if len(ids) != len(seqs) or set(ids) != seqs.keys():
            raise ValueError("Unexpected sample")
        if int(f["layer"]) != 31 or str(f["model"]) != "facebook/esm2_t33_650M_UR50D":
            raise ValueError("Expected ESM2 layer 31")
        if f["keys"].tolist() != [seq_key(seqs[p]) for p in ids] or f["lengths"].tolist() != [
            len(seqs[p]) for p in ids
        ]:
            raise ValueError("Feature sequence mismatch")
        coords = []
        columns = []
        ptr = [0]
        for p in ids:
            path = root / f"AF-{acc[p]}-F1-model_v6.pdb"
            lines = [
                line
                for line in path.read_text().splitlines()
                if line.startswith("ATOM") and line[12:16].strip() == "CA"
            ]
            if "".join(AMINO[line[17:20]] for line in lines) != seqs[p]:
                raise ValueError("Structure sequence mismatch")
            coords.extend([[float(line[k : k + 8]) for k in (30, 38, 46)] for line in lines])
            columns.extend(sorted(index[d] for d in domains[p] if d in index))
            ptr.append(len(columns))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            ids=ids,
            keys=f["keys"],
            accessions=[acc[p] for p in ids],
            node_ptr=np.r_[0, np.cumsum(f["lengths"])],
            residue_features=f["residue_embeddings"],
            ca_coords=np.asarray(coords, dtype=np.float32),
            domain_indptr=ptr,
            domain_indices=columns,
            inter_size=len(index),
            domain_order=sorted(index, key=index.get),
            model=f["model"],
            revision=f["revision"],
            layer=f["layer"],
        )
    meta = dict(
        schema="deepgolab.dpfunc.v1",
        file=out.name,
        sha256=digest(out),
        bytes=out.stat().st_size,
        proteins=len(ids),
        residues=len(coords),
        source=SOURCE,
        inputs=FILES,
        structures="AlphaFold DB v6",
        model="facebook/esm2_t33_650M_UR50D",
        layer=31,
    )
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def evaluate(root, features, weights, recipe=None):
    from deepgolab.dpfunc import DPFuncModel, load_checkpoint_into_model, load_split_npz, predict_dataset
    from deepgolab.paper_profiles import parameters

    seqs, _, _, index = inputs(root)
    if digest(weights) not in {
        WEIGHT_SHA,
        "ed86e9bc70dd01586d90193df04ddf302a2215c19683bcdf6686765fcbfc4023",
    }:
        raise ValueError("Expected the first released MF checkpoint or its verified state dict")
    # Read the sorted GO strings from the pinned sidecar without executing joblib.
    terms = re.findall(r"GO:[0-9]{7}", (root / "mf_go.mlb").read_bytes().decode("latin1"))
    if len(terms) != 6086 or sorted(set(terms)) != terms:
        raise ValueError("Unexpected vocabulary")
    cfg = parameters("dpfunc", recipe)
    with np.load(features, allow_pickle=False) as f:
        ids = f["ids"].tolist()
        if (
            set(ids) != seqs.keys()
            or f["keys"].tolist() != [seq_key(seqs[p]) for p in ids]
            or f["domain_order"].tolist() != sorted(index, key=index.get)
        ):
            raise ValueError("Unexpected feature alignment")
    data = load_split_npz(
        features, expected_graph_size=cfg["graph_size"], expected_inter_size=cfg["inter_size"]
    )
    model = DPFuncModel(
        cfg["inter_size"],
        cfg["inter_hid"],
        cfg["graph_size"],
        cfg["graph_hid"],
        len(terms),
        head=cfg["heads"],
        attention_scale=cfg["attention_scale"],
    )
    load_checkpoint_into_model(model, weights, expected_terms=terms)
    scores = predict_dataset(model, data, add_self_loops=cfg["graph_self_loops"])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    labels = {p: set() for p in ids}
    with zipfile.ZipFile(root / "LargeScaleData.zip") as z:
        for line in z.read("LargeScaleData/mf_test1_go.txt").decode().splitlines():
            p, t, _ = line.split()
            if p in labels:
                labels[p].add(t)
    valid = np.array([t != "GO:0003674" for t in terms])
    truth = np.array([[t in labels[p] for t in terms] for p in ids])[:, valid]
    pred = scores[:, valid] >= 0.5
    tp = int((truth & pred).sum())
    return dict(
        split="MF test1 sample",
        model="DPFunc_model_mf_0of3model.pt",
        proteins=len(ids),
        terms=int(valid.sum()),
        calls=int(pred.sum()),
        true_positives=tp,
        labels=int(truth.sum()),
        micro_f1_at_half=2 * tp / int(pred.sum() + truth.sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--residues", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--recipe", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root)
    if args.residues or args.weights:
        if not args.features:
            parser.error("Supply --features")
        if args.residues:
            pack(args.root, args.residues, args.features)
        if args.weights:
            print(json.dumps(evaluate(args.root, args.features, args.weights, args.recipe), indent=2))
