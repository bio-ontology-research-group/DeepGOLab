"""Sequence-only replay of the three released deepFRI2 networks. Prepare and score on CPU."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BRANCHES = ("MF", "CC", "BP")


def prepare(root, repo, archive):
    from fri_coverage import QUEUE, _read_fasta, _strip_accession, _unpickle, _verify_checkout

    spec = QUEUE["deepfri2"]
    _verify_checkout(repo, spec["commit"], ["params", "src/deepFRI2"])
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != spec["archive"]["md5"]:
            raise ValueError("Unexpected archive")
    stage = root / "stage"
    stage.mkdir(parents=True, exist_ok=True)
    checks = json.loads((HERE / "deepfri2-checks.json").read_text())
    audit = json.loads((HERE / "fri-coverage.json").read_text())
    for file in ("model.py", "config.py"):
        shutil.copyfile(repo / "src/deepFRI2" / file, stage / file)
    shutil.copyfile(Path(__file__), stage / "fri2_sequence.py")
    from check_deepfri2 import load

    cfg = load("config_fri2", stage / "config.py")
    train = "data/source_data/training/"
    dataset = audit["dataset"]
    with zipfile.ZipFile(archive) as z:
        ia = z.read(train + "inputs/20250908/information_content/IA_20250908_HQ.tsv")
        (root / "ia.tsv").write_bytes(ia)
        with z.open(train + f"sequences/{dataset}_test_AF3_ca.fasta") as f:
            seqs = {_strip_accession(k): v for k, v in _read_fasta(f).items()}
        struct = set(z.read(train + "inputs/20250908/testset/proteins.txt").decode().splitlines())
        if len(seqs) != 1863 or set(seqs) != struct or max(map(len, seqs.values())) > cfg.MAX_SEQ_LEN:
            raise ValueError("Wrong test sequences")
        (stage / "inputs.json").write_text(json.dumps(seqs))
        for a in BRANCHES:
            folder = repo / "params" / a
            dest = stage / "params" / a
            dest.mkdir(parents=True, exist_ok=True)
            path = folder / (cfg.MODEL_NAMES[a]["sequence"] + ".pth")
            if hashlib.sha256(path.read_bytes()).hexdigest() != checks[a]["stages"]["sequence"]["sha256"]:
                raise ValueError("Unexpected checkpoint")
            shutil.copyfile(path, dest / path.name)
            labels = json.loads(next(folder.glob("labels_*.json")).read_text())
            terms = [labels[str(i)] for i in range(len(labels))]
            (dest / "terms.json").write_text(json.dumps(terms))
            prefix = train + f"target_matrix/{dataset}/20250722__{a}__50/target_matrix/"
            indices = _unpickle(z.read(prefix + "go_indices.pkl"))[a]
            if indices != {t: i for i, t in enumerate(terms)}:
                raise ValueError("Wrong output order")
            keep = struct.intersection(_unpickle(z.read(prefix + "protein_vectors_test.pkl"))[a])
            gt = _unpickle(z.read(prefix + "grand_truth_test.pkl"))[a]
            gt = gt.loc[gt.DB_Object_ID.isin(keep), ["DB_Object_ID", "GO_ID_all"]]
            if (
                len(keep) != audit["branches"][a]["denominators"]["test_scored"]
                or set(gt.DB_Object_ID) != keep
            ):
                raise ValueError("Wrong test subset")
            gt.to_csv(root / f"{a}.tsv", sep="\t", header=False, index=False)
            base = prefix.removesuffix("target_matrix/")
            with z.open(base + "sequences_trainval.fasta") as f:
                tv = {_strip_accession(k): v for k, v in _read_fasta(f).items()}
            train_ids = z.read(base + "mmseqs_output/train.tsv").decode().splitlines()
            training = {tv[_strip_accession(line.split("\t", 1)[0])] for line in train_ids if line.strip()}
            duplicate = sorted(k for k in keep if seqs[k] in training)
            if len(duplicate) != audit["branches"][a]["overlap"]["test_scored_proteins_exact_seq_in_train"]:
                raise ValueError("Unexpected overlap")
            (root / f"{a}-overlap.json").write_text(json.dumps(duplicate))
            print(a, len(keep), len(terms))


def infer(root):
    import sys
    import time

    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    sys.path.insert(0, str(root.resolve()))
    from config import EMBED_MODEL_NAME, MODEL_NAMES
    from model import build_deepfri2_model

    if not torch.cuda.is_available():
        raise RuntimeError("Use a cluster GPU")
    seqs = json.loads((root / "inputs.json").read_text())
    ids = sorted(seqs, key=lambda k: len(seqs[k]))
    tokenizer = AutoTokenizer.from_pretrained("facebook/" + EMBED_MODEL_NAME, local_files_only=True)
    encoded = tokenizer([seqs[k] for k in ids], padding=True, return_tensors="pt")
    lengths = encoded["attention_mask"].sum(1)
    if lengths.tolist() != [2 + len(seqs[k]) for k in ids]:
        raise ValueError("Residue encoding changed")
    model = (
        AutoModelForMaskedLM.from_pretrained("facebook/" + EMBED_MODEL_NAME, local_files_only=True)
        .float()
        .eval()
        .cuda()
    )
    heads = {}
    for a in BRANCHES:
        size = len(json.loads((root / "params" / a / "terms.json").read_text()))
        heads[a] = build_deepfri2_model(
            a, MODEL_NAMES[a], size, "cuda", params_dir=root / "params", model_type="sequence"
        ).eval()
    tensors = {name: x.cuda() for name, x in encoded.items()}
    outputs = {a: [] for a in BRANCHES}
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(ids), 32):
            stop = min(i + 32, len(ids))
            width = int(lengths[stop - 1])
            batch = {k: x[i:stop, :width] for k, x in tensors.items()}
            # The encoder sees both special tokens. Pool only the start token and residues.
            hidden = model.esm(**batch).last_hidden_state[:, :-1]
            mask = batch["attention_mask"][:, 2:].bool()
            hidden = hidden.masked_fill(~batch["attention_mask"][:, 1:].bool().unsqueeze(-1), 0)
            for a, head in heads.items():
                outputs[a].append(head(hidden, None, mask).sigmoid())
            if i % 320 == 0:
                torch.cuda.synchronize()
                print(stop, width, time.monotonic() - start, flush=True)
        result = {a: torch.cat(v).cpu().numpy() for a, v in outputs.items()}
    np.savez(root / "predictions.npz", ids=ids, **result)
    print(len(ids), time.monotonic() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "infer"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root, args.repo, args.archive)
    else:
        infer(args.root)
