"""Apply DeepFRI graph weights to the GearNet test structures on CPU."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import zipfile
from pathlib import Path

import h5py
import numpy as np
from Bio.SeqUtils import seq1
from fri1_architecture import inference_config

os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf
import tf_keras as keras

ALPHABET = "-DGULNTKHYWC PVSOIEFXQABZRM".replace(" ", "")
REV = "3bd6c7eae67894ccedbe1117e33b3abe544bca71"


def layers_from(repo):
    path = repo / "deepfrier/layers.py"
    if path.read_bytes() != subprocess.check_output(
        ["git", "-C", str(repo), "show", REV + ":deepfrier/layers.py"]
    ):
        raise ValueError("Unexpected DeepFRI graph code")
    spec = importlib.util.spec_from_file_location("reference_layers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_test(archive, cmap_type="ca"):
    if cmap_type not in ("ca", "cb"):
        raise ValueError(f"Unsupported contact atom type {cmap_type!r}")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "376be1f088cd1fe720e1eaafb701b5cb":
            raise ValueError("Unexpected GearNet archive")
    with zipfile.ZipFile(archive) as z:
        flags = z.read("GeneOntology/nrPDB-GO_test.csv")
        keep = {r[0] for r in list(csv.reader(io.StringIO(flags.decode())))[1:] if r[5] == "1"}
        rows = list(
            csv.reader(io.StringIO(z.read("GeneOntology/nrPDB-GO_annot.tsv").decode()), delimiter="\t")
        )
        with zipfile.ZipFile(io.BytesIO(z.read("GeneOntology/test.zip"))) as structures:
            inputs = []
            for k in sorted(structures.namelist()):
                pid = Path(k).name.split("_")[0]
                if not k.endswith(".pdb") or pid not in keep:
                    continue
                ca_atoms = {}
                cb_atoms = {}
                for line in structures.read(k).decode().splitlines():
                    atom_name = line[12:16].strip() if line.startswith("ATOM") else ""
                    if atom_name in ("CA", "CB"):
                        # The archive prints multi-character chains in full,
                        # shifting all subsequent fixed-width fields.
                        chain = pid.split("-", 1)[1]
                        if len(chain) > 1:
                            if line[21 : 21 + len(chain)] != chain:
                                raise ValueError((k, line))
                            line = line[:22] + line[21 + len(chain) :]
                        key = line[21:27]
                        bucket = ca_atoms if atom_name == "CA" else cb_atoms
                        if key not in bucket or float(line[54:60]) > float(bucket[key][54:60]):
                            bucket[key] = line
                seq = seq1("".join(s[17:20] for s in ca_atoms.values()))
                selected = (
                    [cb_atoms.get(key, ca_line) for key, ca_line in ca_atoms.items()]
                    if cmap_type == "cb"
                    else list(ca_atoms.values())
                )
                coords = np.array([[float(s[i : i + 8]) for i in (30, 38, 46)] for s in selected], np.float32)
                if not len(seq) or len(seq) != len(coords):
                    raise ValueError(pid)
                inputs.append((pid, seq, coords))
    return inputs, rows


def seqres_control(inputs, full_sequences):
    """Sensitivity test using full deposited sequences and the release's missing-residue rule."""
    from Bio import Align, SeqIO

    seqs = {r.id: str(r.seq) for r in SeqIO.parse(full_sequences, "fasta")}
    aligner = Align.PairwiseAligner()
    aligner.match_score = 1
    aligner.mismatch_score = 0
    aligner.gap_score = 0
    result = []
    for pid, observed, xyz in inputs:
        # The replacement chain 6UIQ-A has no sequence in the original split.
        full = observed if pid == "6UIQ-A" else seqs[pid]
        if observed == full:
            result.append((pid, full, xyz))
            continue
        coords = np.full((len(full), 3), np.nan, np.float32)
        rows, cols = next(aligner.align(full, observed)).indices
        for i, j in zip(rows, cols):
            if i >= 0 and j >= 0 and full[i] == observed[j]:
                coords[i] = xyz[j]
        result.append((pid, full, coords))
    print("sequences changed", sum(x[1] != y[1] for x, y in zip(inputs, result)))
    return result


def predict(
    inputs,
    rows,
    models,
    ref,
    a,
    out,
    *,
    align=False,
    weights=None,
    cmap_type="ca",
    cmap_thresh=10.0,
    batch_size=12,
    max_batch_error=0.001,
    seq_source="ca_atoms",
):
    idx = ("mf", "bp", "cc").index(a)
    prefix = Path(json.loads((models / "model_config.json").read_text())["gcn"]["models"][a]).name
    params = json.loads((models / (prefix + "_model_params.json")).read_text())
    path = models / (prefix + ".hdf5")
    terms = rows[4 * idx + 1]
    run = json.loads(weights.with_name("params.json").read_text()) if weights else {}
    if weights is not None:
        active_params = {
            **params,
            "goterms": run["goterms"] if align else params["goterms"],
            "gc_layer": run["gc_layer"],
            "gc_dims": run["gc_dims"],
            "fc_dims": run["fc_dims"],
            "cmap_type": cmap_type,
            "cmap_thresh": float(cmap_thresh),
        }
    else:
        if (
            params.get("cmap_type", "ca") != cmap_type
            or abs(float(params["cmap_thresh"]) - float(cmap_thresh)) > 1e-6
        ):
            raise ValueError("Released weights require ca contacts at threshold 10.0")
        active_params = params
    source = active_params["goterms"]
    if len(set(source)) != len(source) or (not align and terms != source):
        raise ValueError("Incorrect label order")
    with h5py.File(path) as f:
        raw = f.attrs["model_config"]
    raw = inference_config(raw, active_params, weights)
    # Keras's HDF5 loader converts the two CuDNN bias vectors for a CPU LSTM.
    model = keras.models.model_from_json(raw.replace("CuDNNLSTM", "LSTM"), custom_objects=vars(ref))
    # Topological load without skip_mismatch replaces every layer when replaying a retrain.
    model.load_weights(path if weights is None else weights)
    embed = keras.Model(model.get_layer("seq").output, model.get_layer("activation").output)
    gc_types = (
        ref.MultiGraphConv,
        ref.GraphConv,
        ref.SAGEConv,
        ref.ChebConv,
        ref.GAT,
        ref.NoGraphConv,
    )
    conv = [m for m in model.layers if isinstance(m, gc_types)]
    if len(conv) != len(active_params["gc_dims"]) or any(
        type(m).__name__ != active_params["gc_layer"] for m in conv
    ):
        raise ValueError("Unexpected DeepFRI architecture")
    pool_idx = model.layers.index(model.get_layer("SumPooling"))
    labels_idx = model.layers.index(model.get_layer("labels"))
    fc_layers = [m for m in model.layers[pool_idx + 1 : labels_idx] if isinstance(m, keras.layers.Dense)]
    if len(fc_layers) != len(active_params["fc_dims"]):
        raise ValueError("Unexpected DeepFRI dense head")
    output = model.get_layer("labels")

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, None, None], tf.float32),
            tf.TensorSpec([None, None, 26], tf.float32),
        ]
    )
    def batch(adj, onehot):
        hidden = embed(onehot, training=False)
        mask = tf.reduce_sum(onehot, axis=-1, keepdims=True)
        pooled = []
        for gc in conv:
            hidden = gc([hidden * mask, adj])
            pooled.append(tf.reduce_sum(hidden * mask, axis=1))
        x = tf.concat(pooled, axis=-1) if len(pooled) > 1 else pooled[0]
        for fc in fc_layers:
            x = fc(x)
        return output(x)[:, :, 0]

    ids = [r[0] for r in inputs]
    labels = {row[0]: set(row[1 + idx].split(",")) for row in rows[13:]}
    truth = np.array([[t in labels[p] for t in terms] for p in ids], bool)
    predictions = np.empty((len(ids), len(source)), np.float32)
    error = 0.0
    order = sorted(range(len(ids)), key=lambda i: len(inputs[i][1]))
    eye = np.eye(26, dtype=np.float32)
    step = int(batch_size)
    thresh = float(cmap_thresh)
    probe_starts = {0, (1200 // step) * step, (2400 // step) * step}
    for start in range(0, len(order), step):
        indices = order[start : start + step]
        length = max(len(inputs[i][1]) for i in indices)
        onehot = np.zeros((len(indices), length, 26), dtype=np.float32)
        adj = np.zeros((len(indices), length, length), dtype=np.float32)
        for j, i in enumerate(indices):
            pid, seq, coords = inputs[i]
            n = len(seq)
            onehot[j, :n] = eye[[ALPHABET.index(c) for c in seq]]
            adj[j, :n, :n] = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1) < thresh
            gaps = np.flatnonzero(np.isnan(coords[:, 0]))
            adj[j, gaps, gaps] = 1
            internal = gaps[gaps + 1 < n]
            adj[j, internal, internal + 1] = adj[j, internal + 1, internal] = 1
        vals = batch(adj, onehot).numpy()
        if start in probe_starts:
            n = len(inputs[indices[0]][1])
            refvals = model([adj[:1, :n, :n], onehot[:1, :n]], training=False).numpy()[0, :, 0]
            error = max(error, float(np.max(np.abs(refvals - vals[0]))))
            print(a, start, length, "max batch difference", error, flush=True)
            if error > float(max_batch_error):
                raise ValueError("Batched predictions differ from original")
        if not np.isfinite(vals).all():
            raise ValueError("Invalid probabilities")
        predictions[indices] = vals
        if start % max(step, (240 // step) * step or step) == 0:
            print(a, start, len(ids), length, flush=True)
    if align:
        lookup = {t: i for i, t in enumerate(source)}
        np.savez(out / (a + "-original.npz"), ids=ids, terms=source, scores=predictions)
        aligned = np.zeros(truth.shape, dtype=np.float32)
        for col, term in enumerate(terms):
            if term in lookup:
                aligned[:, col] = predictions[:, lookup[term]]
        predictions = aligned
    with (weights or path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    np.savez(
        out / (a + ".npz"),
        ids=ids,
        terms=terms,
        labels=truth,
        scores=predictions,
        max_batch_error=error,
        training_source=run["split"] if weights else "released",
        graph_activation=conv[0].activation.__name__,
        mask_padding=run.get("mask_padding", False),
        gc_layer=active_params["gc_layer"],
        gc_dims=active_params["gc_dims"],
        fc_dims=active_params["fc_dims"],
        cmap_type=cmap_type,
        cmap_thresh=float(cmap_thresh),
        use_lm=run.get("use_lm", True),
        seq_source=seq_source,
        pilot=run.get("pilot", False),
        weights_sha256=digest,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "models", "archive", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--aspects", nargs="+", default=["mf", "cc", "bp"])
    p.add_argument("--align", action="store_true", help="Match by GO ID and score absent terms as zero")
    p.add_argument("--seqres", type=Path, help="Full test sequence FASTA for the alignment sensitivity check")
    p.add_argument("--weights", type=Path, help="Complete Keras weights from one training run")
    p.add_argument("--cmap-type", choices=["ca", "cb"], default="ca")
    p.add_argument("--cmap-thresh", type=float, default=10.0)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--max-batch-error", type=float, default=0.001)
    args = p.parse_args()
    if args.weights and len(args.aspects) != 1:
        p.error("Use the matching single-aspect architecture for retrained weights")
    args.out.mkdir(exist_ok=True, parents=True)
    ref = layers_from(args.repo)
    inputs, rows = read_test(args.archive, cmap_type=args.cmap_type)
    seq_source = "ca_atoms"
    if args.seqres:
        inputs = seqres_control(inputs, args.seqres)
        seq_source = "seqres"
    print(len(inputs), "test structures", flush=True)
    for a in args.aspects:
        predict(
            inputs,
            rows,
            args.models,
            ref,
            a,
            args.out,
            align=args.align,
            weights=args.weights,
            cmap_type=args.cmap_type,
            cmap_thresh=args.cmap_thresh,
            batch_size=args.batch_size,
            max_batch_error=args.max_batch_error,
            seq_source=seq_source,
        )
