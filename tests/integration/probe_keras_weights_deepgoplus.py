# Evidence script, not a test (pytest collects only test_*.py).  Run from the worktree root:
#     .venv/bin/python tests/integration/probe_keras_weights_deepgoplus.py [n_proteins]
# Its output is quoted in reports/deepgoplus.md and docs/reproductions.md.
"""Load the authors' own trained Keras weights (`model.h5` of data-cafa.tar.gz) into OUR PyTorch
DeepGOCNN and check that our forward pass reproduces their published `predictions.pkl`.

`probe_published_deepgoplus.py` separates our evaluation from our training.  This probe separates
our *model* from our *training*: it uses our one-hot featuriser, our `deepgocnn` encoder and our
`flat` scorer, with every weight taken from their checkpoint.  If the scores agree, the
architecture, the kernel sizes and their order, the pooling, the output layer, the term order and
the sequence encoding are all exactly theirs, and any difference in a DeepGOCNN row we train here
is a difference in the training run alone.

`model.h5` (654 MB) is not in the snapshot's `members`, because the library has no Keras and the
file is only read here, as plain HDF5 arrays.  The probe extracts it on demand from the pinned
tarball into `<resource dir>/weights/` and reuses it afterwards; delete that directory to reclaim
the space.  Needs `h5py` (`uv pip install h5py`), which is not a dependency of the library.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "python")
from deepgolab.datasets._convert import frame_columns  # noqa: E402
from deepgolab.features.onehot import OneHot  # noqa: E402
from deepgolab.nn.encoders import DeepGOCNN  # noqa: E402
from deepgolab.nn.scorers import FlatScorer  # noqa: E402
from deepgolab.snapshot import Snapshot, safe_extract  # noqa: E402
from deepgolab.types import TermSpace  # noqa: E402

SNAP = Snapshot.load(Path(__file__).resolve().parents[2] / "snapshots" / "cafa3_deepgoplus.yaml")
TOLERANCE = 1e-4   # the checkpoint is float32 and so is our forward pass


def keras_weights() -> Path:
    """Extract `model.h5` from the pinned data-cafa.tar.gz (once) and return its path."""
    SNAP.fetch(["data_cafa"])
    res = SNAP.resource("data_cafa")
    archive = SNAP.path("data_cafa").parent / res.file_name()
    out = archive.parent / "weights"
    h5 = out / "model.h5"
    if not h5.exists():
        out.mkdir(parents=True, exist_ok=True)
        safe_extract(archive, out, "tar.gz", ["model.h5"])
    return h5


def build_model(terms, release: str = "go:keras-checkpoint"):
    enc = DeepGOCNN(input_shape=(21, 2000), preset="deepgoplus")
    sc = FlatScorer(in_dim=enc.out_dim, terms=TermSpace(release, np.asarray(terms, dtype=object)))
    import h5py
    with h5py.File(keras_weights(), "r") as f:
        w = f["model_weights"]
        for i, conv in enumerate(enc.convs):          # Keras (k, in, filters) -> torch (out, in, k)
            k = np.asarray(w[f"conv_{i}"][f"conv_{i}/kernel:0"])
            assert k.shape == (conv.kernel_size[0], 21, conv.out_channels), k.shape
            conv.weight.data = torch.from_numpy(k.transpose(2, 1, 0).copy())
            conv.bias.data = torch.from_numpy(np.asarray(w[f"conv_{i}"][f"conv_{i}/bias:0"]).copy())
        dense = np.asarray(w["dense_out"]["dense_out/kernel:0"])    # (8192, 5220) -> (5220, 8192)
        sc.linear.weight.data = torch.from_numpy(dense.T.copy())
        sc.linear.bias.data = torch.from_numpy(np.asarray(w["dense_out"]["dense_out/bias:0"]).copy())
    enc.eval()
    sc.eval()
    return enc, sc


def compare(n_proteins: int = 64, batch: int = 16) -> dict:
    SNAP.fetch(["data_cafa"])      # re-extracts predictions.pkl if another checkout dropped it
    root = SNAP.path("data_cafa")
    published = frame_columns(root / "predictions.pkl")   # their test frame WITH their own scores
    terms = list(frame_columns(root / "terms.pkl")["terms"])
    enc, sc = build_model(terms)
    sequences = published["sequences"][:n_proteins]
    ref = np.stack(published["preds"][:n_proteins]).astype(np.float64)
    feat = OneHot(preset="deepgoplus")
    ours = []
    with torch.no_grad():
        for s in range(0, len(sequences), batch):
            x = torch.from_numpy(feat.encode(sequences[s:s + batch]))
            ours.append(torch.sigmoid(sc(enc(x))).numpy())
    ours = np.concatenate(ours).astype(np.float64)
    d = np.abs(ours - ref)
    return {"n_proteins": len(sequences), "n_terms": ours.shape[1], "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()),
            "corr": float(np.corrcoef(ours.ravel(), ref.ravel())[0, 1])}


if __name__ == "__main__":
    r = compare(int(sys.argv[1]) if len(sys.argv) > 1 else 64)
    print(f"{r['n_proteins']} test proteins x {r['n_terms']} terms")
    print(f"max abs diff {r['max_abs_diff']:.3e}   mean abs diff {r['mean_abs_diff']:.3e}")
    print(f"correlation  {r['corr']:.8f}")
    print("PASS" if r["max_abs_diff"] < TOLERANCE else "FAIL")
