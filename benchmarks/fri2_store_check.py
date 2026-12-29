"""Compare stored sequence features with the in-memory deepFRI2 prediction replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from config import MODEL_NAMES
from dataloader import DeepFRIDataset
from model import build_deepfri2_model


@torch.inference_mode()
def check(root):
    test = next((root / "fridata/datasets").glob("*_test_AF3"))
    original = np.load(root / "predictions.npz")
    keys = original["ids"].tolist()
    dataset = DeepFRIDataset(
        test, dict.fromkeys(keys, torch.zeros(1)), use_distograms=False, unfix_type="chain"
    )
    if set(dataset.protein_ids) != {k + "_A" for k in keys}:
        raise ValueError("Test identifiers changed")
    heads = {}
    for branch in MODEL_NAMES:
        terms = json.loads((root / "params" / branch / "terms.json").read_text())
        heads[branch] = build_deepfri2_model(
            branch, MODEL_NAMES[branch], len(terms), "cpu", params_dir=root / "params", model_type="sequence"
        ).eval()
    outputs = {a: [] for a in heads}
    for ids, hidden, _, _, mask in torch.utils.data.DataLoader(dataset, batch_size=32, num_workers=0):
        for branch, head in heads.items():
            outputs[branch].append(head(hidden, None, mask).sigmoid())
    positions = {pid.removesuffix("_A"): i for i, pid in enumerate(dataset.protein_ids)}
    for branch in heads:
        pred = torch.cat(outputs[branch]).numpy()[[positions[k] for k in keys]]
        errors = np.abs(pred - original[branch])
        if not np.isfinite(errors).all():
            raise ValueError("Non-finite scores")
        print(
            branch,
            "proteins",
            len(keys),
            "max",
            float(errors.max()),
            "mean",
            float(errors.mean()),
            "proteins above 1e-4",
            int((errors.max(axis=1) > 1e-4).sum()),
            flush=True,
        )
    np.savez(
        root / "store-predictions.npz",
        ids=keys,
        **{a: torch.cat(out).numpy()[[positions[k] for k in keys]] for a, out in outputs.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check(parser.parse_args().root)
