"""Replay published TALE parameters in the library, checking against the original TF graph."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from deepgolab.nn.tale import TALE


def load_release(model, data):
    weights = dict(model.named_parameters())
    used = set()

    def copy(name, key):
        x = torch.from_numpy(data[key])
        if key.endswith("/kernel"):
            x = x.T if x.ndim == 2 else x.permute(2, 1, 0)
        if name == "labels.weight":
            x = torch.nn.functional.pad(x, (0, 0, 0, 1))
        if name == "tokens.weight":
            x[0].zero_()
        target = weights.pop(name)
        if target.shape != x.shape:
            raise ValueError(f"{name} shape mismatch")
        with torch.no_grad():
            target.copy_(x)
        used.add(key)

    def norm(dst, src):
        for p, suffix in (("weight", "scale"), ("bias", "bias")):
            copy(dst + "." + p, src + "/layer_normalization/layer_norm_" + suffix)

    copy("tokens.weight", "embedding_shared_weights/embedding_and_softmax/weights")
    copy("labels.weight", "label_embedding/weights")
    norm("norm", "encoder_stack")
    for i in range(len(model.layers)):
        dst = f"layers.{i}."
        src = f"encoder_stack/layer_{i}/"
        norm(dst + "norm1", src + "self_attention")
        norm(dst + "norm2", src + "ffn")
        for p, key in zip(("query", "key", "value", "out"), ("q", "k", "v", "output_transform"), strict=True):
            copy(dst + p + ".weight", src + "self_attention/self_attention/" + key + "/kernel")
        for j, key in ((0, "filter_layer"), (3, "output_layer")):
            for suffix, kind in (("weight", "kernel"), ("bias", "bias")):
                copy(dst + f"ff.{j}." + suffix, src + "ffn/feed_foward_network/" + key + "/" + kind)
    for dst, src in (("conv", "conv1d"), ("classifier", "dense_out")):
        copy(dst + ".weight", src + "/kernel")
        copy(dst + ".bias", src + "/bias")
    if weights or used != set(data.files) - {"inputs", "probabilities"}:
        raise ValueError("Unmatched parameters")


@torch.inference_mode()
def replay(args, aspect):
    from deepgolab.pugo_config import TaleConfig, strip_tale_defaults

    raw_cfg = yaml.safe_load(args.recipe.read_text())
    clean_cfg = {k: v for k, v in raw_cfg.items() if k not in ("method", "protocol", "no_hit")}
    parsed = TaleConfig.model_validate(clean_cfg)
    cfg = strip_tale_defaults(parsed.model_dump(exclude_none=True))
    path = args.data / f"{aspect}.npz"
    info = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Unexpected data")
    checks = json.loads((args.export / "checks.json").read_text())
    with np.load(path) as inp:
        model = TALE(parsed.model_dump(exclude_none=True), inp["ancestors"], inp["edges"]).eval()
        offsets, tokens = inp["test_offsets"], inp["test_tokens"]
        sizes = np.diff(offsets)
        if sizes.max() > parsed.length:
            raise ValueError("Test windowing required")
        pos = np.arange(parsed.length)
        x = np.where(pos < sizes[:, None], tokens[offsets[:-1, None] + pos], 0)
    device = args.device
    x = torch.as_tensor(x, dtype=torch.long, device=device)
    model.to(device)
    for member in (1, 2, 3):
        tag = f"{aspect}-{member}"
        with np.load(args.export / f"{tag}.npz") as data:
            load_release(model, data)
            ref = data["probabilities"]
            np.testing.assert_array_equal(data["inputs"], x[: len(ref)].cpu().numpy())
        probs = torch.cat([model(b).sigmoid() for b in x.split(32)]).cpu().numpy()
        err = np.abs(ref - probs[: len(ref)])
        print(tag, err.max(), err.mean(), flush=True)
        if not np.isfinite(probs).all() or err.max() > 1e-3:
            raise ValueError("Original graph mismatch")
        out = args.out / tag
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "test.npy", probs)
        meta = dict(
            recipe=cfg,
            data=info,
            aspect=aspect,
            member=member,
            source="released",
            checkpoint=checks[tag],
            max_error=float(err.max()),
            mean_error=float(err.mean()),
        )
        (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, default=Path("export"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--recipe", type=Path, default=Path("ours.yaml"))
    ap.add_argument("--out", type=Path, default=Path("released"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--aspects", nargs="+", default=["cc", "mf", "bp"])
    args = ap.parse_args()
    for a in args.aspects:
        replay(args, a)
