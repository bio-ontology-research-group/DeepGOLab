"""Build and select independent neural predictors with a common feature and label space."""

import hashlib
import json

import numpy as np
import torch
from safetensors.torch import load_model, save_model

from .predictor import NeuralPredictor


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def predictor(network, root, seed, *, inference_only=False):
    """Use the normal component registry for both imported and locally fitted models."""
    from .. import recipe  # noqa: F401  register dataset view featurizers

    cfg = network.model_dump()
    cfg["trainer"].update(seed=seed, regularizer_weight=cfg.pop("regularizer_weight"))
    scorer = cfg["scorer"]
    if scorer.get("axioms"):
        if inference_only:
            # The released state contains only supervised classes and hasFunction.
            scorer.pop("axioms")
            scorer.pop("axioms_sha256", None)
        else:
            scorer["axioms"] = str(root / scorer["axioms"])
    return NeuralPredictor(**cfg, floor=0.0)


def train_member(model, folder, identity, train, labels, valid, valid_labels):
    folder.mkdir(exist_ok=True, parents=True)
    metadata = folder / "fit.json"
    if metadata.exists():
        return read_fit(folder, identity)
    model.fit(train, labels, valid, valid_labels)
    epoch = model.fit_info["best_epoch"]
    loss = model.fit_info["history"][epoch]["val_loss"]
    if not np.isfinite(loss) or epoch < 0:
        raise ValueError("No finite validation checkpoint")
    weights = folder / "best.safetensors"
    pending = folder / "weights.partial"
    save_model(model.net, str(pending))
    pending.replace(weights)
    info = dict(identity=identity, epoch=epoch + 1, validation_loss=loss, weights=checksum(weights))
    (folder / "history.json").write_text(json.dumps(model.fit_info, allow_nan=False))
    pending = folder / "fit.partial"
    pending.write_text(json.dumps(info, indent=2, allow_nan=False))
    pending.replace(metadata)
    return info


def read_fit(folder, identity):
    info = json.loads((folder / "fit.json").read_text())
    if info["identity"] != identity or not np.isfinite(info["validation_loss"]):
        raise ValueError(f"Wrong experiment or invalid validation loss in {folder}")
    if checksum(folder / "best.safetensors") != info["weights"]:
        raise ValueError(f"Changed member weights in {folder}")
    return info


def select(fits, keep):
    if not 0 < keep <= len(fits) or any(not np.isfinite(m["validation_loss"]) for m in fits.values()):
        raise ValueError("Incomplete or invalid ensemble")
    return sorted(fits, key=lambda k: (fits[k]["validation_loss"], k))[:keep]


def restore(model, terms, folder):
    net = model._build_net(terms)
    load_model(net, str(folder / "best.safetensors"), strict=True)
    return net.eval()


def combine(arrays, operation):
    """Stream one member at a time, preserving float32 accumulation order."""
    result = None
    reduce = {"mean": np.add, "max": np.maximum, "min": np.minimum}[operation]
    for count, array in enumerate(arrays, 1):
        if not np.isfinite(array).all() or np.any((array < 0) | (array > 1)):
            raise ValueError("Invalid member probabilities")
        if result is None:
            result = array.copy()
        elif result.shape != array.shape:
            raise ValueError("Different member shapes")
        else:
            reduce(result, array, out=result)
    if result is None:
        raise ValueError("Empty ensemble")
    if operation == "mean":
        result /= count
    return result


@torch.inference_mode()
def probabilities(model, features, batch_size):
    return torch.cat([model(x).sigmoid() for x in features.split(batch_size)]).numpy()


def validate_network(network):
    """Check component names, constructor arguments and trainer settings without data or model allocation."""
    import inspect

    from .. import recipe  # noqa: F401  register the dataset feature views
    from ..registry import resolve
    from .trainer import TrainerConfig

    implicit = {
        "featurizer": {},
        "encoder": {"input_shape": None},
        "scorer": {"in_dim": None, "terms": None, "ontology": None},
        "loss": {},
    }
    for kind, extra in implicit.items():
        cfg = getattr(network, kind).copy()
        name = cfg.pop("name")
        try:
            constructor = resolve(kind, name)
            inspect.signature(constructor).bind(**cfg, **extra)
        except (TypeError, KeyError) as exc:
            raise ValueError(f"Invalid {kind} {name!r}: {exc}") from exc
    trainer = TrainerConfig.model_validate(network.trainer)
    if trainer.optimizer not in ("adam", "adamw", "keras_adam", "sgd"):
        raise ValueError(f"Unknown optimizer {trainer.optimizer!r}")
    if trainer.scheduler not in (None, "step", "multistep", "cosine", "plateau"):
        raise ValueError(f"Unknown scheduler {trainer.scheduler!r}")
    if not np.isfinite(trainer.lr) or trainer.lr <= 0 or trainer.num_workers < 0:
        raise ValueError("Expected a positive learning rate and nonnegative worker count")
