"""Production retraining with the pinned deepFRI2-trainer backend."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


def trainer_digest(root: Path) -> str:
    """Bind the model, loader, loss, loop and merged upstream settings to one revision."""
    digest = hashlib.sha256()
    for f in sorted([*root.glob("src/deepfri2_trainer/**/*.py"), *root.glob("configs/*.yaml")]):
        digest.update(f.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(f.read_bytes()).digest())
    return digest.hexdigest()


def training_loaders(cfg, targets):
    """Build only the published training partition when the test structures are unavailable."""
    from types import SimpleNamespace

    from deepfri2_trainer.utils.dataloader import DeepFRIDataset, create_data_loaders, get_data_config
    from torch.utils.data import ConcatDataset, DataLoader

    config = get_data_config(cfg.dataset_for("trainval"), cfg.datasets_dir)
    data = DeepFRIDataset(
        config["data_path"],
        targets.protein_vectors,
        emb_size=config["emb_size"],
        unfix_type="AFDB_v4",
        use_embeddings=cfg.use_embeddings,
        use_distograms=cfg.use_distograms,
        MAX_SEQ_LEN=int(cfg.data["max_seq_len"]),
        sigma_dist=int(cfg.data["sigma_dist"]),
    )
    kwargs = dict(batch_size=cfg.data["batch_size"], num_workers=cfg.data["num_workers"])
    train, valid = create_data_loaders(data, cfg.split_dir, seed=cfg.seed, **kwargs)
    merged = DataLoader(
        ConcatDataset([train.dataset, valid.dataset]),
        shuffle=True,
        **kwargs,
        pin_memory=True,
        collate_fn=train.collate_fn,
        generator=train.generator,
        worker_init_fn=train.worker_init_fn,
    )
    return SimpleNamespace(train=merged, eval=valid, test=None, emb_size=data.emb_size)


def test_available(cfg):
    """CAZy is a separate benchmark. GO testing requires only its own features."""
    if not cfg.use_distograms:
        return True
    return (cfg.datasets_dir / cfg.dataset_for("testset") / "distograms.idx").is_file()


def component_dir(root, catalogue_root, component, aspect):
    """Select both fusion inputs from the same workflow, with no implicit fallback."""
    if catalogue_root is not None:
        return catalogue_root / f"deepfri2-{component}" / aspect.lower()
    return root / "branches" / component / aspect.lower()


def load_inputs(root, aspect, recipe, catalogue_root=None):
    trainer = root / "trainer"
    if trainer_digest(trainer) != "3efcca2240c0e9fe6d28f50efe09cf7629cec6002988bea9af4d07e96b83c57d":
        raise ValueError("Expected deepFRI2-trainer 9edc355 source and configs")
    sys.path.insert(0, str(trainer / "src"))
    from deepfri2_trainer.config import load_config
    from deepfri2_trainer.data import build_loaders, load_targets

    os.environ["DEEPFRI2_SOURCE_DATA"] = str(root / "data/source_data/training")
    os.environ["DEEPFRI2_FRIDATA"] = str(root / "fridata")
    cfg = load_config(
        recipe["stage"],
        aspect,
        recipe["train_on"],
        trainer / "configs",
        overrides={
            "data": {"num_workers": recipe["workers"], "batch_size": recipe["batch_size"]},
            "training": {
                "num_epochs": recipe["epochs"],
                "learning_rate": recipe["learning_rate"],
                "seed": recipe["seed"],
                "selection": recipe["selection"],
            },
        },
    )
    targets = load_targets(cfg)
    if cfg.model_type == "fusion":
        # Use the two corresponding completed fits, never an implicit released fallback.
        refs = {}
        for component in ("sequence", "structure"):
            folder = component_dir(root, catalogue_root, component, aspect)
            reference = folder / "model.pth"
            metadata = json.loads((folder / "model.json").read_text())
            if (
                metadata["terms"] != targets.go_terms
                or metadata["aspect"] != aspect
                or metadata["recipe"]["stage"] != component
                or hashlib.sha256(reference.read_bytes()).hexdigest() != metadata["sha256"]
            ):
                raise ValueError(f"Invalid {component} branch")
            refs[component] = str(reference)
        cfg.raw["weights"] = {aspect: refs}
    can_test = test_available(cfg)
    if can_test:
        from dataclasses import replace

        loaders = build_loaders(cfg, replace(targets, protein_vectors_cazy=None))
    else:
        loaders = training_loaders(cfg, targets)
    stage = root / "stage" if (root / "stage/inputs.json").exists() else root
    terms = json.loads((stage / "params" / aspect / "terms.json").read_text())
    if targets.go_indices != {term: i for i, term in enumerate(terms)} or targets.go_terms != terms:
        raise ValueError("Released ontology columns differ from the training targets")
    test_ids = set(json.loads((stage / "inputs.json").read_text()))
    expected = test_ids.intersection(targets.protein_vectors_test)
    observed = {p.removesuffix("_A") for p in loaders.test.dataset.protein_ids} if can_test else expected
    if not expected or observed != expected or observed.intersection(targets.protein_vectors):
        raise ValueError("Incorrect test set or accession overlap")
    train, valid = loaders.train.dataset.datasets
    if set(train.protein_ids) & set(valid.protein_ids) or len(train) + len(valid) != len(
        targets.protein_vectors
    ):
        raise ValueError("Incomplete production split")
    return cfg, targets, loaders


def training_device(stage, check):
    if check:
        return "cpu"
    device = os.environ.get("PROTFUNC_FRI2_DEVICE", "cuda")
    if device not in ("cpu", "cuda") or (device == "cpu" and stage != "sequence"):
        raise ValueError("CPU training is supported only for the sequence model")
    return device


def run(root, out, aspect, recipe, *, check=False, pilot=False, catalogue_root=None):
    import numpy as np
    import torch

    cfg, targets, loaders = load_inputs(root, aspect, recipe, catalogue_root)
    from deepfri2_trainer.load_model import build_model
    from deepfri2_trainer.train import build_loss_kwargs
    from deepfri2_trainer.utils.training import (
        initialize_training,
        process_batch,
        seed_everything,
        train_epoch,
    )

    print(
        aspect,
        len(loaders.train.dataset),
        len(loaders.test.dataset) if loaders.test else "no test structures",
        targets.num_labels,
        flush=True,
    )
    seed_everything(cfg.seed)
    device = training_device(recipe["stage"], check)
    print("Training device" if not check else "Check device", device, flush=True)
    model = build_model(cfg, targets.num_labels, loaders.emb_size, device, go_terms=targets.go_terms)
    optimizer, loss = initialize_training(
        model, recipe["learning_rate"], **build_loss_kwargs(cfg, targets, device)
    )
    if check:
        with torch.no_grad():
            batch = next(iter(loaders.eval))
            x, d, y, mask = process_batch(batch, device, cfg.use_embeddings, cfg.use_distograms)
            if not torch.isfinite(loss(model.eval()(x, d, mask), y)):
                raise ValueError("Nonfinite validation batch")
        return
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "epoch.pt"
    start = 0
    if pilot and checkpoint.exists():
        raise ValueError("Run the pilot in a new directory")
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe or state["aspect"] != aspect or state["terms"] != targets.go_terms:
            raise ValueError("Checkpoint belongs to a different experiment")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        loaders.train.generator.set_state(state["shuffle"])
        if state.get("device", "cuda") != device:
            raise ValueError("Cannot resume on a different device")
        if device == "cuda":
            torch.cuda.set_rng_state(state["rng"])
        else:
            torch.set_rng_state(state["rng"])
        start = state["epoch"]
    stop = int(os.environ.get("PROTFUNC_FRI2_STOP_EPOCH", recipe["epochs"]))
    if not 1 <= stop <= recipe["epochs"]:
        raise ValueError("Stop epoch is outside this experiment")
    for epoch in range(start, stop):
        value, _, _ = train_epoch(
            model,
            loaders.train,
            optimizer,
            loss,
            device,
            cfg.use_embeddings,
            cfg.use_distograms,
            max_steps_per_epoch=(900 if recipe["stage"] == "structure" else 300) if pilot else None,
            grad_clip_max_norm=cfg.training["grad_clip_max_norm"],
        )
        print("epoch", epoch + 1, "loss", value, flush=True)
        if not np.isfinite(value):
            raise ValueError("Nonfinite training loss")
        if pilot:
            return
        torch.save(
            dict(
                epoch=epoch + 1,
                recipe=recipe,
                aspect=aspect,
                terms=targets.go_terms,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                shuffle=loaders.train.generator.get_state(),
                device=device,
                rng=torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state(),
            ),
            out / "next.pt",
        )
        os.replace(out / "next.pt", checkpoint)
    if max(start, stop) < recipe["epochs"]:
        print("Paused at epoch", max(start, stop), flush=True)
        return {"paused_epoch": max(start, stop)}
    torch.save(model.state_dict(), out / "model.pth")
    metadata = dict(
        device=device,
        terms=targets.go_terms,
        aspect=aspect,
        recipe=recipe,
        sha256=hashlib.sha256((out / "model.pth").read_bytes()).hexdigest(),
    )
    (out / "model.json").write_text(json.dumps(metadata, indent=2))
    if loaders.test is None:
        print("Weights saved. Test distograms are unavailable. No comparison was made.")
        return
    if catalogue_root is None:
        write_predictions(out, cfg, targets, loaders, model, device, metadata)


def check_predictions(out, aspect, recipe):
    """Do not score stale predictions from a different seed, stage or fit."""
    import numpy as np

    with np.load(out / "predictions.npz") as data:
        if str(data["aspect"]) != aspect or json.loads(str(data["recipe"])) != recipe:
            raise ValueError("DeepFRI2 predictions belong to another recipe or aspect")
        if "weights_sha256" in data:
            metadata = json.loads((out / "model.json").read_text())
            if metadata["sha256"] != str(data["weights_sha256"]):
                raise ValueError("Predictions differ from the selected fit")


def predict(root, out, aspect, recipe, *, catalogue_root=None):
    """Reopen a completed model on CPU, including fits saved before test features arrived."""
    import torch

    metadata = json.loads((out / "model.json").read_text())
    path = out / "model.pth"
    if metadata["aspect"] != aspect or metadata["recipe"] != recipe:
        raise ValueError("DeepFRI2 weights belong to another recipe or aspect")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
            raise ValueError("DeepFRI2 weights changed")
    cfg, targets, loaders = load_inputs(root, aspect, recipe, catalogue_root)
    if loaders.test is None:
        raise ValueError("Missing original AF3 test distograms")
    if metadata["terms"] != targets.go_terms:
        raise ValueError("DeepFRI2 label order changed")
    from deepfri2_trainer.load_model import build_model

    model = build_model(cfg, targets.num_labels, loaders.emb_size, "cpu", go_terms=targets.go_terms)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    write_predictions(out, cfg, targets, loaders, model, "cpu", metadata)


def write_predictions(out, cfg, targets, loaders, model, device, metadata):
    import numpy as np
    import torch
    from deepfri2_trainer.utils.training import process_batch

    ids, rows = [], []
    with torch.inference_mode():
        model.eval()
        for batch in loaders.test:
            x, d, _, mask = process_batch(batch, device, cfg.use_embeddings, cfg.use_distograms)
            rows.append(model(x, d, mask).sigmoid().cpu().numpy())
            ids.extend(p.removesuffix("_A") for p in batch[0])
    np.savez(
        out / "predictions.npz",
        ids=ids,
        terms=targets.go_terms,
        scores=np.concatenate(rows),
        aspect=metadata["aspect"],
        recipe=json.dumps(metadata["recipe"], sort_keys=True),
        weights_sha256=metadata["sha256"],
    )
