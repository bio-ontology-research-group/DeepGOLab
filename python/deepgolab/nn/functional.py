"""Fit ordinary PyTorch modules with the existing DeepGO Lab trainer."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from scipy import sparse
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..pfp import Examples
from ..types import ProteinSet, ProteinTermMatrix, TermSpace
from .data import EpochBatches, dense_rows
from .trainer import Trainer, TrainerConfig, seed_everything


def to_device(x, device):
    """Preserve token indices, masks and graph objects, including PyG Batch."""
    if hasattr(x, "to"):
        return x.to(device)
    if isinstance(x, dict):
        return {k: to_device(v, device) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(to_device(v, device) for v in x)
    return torch.as_tensor(x, device=device)


def _identity(x):
    return x


class _Batches(Dataset):
    def __init__(self, proteins, inputs, labels=None, targets=None):
        self.proteins = proteins
        self.inputs = inputs
        self.labels = labels
        self.targets = targets

    def __len__(self):
        return len(self.proteins)

    def __getitem__(self, idx):
        batch = self.proteins.subset(self.proteins.ids[idx])
        x = self.inputs(batch)
        if self.labels is None:
            return x
        y = torch.from_numpy(dense_rows(self.labels.matrix, idx))
        if self.targets is not None:
            y = self.targets(batch.ids, self.labels.terms, y)
            if not isinstance(y, torch.Tensor) or not y.ndim or len(y) != len(batch):
                raise ValueError("targets must return a tensor with one row per protein")
        return x, y


def _loader(data, config, shuffle=False):
    sampler = EpochBatches(len(data), config.batch_size, shuffle, config.seed)
    return DataLoader(
        data, sampler=sampler, batch_size=None, collate_fn=_identity, num_workers=config.num_workers
    )


class _Loss(nn.Module):
    def __init__(self, loss):
        super().__init__()
        self.loss = loss

    def forward(self, logits, targets):
        if not logits.ndim or len(logits) != len(targets):
            raise ValueError("Expected one output row per protein")
        loss = self.loss(logits, targets)
        if loss.ndim != 0:
            raise ValueError("loss must return a scalar")
        return loss


@dataclass
class TorchScores:
    """The fitted module remains available for analysis and state_dict export."""

    model: nn.Module
    inputs: Callable
    terms: TermSpace
    probabilities: Callable
    config: TrainerConfig
    trainer: Trainer
    history: dict

    @torch.no_grad()
    def __call__(self, query: ProteinSet):
        self.model.eval()
        parts = []
        for x in _loader(_Batches(query, self.inputs), self.config):
            out = self.model(self.trainer.prepare_input(x, self.trainer.device))
            scores = self.probabilities(out.float())
            if scores.ndim != 2 or scores.shape[1] != len(self.terms):
                raise ValueError("Expected a protein by term score matrix")
            parts.append(sparse.csr_matrix(scores.cpu().numpy()))
        matrix = sparse.vstack(parts) if parts else sparse.csr_matrix((0, len(self.terms)))
        return ProteinTermMatrix(query.ids, self.terms, matrix)


def _fit(
    train: Examples,
    valid: Examples | None,
    *,
    model,
    inputs,
    loss,
    optimizer,
    probabilities,
    targets,
    prepare_input,
    config,
):
    if os.environ.get("PROTFUNC_NO_TRAIN"):
        raise RuntimeError("Training disabled with PROTFUNC_NO_TRAIN")
    seed_everything(config.seed)
    net = model(train)
    if not isinstance(net, nn.Module):
        raise TypeError("model(train) must construct a fresh torch.nn.Module")
    if not hasattr(net, "regularizer"):
        if "regularizer_weight" in config.model_fields_set and config.regularizer_weight:
            raise ValueError("Set a regularizer weight only for modules defining regularizer()")
        config = config.model_copy(update={"regularizer_weight": 0.0})
    trainer = Trainer(config, prepare_input=prepare_input, optimizer_factory=optimizer)
    batches = _loader(_Batches(train.proteins, inputs, train.labels, targets), config, config.shuffle)
    validation = None
    if valid is not None:
        validation = _loader(_Batches(valid.proteins, inputs, valid.labels, targets), config)
    history = trainer.run(net, _Loss(copy.deepcopy(loss)), batches, batches.sampler, validation)
    return TorchScores(net, inputs, train.terms, probabilities, config, trainer, history)


def torch_fit(
    model: Callable[[Examples], nn.Module],
    inputs: Callable[[ProteinSet], object],
    *,
    loss=nn.functional.binary_cross_entropy_with_logits,
    optimizer=None,
    probabilities=torch.sigmoid,
    targets=None,
    prepare_input=to_device,
    **training,
):
    """Return fit(train, valid). Pass TrainerConfig options as keyword arguments.

    model(train) creates a fresh module. inputs(proteins) builds a single batch.
    optimizer(parameters) optionally constructs a PyTorch optimizer. targets(ids,
    terms, labels) may attach observation masks or weights to the loss targets.
    """
    cfg = TrainerConfig(**training)
    if cfg.valid_fraction:
        raise ValueError("Put validation proteins in the split")
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.num_workers < 0:
        raise ValueError("Use positive epochs and batch_size, and nonnegative num_workers")
    if optimizer is not None and {"lr", "eps", "weight_decay"} & training.keys():
        raise ValueError("Pass optimizer settings to the optimizer factory")
    if isinstance(optimizer, str):
        raise TypeError("Supply an optimizer factory such as functools.partial(torch.optim.Adam, lr=0.001)")
    if isinstance(model, nn.Module):
        raise TypeError("Supply a factory model(train) to create fresh parameters per fold")
    return partial(
        _fit,
        model=model,
        inputs=inputs,
        loss=loss,
        optimizer=optimizer,
        probabilities=probabilities,
        targets=targets,
        prepare_input=prepare_input,
        config=cfg,
    )
