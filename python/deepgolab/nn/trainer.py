"""Training loop: Adam/AdamW/SGD, optional scheduler, AMP, gradient clipping, early stopping on the
validation loss or on a metric supplied by the caller, restoring the best state."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger("deepgolab.nn")


class EarlyStopping(BaseModel):
    """metric "val_loss" (minimised) or "custom" (the callable given to NeuralPredictor; maximised)."""

    metric: str = "val_loss"
    patience: int = 5
    min_delta: float = 0.0


class TrainerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = 30
    batch_size: int = 64
    shuffle: bool = True
    lr: float = 1e-3
    weight_decay: float = 0.0
    optimizer: str = "adam"  # adam | keras_adam | adamw | sgd
    eps: float = 1e-8  # Adam/AdamW denominator; torch uses 1e-8, Keras 1e-7 (deepgoplus.py trains in Keras)
    scheduler: str | None = None  # None | cosine | step | multistep | plateau
    scheduler_params: dict = Field(default_factory=dict)
    early_stopping: EarlyStopping | None = Field(default_factory=EarlyStopping)
    seed: int = 0
    device: str = "auto"  # auto | cpu | cuda | cuda:N
    amp: bool = False  # float16 autocast + GradScaler on CUDA, bfloat16 autocast on CPU
    dense_graph: bool = False
    num_workers: int = 0
    grad_clip: float | None = None
    validation_average: Literal["example", "batch"] = "example"
    regularizer_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    valid_fraction: float = 0.0  # held out from train when no validation set is given


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class KerasAdam(torch.optim.Adam):
    """TF 1.12 Keras Adam places epsilon before the second-moment bias correction.

    torch divides by sqrt(v / (1 - beta2**t)) + eps. Rescale eps each step to
    implement Keras's sqrt(v) + eps denominator with the same moments.
    All parameters in a group must advance together, as in the dense Keras model.
    """

    def step(self, closure=None):
        if closure is not None:
            raise ValueError("keras_adam requires explicit gradients")
        eps = [g["eps"] for g in self.param_groups]
        try:
            for group in self.param_groups:
                if any(p.grad is None for p in group["params"]):
                    raise ValueError("keras_adam expects a gradient for every parameter")
                state = self.state.get(group["params"][0], {})
                step = int(state.get("step", 0)) + 1
                group["eps"] /= math.sqrt(1 - group["betas"][1] ** step)
            return super().step()
        finally:
            for group, original in zip(self.param_groups, eps):
                group["eps"] = original


def make_optimizer(params, cfg: TrainerConfig):
    if cfg.optimizer == "keras_adam":
        return KerasAdam(params, lr=cfg.lr, weight_decay=cfg.weight_decay, eps=cfg.eps)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay, eps=cfg.eps)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, eps=cfg.eps)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            params,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            momentum=cfg.scheduler_params.get("momentum", 0.9),
        )
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


def make_scheduler(opt, cfg: TrainerConfig):
    p = {k: v for k, v in cfg.scheduler_params.items() if k != "momentum"}
    if cfg.scheduler is None:
        return None
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=p.get("T_max", cfg.epochs), **{k: v for k, v in p.items() if k != "T_max"}
        )
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(opt, **({"step_size": 10, "gamma": 0.1} | p))
    if cfg.scheduler == "multistep":  # DeepGOZero: milestones [5, 20], DeepGO2 MLP/CNN: [1, 3]; gamma 0.1
        return torch.optim.lr_scheduler.MultiStepLR(opt, **({"milestones": [1, 3], "gamma": 0.1} | p))
    if cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **({"factor": 0.1, "patience": 2} | p))
    raise ValueError(f"unknown scheduler {cfg.scheduler!r}")


class Trainer:
    def __init__(self, cfg: TrainerConfig, *, prepare_input=None, optimizer_factory=None):
        if cfg.dense_graph and (prepare_input is not None or optimizer_factory is not None):
            raise ValueError("Dense CUDA graphs require the standard input and optimizer")
        self.prepare_input = prepare_input
        self.optimizer_factory = optimizer_factory
        self.cfg = cfg
        self.device = resolve_device(cfg.device)

    def _input(self, x):
        if self.prepare_input is not None:
            return self.prepare_input(x, self.device)
        return x.to(self.device, non_blocking=True).float()

    def _autocast(self):
        if not self.cfg.amp:
            return torch.autocast(self.device.type, enabled=False)
        return torch.autocast(
            self.device.type, dtype=torch.float16 if self.device.type == "cuda" else torch.bfloat16
        )

    def run(
        self,
        net: torch.nn.Module,
        loss_fn: torch.nn.Module,
        train_loader,
        train_sampler,
        valid_loader=None,
        metric_fn: Callable[[], float] | None = None,
        on_improve: Callable[[dict], None] | None = None,
    ) -> dict:
        """Train `net`; returns history. `metric_fn()` evaluates the (eval-mode) net on validation data."""
        cfg = self.cfg
        net.to(self.device)
        loss_fn.to(self.device)
        if cfg.dense_graph:
            if cfg.validation_average != "example":
                raise ValueError("Dense graphs require example-weighted validation")
            from .scorers import FlatScorer

            if type(getattr(net, "scorer", None)) is not FlatScorer:
                raise ValueError("Dense graphs require a flat scorer without regularization")
            if (
                self.device.type != "cuda"
                or cfg.optimizer != "adam"
                or cfg.amp
                or cfg.grad_clip
                or cfg.scheduler not in (None, "multistep")
            ):
                raise ValueError("Dense graphs require CUDA Adam, full precision and no clipping")
            opt = torch.optim.Adam(
                net.parameters(),
                lr=torch.tensor(cfg.lr, device=self.device),
                eps=cfg.eps,
                weight_decay=cfg.weight_decay,
                fused=True,
                capturable=True,
            )
        elif self.optimizer_factory is not None:
            opt = self.optimizer_factory(net.parameters())
        else:
            opt = make_optimizer(net.parameters(), cfg)
        sched = make_scheduler(opt, cfg)
        scaler = torch.amp.GradScaler("cuda") if cfg.amp and self.device.type == "cuda" else None
        es = cfg.early_stopping if (valid_loader is not None or metric_fn is not None) else None
        use_metric = es is not None and es.metric != "val_loss"
        if use_metric and metric_fn is None:
            raise ValueError("early_stopping.metric='custom' needs a metric callable")
        sign = -1.0 if use_metric else 1.0  # we always minimise sign * score
        best, best_epoch, best_state, bad = math.inf, -1, None, 0
        from .resume import EpochState

        resume = EpochState(net, opt, sched, scaler, cfg, self.device)
        history = []
        restored = resume.load()
        if restored is not None:
            history, best, best_epoch, best_state, bad = restored
        graph = None
        if cfg.dense_graph and len(history) < cfg.epochs and not (es and bad and bad >= es.patience):
            from .dense_graph import DenseGraph

            for group in opt.param_groups:
                for key in ("lr", "initial_lr"):
                    if isinstance(group.get(key), torch.Tensor):
                        group[key] = group[key].to(self.device)
            graph = DenseGraph(net, loss_fn, opt, train_loader, valid_loader, self.device, cfg.batch_size)
        for epoch in range(len(history), cfg.epochs):
            if es is not None and bad and bad >= es.patience:
                break
            train_sampler.set_epoch(epoch)
            net.train()
            tot, cnt = 0.0, 0
            if graph is not None:
                tot, cnt = graph.epoch(train_sampler), 1
            for x, y in () if graph is not None else train_loader:
                x = self._input(x)
                y = y.to(self.device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with self._autocast():
                    logits = net(x)
                loss = loss_fn(logits.float(), y)
                if cfg.regularizer_weight:
                    loss = loss + cfg.regularizer_weight * net.regularizer().to(self.device)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if cfg.grad_clip:
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    if cfg.grad_clip:
                        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
                    opt.step()
                tot += float(loss.detach()) * len(y)
                cnt += len(y)
            rec = {"epoch": epoch, "train_loss": tot / max(cnt, 1)}
            if valid_loader is not None:
                rec["val_loss"] = (
                    graph.validation() if graph else self.evaluate_loss(net, loss_fn, valid_loader)
                )
            net.eval()
            if metric_fn is not None:
                with torch.no_grad():
                    rec["val_metric"] = float(metric_fn())
            history.append(rec)
            log.info("epoch %d %s", epoch, rec)
            if sched is not None:
                if cfg.scheduler == "plateau":
                    sched.step(rec.get("val_loss", rec["train_loss"]))
                else:
                    sched.step()
            if es is None:
                resume.save(
                    history,
                    best,
                    best_epoch,
                    best_state,
                    bad,
                    final=epoch + 1 == cfg.epochs or bool(es and bad and bad >= es.patience),
                )
                continue
            score = sign * (rec["val_metric"] if use_metric else rec["val_loss"])
            if score < best - es.min_delta or best_state is None:
                best, best_epoch, bad = score, epoch, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
                if on_improve is not None:
                    on_improve(best_state)
            else:
                bad += 1
            resume.save(
                history,
                best,
                best_epoch,
                best_state,
                bad,
                final=epoch + 1 == cfg.epochs or bool(es and bad and bad >= es.patience),
            )
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return {
            "history": history,
            "best_epoch": best_epoch if es is not None else len(history) - 1,
            "stopped_epoch": len(history) - 1,
        }

    @torch.no_grad()
    def evaluate_loss(self, net, loss_fn, loader) -> float:
        net.eval()
        tot, cnt = 0.0, 0
        for x, y in loader:
            x = self._input(x)
            y = y.to(self.device)
            with self._autocast():
                logits = net(x)
            weight = len(y) if self.cfg.validation_average == "example" else 1
            tot += float(loss_fn(logits.float(), y)) * weight
            cnt += weight
        return tot / max(cnt, 1)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
